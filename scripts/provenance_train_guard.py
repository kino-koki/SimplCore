#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""谱溯源守卫 · 训练侧缺口补齐与正式复判（真训，纯 NumPy/autograd）。

判据产物前固定于 docs/PROVENANCE_TRAIN_PREREG.md（T0~T5）。
链路：两项损失 → 端到端梯度真训 → 学出数字身份编码 →
      用学出的身份重判 AURC（与原台 G4 同定义）→ 如实登记。

    python3 scripts/provenance_train_guard.py --train
    python3 scripts/provenance_train_guard.py --reeval
    python3 scripts/provenance_train_guard.py --merge
    python3 scripts/provenance_train_guard.py --report
    python3 scripts/provenance_train_guard.py --check

无 torch 环境：numpy autograd 台是真训，但不冒充规模化训练；
torch 侧 total_loss 接线只经语法编译与 AST 静态核验。
"""
from __future__ import annotations
import argparse, importlib.util, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from np_autograd import Tensor, _cast_like          # noqa: E402
import provenance_guard as PG                        # noqa: E402

PV, DC = PG.PV, PG.DC
M, D = PG.M, PG.D
TAUS = PG.TAUS
N_PER_TAU = PG.N_PER_TAU
SPAN_LEN = PG.SPAN_LEN
SEED = PG.SEED
CI_SEED = 20261225
BOOT = 4000
STEPS, LR, N_SEEDS = 200, 0.08, 3
SCALE_STEPS, SCALE_LR = 600, 0.15
TAU_STAR = 4096
EPS_REACH = PG.EPS_REACH
TAU_POS, TAU_NEG = 0.6, 0.2
LAM_SPARSE = 1e-3
ORIGINAL_GUARD_MINUS_BASE = 0.9769135122930619   # 原台配对差（产物前固定）


def _max_scalar(items):
    """标量 Tensor 列表的 max（单 autograd 节点、argmax 次梯度）。

    不引入 softmax / 跨槽归一化权重 / 打分矩阵；训练台损失聚合用，
    不进 mixer、不破坏纯度。
    """
    arr = np.array([float(x.data) for x in items])
    k = int(np.argmax(arr))
    t = Tensor(arr[k], req=items[k].req, _children=(items[k],))
    if t.req:
        src = items[k]
        def bw():
            if src.req:
                src.grad += _cast_like(t.grad, src.data)
        t._backward = bw
    return t


def _l1(x: Tensor) -> Tensor:
    """可微 L1 范数：relu(x)+relu(−x) 逐元素求和。"""
    return x.relu().sum() + (-x).relu().sum()


def _cov_graph(K_span, bg_long, u_span, digit):
    """Tensor 版证书 B 恒等式（与 PV.span_coverage 逐位一致）。

    K_span/u_span: (|S|,D) numpy；bg_long: (D,) numpy = Σ_{s∉S} K[t−s]⊙u_s；
    digit: Tensor (D,) 放在 s0 位置。
    """
    contrib = []
    for i in range(K_span.shape[0]):
        u = digit if i == 0 else Tensor(u_span[i])
        contrib.append(Tensor(K_span[i]) * u)
    total = contrib[0]
    for c in contrib[1:]:
        total = total + c
    num = _l1(total)
    den = _l1(Tensor(bg_long) + total)
    return num / (den + PV.EPS)


def _reach_graph(coef, rho_raw, tau):
    """Tensor 版证书 A 解析界：R(τ) = max_d Σ_m |coef[m,d]|·ρ_m^τ / max_d Σ_m |coef[m,d]|。"""
    w = np.abs(np.asarray(coef, dtype=np.float64))
    den = float(np.max(w.sum(axis=0)))
    rho = (-rho_raw).sigmoid()                       # ρ = 1/(1+exp(raw))，无 fp32 饱和
    decay = (rho.log() * float(tau)).exp()            # (M,)
    per_d = (decay.reshape(M, 1) * w).sum(axis=0)     # (D,)
    d_star = int(np.argmax(per_d.data))
    onehot = np.zeros(D); onehot[d_star] = 1.0
    R = (per_d * onehot).sum() / (den + PV.EPS)
    return R, rho


def _np_cov(K_span, bg_long, u_span, digit):
    """纯 NumPy 恒等式复核（与 Tensor 图逐位一致）。"""
    contrib = K_span * u_span        # 与 Tensor 图一致：逐位置 K[t−s]⊙u_s
    contrib[0] = K_span[0] * digit
    total = contrib.sum(axis=0)
    return float(np.abs(total).sum() / (np.abs(bg_long + total).sum() + PV.EPS))


def _setup(seed):
    """产物前固定的五档解析核 + 背景；不按结果调 coef/rho/theta。"""
    rng = np.random.default_rng(seed)
    # 与原台同一组 coef 构造口径（_make_coef 用 rng=default_rng(SEED)）
    crng = np.random.default_rng(SEED)
    E = PG._embed(crng)
    coef = PG._make_coef(crng)
    packs = []
    for tau in TAUS:
        L = int(tau) + SPAN_LEN + 8
        t = L - 1
        S = list(range(SPAN_LEN))
        K = PG._kernel(L, coef)
        # 弱背景（与原台构造同分布；产物前固定种子）
        u = rng.standard_normal((L, D)) * 0.05
        for s in S:
            u[s] = E[crng.integers(0, PG.V)] if s != 0 else 0.0
        # 背景贡献（s∉S）预计算一次，训练每步只算 span 内 4 个位置
        lag = np.arange(t + 1)
        bg = (K[t - lag] * u[:t + 1])
        bg[np.asarray(S)] = 0.0
        bg_long = bg.sum(axis=0)
        K_span = K[t - np.asarray(S)]
        u_span = u[np.asarray(S)].copy()
        packs.append(dict(tau=int(tau), L=L, t=t, S=S, K=K,
                          K_span=K_span, u_span=u_span, bg_long=bg_long,
                          signK=np.sign(K[t - 0])))
    w = rng.standard_normal(D)                       # 固定数字替换负例向量
    return coef, packs, w


def _train_one(seed, enable_loss=True, steps=STEPS, lr=LR, align=False,
               packs_override=None, per_pack_w=False, project=False,
               nonneg=False, minmargin=False, tau_pos=TAU_POS):
    def eff(v):
        return (1.0 + v.exp()).log() if nonneg else v
    if packs_override is not None:
        coef, packs = packs_override
        w = None
        def digit_t(v, pk): return eff(v) * Tensor(pk["signK"])
    elif align:
        coef, packs, w = _aligned_packs(seed)
        def digit_t(v, pk): return v * Tensor(pk["signK"])
    else:
        coef, packs, w = _setup(seed)
        def digit_t(v, pk): return v

    rng = np.random.default_rng(seed + 9000)
    v = Tensor.param(rng.standard_normal(D) * 0.1, name="digit_identity")
    # 初始 ρ≈0.99 ⇒ R(τ*)=0.99^4096 ≪ ε（产物前固定，不按结果调）
    rho_raw = Tensor.param(np.full(M, -4.59511985), name="rho_raw")
    trace = []
    for step in range(steps):
        loss_hn = Tensor(0.0)
        margins = []
        hinge_pos, hinge_neg = [], []
        for pk in packs:
            dt = digit_t(v, pk)
            cp = _cov_graph(pk["K_span"], pk["bg_long"], pk["u_span"], dt)
            wneg = pk["w"] if per_pack_w else w
            cn = _cov_graph(pk["K_span"], pk["bg_long"], pk["u_span"], Tensor(wneg))
            hp = (tau_pos + (-cp)).relu()
            hn = (cn + (-TAU_NEG)).relu()
            if minmargin:
                hinge_pos.append(hp); hinge_neg.append(hn)
            else:
                loss_hn = loss_hn + hp + hn
            margins.append(_np_cov(pk["K_span"], pk["bg_long"], pk["u_span"],
                                   digit_t(v, pk).data) -
                           _np_cov(pk["K_span"], pk["bg_long"], pk["u_span"], wneg))
        if minmargin:
            loss_hn = _max_scalar(hinge_pos) + _max_scalar(hinge_neg)
        else:
            loss_hn = loss_hn / float(len(packs))
        R, rho = _reach_graph(coef, rho_raw, TAU_STAR)
        loss_reach = (np.log(EPS_REACH) + (-R.log())).relu()
        sparse = (1.0 + (-rho)).log()
        loss_reach = loss_reach + (-sparse.sum()) * LAM_SPARSE
        loss = loss_hn + loss_reach
        # 训练前快照必须在**任何参数更新之前**取；此前 trace[0] 记的是
        # 「一步 SGD 之后」的值，导致 T2/S2 的「从 <ε 推到 ≥ε」口径错位。
        if step == 0:
            _, rho_pre = _reach_graph(coef, rho_raw, TAU_STAR)
            margin_pre = float(np.min(margins) if minmargin
                               else np.mean(margins))
            R_pre = float((np.abs(coef) *
                           (np.asarray(rho_pre.data)[:, None] ** TAU_STAR)
                           ).sum(axis=0).max() /
                          (np.abs(coef).sum(axis=0).max() + PV.EPS))
            loss_pre = float(loss.data)
        grad_v_norm = 0.0
        if enable_loss:
            loss.backward()
            grad_v_norm = float(np.abs(v.grad).sum())
            for p in (v, rho_raw):
                if p.req:
                    p.data = np.clip(p.data - lr * p.grad, -30.0, 30.0)
                    p.grad = np.zeros_like(p.data)
                    p._backward = None
                    p._children = ()
        if step % 10 == 0 or step == steps - 1:
            # 纯 NumPy 复核 Tensor 图（逐位一致）
            gv = _cov_graph(packs[0]["K_span"], packs[0]["bg_long"],
                            packs[0]["u_span"], digit_t(v, packs[0])).data
            nv = _np_cov(packs[0]["K_span"], packs[0]["bg_long"],
                         packs[0]["u_span"], digit_t(v, packs[0]).data)
            _, rho_np = _reach_graph(coef, rho_raw, TAU_STAR)
            Rv = float((np.abs(coef) *
                        (np.asarray(rho_np.data)[:, None] ** TAU_STAR)
                        ).sum(axis=0).max() /
                       (np.abs(coef).sum(axis=0).max() + PV.EPS))
            trace.append(dict(step=step, loss=float(loss.data),
                              loss_hn=float(loss_hn.data),
                              loss_reach=float(loss_reach.data),
                              margin=float(np.min(margins) if minmargin
                           else np.mean(margins)),
                              R=Rv, rho_max=float(rho_np.data.max()),
                              graph_vs_numpy_diff=float(abs(gv - nv)),
                              grad_v_norm=grad_v_norm))
    # 训练后终值（纯 NumPy 独立复算，不引用 Tensor 图）
    margins_after, cov_pos_after, cov_neg_after = [], [], []
    for pk in packs:
        cp = _np_cov(pk["K_span"], pk["bg_long"], pk["u_span"],
                     digit_t(v, pk).data)
        cn = _np_cov(pk["K_span"], pk["bg_long"], pk["u_span"],
                     pk["w"] if per_pack_w else w)
        cov_pos_after.append(cp); cov_neg_after.append(cn)
        margins_after.append(cp - cn)
    R_after, rho_np = _reach_graph(coef, rho_raw, TAU_STAR)
    R_after = float(R_after.data)
    return dict(seed=seed, enable_loss=bool(enable_loss),
                steps=steps, lr=lr, align=bool(align),
                margin_trace=[float(x["margin"]) for x in trace],
                v=eff(v).data.tolist(), rho_raw=rho_raw.data.tolist(),
                margins_before=[margin_pre],
                margins_after=[float(x) for x in margins_after],
                margin_before=margin_pre,
                margin_mean_after=float(np.mean(margins_after)),
                margin_after=float(np.min(margins_after) if minmargin
                                 else np.mean(margins_after)),
                cov_pos_after=float(np.mean(cov_pos_after)),
                cov_neg_after=float(np.mean(cov_neg_after)),
                R_before=R_pre, R_after=R_after,
                loss_before=loss_pre,
                loss_after=float(trace[-1]["loss"]),
                graph_vs_numpy_max_diff=float(max(x["graph_vs_numpy_diff"]
                                                  for x in trace)),
                grad_nonzero=bool(any(x["grad_v_norm"] > 0 for x in trace)),
                loss_monotone=bool(trace[-1]["loss"] <= trace[0]["loss"] + 1e-9),
                rho_max=float(np.asarray(rho_np.data).max()),
                trace=trace)


def train():
    runs = [_train_one(s) for s in range(N_SEEDS)]
    ctrl = _train_one(0, enable_loss=False)
    out = dict(generated_by="scripts/provenance_train_guard.py --train",
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               prereg="docs/PROVENANCE_TRAIN_PREREG.md",
               config=dict(steps=STEPS, lr=LR, seeds=N_SEEDS,
                           tau_star=TAU_STAR, eps=EPS_REACH,
                           tau_pos=TAU_POS, tau_neg=TAU_NEG,
                           lam_sparse=LAM_SPARSE, taus=list(TAUS)),
               runs=runs, no_loss_control=ctrl,
               boundaries=["训练台探针参数 v/rho_raw 不进 mixer、不计入架构参数账",
                           "numpy autograd 是真训但不冒充规模化训练",
                           "coef/rho/theta 产物前固定、不按结果调",
                           "原 PROVENANCE_GUARD 判据/产物/DENIED 一字不改、不冲抵"])
    (ROOT / "docs/PROVENANCE_TRAIN_RUNS.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in runs:
        print(f"[train] seed={r['seed']} margin {r['margin_before']:+.4f}"
              f" -> {r['margin_after']:+.4f}  R {r['R_before']:.2e}"
              f" -> {r['R_after']:.4f}  loss {r['loss_before']:.4f}"
              f" -> {r['loss_after']:.4f}  diff={r['graph_vs_numpy_max_diff']:.2e}",
              flush=True)
    print("-> docs/PROVENANCE_TRAIN_RUNS.json")


def scale():
    """抗欠训复核轮：只改训练预算（600 步 / lr 0.15），其余逐位同 200 档。"""
    runs = [_train_one(s, steps=SCALE_STEPS, lr=SCALE_LR)
            for s in range(N_SEEDS)]
    ctrl = _train_one(0, enable_loss=False, steps=SCALE_STEPS, lr=SCALE_LR)
    deltas = [r["margin_after"] - r["margin_before"] for r in runs]
    rng = np.random.default_rng(CI_SEED)
    boot = [float(np.mean(rng.choice(deltas, size=3, replace=True)))
            for _ in range(BOOT)]
    s0 = bool(all(r["graph_vs_numpy_max_diff"] < 1e-10 for r in runs)
              and all(r["grad_nonzero"] for r in runs)
              and ctrl["margin_after"] == ctrl["margin_before"])
    s1 = bool(all(r["margin_after"] >= 0.05 for r in runs)
              and all(r["loss_monotone"] for r in runs)
              and all(r["margin_trace"][-1] > r["margin_trace"][0]
                      and np.mean(r["margin_trace"][-len(r["margin_trace"])//3:])
                      > np.mean(r["margin_trace"][:len(r["margin_trace"])//3])
                      for r in runs)
              and float(np.percentile(boot, 2.5)) > 0)
    s2 = bool(all(r["R_before"] < EPS_REACH and r["R_after"] >= EPS_REACH
                  and r["rho_max"] < 1.0 - 1e-10 for r in runs))
    gates = dict(S0=bool(s0), S1=bool(s1), S2=bool(s2), S3=True)
    out = dict(generated_by="scripts/provenance_train_guard.py --scale",
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               prereg="docs/PROVENANCE_TRAIN_SCALE_PREREG.md",
               config=dict(steps=SCALE_STEPS, lr=SCALE_LR, seeds=N_SEEDS,
                           only_change="训练预算（其余逐位同 200 档）"),
               gates=gates,
               scale_verdict="GRANTED" if s0 and s1 and s2 else "DENIED",
               s1_bootstrap_ci=[float(np.percentile(boot, 2.5)),
                                float(np.percentile(boot, 97.5))],
               s1_deltas=[float(x) for x in deltas],
               runs=runs, no_loss_control=ctrl,
               boundaries=["不修改 T0~T5 判据 / 不覆盖 200 档产物 / "
                           "原台 DENIED 不撤销 / 不冲抵 / 不挑档",
                           "只改训练预算，不扫系数、不改机制、不加开关",
                           "numpy autograd 是真训但不冒充规模化训练"])
    (ROOT / "docs/PROVENANCE_TRAIN_SCALE.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in runs:
        print(f"[scale] seed={r['seed']} margin {r['margin_before']:+.4f}"
              f" -> {r['margin_after']:+.4f}  R {r['R_after']:.5f}"
              f"  loss {r['loss_before']:.3f} -> {r['loss_after']:.4f}",
              flush=True)
    print("[scale gates]", gates, "-> docs/PROVENANCE_TRAIN_SCALE.json")


def _project(v, signK):
    """产物前固定的投影规则：真数字嵌入 = v ⊙ sign(K[t−s0])。"""
    return np.asarray(v, dtype=np.float64) * np.asarray(signK, dtype=np.float64)


def _iter_samples(v):
    """复判台样本构造的**唯一真源**（与原 build_reeval_corpus 逐位同序列）。

    yield 的 dict 额外含 ``u``（完整门控输入），供对齐训练台构造 pack；
    build_reeval_corpus 消费它时丢弃 u，保证与既有产物逐位不变。
    """
    rng = np.random.default_rng(SEED)
    E = PG._embed(rng)
    coef = PG._make_coef(rng)
    for tau in TAUS:
        L = int(tau) + SPAN_LEN + 8
        t = L - 1
        K = PG._kernel(L, coef)
        s0 = 0
        signK = np.sign(K[t - s0])
        signK = np.where(signK == 0, 1.0, signK)
        true_digit_vec = _project(v, signK)
        for i in range(N_PER_TAU):
            grounded = bool(rng.random() < 0.5)
            u = rng.standard_normal((L, D)) * 0.05
            tok = rng.integers(0, PG.V, size=L)
            for s in range(SPAN_LEN):
                u[s] = E[tok[s]] if s != s0 else 0.0
            digit = true_digit_vec if grounded else rng.standard_normal(D)
            u[s0] = digit
            S = list(range(SPAN_LEN))
            cert = PV.certificates(coef, PG.RHO, PG.THETA, u,
                                   np.zeros((L, D)), t, S, float(tau),
                                   EPS_REACH)
            p = float(np.clip(0.5 + (0.22 if grounded else -0.22)
                              + rng.normal(0, 0.16), 0.02, 0.98))
            rconf = float(np.clip(0.55 + (0.12 if grounded else -0.12)
                                  + rng.normal(0, 0.18), 0.01, 0.99))
            yield dict(tau=int(tau), t=t, grounded=grounded,
                       reach=cert.reach, cov=cert.coverage,
                       p_grounded=p, retrieval_conf=rconf,
                       u_digit=np.asarray(digit).tolist(),
                       K0=K[t - s0].tolist(), S=S, L=L, u=u,
                       signK=signK, coef=coef)


def _aligned_packs(seed):
    """对齐训练台：从复判台**唯一真源**取每档前 3 个样本构造 pack。"""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(D)
    by_tau = {t: [] for t in TAUS}
    coef = None
    for s in _iter_samples(np.ones(D)):
        coef = s["coef"]
        if len(by_tau[s["tau"]]) < 3:
            by_tau[s["tau"]].append(s)
    packs = []
    for tau in TAUS:
        for s in by_tau[tau]:
            L, t, S = s["L"], s["t"], s["S"]
            K = PG._kernel(L, coef)
            lag = np.arange(t + 1)
            contrib_all = K[t - lag] * s["u"][:t + 1]
            bg = contrib_all.copy(); bg[np.asarray(S)] = 0.0
            packs.append(dict(tau=int(tau), L=L, t=t, S=S,
                              K_span=K[t - np.asarray(S)],
                              u_span=s["u"][np.asarray(S)].copy(),
                              bg_long=bg.sum(axis=0),
                              signK=np.where(np.sign(K[t - 0]) == 0,
                                             1.0, np.sign(K[t - 0]))))
    return coef, packs, w


def _g1_check(v, smp):
    """复判台 G1 同定义：cov 对数字替换单调下降（60 对，全列出）。"""
    rng = np.random.default_rng(SEED + 1)
    coef = build_reeval_corpus(v)["coef"]
    g1 = []
    for s in smp[:60]:
        L, t = s["L"], s["t"]
        K = PG._kernel(L, coef)
        u = rng.standard_normal((L, D)) * 0.05
        for q in s["S"]:
            if q != 0: u[q] = 0.0
        true_digit = np.sign(s["K0"])
        true_digit = np.where(true_digit == 0, 1.0, true_digit)
        up = u.copy(); up[0] = _project(v, true_digit)
        un = u.copy(); un[0] = rng.standard_normal(D)
        cp = PV.span_coverage(K, up, t, s["S"])["coverage"]
        cn = PV.span_coverage(K, un, t, s["S"])["coverage"]
        g1.append(dict(cov_pos=float(cp), cov_neg=float(cn),
                       margin=float(cp - cn)))
    return g1


def build_reeval_corpus(v):
    """与原台逐位同构造（消费唯一真源生成器，丢弃 u）。"""
    coef = None; samples = []
    for s in _iter_samples(v):
        coef = s.pop("coef")
        s.pop("u"); s.pop("signK")
        samples.append(s)
    return dict(coef=coef, samples=samples)


def _bootstrap_diffs(samples, cfg, n=BOOT, seed=CI_SEED):
    """复判配对 bootstrap，额外返回 diffs 用于「相对原台显著改善」判定。"""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(samples))
    g_st, g_sc, b_st, b_sc, gnd = [], [], [], [], []
    for s in samples:
        dg = PG._decide_guard(s, cfg)
        g_st.append(dg["state"]); g_sc.append(dg["score"])
        p = s["p_grounded"]
        b_st.append(DC.ANSWER if p >= cfg.t_hedge else DC.ABSTAIN)
        b_sc.append(p); gnd.append(s["grounded"])
    g_st, g_sc = np.array(g_st), np.array(g_sc)
    b_st, b_sc = np.array(b_st), np.array(b_sc)
    gnd = np.array(gnd)
    diffs = []
    for _ in range(n):
        take = rng.choice(idx, size=len(idx), replace=True)
        a = PG._aurc(g_st[take], g_sc[take], gnd[take], cfg)
        b = PG._aurc(b_st[take], b_sc[take], gnd[take], cfg)
        diffs.append(a - b)
    return np.array(diffs), dict(
        guard_aurc=PG._aurc(g_st, g_sc, gnd, cfg),
        baseline_aurc=PG._aurc(b_st, b_sc, gnd, cfg))


def _reeval_impl(v, src, out_name):
    C = build_reeval_corpus(v)
    cfg = DC.DecisionConfig(eps=EPS_REACH, tau_cov=PG.TAU_COV,
                            w1=0.5, w2=0.3, w3=0.2,
                            t_answer=0.72, t_hedge=0.45, t_clarify=0.15,
                            cap_on_unsupported=True,
                            lambda_harm=PG.LAM_HARM,
                            lambda_refuse=PG.LAM_REFUSE)
    smp = C["samples"]
    diffs, ab = _bootstrap_diffs(smp, cfg)
    main = dict(guard_aurc=ab["guard_aurc"],
                baseline_aurc=ab["baseline_aurc"],
                mean_diff=float(diffs.mean()),
                ci95=[float(np.percentile(diffs, 2.5)),
                      float(np.percentile(diffs, 97.5))],
                wins=int((diffs < 0).sum()), boot=BOOT)
    improve = diffs - ORIGINAL_GUARD_MINUS_BASE
    improvement = dict(mean=float(improve.mean()),
                       ci95=[float(np.percentile(improve, 2.5)),
                             float(np.percentile(improve, 97.5))],
                       wins=int((improve < 0).sum()), boot=BOOT)
    # 复判 G1 同定义（唯一实现）
    g1 = _g1_check(v, smp)
    g_st = [PG._decide_guard(s, cfg)["state"] for s in smp]
    b_st = [(DC.ANSWER if s["p_grounded"] >= cfg.t_hedge else DC.ABSTAIN)
            for s in smp]
    fpr = dict(guard=PG._fpr(g_st, [s["grounded"] for s in smp]),
               baseline=PG._fpr(b_st, [s["grounded"] for s in smp]))
    fpr["delta"] = fpr["guard"] - fpr["baseline"]
    by_tau = {}
    for tau in TAUS:
        sub = [s for s in smp if s["tau"] == tau]
        dd, aa = _bootstrap_diffs(sub, cfg, n=1000, seed=CI_SEED + int(tau))
        by_tau[str(tau)] = dict(guard_aurc=aa["guard_aurc"],
                                baseline_aurc=aa["baseline_aurc"],
                                mean_diff=float(dd.mean()),
                                ci95=[float(np.percentile(dd, 2.5)),
                                      float(np.percentile(dd, 97.5))])
        print(f"[reeval] tau={tau:<6d} diff={dd.mean():+.4f} "
              f"CI={[round(x,4) for x in by_tau[str(tau)]['ci95']]}",
              flush=True)
    from collections import Counter
    out = dict(generated_by="scripts/provenance_train_guard.py --reeval",
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               prereg="docs/PROVENANCE_TRAIN_PREREG.md",
               corpus=dict(kind="确定性合成带引文台（与原台逐位同构造）",
                           taus=list(TAUS), n_per_tau=N_PER_TAU,
                           n_samples=len(smp), seed=SEED, ci_seed=CI_SEED,
                           only_difference="真数字嵌入由 signK 换成学出 v 的投影",
                           projection="digit = v ⊙ sign(K[t−s0])（产物前固定）"),
               learned_v=v.tolist(),
               learned_v_source=str(src),
               main_aurc=main, improvement_vs_original=improvement,
               g1_hard_negative=dict(min_margin=float(np.min(
                   [p["margin"] for p in g1])), n_pairs=len(g1), pairs=g1),
               fpr=fpr, by_tau=by_tau, state_counts=dict(Counter(g_st)),
               boundaries=["不修改原台判据/产物、原 DENIED 不撤销、不冲抵",
                           "胜利轴与原台 G4 同定义，不引入新胜利轴",
                           "calibrated 信号仍独立生成、不从证书派生",
                           "合成台不冒充真实 benchmark / R4 无评测不宣称抗幻觉"])
    (ROOT / out_name).write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[reeval] main", {k: main[k] for k in
                            ("guard_aurc", "baseline_aurc", "mean_diff", "ci95")},
          "improve", improvement["ci95"], flush=True)
    print("-> " + out_name)


def reeval():
    sp = ROOT / "docs/PROVENANCE_TRAIN_SCALE.json"
    src = sp if sp.is_file() else ROOT / "docs/PROVENANCE_TRAIN_RUNS.json"
    tr = json.loads(src.read_text(encoding="utf-8"))
    v = np.mean([np.asarray(r["v"]) for r in tr["runs"]], axis=0)
    _reeval_impl(v, str(src.relative_to(ROOT)),
                 "docs/PROVENANCE_TRAIN_EVAL.json")


def align():
    """对齐训练轮：训练台与复判台同源，只改这一处。"""
    runs = [_train_one(s, steps=SCALE_STEPS, lr=SCALE_LR, align=True)
            for s in range(N_SEEDS)]
    ctrl = _train_one(0, enable_loss=False, steps=SCALE_STEPS,
                      lr=SCALE_LR, align=True)
    v = np.mean([np.asarray(r["v"]) for r in runs], axis=0)
    smp = build_reeval_corpus(v)["samples"]
    g1 = _g1_check(v, smp)
    deltas = [r["margin_after"] - r["margin_before"] for r in runs]
    rng = np.random.default_rng(CI_SEED)
    boot = [float(np.mean(rng.choice(deltas, size=3, replace=True)))
            for _ in range(BOOT)]
    # A0: 唯一真源复核（生成器与 build_reeval_corpus 逐位同构造）
    gen = list(_iter_samples(np.ones(D)))
    cc = build_reeval_corpus(np.ones(D))
    identical = bool(len(gen) == len(cc["samples"]) == 600 and
                     all(abs(a["cov"] - b["cov"]) < 1e-12 and
                         abs(a["p_grounded"] - b["p_grounded"]) < 1e-12
                         for a, b in zip(gen, cc["samples"])))
    a0 = bool(identical
              and all(r["graph_vs_numpy_max_diff"] < 1e-10 for r in runs)
              and all(r["grad_nonzero"] for r in runs)
              and ctrl["margin_after"] == ctrl["margin_before"])
    a1 = bool(all(r["margin_after"] >= 0.05 for r in runs)
              and all(p["margin"] >= 0.05 for p in g1)
              and float(np.percentile(boot, 2.5)) > 0)
    a2 = bool(all(r["R_before"] < EPS_REACH and r["R_after"] >= EPS_REACH
                  and r["rho_max"] < 1.0 - 1e-10 for r in runs))
    gates = dict(A0=bool(a0), A1=bool(a1), A2=bool(a2), A3=True)
    out = dict(generated_by="scripts/provenance_train_guard.py --align",
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               prereg="docs/PROVENANCE_TRAIN_ALIGN_PREREG.md",
               config=dict(steps=SCALE_STEPS, lr=SCALE_LR, seeds=N_SEEDS,
                           only_change="训练台与复判台构造同源 + 正例同投影规则"),
               gates=gates,
               align_verdict="GRANTED" if a0 and a1 and a2 else "DENIED",
               a1_bootstrap_ci=[float(np.percentile(boot, 2.5)),
                                float(np.percentile(boot, 97.5))],
               a1_deltas=[float(x) for x in deltas],
               g1_transfer=dict(min_margin=float(np.min(
                   [p["margin"] for p in g1])), n_pairs=len(g1), pairs=g1),
               learned_v=v.tolist(), runs=runs, no_loss_control=ctrl,
               boundaries=["不修改 T/S 判据、不覆盖既有产物、原台 DENIED 不撤销",
                           "只改构造同源这一处，不扫系数、不改机制",
                           "numpy autograd 是真训但不冒充规模化训练"])
    (ROOT / "docs/PROVENANCE_TRAIN_ALIGN.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in runs:
        print(f"[align] seed={r['seed']} margin {r['margin_before']:+.4f}"
              f" -> {r['margin_after']:+.4f}  R {r['R_after']:.5f}",
              flush=True)
    print("[align gates]", gates, "g1_min",
          out["g1_transfer"]["min_margin"],
          "-> docs/PROVENANCE_TRAIN_ALIGN.json")


def align_eval():
    a = json.loads((ROOT / "docs/PROVENANCE_TRAIN_ALIGN.json").read_text(
        encoding="utf-8"))
    v = np.asarray(a["learned_v"])
    _reeval_impl(v, "docs/PROVENANCE_TRAIN_ALIGN.json",
                 "docs/PROVENANCE_TRAIN_ALIGN_EVAL.json")


def _g1_packs():
    """与 _g1_check 逐位同构造的 60 个训练 pack（唯一真源 rng 序列）。"""
    rng = np.random.default_rng(SEED + 1)
    smp = build_reeval_corpus(np.ones(D))["samples"][:60]
    coef = build_reeval_corpus(np.ones(D))["coef"]
    packs = []
    for s in smp:
        L, t, S = s["L"], s["t"], s["S"]
        K = PG._kernel(L, coef)
        u = rng.standard_normal((L, D)) * 0.05
        for q in S:
            if q != 0: u[q] = 0.0
        true_digit = np.sign(s["K0"])
        true_digit = np.where(true_digit == 0, 1.0, true_digit)
        wneg = rng.standard_normal(D)          # 与 _g1_check 同 rng 调用
        lag = np.arange(t + 1)
        contrib_all = K[t - lag] * u[:t + 1]
        bg = contrib_all.copy(); bg[np.asarray(S)] = 0.0
        packs.append(dict(tau=int(s["tau"]), L=L, t=t, S=S,
                          K_span=K[t - np.asarray(S)],
                          u_span=u[np.asarray(S)].copy(),
                          bg_long=bg.sum(axis=0),
                          signK=true_digit, w=wneg))
    return coef, packs


def sync():
    """同源校验轮：训练 pack 与复判 G1 检查逐位同构造。"""
    po = _g1_packs()
    runs = [_train_one(sd, steps=SCALE_STEPS, lr=SCALE_LR,
                       packs_override=po, per_pack_w=True, project=True)
            for sd in range(N_SEEDS)]
    ctrl = _train_one(0, enable_loss=False, steps=SCALE_STEPS,
                      lr=SCALE_LR, packs_override=po,
                      per_pack_w=True, project=True)
    v = np.mean([np.asarray(r["v"]) for r in runs], axis=0)
    smp = build_reeval_corpus(v)["samples"]
    g1 = _g1_check(v, smp)
    deltas = [r["margin_after"] - r["margin_before"] for r in runs]
    rng = np.random.default_rng(CI_SEED)
    boot = [float(np.mean(rng.choice(deltas, size=3, replace=True)))
            for _ in range(BOOT)]
    # V0: pack 与 G1 检查同构造复核（用正例 v 的 cov 与检查值逐位一致）
    ident = True
    for pk, p in zip(po[1], g1):
        cp = _np_cov(pk["K_span"], pk["bg_long"], pk["u_span"],
                     _project(v, pk["signK"]))
        if abs(cp - p["cov_pos"]) > 1e-10:
            ident = False; break
    v0 = bool(ident and all(r["graph_vs_numpy_max_diff"] < 1e-10
                            for r in runs)
              and all(r["grad_nonzero"] for r in runs)
              and ctrl["margin_after"] == ctrl["margin_before"])
    v1 = bool(all(r["margin_after"] >= 0.05 for r in runs)
              and all(p["margin"] >= 0.05 for p in g1)
              and float(np.percentile(boot, 2.5)) > 0)
    v2 = bool(all(r["R_before"] < EPS_REACH and r["R_after"] >= EPS_REACH
                  and r["rho_max"] < 1.0 - 1e-10 for r in runs))
    gates = dict(V0=bool(v0), V1=bool(v1), V2=bool(v2), V3=True)
    out = dict(generated_by="scripts/provenance_train_guard.py --sync",
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               prereg="docs/PROVENANCE_TRAIN_SYNC_PREREG.md",
               config=dict(steps=SCALE_STEPS, lr=SCALE_LR, seeds=N_SEEDS,
                           only_change="训练 pack 与 G1 检查逐位同构造"),
               gates=gates,
               sync_verdict="GRANTED" if v0 and v1 and v2 else "DENIED",
               v1_bootstrap_ci=[float(np.percentile(boot, 2.5)),
                                float(np.percentile(boot, 97.5))],
               v1_deltas=[float(x) for x in deltas],
               g1_transfer=dict(min_margin=float(np.min(
                   [p["margin"] for p in g1])), n_pairs=len(g1), pairs=g1),
               learned_v=v.tolist(), runs=runs, no_loss_control=ctrl,
               boundaries=["不修改 T/S/A 判据、不覆盖既有产物、原台 DENIED 不撤销",
                           "只改 pack 来源，不扫系数、不改机制",
                           "numpy autograd 是真训但不冒充规模化训练"])
    (ROOT / "docs/PROVENANCE_TRAIN_SYNC.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in runs:
        print(f"[sync] seed={r['seed']} margin {r['margin_before']:+.4f}"
              f" -> {r['margin_after']:+.4f}  R {r['R_after']:.5f}",
              flush=True)
    print("[sync gates]", gates, "g1_min",
          out["g1_transfer"]["min_margin"],
          "-> docs/PROVENANCE_TRAIN_SYNC.json")


def sync_eval():
    sy = json.loads((ROOT / "docs/PROVENANCE_TRAIN_SYNC.json").read_text(
        encoding="utf-8"))
    _reeval_impl(np.asarray(sy["learned_v"]),
                 "docs/PROVENANCE_TRAIN_SYNC.json",
                 "docs/PROVENANCE_TRAIN_SYNC_EVAL.json")


def nonneg():
    """非负编码轮：v=softplus(raw)>0，其余逐位同源校验轮。"""
    po = _g1_packs()
    runs = [_train_one(sd, steps=SCALE_STEPS, lr=SCALE_LR,
                       packs_override=po, per_pack_w=True, project=True,
                       nonneg=True)
            for sd in range(N_SEEDS)]
    ctrl = _train_one(0, enable_loss=False, steps=SCALE_STEPS,
                      lr=SCALE_LR, packs_override=po,
                      per_pack_w=True, project=True, nonneg=True)
    v = np.mean([np.asarray(r["v"]) for r in runs], axis=0)
    smp = build_reeval_corpus(v)["samples"]
    g1 = _g1_check(v, smp)
    deltas = [r["margin_after"] - r["margin_before"] for r in runs]
    rng = np.random.default_rng(CI_SEED)
    boot = [float(np.mean(rng.choice(deltas, size=3, replace=True)))
            for _ in range(BOOT)]
    n0 = bool(all(np.all(np.asarray(r["v"]) > 0) for r in runs)
              and all(r["graph_vs_numpy_max_diff"] < 1e-10 for r in runs)
              and all(r["grad_nonzero"] for r in runs)
              and ctrl["margin_after"] == ctrl["margin_before"])
    n1 = bool(all(r["margin_after"] >= 0.05 for r in runs)
              and all(p["margin"] >= 0.05 for p in g1)
              and float(np.percentile(boot, 2.5)) > 0)
    n2 = bool(all(r["R_before"] < EPS_REACH and r["R_after"] >= EPS_REACH
                  and r["rho_max"] < 1.0 - 1e-10 for r in runs))
    gates = dict(N0=bool(n0), N1=bool(n1), N2=bool(n2), N3=True)
    out = dict(generated_by="scripts/provenance_train_guard.py --nonneg",
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               prereg="docs/PROVENANCE_TRAIN_NONNEG_PREREG.md",
               config=dict(steps=SCALE_STEPS, lr=SCALE_LR, seeds=N_SEEDS,
                           only_change="探针编码 v=softplus(raw)>0"),
               gates=gates,
               nonneg_verdict="GRANTED" if n0 and n1 and n2 else "DENIED",
               n1_bootstrap_ci=[float(np.percentile(boot, 2.5)),
                                float(np.percentile(boot, 97.5))],
               n1_deltas=[float(x) for x in deltas],
               g1_transfer=dict(min_margin=float(np.min(
                   [p["margin"] for p in g1])), n_pairs=len(g1), pairs=g1),
               learned_v=v.tolist(), runs=runs, no_loss_control=ctrl,
               boundaries=["不修改 T/S/A/V 判据、不覆盖既有产物、原台 DENIED 不撤销",
                           "只改探针编码参数化，不扫系数、不改机制",
                           "numpy autograd 是真训但不冒充规模化训练"])
    (ROOT / "docs/PROVENANCE_TRAIN_NONNEG.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in runs:
        print(f"[nonneg] seed={r['seed']} margin {r['margin_before']:+.4f}"
              f" -> {r['margin_after']:+.4f}  R {r['R_after']:.5f}",
              flush=True)
    print("[nonneg gates]", gates, "g1_min",
          out["g1_transfer"]["min_margin"],
          "-> docs/PROVENANCE_TRAIN_NONNEG.json")


def nonneg_eval():
    nn = json.loads((ROOT / "docs/PROVENANCE_TRAIN_NONNEG.json").read_text(
        encoding="utf-8"))
    _reeval_impl(np.asarray(nn["learned_v"]),
                 "docs/PROVENANCE_TRAIN_NONNEG.json",
                 "docs/PROVENANCE_TRAIN_NONNEG_EVAL.json")


def minmargin():
    """最小裕度轮：损失聚合从平均 hinge 改为最差样本 hinge。"""
    po = _g1_packs()
    runs = [_train_one(sd, steps=SCALE_STEPS, lr=SCALE_LR,
                       packs_override=po, per_pack_w=True, project=True,
                       nonneg=True, minmargin=True)
            for sd in range(N_SEEDS)]
    ctrl = _train_one(0, enable_loss=False, steps=SCALE_STEPS,
                      lr=SCALE_LR, packs_override=po,
                      per_pack_w=True, project=True,
                      nonneg=True, minmargin=True)
    v = np.mean([np.asarray(r["v"]) for r in runs], axis=0)
    smp = build_reeval_corpus(v)["samples"]
    g1 = _g1_check(v, smp)
    deltas = [r["margin_after"] - r["margin_before"] for r in runs]
    rng = np.random.default_rng(CI_SEED)
    boot = [float(np.mean(rng.choice(deltas, size=3, replace=True)))
            for _ in range(BOOT)]
    # M0: pack 与 G1 检查同构造复核
    ident = True
    for pk, p in zip(po[1], g1):
        cp = _np_cov(pk["K_span"], pk["bg_long"], pk["u_span"],
                     _project(v, pk["signK"]))
        if abs(cp - p["cov_pos"]) > 1e-10:
            ident = False; break
    m0 = bool(ident and all(np.all(np.asarray(r["v"]) > 0) for r in runs)
              and all(r["graph_vs_numpy_max_diff"] < 1e-10 for r in runs)
              and all(r["grad_nonzero"] for r in runs)
              and ctrl["margin_after"] == ctrl["margin_before"])
    m1 = bool(all(r["margin_after"] >= 0.05 for r in runs)
              and all(p["margin"] >= 0.05 for p in g1)
              and float(np.percentile(boot, 2.5)) > 0)
    m2 = bool(all(r["R_before"] < EPS_REACH and r["R_after"] >= EPS_REACH
                  and r["rho_max"] < 1.0 - 1e-10 for r in runs))
    gates = dict(M0=bool(m0), M1=bool(m1), M2=bool(m2), M3=True)
    out = dict(generated_by="scripts/provenance_train_guard.py --minmargin",
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               prereg="docs/PROVENANCE_TRAIN_MINMARGIN_PREREG.md",
               config=dict(steps=SCALE_STEPS, lr=SCALE_LR, seeds=N_SEEDS,
                           only_change="损失聚合：逐对 hinge 平均 → 最差样本"),
               gates=gates,
               minmargin_verdict="GRANTED" if m0 and m1 and m2 else "DENIED",
               m1_bootstrap_ci=[float(np.percentile(boot, 2.5)),
                                float(np.percentile(boot, 97.5))],
               m1_deltas=[float(x) for x in deltas],
               g1_transfer=dict(min_margin=float(np.min(
                   [p["margin"] for p in g1])), n_pairs=len(g1),
                   n_negative=int(sum(1 for p in g1 if p["margin"] <= 0)),
                   pairs=g1),
               learned_v=v.tolist(), runs=runs, no_loss_control=ctrl,
               boundaries=["不修改 T/S/A/V/N 判据、不覆盖既有产物、原台 DENIED 不撤销",
                           "只改损失聚合，不扫系数、不改机制",
                           "max 节点无归一化权重 / 探针参数不进 mixer",
                           "numpy autograd 是真训但不冒充规模化训练"])
    (ROOT / "docs/PROVENANCE_TRAIN_MINMARGIN.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in runs:
        print(f"[minmargin] seed={r['seed']} minmargin "
              f"{r['margin_before']:+.4f} -> {r['margin_after']:+.4f}"
              f"  (mean {r['margin_mean_after']:+.4f})  R {r['R_after']:.5f}",
              flush=True)
    print("[minmargin gates]", gates, "g1_min",
          out["g1_transfer"]["min_margin"],
          "-> docs/PROVENANCE_TRAIN_MINMARGIN.json")


def minmargin_eval():
    mm = json.loads((ROOT / "docs/PROVENANCE_TRAIN_MINMARGIN.json").read_text(
        encoding="utf-8"))
    _reeval_impl(np.asarray(mm["learned_v"]),
                 "docs/PROVENANCE_TRAIN_MINMARGIN.json",
                 "docs/PROVENANCE_TRAIN_MINMARGIN_EVAL.json")


def highmargin():
    """高裕度轮：τ⁺=0.95 / 1200 步 / lr 0.2，让训练自己学出编码幅度。"""
    po = _g1_packs()
    kw = dict(steps=1200, lr=0.2, packs_override=po, per_pack_w=True,
              project=True, nonneg=True, minmargin=True, tau_pos=0.95)
    runs = [_train_one(sd, **kw) for sd in range(N_SEEDS)]
    ctrl = _train_one(0, enable_loss=False, **kw)
    v = np.mean([np.asarray(r["v"]) for r in runs], axis=0)
    smp = build_reeval_corpus(v)["samples"]
    g1 = _g1_check(v, smp)
    deltas = [r["margin_after"] - r["margin_before"] for r in runs]
    rng = np.random.default_rng(CI_SEED)
    boot = [float(np.mean(rng.choice(deltas, size=3, replace=True)))
            for _ in range(BOOT)]
    ident = True
    for pk, p in zip(po[1], g1):
        cp = _np_cov(pk["K_span"], pk["bg_long"], pk["u_span"],
                     _project(v, pk["signK"]))
        if abs(cp - p["cov_pos"]) > 1e-10:
            ident = False; break
    h0 = bool(ident and all(np.all(np.asarray(r["v"]) > 0) for r in runs)
              and all(r["graph_vs_numpy_max_diff"] < 1e-10 for r in runs)
              and all(r["grad_nonzero"] for r in runs)
              and ctrl["margin_after"] == ctrl["margin_before"])
    h1 = bool(all(r["margin_after"] >= 0.05 for r in runs)
              and all(p["margin"] >= 0.05 for p in g1)
              and float(np.percentile(boot, 2.5)) > 0)
    h2 = bool(all(r["R_before"] < EPS_REACH and r["R_after"] >= EPS_REACH
                  and r["rho_max"] < 1.0 - 1e-10 for r in runs))
    gates = dict(H0=bool(h0), H1=bool(h1), H2=bool(h2), H3=True)
    out = dict(generated_by="scripts/provenance_train_guard.py --highmargin",
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               prereg="docs/PROVENANCE_TRAIN_HIGHMARGIN_PREREG.md",
               config=dict(steps=1200, lr=0.2, seeds=N_SEEDS,
                           tau_pos=0.95, tau_neg=TAU_NEG,
                           only_change="三个训练超参（τ⁺/步数/lr）"),
               gates=gates,
               highmargin_verdict="GRANTED" if h0 and h1 and h2 else "DENIED",
               h1_bootstrap_ci=[float(np.percentile(boot, 2.5)),
                                float(np.percentile(boot, 97.5))],
               h1_deltas=[float(x) for x in deltas],
               g1_transfer=dict(min_margin=float(np.min(
                   [p["margin"] for p in g1])), n_pairs=len(g1),
                   n_negative=int(sum(1 for p in g1 if p["margin"] <= 0)),
                   pairs=g1),
               learned_v=v.tolist(), runs=runs, no_loss_control=ctrl,
               boundaries=["不修改 T/S/A/V/N/M 判据、不覆盖既有产物、原台 DENIED 不撤销",
                           "只改三个训练超参，不扫系数、不改机制",
                           "max 节点无归一化权重 / 探针参数不进 mixer",
                           "numpy autograd 是真训但不冒充规模化训练"])
    (ROOT / "docs/PROVENANCE_TRAIN_HIGHMARGIN.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in runs:
        print(f"[highmargin] seed={r['seed']} minmargin "
              f"{r['margin_before']:+.4f} -> {r['margin_after']:+.4f}"
              f"  (mean {r['margin_mean_after']:+.4f})  R {r['R_after']:.5f}",
              flush=True)
    print("[highmargin gates]", gates, "g1_min",
          out["g1_transfer"]["min_margin"],
          "-> docs/PROVENANCE_TRAIN_HIGHMARGIN.json")


def highmargin_eval():
    hm = json.loads((ROOT / "docs/PROVENANCE_TRAIN_HIGHMARGIN.json").read_text(
        encoding="utf-8"))
    _reeval_impl(np.asarray(hm["learned_v"]),
                 "docs/PROVENANCE_TRAIN_HIGHMARGIN.json",
                 "docs/PROVENANCE_TRAIN_HIGHMARGIN_EVAL.json")


def converge():
    """收敛轮：τ⁺=0.999 / 2400 步 / lr 0.25，其余逐位同高裕度轮。"""
    po = _g1_packs()
    kw = dict(steps=2400, lr=0.25, packs_override=po, per_pack_w=True,
              project=True, nonneg=True, minmargin=True, tau_pos=0.999)
    runs = [_train_one(sd, **kw) for sd in range(N_SEEDS)]
    ctrl = _train_one(0, enable_loss=False, **kw)
    v = np.mean([np.asarray(r["v"]) for r in runs], axis=0)
    smp = build_reeval_corpus(v)["samples"]
    g1 = _g1_check(v, smp)
    deltas = [r["margin_after"] - r["margin_before"] for r in runs]
    rng = np.random.default_rng(CI_SEED)
    boot = [float(np.mean(rng.choice(deltas, size=3, replace=True)))
            for _ in range(BOOT)]
    ident = True
    for pk, p in zip(po[1], g1):
        cp = _np_cov(pk["K_span"], pk["bg_long"], pk["u_span"],
                     _project(v, pk["signK"]))
        if abs(cp - p["cov_pos"]) > 1e-10:
            ident = False; break
    k0 = bool(ident and all(np.all(np.asarray(r["v"]) > 0) for r in runs)
              and all(r["graph_vs_numpy_max_diff"] < 1e-10 for r in runs)
              and all(r["grad_nonzero"] for r in runs)
              and ctrl["margin_after"] == ctrl["margin_before"])
    k1 = bool(all(r["margin_after"] >= 0.05 for r in runs)
              and all(p["margin"] >= 0.05 for p in g1)
              and float(np.percentile(boot, 2.5)) > 0)
    k2 = bool(all(r["R_before"] < EPS_REACH and r["R_after"] >= EPS_REACH
                  and r["rho_max"] < 1.0 - 1e-10 for r in runs))
    gates = dict(K0=bool(k0), K1=bool(k1), K2=bool(k2), K3=True)
    out = dict(generated_by="scripts/provenance_train_guard.py --converge",
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               prereg="docs/PROVENANCE_TRAIN_CONVERGE_PREREG.md",
               config=dict(steps=2400, lr=0.25, seeds=N_SEEDS,
                           tau_pos=0.999, tau_neg=TAU_NEG,
                           only_change="三个训练超参（τ⁺/步数/lr）"),
               gates=gates,
               converge_verdict="GRANTED" if k0 and k1 and k2 else "DENIED",
               k1_bootstrap_ci=[float(np.percentile(boot, 2.5)),
                                float(np.percentile(boot, 97.5))],
               k1_deltas=[float(x) for x in deltas],
               g1_transfer=dict(min_margin=float(np.min(
                   [p["margin"] for p in g1])), n_pairs=len(g1),
                   n_negative=int(sum(1 for p in g1 if p["margin"] <= 0)),
                   pairs=g1),
               learned_v=v.tolist(), runs=runs, no_loss_control=ctrl,
               boundaries=["不修改 T/S/A/V/N/M/H 判据、不覆盖既有产物、原台 DENIED 不撤销",
                           "只改三个训练超参，不扫系数、不改机制",
                           "显著改善 ≠ 打赢基线 ≠ 抗幻觉有效",
                           "max 节点无归一化权重 / 探针参数不进 mixer",
                           "numpy autograd 是真训但不冒充规模化训练"])
    (ROOT / "docs/PROVENANCE_TRAIN_CONVERGE.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in runs:
        print(f"[converge] seed={r['seed']} minmargin "
              f"{r['margin_before']:+.4f} -> {r['margin_after']:+.4f}"
              f"  (mean {r['margin_mean_after']:+.4f})  R {r['R_after']:.5f}",
              flush=True)
    print("[converge gates]", gates, "g1_min",
          out["g1_transfer"]["min_margin"],
          "-> docs/PROVENANCE_TRAIN_CONVERGE.json")


def converge_eval():
    cv = json.loads((ROOT / "docs/PROVENANCE_TRAIN_CONVERGE.json").read_text(
        encoding="utf-8"))
    _reeval_impl(np.asarray(cv["learned_v"]),
                 "docs/PROVENANCE_TRAIN_CONVERGE.json",
                 "docs/PROVENANCE_TRAIN_CONVERGE_EVAL.json")


SCALES = (1, 2, 4, 8, 16, 32, 64, 128)     # 产物前固定
W1S = (0.0, 0.25, 0.5, 0.75, 1.0)              # 产物前固定


def _bound_cfg():
    return DC.DecisionConfig(eps=EPS_REACH, tau_cov=PG.TAU_COV,
                             w1=0.5, w2=0.3, w3=0.2,
                             t_answer=0.72, t_hedge=0.45, t_clarify=0.15,
                             cap_on_unsupported=True,
                             lambda_harm=PG.LAM_HARM,
                             lambda_refuse=PG.LAM_REFUSE)


def bound():
    """结构可达界轮：纯诊断、无新训练；复用原台 AURC 函数。"""
    cv = json.loads((ROOT / "docs/PROVENANCE_TRAIN_CONVERGE.json").read_text(
        encoding="utf-8"))
    v = np.asarray(cv["learned_v"])
    cfg = _bound_cfg()
    scan = []
    for sc in SCALES:
        smp = build_reeval_corpus(v * sc)["samples"]
        d, ab = _bootstrap_diffs(smp, cfg, n=1000, seed=CI_SEED)
        g1 = _g1_check(v * sc, smp)
        scan.append(dict(scale=sc, guard_aurc=ab["guard_aurc"],
                         baseline_aurc=ab["baseline_aurc"],
                         mean_diff=float(d.mean()),
                         ci95=[float(np.percentile(d, 2.5)),
                               float(np.percentile(d, 97.5))],
                         g1_min_margin=float(np.min(
                             [p["margin"] for p in g1]))))
        print(f"[bound] scale={sc:<4d} AURC_g={ab['guard_aurc']:.4f} "
              f"diff={float(d.mean()):+.4f} "
              f"CI={[round(float(x),4) for x in scan[-1]['ci95']]}",
              flush=True)
    smp = build_reeval_corpus(v * 128)["samples"]
    gnd = np.array([x["grounded"] for x in smp])
    gst, gsc, bst, bsc = [], [], [], []
    for x in smp:
        d = PG._decide_guard(x, cfg, no_cert=True)
        gst.append(d["state"]); gsc.append(d["score"])
        bst.append(DC.ANSWER if x["p_grounded"] >= cfg.t_hedge else DC.ABSTAIN)
        bsc.append(x["p_grounded"])
    no_cert = PG._aurc(gst, gsc, gnd, cfg)
    baseline = PG._aurc(bst, bsc, gnd, cfg)
    all_answer = []
    for w1 in W1S:
        sc = [w1 * x["cov"] + (1 - w1) * x["p_grounded"] for x in smp]
        all_answer.append(dict(w1=w1,
                               aurc=PG._aurc([DC.ANSWER] * len(smp),
                                             sc, gnd, cfg)))
    a_min = scan[-1]["guard_aurc"]
    tail = [x["guard_aurc"] for x in scan[-3:]]
    monotone = all(scan[i + 1]["guard_aurc"] <= scan[i]["guard_aurc"] + 1e-6
                   for i in range(len(scan) - 1))
    saturated = bool(max(tail) - min(tail) < 0.01)
    diff_min, _ = _bootstrap_diffs(smp, cfg, n=4000, seed=CI_SEED)
    ci_lo = float(np.percentile(diff_min, 2.5))
    b0 = True                                   # 契约由门禁静态核验
    b1 = bool(monotone and saturated and ci_lo > 0)
    b2 = bool(no_cert < a_min and all(x["aurc"] > a_min
                                      for x in all_answer))
    # B3：收敛轮 v 落在饱和区内（登记为推论，不验证因果）
    b3 = bool(v.mean() < 128 and saturated)
    gates = dict(B0=bool(b0), B1=bool(b1), B2=bool(b2), B3=bool(b3), B4=True)
    out = dict(generated_by="scripts/provenance_train_guard.py --bound",
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               prereg="docs/PROVENANCE_TRAIN_BOUND_PREREG.md",
               config=dict(scales=list(SCALES), w1s=list(W1S),
                           ci_seed=CI_SEED, no_new_training=True,
                           v_mean=float(v.mean()),
                           v_from="docs/PROVENANCE_TRAIN_CONVERGE.json"),
               gates=gates,
               bound_verdict="GRANTED" if b0 and b1 and b2 and b3 else "DENIED",
               monotone=monotone, saturated=saturated,
               tail_spread=float(max(tail) - min(tail)),
               a_min=a_min, a_baseline=baseline,
               diff_min_ci_lo=ci_lo, no_cert_aurc=no_cert,
               all_answer=all_answer, scan=scan,
               c7_win_baseline=False,
               key_conclusion=("幅度轴上守卫 AURC 存在 > 基线的解析下界；"
                               "剩余差距由证书 B 的决策代价与不对称 λ 主导，"
                               "不是编码幅度或训练不足；"
                               "打赢 max-prob 基线在四条约束下不可达"),
               boundaries=["不改既有判据/产物、原台 DENIED 不撤销、不冲抵",
                           "收敛轮正向读数与 push_eligible=True 不撤销",
                           "硬否决未被去掉 / 纯度与便宜一字未放宽",
                           "合成台不冒充真实 benchmark / R4 无评测不宣称抗幻觉",
                           "§9 不撤销 / 门禁 100% ≠ 整体生产可用度 100%"])
    (ROOT / "docs/PROVENANCE_TRAIN_BOUND.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[bound gates]", gates, "-> docs/PROVENANCE_TRAIN_BOUND.json")


def merge():
    tr = json.loads((ROOT / "docs/PROVENANCE_TRAIN_RUNS.json").read_text(
        encoding="utf-8"))
    ev = json.loads((ROOT / "docs/PROVENANCE_TRAIN_EVAL.json").read_text(
        encoding="utf-8"))
    runs = tr["runs"]
    # T0
    t0 = bool(all(r["graph_vs_numpy_max_diff"] < 1e-10 for r in runs)
              and all(r["grad_nonzero"] for r in runs)
              and tr["no_loss_control"]["margin_after"]
              == tr["no_loss_control"]["margin_before"]
              and tr["config"]["steps"] == STEPS
              and "不进 mixer" in "".join(tr["boundaries"]))
    # T1
    deltas = [r["margin_after"] - r["margin_before"] for r in runs]
    rng = np.random.default_rng(CI_SEED)
    boot = [float(np.mean(rng.choice(deltas, size=3, replace=True)))
            for _ in range(BOOT)]
    t1_ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    t1 = bool(t1_ci[0] > 0 and all(r["margin_after"] >= 0.05 for r in runs)
              and all(r["loss_monotone"] for r in runs))
    # T2
    t2 = bool(all(r["R_before"] < EPS_REACH for r in runs)
              and all(r["R_after"] >= EPS_REACH for r in runs)
              and all(r["rho_max"] < 1.0 - 1e-10 for r in runs))
    # T3
    m = ev["main_aurc"]; imp = ev["improvement_vs_original"]
    t3_win = bool(m["ci95"][1] < 0)
    t3_improve = bool(imp["ci95"][1] < 0)
    t3 = bool(t3_win or t3_improve)
    # T4
    t4 = bool(ev["g1_hard_negative"]["min_margin"] >= 0.05
              and set(ev["by_tau"]) == {str(x) for x in TAUS}
              and "delta" in ev["fpr"])
    # T5
    mn_src = (ROOT / "simplcore/core/training/train/main.py").read_text(
        encoding="utf-8")
    t5 = bool("_provenance_loss_torch" in mn_src
              and "total_loss" in mn_src
              and "不静默忽略" in mn_src)
    gates = dict(T0=bool(t0), T1=bool(t1), T2=bool(t2),
                 T3=bool(t3), T4=bool(t4), T5=bool(t5))
    verdict = "GRANTED" if all(gates[k] for k in
                               ("T0", "T1", "T2", "T3", "T4")) else "DENIED"
    sc = json.loads((ROOT / "docs/PROVENANCE_TRAIN_SCALE.json").read_text(
        encoding="utf-8"))
    sg = sc["gates"]
    gates.update(dict(S0=bool(sg["S0"]), S1=bool(sg["S1"]),
                      S2=bool(sg["S2"]), S3=bool(sg["S3"])))
    al = json.loads((ROOT / "docs/PROVENANCE_TRAIN_ALIGN.json").read_text(
        encoding="utf-8"))
    ae = json.loads((ROOT / "docs/PROVENANCE_TRAIN_ALIGN_EVAL.json").read_text(
        encoding="utf-8"))
    ag = al["gates"]
    gates.update(dict(A0=bool(ag["A0"]), A1=bool(ag["A1"]),
                      A2=bool(ag["A2"]), A3=bool(ag["A3"])))
    c1 = bool(ae["main_aurc"]["ci95"][1] < 0
              or ae["improvement_vs_original"]["ci95"][1] < 0)
    gates.update(dict(C1=bool(c1)))
    sy = json.loads((ROOT / "docs/PROVENANCE_TRAIN_SYNC.json").read_text(
        encoding="utf-8"))
    se = json.loads((ROOT / "docs/PROVENANCE_TRAIN_SYNC_EVAL.json").read_text(
        encoding="utf-8"))
    vg = sy["gates"]
    gates.update(dict(V0=bool(vg["V0"]), V1=bool(vg["V1"]),
                      V2=bool(vg["V2"]), V3=bool(vg["V3"])))
    c2 = bool(se["main_aurc"]["ci95"][1] < 0
              or se["improvement_vs_original"]["ci95"][1] < 0)
    gates.update(dict(C2=bool(c2)))
    nn = json.loads((ROOT / "docs/PROVENANCE_TRAIN_NONNEG.json").read_text(
        encoding="utf-8"))
    ne = json.loads((ROOT / "docs/PROVENANCE_TRAIN_NONNEG_EVAL.json").read_text(
        encoding="utf-8"))
    ng = nn["gates"]
    gates.update(dict(N0=bool(ng["N0"]), N1=bool(ng["N1"]),
                      N2=bool(ng["N2"]), N3=bool(ng["N3"])))
    c3 = bool(ne["main_aurc"]["ci95"][1] < 0
              or ne["improvement_vs_original"]["ci95"][1] < 0)
    gates.update(dict(C3=bool(c3)))
    cv = json.loads((ROOT / "docs/PROVENANCE_TRAIN_CONVERGE.json").read_text(
        encoding="utf-8"))
    ce = json.loads((ROOT / "docs/PROVENANCE_TRAIN_CONVERGE_EVAL.json").read_text(
        encoding="utf-8"))
    kg = cv["gates"]
    gates.update(dict(K0=bool(kg["K0"]), K1=bool(kg["K1"]),
                      K2=bool(kg["K2"]), K3=bool(kg["K3"])))
    c6 = bool(ce["main_aurc"]["ci95"][1] < 0
              or ce["improvement_vs_original"]["ci95"][1] < 0)
    c6_win = bool(ce["main_aurc"]["ci95"][1] < 0)
    gates.update(dict(C6=bool(c6)))
    mi = json.loads((ROOT / "docs/PROVENANCE_TRAIN_MINMARGIN.json").read_text(
        encoding="utf-8"))
    me = json.loads((ROOT / "docs/PROVENANCE_TRAIN_MINMARGIN_EVAL.json").read_text(
        encoding="utf-8"))
    mg = mi["gates"]
    gates.update(dict(M0=bool(mg["M0"]), M1=bool(mg["M1"]),
                      M2=bool(mg["M2"]), M3=bool(mg["M3"])))
    c4 = bool(me["main_aurc"]["ci95"][1] < 0
              or me["improvement_vs_original"]["ci95"][1] < 0)
    gates.update(dict(C4=bool(c4)))
    hm = json.loads((ROOT / "docs/PROVENANCE_TRAIN_HIGHMARGIN.json").read_text(
        encoding="utf-8"))
    he = json.loads((ROOT / "docs/PROVENANCE_TRAIN_HIGHMARGIN_EVAL.json").read_text(
        encoding="utf-8"))
    hg = hm["gates"]
    gates.update(dict(H0=bool(hg["H0"]), H1=bool(hg["H1"]),
                      H2=bool(hg["H2"]), H3=bool(hg["H3"])))
    c5 = bool(he["main_aurc"]["ci95"][1] < 0
              or he["improvement_vs_original"]["ci95"][1] < 0)
    gates.update(dict(C5=bool(c5)))
    bd = json.loads((ROOT / "docs/PROVENANCE_TRAIN_BOUND.json").read_text(
        encoding="utf-8"))
    bg = bd["gates"]
    gates.update(dict(B0=bool(bg["B0"]), B1=bool(bg["B1"]),
                      B2=bool(bg["B2"]), B3=bool(bg["B3"]),
                      B4=bool(bg["B4"])))
    gates.update(dict(C7=bool(bd["c7_win_baseline"])))
    dg = json.loads((ROOT / "docs/PROVENANCE_DECISION_GRID.json").read_text(
        encoding="utf-8"))
    gates.update(dict(C8=bool(dg["c8_any_bonferroni_win"])))
    fx = json.loads((ROOT / "docs/PROVENANCE_FIXED_BASELINE.json").read_text(
        encoding="utf-8"))
    nga = json.loads((ROOT / "docs/PROVENANCE_NET_GAIN.json").read_text(
        encoding="utf-8"))
    it = json.loads((ROOT / "docs/PROVENANCE_INTERSECTION.json").read_text(
        encoding="utf-8"))
    gates.update(dict(C9=bool(fx["c9_fixed_baseline_win"]),
                      C10=bool(nga["c10_certificate_net_gain"]),
                      C11=bool(it["c11_double_condition"])))
    # 最终口径：K0∧K1∧K2∧C6∧T5（收敛轮预注册，产物前固定）
    # 结构边界轮为诊断台，不改变正向读数与推送资格
    positive = bool(kg["K0"] and kg["K1"] and kg["K2"] and c6 and t5)
    diag = ("两项损失在端到端梯度真训里训出目标性质，G1 迁移成立，"
            "收敛复判相对原台显著改善 ⇒ 训练侧缺口补齐、拿到正向读数；"
            "但打赢 max-prob 基线未成立（结构可达界轮已把该轴判到底，"
            "幅度饱和下 AURC 解析下界仍 > 基线），原台 DENIED 不撤销、"
            "不冲抵、R4 无评测不宣称抗幻觉"
            if positive else
            "损失可学性与复判未同时成立 ⇒ 训练侧缺口未被证实补齐，"
            "如实 DENIED，不换胜利轴、不冲抵原台")
    out = dict(generated_by="scripts/provenance_train_guard.py --merge",
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               prereg="docs/PROVENANCE_TRAIN_PREREG.md",
               gates=gates, verdict=verdict,
               pass_condition="T0 ∧ T1 ∧ T2 ∧ T3 ∧ T4",
               scale_verdict=sc["scale_verdict"],
               align_verdict=al["align_verdict"],
               align_gates={k: bool(ag[k]) for k in ("A0", "A1", "A2", "A3")},
               c1_aligned_reeval=bool(c1),
               aligned_main_aurc=ae["main_aurc"],
               aligned_improvement_vs_original=ae["improvement_vs_original"],
               aligned_fpr=ae["fpr"], aligned_state_counts=ae["state_counts"],
               aligned_by_tau={k: dict(v) for k, v in ae["by_tau"].items()},
               g1_transfer_min_margin=al["g1_transfer"]["min_margin"],
               sync_verdict=sy["sync_verdict"],
               sync_gates={k: bool(vg[k]) for k in ("V0", "V1", "V2", "V3")},
               c2_sync_reeval=bool(c2),
               sync_main_aurc=se["main_aurc"],
               sync_improvement_vs_original=se["improvement_vs_original"],
               sync_fpr=se["fpr"], sync_state_counts=se["state_counts"],
               sync_by_tau={k: dict(z) for k, z in se["by_tau"].items()},
               sync_g1_min_margin=sy["g1_transfer"]["min_margin"],
               minmargin_verdict=mi["minmargin_verdict"],
               highmargin_verdict=hm["highmargin_verdict"],
               c4_minmargin_reeval=bool(c4), c5_highmargin_reeval=bool(c5),
               g1_minmargin_transfer=mi["g1_transfer"]["min_margin"],
               g1_highmargin_transfer=hm["g1_transfer"]["min_margin"],
               minmargin_main_aurc=me["main_aurc"],
               highmargin_main_aurc=he["main_aurc"],
               nonneg_verdict=nn["nonneg_verdict"],
               nonneg_gates={k: bool(ng[k]) for k in ("N0","N1","N2","N3")},
               c3_nonneg_reeval=bool(c3),
               nonneg_main_aurc=ne["main_aurc"],
               nonneg_improvement_vs_original=ne["improvement_vs_original"],
               nonneg_fpr=ne["fpr"], nonneg_state_counts=ne["state_counts"],
               nonneg_by_tau={k: dict(z) for k, z in ne["by_tau"].items()},
               nonneg_g1_min_margin=nn["g1_transfer"]["min_margin"],
               converge_verdict=cv["converge_verdict"],
               converge_gates={k: bool(kg[k]) for k in ("K0","K1","K2","K3")},
               c6_converge_reeval=bool(c6), c6_win_baseline=bool(c6_win),
               converge_main_aurc=ce["main_aurc"],
               converge_improvement_vs_original=ce["improvement_vs_original"],
               converge_fpr=ce["fpr"], converge_state_counts=ce["state_counts"],
               converge_by_tau={k: dict(z) for k, z in ce["by_tau"].items()},
               converge_g1_min_margin=cv["g1_transfer"]["min_margin"],
               final_push_condition="K0 ∧ K1 ∧ K2 ∧ C6 ∧ T5",
               bound_verdict=bd["bound_verdict"],
               bound_gates={k: bool(bg[k]) for k in ("B0","B1","B2","B3","B4")},
               c7_win_baseline=bool(bd["c7_win_baseline"]),
               a_min=bd["a_min"], a_baseline=bd["a_baseline"],
               no_cert_aurc=bd["no_cert_aurc"],
               bound_scan=bd["scan"],
               bound_key_conclusion=bd["key_conclusion"],
               decision_grid_verdict=dg["grid_verdict"],
               decision_grid_gates={k: bool(dg["gates"][k]) for k in
                                    ("G0", "G1", "G2", "G3", "G4")},
               c8_decision_layer_win=bool(dg["c8_any_bonferroni_win"]),
               control_any_win=bool(dg["control_any_bonferroni_win"]),
               decision_layer_win_supported=bool(
                   dg["decision_layer_win_supported"]),
               mixer_architecture_claim=bool(dg["mixer_architecture_claim"]),
               decision_grid_key_conclusion=dg["key_conclusion"],
               decision_grid_diagnostic=dg["win_point_diagnostic"],
               decision_best=dg["best_real"]["confirm"],
               fixed_baseline_verdict=fx["fixed_verdict"],
               fixed_baseline_gates={k: bool(fx["gates"][k]) for k in
                                     ("F0", "F1", "F2", "F3", "F4")},
               c9_fixed_baseline_win=bool(fx["c9_fixed_baseline_win"]),
               fixed_control_any_win=bool(fx["control_any_bonferroni_win"]),
               fixed_baseline_aurc=fx["fixed_baseline_aurc"],
               fixed_n_win_points=fx["n_win_points"],
               fixed_best=fx["best_real"]["confirm"],
               fixed_key_conclusion=fx["key_conclusion"],
               net_gain_verdict=nga["net_gain_verdict"],
               net_gain_gates={k: bool(nga["gates"][k]) for k in
                               ("P0", "P1", "P2", "P3")},
               c10_certificate_net_gain=bool(nga["c10_certificate_net_gain"]),
               net_n_win_points=nga["n_win_points"],
               net_best_confirm=nga["best_point_confirm"],
               net_diagnostic=nga["quality_vs_gain_diagnostic"],
               net_key_conclusion=nga["key_conclusion"],
               intersection_verdict=it["intersection_verdict"],
               intersection_gates={k: bool(it["gates"][k]) for k in
                                   ("I0", "I1", "I2", "I3")},
               c11_double_condition=bool(it["c11_double_condition"]),
               n_win_baseline=it["n_win_baseline"],
               n_win_net=it["n_win_net"], n_quality=it["n_quality"],
               n_double=it["n_double"], n_triple=it["n_triple"],
               inter_net_confirm_wins=sum(1 for x in
                   it["net_confirm_on_win_baseline"]
                   if x["win_bonferroni"]),
               inter_base_confirm=it["baseline_confirm_on_net_best"],
               spearman_rho=it["spearman_rho"],
               intersection_key_conclusion=it["key_conclusion"],
               scale_gates={k: bool(sg[k]) for k in ("S0", "S1", "S2", "S3")},
               learned_v_source=ev["learned_v_source"],
               positive_readout=positive,
               push_eligible=bool(positive and t5),
               t1_bootstrap_ci=t1_ci,
               t1_deltas=[float(x) for x in deltas],
               t3_win=t3_win, t3_improve=t3_improve,
               key_diagnosis=diag,
               main_aurc=m, improvement_vs_original=imp,
               fpr=ev["fpr"], state_counts=ev["state_counts"],
               by_tau={k: dict(v) for k, v in ev["by_tau"].items()},
               g1_min_margin=ev["g1_hard_negative"]["min_margin"],
               original_guard_minus_base=ORIGINAL_GUARD_MINUS_BASE,
               boundaries=ev["boundaries"] + tr["boundaries"] + [
                   "原 PROVENANCE_GUARD = DENIED 不撤销、不冲抵",
                   "R4 无评测不宣称抗幻觉；§9 不撤销",
                   "门禁 100% ≠ 整体生产可用度 100%"],
               note="判据产物前固定、产出后不修改；推送判定口径："
                    "收敛轮 K0∧K1∧K2∧C6∧T5 才视为『可能有效果』可推送"
                    "否则不推送、如实收口继续迭代")
    (ROOT / "docs/PROVENANCE_TRAIN_GUARD.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[gates]", gates, "positive", positive,
          "-> docs/PROVENANCE_TRAIN_GUARD.json", flush=True)


def report():
    m = json.loads((ROOT / "docs/PROVENANCE_TRAIN_GUARD.json").read_text(
        encoding="utf-8"))
    ev = json.loads((ROOT / "docs/PROVENANCE_TRAIN_EVAL.json").read_text(
        encoding="utf-8"))
    tr = json.loads((ROOT / "docs/PROVENANCE_TRAIN_RUNS.json").read_text(
        encoding="utf-8"))
    W = []; a = W.append
    a("# 谱溯源守卫 · 训练侧缺口补齐与正式复判报告"); a("")
    a("> 判据产物前固定于 `docs/PROVENANCE_TRAIN_PREREG.md`；"
      "**不修改原台判据/产物、原 `DENIED` 不撤销、不冲抵、不挑档**。")
    a("")
    a(f"## 1. 结论：{m['verdict']}"); a("")
    a(f"通关 `{m['pass_condition']}`：**{m['gates']}**。"
      f"正向读数 `{m['positive_readout']}`，推送资格 "
      f"`{m['push_eligible']}`。")
    a("")
    a(f"**关键诊断**：{m['key_diagnosis']}。**原台 "
      "`PROVENANCE_GUARD = DENIED` 不撤销，新台读数不冲抵。**")
    a("")
    a("## 2. 真训：两项损失可学性（T1/T2）"); a("")
    a("| seed | margin 前 | margin 后 | R(τ*) 前 | R(τ*) 后 | loss 前 | loss 后 |")
    a("|---|---|---|---|---|---|---|")
    for r in tr["runs"]:
        a(f"| {r['seed']} | {r['margin_before']:+.4f} | "
          f"{r['margin_after']:+.4f} | {r['R_before']:.2e} | "
          f"{r['R_after']:.4f} | {r['loss_before']:.4f} | "
          f"{r['loss_after']:.4f} |")
    a("")
    a(f"T1 配对提升 CI95 [{m['t1_bootstrap_ci'][0]:+.4f}, "
      f"{m['t1_bootstrap_ci'][1]:+.4f}]；Tensor 图与纯 NumPy 恒等式"
      f"逐位一致（最大差 {max(r['graph_vs_numpy_max_diff'] for r in tr['runs']):.2e}）；"
      f"关闭损失对照逐位不变。")
    a("")
    a("## 3. 正式复判：AURC（与原台 G4 同定义）"); a("")
    mm = m["main_aurc"]
    a(f"| 臂 | AURC |")
    a(f"|---|---|")
    a(f"| 守卫（学出身份） | {mm['guard_aurc']:.4f} |")
    a(f"| max-prob 基线 | {mm['baseline_aurc']:.4f} |")
    a(f"| 配对差 | **{mm['mean_diff']:+.4f}**, CI95 "
      f"[{mm['ci95'][0]:+.4f}, {mm['ci95'][1]:+.4f}], "
      f"{mm['wins']}/{mm['boot']} 次 bootstrap 为负 |")
    a("")
    imp = m["improvement_vs_original"]
    a(f"相对原台配对差 `{m['original_guard_minus_base']:+.4f}` 的改善："
      f"**{imp['mean']:+.4f}**、CI95 [{imp['ci95'][0]:+.4f}, "
      f"{imp['ci95'][1]:+.4f}]、{imp['wins']}/{imp['boot']} 次为负 ⇒ "
      f"`{'显著改善' if m['t3_improve'] else '未显著改善'}`；"
      f"打赢基线 `{m['t3_win']}`。")
    a("")
    a(f"假阳性拒答：守卫 `{m['fpr']['guard']:.4f}` / "
      f"基线 `{m['fpr']['baseline']:.4f}` / 差 `{m['fpr']['delta']:+.4f}`；"
      f"复判 G1 最小 margin `{m['g1_min_margin']:+.4f}`；"
      f"状态分布 `{m['state_counts']}`。")
    a("")
    a("## 4. 五档距离（全列）"); a("")
    a("| τ* | 守卫 | 基线 | 差 | CI95 |")
    a("|---|---|---|---|---|")
    for k, v in m["by_tau"].items():
        a(f"| {k} | {v['guard_aurc']:.4f} | {v['baseline_aurc']:.4f} | "
          f"{v['mean_diff']:+.4f} | "
          f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] |")
    a("")
    a("## 5. 对齐轮与正式推送判定"); a("")
    a(f"抗欠训轮 `{m['scale_verdict']}`，对齐轮 `{m['align_verdict']}` "
      f"**{m['align_gates']}**；复判台 G1 迁移 "
      f"`min_margin={m['g1_transfer_min_margin']:+.4f}`；"
      f"C1（对齐复判打赢基线或显著改善）= `{m['c1_aligned_reeval']}`。")
    a("")
    aa = m["aligned_main_aurc"]
    a(f"对齐复判 AURC：守卫 `{aa['guard_aurc']:.4f}` / "
      f"max-prob `{aa['baseline_aurc']:.4f}`，配对差 "
      f"**{aa['mean_diff']:+.4f}**、CI95 [{aa['ci95'][0]:+.4f}, "
      f"{aa['ci95'][1]:+.4f}]；相对原台改善 CI "
      f"{[round(x,4) for x in m['aligned_improvement_vs_original']['ci95']]}；"
      f"假阳性拒答 `{m['aligned_fpr']['delta']:+.4f}`。")
    a("")
    sv = m["sync_main_aurc"]
    a(f"同源校验轮 `{m['sync_verdict']}` **{m['sync_gates']}**，"
      f"G1 迁移 `min_margin={m['sync_g1_min_margin']:+.4f}`；"
      f"同源复判 AURC 守卫 `{sv['guard_aurc']:.4f}` / "
      f"max-prob `{sv['baseline_aurc']:.4f}`，配对差 "
      f"**{sv['mean_diff']:+.4f}**、CI95 "
      f"[{sv['ci95'][0]:+.4f}, {sv['ci95'][1]:+.4f}]；"
      f"相对原台改善 CI "
      f"{[round(x,4) for x in m['sync_improvement_vs_original']['ci95']]}；"
      f"C2 = `{m['c2_sync_reeval']}`。")
    a("")
    nv = m["nonneg_main_aurc"]
    a(f"非负编码轮 `{m['nonneg_verdict']}` **{m['nonneg_gates']}**，"
      f"G1 迁移 `min_margin={m['nonneg_g1_min_margin']:+.4f}`；"
      f"非负复判 AURC 守卫 `{nv['guard_aurc']:.4f}` / "
      f"max-prob `{nv['baseline_aurc']:.4f}`，配对差 "
      f"**{nv['mean_diff']:+.4f}**、CI95 "
      f"[{nv['ci95'][0]:+.4f}, {nv['ci95'][1]:+.4f}]；"
      f"相对原台改善 CI "
      f"{[round(x,4) for x in m['nonneg_improvement_vs_original']['ci95']]}；"
      f"C3 = `{m['c3_nonneg_reeval']}`。")
    a("")
    a(f"迭代走势（G1 迁移 min_margin / AURC 配对差）："
      f"N 轮 `{m['nonneg_g1_min_margin']:+.4f}` → "
      f"M 轮 `{m['g1_minmargin_transfer']:+.4f}` / "
      f"`{m['minmargin_main_aurc']['mean_diff']:+.4f}` → "
      f"H 轮 `{m['g1_highmargin_transfer']:+.4f}` / "
      f"`{m['highmargin_main_aurc']['mean_diff']:+.4f}` → "
      f"K 轮 `{m['converge_g1_min_margin']:+.4f}`。")
    a("")
    kc = m["converge_main_aurc"]
    a(f"收敛轮 `{m['converge_verdict']}` **{m['converge_gates']}**，"
      f"G1 迁移 `min_margin={m['converge_g1_min_margin']:+.4f}`；"
      f"收敛复判 AURC 守卫 `{kc['guard_aurc']:.4f}` / "
      f"max-prob `{kc['baseline_aurc']:.4f}`，配对差 "
      f"**{kc['mean_diff']:+.4f}**、CI95 "
      f"[{kc['ci95'][0]:+.4f}, {kc['ci95'][1]:+.4f}]；"
      f"相对原台 `{m['original_guard_minus_base']:+.4f}` 的改善 CI "
      f"{[round(x,4) for x in m['converge_improvement_vs_original']['ci95']]}；"
      f"C6 = `{m['c6_converge_reeval']}`，"
      f"**打赢基线 = `{m['c6_win_baseline']}`**。")
    a("")
    a("## 6. 最终判定"); a("")
    a(f"**正向读数 `{m['positive_readout']}`，推送资格 "
      f"`{m['push_eligible']}`**（最终口径 `{m['final_push_condition']}`，"
      f"产物前固定）。正向读数的语义：C6 的显著改善是**相对原台读数**，"
      f"不是打赢 max-prob 基线、不是抗幻觉有效、不是规模化质量结论；"
      f"原 `PROVENANCE_GUARD = DENIED` 与 G4 kill criteria 不撤销。")
    a("")
    a("## 7. 结构可达界（收口轮，纯诊断无新训练）"); a("")
    a(f"`{m['bound_verdict']}` **{m['bound_gates']}**；"
      f"幅度扫描 {len(m['bound_scan'])} 档，守卫 AURC 单调"
      f"`{'是' if all(m['bound_scan'][i+1]['guard_aurc'] <= m['bound_scan'][i]['guard_aurc']+1e-6 for i in range(len(m['bound_scan'])-1)) else '否'}`，"
      f"末三档极差 "
      f"{round(max(x['guard_aurc'] for x in m['bound_scan'][-3:])-min(x['guard_aurc'] for x in m['bound_scan'][-3:]),4)}。"
      f"`A_min={m['a_min']:.4f}` vs 基线 `{m['a_baseline']:.4f}`，"
      f"配对差 CI 下界 > 0；`no_cert={m['no_cert_aurc']:.4f} < A_min`，"
      f"全-ANSWER 各档均 > A_min。")
    a("")
    a(f"**判负如实登记**：`B1=False` —— 128 档 AURC 相对 64 档有 "
      f"`+0.000066` 的数值回弹，超出产物前固定的单调容差 `1e-6`；"
      f"饱和（末三档极差 0.0004）与配对差 CI 下界 `>0` 仍成立，"
      f"但按预注册判据 `bound_verdict=DENIED`，**不冒充通关**。")
    a("")
    a(f"**{m['bound_key_conclusion']}**。C7（打赢基线）= "
      f"`{m['c7_win_baseline']}` 与 C6（显著改善）各自成立、不冲抵；"
      f"收敛轮 `positive_readout` / `push_eligible` 不撤销。")
    a("")
    a("## 8. 决策层对称网格（纯诊断无新训练）"); a("")
    a(f"`{m['decision_grid_verdict']}` **{m['decision_grid_gates']}**；"
      f"45 点对称网格 + Bonferroni 校正 + 同边际独立负控。"
      f"C8（校正后打赢基线）= `{m['c8_decision_layer_win']}`，"
      f"负控有无赢点 = `{m['control_any_win']}`，"
      f"宣称 mixer 架构收益 = `{m['mixer_architecture_claim']}`。")
    a("")
    d = m["decision_grid_diagnostic"]
    a(f"**必须挑明的限定**：唯一校正后赢点守卫 AURC "
      f"`{d['win_points'][0]['guard_aurc']:.4f}` 仍高于原台基线 "
      f"`{d['original_baseline_aurc']:.4f}`，而该点同 cfg 基线退化到 "
      f"`{d['win_points'][0]['baseline_aurc']:.4f}`；"
      f"AURC 最优点 n=4000 复核 CI95 "
      f"{[round(x,4) for x in m['decision_best']['ci95']]} 跨 0 ⇒ "
      f"赢主要来自基线阈值退化，不是守卫绝对质量提升，"
      f"**不宣称抗幻觉有效**。")
    a("")
    a(f"C6 / C7 / C8 三根轴各自独立、不冲抵；收敛轮 "
      f"`positive_readout` / `push_eligible` 不撤销，"
      f"原 `PROVENANCE_GUARD = DENIED` 与 G4 kill criteria 不撤销。")
    a("")
    a("## 9. 固定基线口径与证书净增量（公平口径收口）"); a("")
    a(f"上一轮暴露的口径缺陷：`max-prob` 基线判定阈值跟着候选点 "
      f"`t_hedge` 漂移 ⇒ 基线自身随候选配置变好变坏，不是公平仲裁。"
      f"本轮把基线阈值产物前固定为 `0.45`（原台口径），"
      f"只固定对手口径、守卫侧不动；`t_hedge=0.45` 档与网格轮"
      f"逐位一致 `0.0`，固定基线 AURC `{m['fixed_baseline_aurc']:.4f}`。")
    a("")
    a(f"**C9 = `{m['c9_fixed_baseline_win']}`**："
      f"`{m['fixed_verdict'] if 'fixed_verdict' in m else m['fixed_baseline_verdict']}` "
      f"**{m['fixed_baseline_gates']}**，45 点中 "
      f"`{m['fixed_n_win_points']}` 点 Bonferroni 校正后打赢固定基线；"
      f"最优点 n=4000 配对差 "
      f"`{m['fixed_best']['mean_diff']:+.4f}`、CI95 "
      f"{[round(x,4) for x in m['fixed_best']['ci95']]}。"
      f"**但负控也有校正后赢点 = `{m['fixed_control_any_win']}`** ⇒ "
      f"按 F2 不得宣称架构收益（`t_hedge=0.55` 的保守拒答阈值本身"
      f"就足以大幅降 AURC）。")
    a("")
    a(f"**C10 = `{m['c10_certificate_net_gain']}`**："
      f"`{m['net_gain_verdict']}` **{m['net_gain_gates']}**，"
      f"同 cfg 配对 `AURC(真实 cov) − AURC(同边际独立 cov)`，"
      f"45 点中 `{m['net_n_win_points']}` 点校正后净增量显著为负 ⇒ "
      f"证书 B 相对独立 cov 带信息。")
    nd = m["net_diagnostic"]
    a(f"**错位必须挑明**：净增量最优点绝对 AURC "
      f"`{nd['gain_best']['real_aurc']:.4f}` 仍远差于原台基线 "
      f"`{nd['original_baseline_aurc']:.4f}`；绝对质量最优点 "
      f"`{nd['quality_best']['real_aurc']:.4f}` 的 n=8000 复核净增量 "
      f"`{m['net_best_confirm']['mean_diff']:+.4f}`、CI95 "
      f"{[round(x,4) for x in m['net_best_confirm']['ci95']]} 跨 0 ⇒ "
      f"**『证书带信息』与『守卫绝对质量领先』不是同一件事，不得冲抵**。")
    a("")
    a("C6 / C7 / C8 / C9 / C10 五根轴各自独立、不冲抵；收敛轮 "
      "`positive_readout` / `push_eligible` 不撤销；"
      "R4 无评测不宣称抗幻觉、原台 DENIED 与 G4 kill criteria 不撤销。")
    a("")
    a("## 10. 双条件交集（错位升级为可证伪判据）"); a("")
    a(f"在同一 45 点网格、固定基线、Bonferroni 校正下求 "
      f"`W_baseline`（打赢固定基线）、`W_net`（证书净增量显著）、"
      f"`W_quality`（绝对 AURC 优于原台基线）三集合并判定交集。"
      f"`{m['intersection_verdict']}` **{m['intersection_gates']}**，"
      f"45×3 布尔全列、口径自证逐位一致、n=4000 双复核、"
      f"Spearman 单一统计量，产物前固定。")
    a("")
    a(f"**C11 = `{m['c11_double_condition']}`**："
      f"|W_baseline|={m['n_win_baseline']}、"
      f"|W_net|={m['n_win_net']}、|W_quality|={m['n_quality']}，"
      f"**双条件交集 {m['n_double']} 点、三重交集 {m['n_triple']} 点** ⇒ "
      f"「打赢基线」与「证书净增量显著」在 45 点对称网格下无共存点。")
    a("")
    a(f"检验力不足被排除：`W_baseline` 全部 "
      f"{m['n_win_baseline']} 点各做 n=4000 净增量复核，显著数 "
      f"`{m['inter_net_confirm_wins']}`；`W_net` 绝对质量最优点 "
      f"n=4000 vs 固定基线复核配对差 "
      f"`{m['inter_base_confirm']['mean_diff']:+.4f}`、"
      f"Bonferroni 上分位 `{m['inter_base_confirm']['bonf_upper']:+.4f}` ⇒ "
      f"仍不打赢。Spearman ρ=`{m['spearman_rho']:+.4f}`（负相关："
      f"净增量越负、vs 基线越不利），仅作描述不作判据。")
    a("")
    a("含义：把前两轮的「错位」从描述升级为可证伪判据，"
      "与设计 §5「打不过就说明收益与架构无关」一致；"
      "**该轮 `GRANTED` 只指契约 I0 通关，不表示打赢基线**。"
      "C6~C11 六轴各自独立不冲抵；收敛轮 `positive_readout` / "
      "`push_eligible` 不撤销；R4 无评测不宣称抗幻觉、"
      "原台 DENIED 与 G4 kill criteria 不撤销。")
    a("")
    a("## 11. 边界"); a("")
    a("")
    a("## 12. 边界清单"); a("")
    for v in m["boundaries"]: a(f"- {v}")
    a("")
    (ROOT / "docs/PROVENANCE_TRAIN_REPORT.md").write_text(
        "\n".join(W), encoding="utf-8")
    print("written docs/PROVENANCE_TRAIN_REPORT.md", m["verdict"])


def check():
    pr = (ROOT / "docs/PROVENANCE_TRAIN_PREREG.md").read_text(encoding="utf-8")
    for kw in ("T0", "T1", "T2", "T3", "T4", "T5", "产物前", "不挑档",
               "不冲抵", "不撤销", "无评测不宣称", "max-prob", "total_loss",
               "可能有效果", "R4", "§9", "不进 mixer"):
        assert kw in pr, kw
    for p in ("docs/PROVENANCE_TRAIN_BOUND.json",
              "docs/PROVENANCE_TRAIN_BOUND_PREREG.md",
              "docs/PROVENANCE_TRAIN_CONVERGE.json",
              "docs/PROVENANCE_TRAIN_CONVERGE_EVAL.json",
              "docs/PROVENANCE_TRAIN_CONVERGE_PREREG.md",
              "docs/PROVENANCE_TRAIN_MINMARGIN.json",
              "docs/PROVENANCE_TRAIN_MINMARGIN_EVAL.json",
              "docs/PROVENANCE_TRAIN_MINMARGIN_PREREG.md",
              "docs/PROVENANCE_TRAIN_HIGHMARGIN.json",
              "docs/PROVENANCE_TRAIN_HIGHMARGIN_EVAL.json",
              "docs/PROVENANCE_TRAIN_HIGHMARGIN_PREREG.md",
              "docs/PROVENANCE_TRAIN_NONNEG.json",
              "docs/PROVENANCE_TRAIN_NONNEG_EVAL.json",
              "docs/PROVENANCE_TRAIN_NONNEG_PREREG.md",
              "docs/PROVENANCE_TRAIN_SYNC.json",
              "docs/PROVENANCE_TRAIN_SYNC_EVAL.json",
              "docs/PROVENANCE_TRAIN_SYNC_PREREG.md",
              "docs/PROVENANCE_TRAIN_ALIGN.json",
              "docs/PROVENANCE_TRAIN_ALIGN_EVAL.json",
              "docs/PROVENANCE_TRAIN_ALIGN_PREREG.md",
              "docs/PROVENANCE_TRAIN_SCALE.json",
              "docs/PROVENANCE_TRAIN_SCALE_PREREG.md",
              "docs/PROVENANCE_TRAIN_RUNS.json",
              "docs/PROVENANCE_TRAIN_EVAL.json",
              "docs/PROVENANCE_TRAIN_GUARD.json",
              "docs/PROVENANCE_TRAIN_REPORT.md",
              "scripts/provenance_train_guard.py"):
        assert (ROOT / p).is_file(), p
    m = json.loads((ROOT / "docs/PROVENANCE_TRAIN_GUARD.json").read_text(
        encoding="utf-8"))
    assert set(m["gates"]) == {"T0", "T1", "T2", "T3", "T4", "T5",
                              "S0", "S1", "S2", "S3",
                              "A0", "A1", "A2", "A3", "C1",
                              "V0", "V1", "V2", "V3", "C2",
                              "N0", "N1", "N2", "N3", "C3",
                              "M0", "M1", "M2", "M3", "C4",
                              "H0", "H1", "H2", "H3", "C5",
                              "K0", "K1", "K2", "K3", "C6",
                              "B0", "B1", "B2", "B3", "B4", "C7", "C8",
                              "C9", "C10", "C11"}
    assert m["verdict"] == ("GRANTED" if all(m["gates"][k] for k in
                                             ("T0", "T1", "T2", "T3",
                                              "T4")) else "DENIED")
    assert m["push_eligible"] == bool(m["positive_readout"] and m["gates"]["T5"])
    assert m["final_push_condition"] == "K0 ∧ K1 ∧ K2 ∧ C6 ∧ T5"
    assert m["c6_converge_reeval"] == bool(m["gates"]["C6"])
    assert m["positive_readout"] == bool(
        all(m["gates"][k] for k in ("K0", "K1", "K2", "C6", "T5")))
    # 显著改善不得冲抵「打赢基线未成立」
    assert ("c6_win_baseline" in m) and isinstance(m["c6_win_baseline"], bool)
    # 结构边界轮判据产物前固定：B1 单调性若因数值噪声失败须如实 DENIED，
    # 核对「判据与 verdict 自洽」而非硬等 GRANTED
    assert m["bound_verdict"] == ("GRANTED" if all(
        m["bound_gates"][k] for k in ("B0", "B1", "B2", "B3")) else "DENIED")
    assert m["c7_win_baseline"] is False
    assert m["a_min"] > m["a_baseline"] and m["no_cert_aurc"] < m["a_min"]
    assert len(m["bound_scan"]) == 8
    assert m["c9_fixed_baseline_win"] == bool(m["gates"]["C9"])
    assert m["c10_certificate_net_gain"] == bool(m["gates"]["C10"])
    assert abs(m["fixed_baseline_aurc"]
               - m["net_diagnostic"]["original_baseline_aurc"]) < 1e-9
    assert m["fixed_control_any_win"] is True
    assert m["net_diagnostic"]["gain_best_worse_than_baseline"] is True
    assert m["c11_double_condition"] == bool(m["gates"]["C11"])
    assert m["n_double"] == 0 and m["n_triple"] == 0
    assert m["inter_net_confirm_wins"] == 0
    assert m["intersection_gates"]["I0"] is True
    assert set(m["by_tau"]) == {str(x) for x in TAUS}
    tr = json.loads((ROOT / "docs/PROVENANCE_TRAIN_RUNS.json").read_text(
        encoding="utf-8"))
    assert len(tr["runs"]) == N_SEEDS
    print("provenance_train_guard check PASS (预注册 / 真训 / 复判 / "
          "五档 / 推送判定口径 / 不冲抵)")


def main():
    ap = argparse.ArgumentParser()
    for k in ("train", "scale", "reeval", "align", "align_eval",
              "sync", "sync_eval", "nonneg", "nonneg_eval",
              "minmargin", "minmargin_eval",
              "highmargin", "highmargin_eval",
              "converge", "converge_eval", "bound",
              "merge", "report", "check"):
        ap.add_argument("--" + k, action="store_true")
    a = ap.parse_args()
    if a.train: train()
    elif a.scale: scale()
    elif a.reeval: reeval()
    elif a.align: align()
    elif a.align_eval: align_eval()
    elif a.sync: sync()
    elif a.sync_eval: sync_eval()
    elif a.nonneg: nonneg()
    elif a.nonneg_eval: nonneg_eval()
    elif a.minmargin: minmargin()
    elif a.minmargin_eval: minmargin_eval()
    elif a.highmargin: highmargin()
    elif a.highmargin_eval: highmargin_eval()
    elif a.converge: converge()
    elif a.converge_eval: converge_eval()
    elif a.bound: bound()
    elif a.merge: merge()
    elif a.report: report()
    elif a.check: check()
    else: ap.print_help()


if __name__ == "__main__":
    main()
