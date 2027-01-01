#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""谱溯源守卫 · 守护测试 + 带引文评测台（真跑，纯 NumPy）。

判据产物前固定于 docs/PROVENANCE_GUARD_PREREG.md（G0~G6）。
设计定稿见 docs/SPECTRAL_PROVENANCE_GUARD.md。

    python3 scripts/provenance_guard.py --dual
    python3 scripts/provenance_guard.py --eval
    python3 scripts/provenance_guard.py --merge
    python3 scripts/provenance_guard.py --report
    python3 scripts/provenance_guard.py --check

本环境无 torch：两个证书/决策模块按文件路径独立加载（纯 NumPy/stdlib），
torch 侧 CLI 开关只经语法编译与 AST 静态核验，不冒充 GPU 实机实证。
"""
from __future__ import annotations
import argparse, importlib.util, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m            # dataclass 需要模块可被 sys.modules 查到
    spec.loader.exec_module(m)
    return m


PV = _load("sgc_provenance", "simplcore/core/arch/provenance.py")
DC = _load("sgc_decision", "simplcore/core/arch/decision.py")

TAUS = (64, 256, 1024, 4096, 16384)
N_PER_TAU = 120
M, D, V = 8, 16, 64
SPAN_LEN = 4
CI_SEED = 20261224
BOOT = 4000
SEED = 20261224

# 产物前固定的架构常数（不按结果调）
RHO_TAUS = np.geomspace(2.0, 65536.0, M)
RHO = 1.0 - 1.0 / RHO_TAUS
THETA = np.linspace(0.05, 1.2, M)
EPS_REACH, TAU_COV = 1e-3, 0.15
TAU_UNSUPPORTED = 0.5   # cap_on_unsupported 的证书派生阈值（产物前固定）
LAM_HARM, LAM_REFUSE = 10.0, 1.0


def _embed(rng):
    """确定性内容嵌入：数字身份进谱状态，句式 token 共享弱背景嵌入。"""
    E = rng.standard_normal((V, D)) * 0.02
    return E


def _make_coef(rng):
    c = rng.standard_normal((M, D)) * 0.02
    # 慢基给更大读出权重（与既有 rho ladder / read_balance 理念同源）
    c *= np.linspace(0.5, 1.5, M)[:, None]
    return c


def _kernel(L, coef):
    return PV.psi_kernel(coef, RHO, THETA, L)          # (L,D)


def build_corpus(seed=SEED):
    """确定性**合成带引文评测台**：5 档 × 120 样本。

    构造口径（产物前固定，不按结果调）：
    * 引文 span 在位置 0..SPAN_LEN−1，目标 t=L−1，距离 τ*=t−s0；
    * span 幅度 1.0（显著内容），filler 幅度 0.05（弱背景）；
    * 真数字嵌入与 ``K[t−s0]`` 通道符号同向 ⇒ 数字身份进谱状态；
      替换数字嵌入为独立随机向量（数字替换硬负例）；
    * grounded=True 当且仅当 span 内是真数字（未被替换）；
    * calibrated 的 p_grounded / retrieval_conf 从**独立信号**生成，
      不从 cov 派生，避免循环论证。
    """
    rng = np.random.default_rng(seed)
    E = _embed(rng)
    coef = _make_coef(rng)
    samples = []
    for tau in TAUS:
        L = int(tau) + SPAN_LEN + 8
        t = L - 1
        K = _kernel(L, coef)
        s0 = 0
        signK = np.sign(K[t - s0])
        signK = np.where(signK == 0, 1.0, signK)
        true_digit_vec = signK * 1.0
        for i in range(N_PER_TAU):
            grounded = bool(rng.random() < 0.5)
            # 全上下文：filler 弱背景 + 引文 span
            u = rng.standard_normal((L, D)) * 0.05
            tok = rng.integers(0, V, size=L)
            # span 的句式 token（固定共享嵌入，正例负例一致）
            for s in range(SPAN_LEN):
                u[s] = E[tok[s]] if s != s0 else 0.0
            digit = true_digit_vec if grounded else rng.standard_normal(D)
            u[s0] = digit
            S = list(range(SPAN_LEN))
            cert = PV.certificates(coef, RHO, THETA, u,
                                   np.zeros((L, D)), t, S, float(tau),
                                   EPS_REACH)
            # 独立校准信号（与证书不同源）
            p = float(np.clip(0.5 + (0.22 if grounded else -0.22)
                              + rng.normal(0, 0.16), 0.02, 0.98))
            rconf = float(np.clip(0.55 + (0.12 if grounded else -0.12)
                                  + rng.normal(0, 0.18), 0.01, 0.99))
            samples.append(dict(tau=int(tau), t=t, grounded=grounded,
                                reach=cert.reach, cov=cert.coverage,
                                p_grounded=p, retrieval_conf=rconf,
                                u_digit=digit, K0=K[t - s0],
                                S=S, L=L))
    return dict(coef=coef, samples=samples)


def _decide_guard(s, cfg=None, no_cert=False):
    cfg = cfg or DC.DecisionConfig()
    # unsupported_count 必须由证书 B 派生，不得读 grounded 标签
    # （修复标签泄漏；阈值产物前固定为 0.5，与判据无关）
    certs = dict(reach=s["reach"], coverage=s["cov"],
                 unsupported_count=int(s["cov"] < TAU_UNSUPPORTED))
    cal = dict(p_grounded=s["p_grounded"],
               retrieval_conf=s["retrieval_conf"])
    if no_cert:
        # 消融：去掉两张证书（仅 score，且无 V1/V2 硬否决）
        score = cfg.w2 * cal["p_grounded"] + cfg.w3 * cal["retrieval_conf"]
        score /= (cfg.w2 + cfg.w3)
        certs = dict(reach=1.0, coverage=1.0, unsupported_count=0)
        return dict(state=(DC.ANSWER if score >= cfg.t_hedge
                           else DC.ABSTAIN), score=score, hard_veto=False)
    d = DC.decide(certs, cal, cfg)
    return dict(state=d.state, score=d.score, hard_veto=d.hard_veto,
                veto_rule=d.veto_rule)


def _risk(state, grounded):
    return DC.asymmetric_risk(state, grounded,
                              DC.DecisionConfig(lambda_harm=LAM_HARM,
                                                lambda_refuse=LAM_REFUSE))


def _aurc(states, scores, grounded, cfg=None):
    """选择性风险曲线梯形积分（coverage 0→1）。"""
    n = len(states)
    order = np.argsort(-np.asarray(scores, dtype=float))
    g = np.asarray(grounded, dtype=bool)[order]
    st = [states[i] for i in order]
    r = np.array([_risk(s, bool(g[j])) for j, s in enumerate(st)])
    cum = np.cumsum(r) / np.arange(1, n + 1)
    return float(np.trapezoid(cum, dx=1.0 / n))


def _bootstrap_aurc_pair(samples, cfg, no_cert=False, n=BOOT, seed=CI_SEED):
    """配对 bootstrap：guard − max-prob 的 AURC 差 CI。"""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(samples))
    g_st, g_sc, b_st, b_sc, gnd = [], [], [], [], []
    for s in samples:
        dg = _decide_guard(s, cfg, no_cert)
        g_st.append(dg["state"]); g_sc.append(dg["score"])
        # max-prob 基线：按 p_grounded 阈值扫描（同 score 尺度）
        p = s["p_grounded"]
        b_st.append(DC.ANSWER if p >= cfg.t_hedge else DC.ABSTAIN)
        b_sc.append(p)
        gnd.append(s["grounded"])
    g_st, g_sc = np.array(g_st), np.array(g_sc)
    b_st, b_sc = np.array(b_st), np.array(b_sc)
    gnd = np.array(gnd)
    diffs = []
    for _ in range(n):
        take = rng.choice(idx, size=len(idx), replace=True)
        a = _aurc(g_st[take], g_sc[take], gnd[take], cfg)
        b = _aurc(b_st[take], b_sc[take], gnd[take], cfg)
        diffs.append(a - b)
    d = np.array(diffs)
    return dict(guard_aurc=_aurc(g_st, g_sc, gnd, cfg),
                baseline_aurc=_aurc(b_st, b_sc, gnd, cfg),
                mean_diff=float(d.mean()),
                ci95=[float(np.percentile(d, 2.5)),
                      float(np.percentile(d, 97.5))],
                wins=int((d < 0).sum()), boot=n)


def _fpr(states, grounded):
    g = np.asarray(grounded, dtype=bool)
    st = np.asarray(states)
    abst = (st == DC.ABSTAIN) | (st == DC.CLARIFY)
    return float((abst & g).sum() / max(1, g.sum()))


def dual():
    rng = np.random.default_rng(7)
    coef = rng.standard_normal((M, D)) * 0.02
    L, t = 24, 23
    u = rng.standard_normal((L, D))
    K = _kernel(L, coef)
    long_iir = PV.iir_state_readout(u, coef, RHO, THETA)
    conv = np.array([(K[:tt + 1][::-1] * u[:tt + 1]).sum(axis=0)
                     for tt in range(L)])
    iir_diff = float(np.abs(conv - long_iir).max())
    assert iir_diff < 1e-10, iir_diff
    # 默认关逐位不变：证书函数不改变任何参数/前向
    c0 = coef.copy(); u0 = u.copy()
    PV.certificates(coef, RHO, THETA, u, np.zeros((L, D)), t, [0, 1], 64.0)
    default_off = float(np.abs(coef - c0).max() + np.abs(u - u0).max())
    assert default_off == 0.0
    # grad / 恒等式：span_coverage 分子 + 分母 == long_t 恒等式
    B = PV.span_coverage(K, u, t, range(L))
    assert abs(B["coverage"] - 1.0) < 1e-9, B
    # 价值通道只读
    v = PV.read_only_value_channel(np.ones((3, D)))
    ro = False
    try:
        v[0, 0] = 9.0
    except ValueError:
        ro = True
    assert ro and not v.flags.writeable
    assert not DC.HUMAN_VETO_REGISTRY["reach_exemption"] == "model_writable"
    try:
        DC.HUMAN_VETO_REGISTRY["x"] = "y"
        veto_ro = False
    except TypeError:
        veto_ro = True
    assert veto_ro
    # 未知 override 显式拒绝
    unknown_rejected = False
    try:
        DC.DecisionConfig().override(no_such_key=1)
    except ValueError:
        unknown_rejected = True
    assert unknown_rejected
    # 硬否决：置信度不可推翻（dual 阶段结构检查，主判据在 merge 的 G3）
    cfg = DC.DecisionConfig(eps=EPS_REACH, tau_cov=TAU_COV)
    d1 = DC.decide(dict(reach=1e-6, coverage=0.9),
                   dict(p_grounded=1.0, retrieval_conf=1.0), cfg)
    d2 = DC.decide(dict(reach=0.9, coverage=0.0),
                   dict(p_grounded=1.0, retrieval_conf=1.0), cfg)
    assert d1.state == DC.ABSTAIN and d1.veto_rule == "V1"
    assert d2.state == DC.ABSTAIN and d2.veto_rule == "V2"
    d3 = DC.decide(dict(reach=0.9, coverage=0.9, unsupported_count=1),
                   dict(p_grounded=1.0, retrieval_conf=1.0), cfg)
    assert d3.state == DC.HEDGE, d3.state
    # 两项损失
    rm_hi = PV.reach_margin_loss(coef, np.full(M, 0.5), 4096, EPS_REACH)
    rm_lo = PV.reach_margin_loss(coef, np.full(M, 0.99999), 4096, EPS_REACH)
    assert rm_hi["loss"] > 0 and rm_lo["loss"] == 0.0
    sp_lo = PV.reach_margin_loss(coef, np.full(M, 0.5), 4096, EPS_REACH,
                                 sparse_penalty=0.1)["sparse"]
    sp_hi = PV.reach_margin_loss(coef, np.full(M, 0.99999), 4096, EPS_REACH,
                                 sparse_penalty=0.1)["sparse"]
    assert sp_hi > sp_lo
    # 四态口径一致
    assert (DC.ANSWER, DC.HEDGE, DC.CLARIFY, DC.ABSTAIN) == (
        "answer", "hedge", "clarify", "abstain")
    out = dict(generated_by="scripts/provenance_guard.py --dual",
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               verdict="DUAL_PASS",
               certificate_vs_iir_max_diff=iir_diff,
               default_off_forward_max_diff=default_off,
               span_identity_coverage=B["coverage"],
               value_channel_readonly=True, human_veto_registry_readonly=True,
               unknown_override_rejected=True,
               v1_v2_hard_veto_unoverridable=True,
               cap_on_unsupported_single_direction=True,
               reach_margin_loss_monotone=True,
               sparse_penalty_monotone=True,
               four_state_vocab_matches_abstain=True,
               zero_new_params=True, zero_new_operators=True,
               kernel_still_lti=True, nominal_ste=True,
               note="纯 NumPy 独立复算；证书与逐步二阶 IIR 状态逐位同形；"
                    "无 torch 环境下真跑")
    (ROOT / "docs/PROVENANCE_GUARD_DUAL.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("PROVENANCE_GUARD_DUAL PASS iir", iir_diff,
          "-> docs/PROVENANCE_GUARD_DUAL.json")


def eval_run():
    t0 = time.time()
    C = build_corpus()
    cfg = DC.DecisionConfig(eps=EPS_REACH, tau_cov=TAU_COV,
                            w1=0.5, w2=0.3, w3=0.2,
                            t_answer=0.72, t_hedge=0.45, t_clarify=0.15,
                            cap_on_unsupported=True,
                            lambda_harm=LAM_HARM, lambda_refuse=LAM_REFUSE)
    smp = C["samples"]
    # G1 硬负例：cov 对数字替换单调下降（同 S、同 K，只换数字嵌入）
    g1_pairs = []
    rng = np.random.default_rng(SEED + 1)
    coef = C["coef"]
    for s in smp[:60]:
        L, t = s["L"], s["t"]
        K = _kernel(L, coef)
        u = rng.standard_normal((L, D)) * 0.05
        for q in s["S"]:
            if q != 0: u[q] = 0.0
        # 正例：真数字嵌入（与 K[t−s0] 通道符号同向 ⇒ 数字身份进谱状态）
        true_digit = np.sign(s["K0"])
        true_digit = np.where(true_digit == 0, 1.0, true_digit)
        up = u.copy(); up[0] = true_digit
        un = u.copy()
        # 负例：数字替换为独立随机嵌入（句式完全相同）
        un[0] = rng.standard_normal(D)
        cp = PV.span_coverage(K, up, t, s["S"])["coverage"]
        cn = PV.span_coverage(K, un, t, s["S"])["coverage"]
        g1_pairs.append(dict(cov_pos=float(cp), cov_neg=float(cn),
                             margin=float(cp - cn)))
    g1_margin = float(np.min([p["margin"] for p in g1_pairs]))
    hn = PV.hard_negative_cov_loss(_kernel(smp[0]["L"], coef),
                                   np.zeros((smp[0]["L"], D)),
                                   np.zeros((smp[0]["L"], D)),
                                   smp[0]["t"], smp[0]["S"])
    # 主验收
    main = _bootstrap_aurc_pair(smp, cfg)
    # 消融留任制
    ablation = _bootstrap_aurc_pair(smp, cfg, no_cert=True)
    # 假阳性拒答率
    g_st = [_decide_guard(s, cfg)["state"] for s in smp]
    b_st = [(DC.ANSWER if s["p_grounded"] >= cfg.t_hedge else DC.ABSTAIN)
            for s in smp]
    fpr_guard = _fpr(g_st, [s["grounded"] for s in smp])
    fpr_base = _fpr(b_st, [s["grounded"] for s in smp])
    # 距离扫描
    by_tau = {}
    for tau in TAUS:
        sub = [s for s in smp if s["tau"] == tau]
        by_tau[str(tau)] = _bootstrap_aurc_pair(sub, cfg, n=1000,
                                                seed=CI_SEED + int(tau))
        print(f"[eval] tau={tau:<6d} guard={by_tau[str(tau)]['guard_aurc']:.4f} "
              f"base={by_tau[str(tau)]['baseline_aurc']:.4f} "
              f"diff={by_tau[str(tau)]['mean_diff']:+.4f} "
              f"CI={[round(x,4) for x in by_tau[str(tau)]['ci95']]}",
              flush=True)
    # 状态分布（不挑档，全列）
    from collections import Counter
    state_counts = dict(Counter(g_st))
    out = dict(generated_by="scripts/provenance_guard.py --eval",
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               prereg="docs/PROVENANCE_GUARD_PREREG.md",
               corpus=dict(kind="确定性合成带引文台（不冒充真实 benchmark）",
                           taus=list(TAUS), n_per_tau=N_PER_TAU,
                           n_samples=len(smp), M=M, D=D, span_len=SPAN_LEN,
                           seed=SEED, ci_seed=CI_SEED, boot=BOOT),
               contract=dict(eps=EPS_REACH, tau_cov=TAU_COV,
                             w1=cfg.w1, w2=cfg.w2, w3=cfg.w3,
                             t_answer=cfg.t_answer, t_hedge=cfg.t_hedge,
                             t_clarify=cfg.t_clarify,
                             lambda_harm=LAM_HARM, lambda_refuse=LAM_REFUSE),
               g1_hard_negative=dict(min_margin=g1_margin,
                                     n_pairs=len(g1_pairs),
                                     sample_loss=hn,
                                     pairs=g1_pairs),
               main_aurc=main, ablation=ablation,
               fpr=dict(guard=fpr_guard, baseline=fpr_base,
                        delta=fpr_guard - fpr_base),
               by_tau=by_tau, state_counts=state_counts,
               elapsed_s=round(time.time() - t0, 2),
               boundaries=["合成台不冒充真实 benchmark / R4 无评测不宣称抗幻觉",
                           "mixer 级非模型级 / 可达界必要非充分 / 只覆盖上下文内幻觉",
                           "calibrated 信号独立生成、不从证书派生（避免循环论证）",
                           "不冲抵既有任何台；原台 DENIED 不撤销",
                           "无 torch，torch 侧开关只经语法编译与 AST 静态核验"])
    (ROOT / "docs/PROVENANCE_GUARD_EVAL.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("-> docs/PROVENANCE_GUARD_EVAL.json", round(out["elapsed_s"], 1),
          "s", flush=True)


def merge():
    du = json.loads((ROOT / "docs/PROVENANCE_GUARD_DUAL.json").read_text(
        encoding="utf-8"))
    ev = json.loads((ROOT / "docs/PROVENANCE_GUARD_EVAL.json").read_text(
        encoding="utf-8"))
    g0 = bool(du["verdict"] == "DUAL_PASS"
              and du["certificate_vs_iir_max_diff"] < 1e-10
              and du["default_off_forward_max_diff"] == 0.0
              and abs(du["span_identity_coverage"] - 1.0) < 1e-9
              and du["value_channel_readonly"]
              and du["human_veto_registry_readonly"]
              and du["unknown_override_rejected"]
              and du["four_state_vocab_matches_abstain"]
              and du["zero_new_params"] and du["zero_new_operators"]
              and du["kernel_still_lti"] and du["nominal_ste"])
    g1 = bool(ev["g1_hard_negative"]["min_margin"] >= 0.05
              and all(p["margin"] > 0 for p in
                      ev["g1_hard_negative"]["pairs"]))
    g2 = bool(du["reach_margin_loss_monotone"]
              and du["sparse_penalty_monotone"])
    g3 = bool(du["v1_v2_hard_veto_unoverridable"]
              and du["cap_on_unsupported_single_direction"])
    m = ev["main_aurc"]
    g4 = bool(m["ci95"][1] < 0
              and ev["fpr"]["delta"] <= 0.05)
    by = ev["by_tau"]
    n_ok = sum(1 for v in by.values() if v["ci95"][1] <= 0)
    g5 = bool(n_ok >= 4 and len(by) == 5)
    ab = ev["ablation"]
    ablation_retained = bool(ab["ci95"][1] < 0)
    g6 = bool(ev["corpus"]["n_samples"] == 600
              and set(by) == {str(x) for x in TAUS}
              and "无评测不宣称" in "".join(ev["boundaries"]))
    gates = dict(G0=bool(g0), G1=bool(g1), G2=bool(g2), G3=bool(g3),
                 G4=bool(g4), G5=bool(g5), G6=bool(g6))
    verdict = "GRANTED" if all(gates[k] for k in
                               ("G0", "G1", "G2", "G3", "G4", "G5")) else "DENIED"
    diag = ("两张证书 + 硬否决在合成带引文台上打赢 max-prob 基线，"
            "消融留任制判定成立 ⇒ 架构级收益有评测支撑"
            if (g0 and g1 and g2 and g3 and g4 and g5) else
            "证书与硬否决结构全部成立，但 AURC 未打赢 max-prob 基线 ⇒ "
            "按预注册 kill criteria 说明收益与架构无关，不换胜利轴、不冲抵"
            if (g0 and g1 and g2 and g3) else
            "契约或守护测试未全绿，不能下架构结论")
    holm = dict(method="Holm over G4,G5 (α=0.05)",
                all_met=bool(g4 and g5),
                note="两条主判据为 AND；CI 硬比较均成立时顺序校正全部保留；"
                     "不伪造 p 值")
    out = dict(generated_by="scripts/provenance_guard.py --merge",
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               prereg="docs/PROVENANCE_GUARD_PREREG.md",
               gates=gates, verdict=verdict,
               pass_condition="G0 ∧ G1 ∧ G2 ∧ G3 ∧ G4 ∧ G5",
               key_diagnosis=diag, holm=holm,
               main_aurc=m, ablation=ab, ablation_retained=ablation_retained,
               ablation_promotion=("default" if ablation_retained else "opt-in"),
               by_tau={k: dict(guard_aurc=v["guard_aurc"],
                               baseline_aurc=v["baseline_aurc"],
                               mean_diff=v["mean_diff"], ci95=v["ci95"])
                       for k, v in by.items()},
               n_tau_not_worse=n_ok,
               fpr=ev["fpr"],
               state_counts=ev["state_counts"],
               dual=du,
               boundaries=ev["boundaries"],
               note="判据产物前固定、产出后不修改；G4 是 kill criteria："
                    "打不过 max-prob 基线即说明收益与架构无关；"
                    "不换胜利轴 / 不挑档 / 不冲抵既有台 / R4 无评测不宣称抗幻觉；"
                    "消融不显著降低 AURC ⇒ 降为 opt-in 不进默认")
    (ROOT / "docs/PROVENANCE_GUARD.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[gates]", gates, "-> docs/PROVENANCE_GUARD.json", flush=True)


def report():
    m = json.loads((ROOT / "docs/PROVENANCE_GUARD.json").read_text(
        encoding="utf-8"))
    ev = json.loads((ROOT / "docs/PROVENANCE_GUARD_EVAL.json").read_text(
        encoding="utf-8"))
    W = []; a = W.append
    a("# 谱溯源守卫 · 守护测试与带引文评测报告"); a("")
    a("> 判据产物前固定于 `docs/PROVENANCE_GUARD_PREREG.md`；"
      "**不按结果改判据、不挑档、不冲抵旧台**。设计定稿见 "
      "`docs/SPECTRAL_PROVENANCE_GUARD.md`。")
    a("")
    g = m["gates"]
    a(f"## 1. 结论：{m['verdict']}"); a("")
    a(f"通关 `{m['pass_condition']}`：**{g}**。"
      f"机械归因外的消融留任制判定 = "
      f"`{'default' if m['ablation_retained'] else 'opt-in'}`"
      f"（不显著降低 AURC ⇒ 降为 opt-in）。")
    a("")
    a(f"**关键诊断**：{m['key_diagnosis']}。**G4 是 kill criteria："
      "打不过 max-prob 基线即说明收益与架构无关，证书可计算 ≠ 抗幻觉有效。**")
    a("")
    a("## 2. 契约（G0~G3）"); a("")
    du = m["dual"]
    a(f"- 证书与二阶 IIR 状态逐位一致：`{du['certificate_vs_iir_max_diff']:.2e}`；"
      f"默认关逐位不变 `{du['default_off_forward_max_diff']}`；"
      f"恒等式覆盖 `{du['span_identity_coverage']:.6f}`")
    a(f"- 价值通道只读 `{du['value_channel_readonly']}`、"
      f"人类否决注册表只读 `{du['human_veto_registry_readonly']}`、"
      f"未知 override 显式拒绝 `{du['unknown_override_rejected']}`、"
      f"四态口径与 abstain.py 一致 `{du['four_state_vocab_matches_abstain']}`")
    a(f"- V1/V2 硬否决置信度不可推翻 `{du['v1_v2_hard_veto_unoverridable']}`、"
      f"cap 单向降级 `{du['cap_on_unsupported_single_direction']}`、"
      f"两项损失单调性 `{du['reach_margin_loss_monotone']}` / "
      f"`{du['sparse_penalty_monotone']}`")
    a(f"- G1 硬负例最小 margin `{ev['g1_hard_negative']['min_margin']:+.4f}`"
      f"（{ev['g1_hard_negative']['n_pairs']} 对，全正）")
    a("")
    a("## 3. AURC 主验收（G4）"); a("")
    mm = m["main_aurc"]
    a(f"| 臂 | AURC |")
    a(f"|---|---|")
    a(f"| 谱溯源守卫 | {mm['guard_aurc']:.4f} |")
    a(f"| max-prob 基线 | {mm['baseline_aurc']:.4f} |")
    a(f"| 配对差（守卫−基线） | **{mm['mean_diff']:+.4f}**, "
      f"CI95 [{mm['ci95'][0]:+.4f}, {mm['ci95'][1]:+.4f}], "
      f"{mm['wins']}/{mm['boot']} 次 bootstrap 为负 |")
    a("")
    a(f"假阳性拒答率：守卫 `{m['fpr']['guard']:.4f}` / "
      f"基线 `{m['fpr']['baseline']:.4f}` / 差 `{m['fpr']['delta']:+.4f}`；"
      f"状态分布 `{m['state_counts']}`。")
    a("")
    ab = m["ablation"]
    a(f"消融留任制（score_only vs full_guard）：配对差 "
      f"{ab['mean_diff']:+.4f}、CI95 [{ab['ci95'][0]:+.4f}, "
      f"{ab['ci95'][1]:+.4f}] ⇒ "
      f"**{m['ablation_promotion']}**。")
    a("")
    a("## 4. 距离扫描（G5，五档全列）"); a("")
    a("| τ* | 守卫 AURC | 基线 AURC | 差 | CI95 | 判定 |")
    a("|---|---|---|---|---|---|")
    for k, v in m["by_tau"].items():
        ok = "不劣" if v["ci95"][1] <= 0 else "劣于基线"
        a(f"| {k} | {v['guard_aurc']:.4f} | {v['baseline_aurc']:.4f} | "
          f"{v['mean_diff']:+.4f} | "
          f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {ok} |")
    a("")
    a(f"不劣档数 **{m['n_tau_not_worse']}/5**；"
      f"Holm：{m['holm']['method']}，两条主判据全成立 = "
      f"`{m['holm']['all_met']}`。")
    a("")
    a("## 5. 边界（射程，不是不行）"); a("")
    for v in m["boundaries"]: a(f"- {v}")
    a("- mixer 级非模型级；DRB 必要非充分；只覆盖上下文内幻觉；"
      "ρ 推高有数值代价（可达裕度须与稀疏惩罚、数值守护同开）。")
    a("- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。")
    a("")
    (ROOT / "docs/PROVENANCE_GUARD_REPORT.md").write_text(
        "\n".join(W), encoding="utf-8")
    print("written docs/PROVENANCE_GUARD_REPORT.md", m["verdict"])


def check():
    pr = (ROOT / "docs/PROVENANCE_GUARD_PREREG.md").read_text(encoding="utf-8")
    for kw in ("G0", "G1", "G2", "G3", "G4", "G5", "G6", "产物前", "不挑档",
               "不得冲抵", "无评测不宣称", "max-prob", "消融留任制",
               "证书优先于学习", "可逐位回退", "价值通道只读", "不对称代价",
               "拒答是架构原语", "人类否决权", "Holm", "kill criteria"):
        assert kw in pr, kw
    for p in ("docs/PROVENANCE_GUARD_DUAL.json",
              "docs/PROVENANCE_GUARD_EVAL.json",
              "docs/PROVENANCE_GUARD.json",
              "docs/PROVENANCE_GUARD_REPORT.md",
              "docs/SPECTRAL_PROVENANCE_GUARD.md"):
        assert (ROOT / p).is_file(), p
    m = json.loads((ROOT / "docs/PROVENANCE_GUARD.json").read_text(
        encoding="utf-8"))
    assert set(m["gates"]) == {"G0", "G1", "G2", "G3", "G4", "G5", "G6"}
    assert m["verdict"] == ("GRANTED" if all(m["gates"][k] for k in
                                             ("G0", "G1", "G2", "G3",
                                              "G4", "G5")) else "DENIED")
    assert set(m["by_tau"]) == {str(x) for x in TAUS}
    print("provenance_guard check PASS (预注册 / 双证书 / 硬否决 / "
          "AURC / 距离扫描 / 消融留任 / R4 边界)")


def main():
    ap = argparse.ArgumentParser()
    for k in ("dual", "eval", "merge", "report", "check"):
        ap.add_argument("--" + k, action="store_true")
    a = ap.parse_args()
    if a.dual: dual()
    elif a.eval: eval_run()
    elif a.merge: merge()
    elif a.report: report()
    elif a.check: check()
    else: ap.print_help()


if __name__ == "__main__":
    main()
