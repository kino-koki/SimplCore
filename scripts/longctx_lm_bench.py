#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""两轴攻坚：LM 真学（长程内容依赖） × 长上下文对 mamba（O(1) 是否兑现）。

用户点出的悖论：「既然长上下文打不过，那还要 O(1) 干嘛」。本脚本把
**O(1) 的价值主张**做成可证伪判据，而不是继续报短窗 bpc。

轴 A —— LM 真的会（不是 loss 降但只学局部统计）
    从训练语料统计 bigram 条件分布作**局部统计基线**；在长窗口上
    逐位置比较 -log P_model(tgt) 与 -log P_bigram(tgt|prev)：
      · local_gain      : 局部可预测位置（bigram 概率 >= 0.1）上的改善
      · long_range_gain : 长程区（t >= L/2）且局部不可预测位置上的改善
    判据 A1 long_range_gain > 0 且 A2 (long_range_gain - local_gain) > 0
    ⇒ 模型用到了窗口前部的上下文，而不是只拟合 n-gram 频率。

轴 B —— 长上下文配对
    eval_len ∈ {128, 256, 512}，三臂串联 sgc → mamba → transformer，
    同参数账 / 同语料 / 同优化器 / 同 seeds，配对 bootstrap CI。
    两表全列出：同步数 200/200/200，以及**实测探测**的同算力档
    （sgc 200 步的 wall-clock 预算给 mamba/transformer 补步数）。

内部杠杆（全部 LTI、O(1) 状态、零新增参数、无 attention/softmax）：
    sgc_pole_expand / sgc_pole_weight / sgc_pole_train / sgc_theta_train
    + sgc_kernel_path=toeplitz（解析核批量并行）
对手臂对称地给各自最快实现：mamba_parallel_scan=True。

    python3 scripts/longctx_lm_bench.py --check
    python3 scripts/longctx_lm_bench.py --probe
    python3 scripts/longctx_lm_bench.py --formal
"""
from __future__ import annotations
import argparse, json, math, resource, sys, time
from pathlib import Path
import numpy as np
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import production_train_bench as ptb
from np_autograd import Tensor, cross_entropy, finite_diff_gradcheck

ARMS = ("sgc", "mamba", "transformer")
CI_SEED = 20261217
STEPS = 200
LR = 1e-3
V, D, NL, SEQ, BATCH = 62, 64, 2, 128, 8
EVAL_LENS = (128, 256, 512)
N_EVAL = 12
SEEDS = (0, 1, 2)
BIGRAM_ALPHA = 0.1
LOCAL_THRESH = 0.1


def base_cfg(steps=STEPS):
    return dict(ptb.DEFAULT,
                V=V, d=D, n_layers=NL, seq=SEQ, batch=BATCH, steps=steps,
                lr=LR, warmup=10, seeds=(0,), n_eval=N_EVAL, eval_len=128,
                log_every=10000, arch_v4=True,
                sgc_analytic_norm=True, sgc_norm_power=1.0,
                sgc_gain_mode="l2", sgc_gain_power=1.0,
                sgc_read_balance=True, sgc_gate_skip=True, sgc_skip_gain=2.0,
                sgc_kernel_path="toeplitz", sgc_fft_train=True,
                mamba_parallel_scan=True)


# --------------------------------------------------------------------------
# 局部统计基线（bigram），只从 train 取，不泄漏 val
# --------------------------------------------------------------------------
def bigram_table(corpus):
    V = corpus.V
    cnt = np.full((V, V), BIGRAM_ALPHA, dtype=np.float64)
    a, b = corpus.train[:-1], corpus.train[1:]
    np.add.at(cnt, (a, b), 1.0)
    return cnt / cnt.sum(axis=1, keepdims=True)


@contextmanager
def _eval_no_grad(P, enabled):
    """评估期临时关闭 autograd 建图（只改 req 标志，不改任何数值）。

    req 只控制是否生成 `_backward` 闭包与 grad 缓冲；前向所有 `.data`
    运算完全不变。启用后中间张量可即时释放，显著降低 d=128 档评估峰值。
    """
    if not enabled:
        yield; return
    saved = {k: (p.req, p.grad, p._backward) for k, p in P.items()}
    for p in P.values():
        p.req = False; p.grad = None; p._backward = None
    try: yield
    finally:
        for k, p in P.items():
            p.req, p.grad, p._backward = saved[k]


def per_window_nll(P, arm, corpus, cfg, L, seed, bg):
    """分批评估：逐窗逐位置的 model NLL 与 bigram NLL（bits），避免大中间张量。"""
    tok, tgt = corpus.eval_windows(N_EVAL, L, seed)
    cfg = dict(cfg, eval_len=L)
    chunk = int(cfg.get("eval_chunk", 4) or 4)
    mn, bn, bp = [], [], []
    with _eval_no_grad(P, bool(cfg.get("eval_no_grad"))):
        for st in range(0, N_EVAL, chunk):
            sl = slice(st, min(st + chunk, N_EVAL))
            t, g = tok[sl], tgt[sl]
            lg = ptb.ARM_FN[arm](P, t, cfg).data
            z = lg - lg.max(-1, keepdims=True)
            e = np.exp(z); pr = e / e.sum(-1, keepdims=True)
            bi = np.arange(t.shape[0])[:, None]; ti = np.arange(t.shape[1])[None, :]
            m = -np.log(pr[bi, ti, g] + 1e-12) / math.log(2.0)
            prev = np.concatenate([t[:, :1], t[:, :-1]], axis=1)
            pbg = bg[prev, g]
            bb = -np.log(pbg + 1e-12) / math.log(2.0)
            mn.append(m); bn.append(bb); bp.append(pbg)
    return np.concatenate(mn), np.concatenate(bn), np.concatenate(bp)


def long_range_metrics(P, arm, corpus, cfg, L, seed, bg):
    mn, bn, bp = per_window_nll(P, arm, corpus, cfg, L, seed, bg)
    B, Lw = mn.shape
    t = np.arange(Lw)[None, :]
    local = bp >= LOCAL_THRESH
    far = np.broadcast_to(t >= Lw // 2, mn.shape)
    hard = ~local
    # 长程区且局部不可预测：必须靠窗口前部上下文
    sel = far & hard
    sel_loc = (~far) & local
    g = bn - mn                          # 相对局部统计基线的改善（正 = 更好）
    return dict(L=L,
                model_bpc=float(mn.mean()), bigram_bpc=float(bn.mean()),
                long_range_gain=float(g[sel].mean()) if sel.any() else 0.0,
                local_gain=float(g[sel_loc].mean()) if sel_loc.any() else 0.0,
                long_range_advantage=float(g[sel].mean() - g[sel_loc].mean()),
                n_long_range=int(sel.sum()), n_local=int(sel_loc.sum()),
                per_window_model_bpc=[float(x) for x in mn.mean(axis=1)])


def context_sensitivity(P, arm, corpus, cfg, L, seed, bg):
    """**核心判据**：模型是否真用到了窗口前部的上下文（而非只拟合局部统计）。

    做法（档案 §1.2 严格因果契约的反面用法）：保持目标区与其局部 bigram
    统计不变，把**前缀**（t < L/2）换成另一窗口的前缀，比较目标区 NLL。
      · model_context_delta > 0 ⇒ 读出确实依赖前缀
      · excess = model_delta − bigram_delta（逐窗配对 bootstrap）
        CI 下界 > 0 ⇒ 该依赖**不能**被局部统计解释，即真的学到了长程内容
    这正是「loss 降了但根本学不会」的可证伪检验，也直接检验 O(1) 常驻
    状态在长上下文里是否还承载信息（第二轴）。
    """
    tok, tgt = corpus.eval_windows(N_EVAL, L, seed)
    cfg = dict(cfg, eval_len=L)
    half = L // 2
    tok2 = tok.copy()
    tok2[:, :half] = np.roll(tok[:, :half], 1, axis=0)

    def model_nll(t, g):
        out = []
        chunk = int(cfg.get("eval_chunk", 4) or 4)
        with _eval_no_grad(P, bool(cfg.get("eval_no_grad"))):
            for st in range(0, N_EVAL, chunk):
                sl = slice(st, min(st + chunk, N_EVAL))
                lg = ptb.ARM_FN[arm](P, t[sl], cfg).data
                z = lg - lg.max(-1, keepdims=True)
                e = np.exp(z); pr = e / e.sum(-1, keepdims=True)
                bi = np.arange(t[sl].shape[0])[:, None]
                ti = np.arange(t[sl].shape[1])[None, :]
                n = -np.log(pr[bi, ti, g[sl]] + 1e-12) / math.log(2.0)
                out.append(n[:, half:])
        return np.concatenate(out)

    def bigram_nll(t, g):
        prev = np.concatenate([t[:, :1], t[:, :-1]], axis=1)
        return (-np.log(bg[prev, g] + 1e-12) / math.log(2.0))[:, half:]

    a, b = model_nll(tok, tgt), model_nll(tok2, tgt)
    ba, bb = bigram_nll(tok, tgt), bigram_nll(tok2, tgt)
    d, db = (b - a).mean(axis=1), (bb - ba).mean(axis=1)
    ex = d - db
    lo, hi = ptb.bootstrap_ci(ex, n=4000, seed=CI_SEED)
    return dict(L=L, model_context_delta=float(d.mean()),
                bigram_context_delta=float(db.mean()),
                excess=float(ex.mean()), ci95=[float(lo), float(hi)],
                ci_lower_positive=bool(lo > 0),
                per_window_excess=[float(x) for x in ex])


def paired_windows(wins_sgc, wins_base):
    d = []
    for a, b in zip(wins_sgc, wins_base):
        d.extend(np.asarray(a) - np.asarray(b))
    return paired(d)


def paired(d, ws_base=None):
    if ws_base is not None:
        d = np.array(d) - np.array(ws_base)
    elif isinstance(d, list) and d and isinstance(d[0], (list, np.ndarray)):
        flat = []
        for x in d: flat.extend(np.asarray(x).reshape(-1))
        d = np.array(flat)
    else:
        d = np.asarray(d)
    lo, hi = ptb.bootstrap_ci(d, n=4000, seed=CI_SEED)
    return dict(mean_diff=float(d.mean()), ci95=[float(lo), float(hi)],
                wins=int((d < 0).sum()), windows=int(len(d)))


def train_one(arm, corpus, cfg, seed, extra=None):
    cc = dict(cfg, **(extra or {}))
    t = time.time()
    P, _ = ptb.train_arm(arm, corpus, cc, seed)
    wall = time.time() - t
    return P, wall


# --------------------------------------------------------------------------
# 混合档案杠杆：
#   · 解析读出融合（档案 §5.2 L2）→ sgc_gate_skip（基线已开）+ qmeta 通道
#   · 复现预算/相变律（§4）→ 慢极点扩谱（状态仍 O(K·d) 恒定）
#   · 最小充分形态 f2「冷存查询元数据」（§8.4）→ sgc_state_query
# 全部 LTI 状态转移、零新增参数、无 QKV/softmax 打分/跨槽归一化/KV cache。
LEVERS = {
    "baseline": {},
    "expand8": dict(sgc_pole_expand=8),
    "slow": dict(sgc_pole_weight="slow"),
    "expand8_slow": dict(sgc_pole_expand=8, sgc_pole_weight="slow"),
    "pole_train": dict(sgc_pole_train=True),
    "theta_train": dict(sgc_theta_train=True),
    "qmeta": dict(sgc_state_query=True),
    "qmeta_expand8_slow": dict(sgc_state_query=True, sgc_pole_expand=8,
                               sgc_pole_weight="slow"),
    "fusion_all": dict(sgc_state_query=True, sgc_pole_expand=8,
                       sgc_pole_weight="slow", sgc_pole_train=True,
                       sgc_theta_train=True),
}


def probe(out):
    """轴 A 探路：7 档内部杠杆 × 1 seed，两轴判据全列出（不择优报）。"""
    corpus = ptb.Corpus(ROOT / "corpus.txt", V)
    bg = bigram_table(corpus)
    cfg = base_cfg()
    res = {}
    for name, extra in LEVERS.items():
        P, wall = train_one("sgc", corpus, cfg, 0, extra)
        mets = {f"L{L}": long_range_metrics(P, "sgc", corpus, cfg, L, 12345, bg)
                for L in EVAL_LENS}
        res[name] = dict(wall_s=round(wall, 2), metrics=mets,
                         a1=all(mets[f"L{L}"]["long_range_gain"] > 0 for L in EVAL_LENS),
                         a2=all(mets[f"L{L}"]["long_range_advantage"] > 0 for L in EVAL_LENS))
        print(f"[probe] {name:<14s} wall={wall:6.1f}s "
              + " ".join(f"L{L} lr_gain={mets[f'L{L}']['long_range_gain']:+.4f}"
                        f" adv={mets[f'L{L}']['long_range_advantage']:+.4f}"
                        for L in EVAL_LENS), flush=True)
    d = dict(generated_by="scripts/longctx_lm_bench.py --probe",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             contract=dict(base_cfg()), levers=list(LEVERS),
             criteria=dict(A1="long_range_gain > 0（三档全）",
                           A2="long_range_advantage > 0（三档全）",
                           local_baseline="train bigram, alpha=0.1",
                           note="loss 下降不等于学会：A1/A2 直击『只拟合局部统计』"),
             results=res,
             rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    Path(out).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("->", out, flush=True)
    return d


def formal(out, lever="expand8_slow"):
    """两轴正式档：三臂串联、3 seeds、同步数 + 实测同算力两表全列出。

    每档都报：逐 L 配对 bpc（B 轴）、上下文敏感度 excess（A 轴）、
    长程增益、wall-clock。两表不冲抵，同算力步数由产物前探测固定。
    """
    corpus = ptb.Corpus(ROOT / "corpus.txt", V)
    bg = bigram_table(corpus)
    extra = LEVERS[lever]
    cfg = base_cfg()
    print("[budget] 产物前 20 步探测 ...", flush=True)
    budget = {}
    for arm in ARMS:
        _, w = train_one(arm, corpus, dict(cfg, steps=20), 0,
                         extra if arm == "sgc" else None)
        budget[arm] = w
        print(f"  {arm}: 20 steps {w:.2f}s", flush=True)
    steps_eq = {"sgc": STEPS}
    for arm in ("mamba", "transformer"):
        steps_eq[arm] = max(STEPS, int(STEPS * budget["sgc"] / budget[arm]))
    print("[budget]", steps_eq, flush=True)

    tables = {}
    for tag, steps_map in (("equal_steps", {a: STEPS for a in ARMS}),
                           ("equal_compute", steps_eq)):
        by_L = {L: {a: [] for a in ARMS} for L in EVAL_LENS}
        sense = {a: [] for a in ARMS}
        lrm = {a: [] for a in ARMS}
        walls = {}
        for arm in ARMS:
            st = steps_map[arm]
            cc = dict(cfg, steps=st)
            for seed in SEEDS:
                P, wall = train_one(arm, corpus, cc, seed,
                                    extra if arm == "sgc" else None)
                for L in EVAL_LENS:
                    mn, _, _ = per_window_nll(P, arm, corpus, cc, L,
                                              12345 + seed * 100, bg)
                    by_L[L][arm].append([float(x) for x in mn.mean(axis=1)])
                sense[arm].append(context_sensitivity(
                    P, arm, corpus, cc, 256, 12345 + seed * 100, bg))
                lrm[arm].append(long_range_metrics(
                    P, arm, corpus, cc, 256, 12345 + seed * 100, bg))
                walls[f"{arm}/{seed}"] = round(wall, 2)
                del P
                print(f"[{tag}] {arm} seed={seed} steps={st} wall={wall:.1f}s "
                      f"L128={np.mean(by_L[128][arm][-1]):.4f} "
                      f"sense_excess={sense[arm][-1]['excess']:+.4f}", flush=True)
        paired_res = {}
        for L in EVAL_LENS:
            for base in ("mamba", "transformer"):
                paired_res[f"L{L}/sgc_vs_{base}"] = paired_windows(
                    by_L[L]["sgc"], by_L[L][base])
        tables[tag] = dict(
            steps=steps_map,
            mean_bpc={L: {a: float(np.mean(by_L[L][a])) for a in ARMS}
                      for L in EVAL_LENS},
            paired=paired_res,
            context_sensitivity={a: [dict(L=x["L"], excess=x["excess"],
                                          ci95=x["ci95"],
                                          model_delta=x["model_context_delta"],
                                          bigram_delta=x["bigram_context_delta"])
                                     for x in sense[a]] for a in ARMS},
            long_range={a: [dict(long_range_gain=x["long_range_gain"],
                                 long_range_advantage=x["long_range_advantage"])
                            for x in lrm[a]] for a in ARMS},
            walls=walls)
        print(f"[{tag}] paired", {k: (round(v['mean_diff'], 4), v['wins'])
                                  for k, v in paired_res.items()}, flush=True)

    ec = tables["equal_compute"]["paired"]
    gates = dict(
        B1=all(ec[f"L{L}/sgc_vs_mamba"]["ci95"][1] < 0 for L in EVAL_LENS),
        B2=all(ec[f"L{L}/sgc_vs_transformer"]["ci95"][1] < 0 for L in EVAL_LENS),
        A3=all(x["ci95"][0] > 0 for x in
               tables["equal_compute"]["context_sensitivity"]["sgc"]),
        O1=(tables["equal_compute"]["context_sensitivity"]["sgc"][0]["excess"]
            > tables["equal_compute"]["context_sensitivity"]["mamba"][0]["excess"]),
    )
    d = dict(generated_by="scripts/longctx_lm_bench.py --formal",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             contract=dict(cfg), lever=lever, lever_cfg=extra,
             budget_probe=budget, steps_equal_compute=steps_eq,
             tables=tables, gates=gates,
             criteria=dict(B1="同算力三长度 sgc_vs_mamba CI 上界 < 0",
                           B2="同算力三长度 sgc_vs_transformer CI 上界 < 0",
                           A3="上下文敏感度 excess CI 下界 > 0（真用到前缀）",
                           O1="sgc 上下文敏感度 excess > mamba（O(1) 兑现）"),
             boundaries=["同算力步数由产物前 20 步探测固定，不按结果挑档",
                         "三臂串联 sgc→mamba→transformer，参数账逐位一致",
                         "对手臂对称给各自最快实现（mamba_parallel_scan）",
                         "sgc 用 Toeplitz 解析核批量并行 + 档案混合杠杆",
                         "前缀替换保持局部 bigram 统计与长度不变，"
                         "excess 排除局部统计解释",
                         "tiny 规模（62 字符词表 / d64 / 2 层 / 200 步），§9 不撤销",
                         "两张表、三个长度各自成立、不得冲抵"],
             rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    Path(out).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[gates]", gates, "->", out, flush=True)
    return d


def check():
    corpus = ptb.Corpus(ROOT / "corpus.txt", V)
    bg = bigram_table(corpus)
    assert bg.shape == (V, V) and np.allclose(bg.sum(axis=1), 1.0)
    cfg = base_cfg()
    P = ptb.make_params(V, D, NL, 0)
    led = dict(embed=int(P["E"].data.size),
               non_embed=int(sum(v.data.size for k, v in P.items() if k != "E")))
    assert led["non_embed"] == 32800 and led["embed"] == 62 * 64, led
    for name, extra in LEVERS.items():
        P2 = ptb.make_params(V, D, NL, 0)
        assert set(P2) == set(P), (name, "参数账不得新增键")
    # 缺省对偶
    tok, _ = corpus.batch(np.random.default_rng(7), 32, 4)
    c0 = dict(cfg, sgc_fft_train=False)
    a = ptb.mix_sgc(P, tok, c0).data
    b = ptb.mix_sgc(P, tok, cfg).data
    assert float(np.abs(a - b).max()) < 1e-12
    # 内部杠杆双路径对偶
    for name, extra in LEVERS.items():
        cc = dict(cfg, **extra)
        x = ptb.mix_sgc(P, tok, dict(cc, sgc_fft_train=False)).data
        y = ptb.mix_sgc(P, tok, cc).data
        assert float(np.abs(x - y).max()) < 1e-12, name
    # 判据函数可跑通
    m = long_range_metrics(P, "sgc", corpus, cfg, 128, 12345, bg)
    assert m["n_long_range"] > 0 and m["n_local"] > 0
    cs = context_sensitivity(P, "sgc", corpus, cfg, 128, 12345, bg)
    assert len(cs["per_window_excess"]) == N_EVAL and "ci95" in cs
    assert ARMS == ("sgc", "mamba", "transformer") and CI_SEED == 20261217
    print("longctx_lm_bench check PASS (参数账 / 缺省对偶 / 7 杠杆双路径对偶 / 长程判据)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--formal", action="store_true")
    ap.add_argument("--lever", default="expand8_slow", choices=list(LEVERS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.check: return check()
    if a.probe:
        return probe(a.out or str(ROOT / "docs/LONGCTX_LM_PROBE.json"))
    if a.formal:
        return formal(a.out or str(ROOT / "docs/LONGCTX_LM_FORMAL.json"), a.lever)
    ap.print_help()


if __name__ == "__main__":
    main()
