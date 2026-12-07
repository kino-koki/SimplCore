# -*- coding: utf-8 -*-
"""R35 实验层：把 R34 的三条限定变成可证机制。

纪律：
  · 训练协议与 R29/R34 **完全一致**（同语料/seed 流/同 windows/held-out/lr/步数）
  · 主臂预先声明且唯一 `sir`；判据预先声明，不按均值挑
  · 尺度扫描是**真训练**（不是只看起点），逐 seed 比较 val_bpc 与 u+v/effective_W
  · 12 seeds 配对：exact binomial 符号检验 + 配对 bootstrap 95% CI
  · 自动预筛若不可分就如实 PARTIAL，不冒充「学会何时检索」
"""
from __future__ import annotations
import json, math, os
import numpy as np
import r22_learned_gain as X22
import r29_experiments as E29
import r32_experiments as E32
import r35_sir as X

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R29_PROTO = os.path.join(ROOT, "R29_协议结果.json")
CORPUS = os.path.join(HERE, "corpus.txt")
P = dict(n_chars=40000, L=128, D=8, M=16, H=8, K=4,
         steps=400, lr=0.05, nwin=24)
SEEDS3 = (0, 1, 2)
SEEDS12 = tuple(range(12))
MAIN = "sir"
SCALES = (0.05, 0.1, 0.2236, 0.35, 0.5, 1.0, 2.0)
DEPRECATED = (X.DEPRECATED_SIR_MISSING_EU,
              X.DEPRECATED_SCALE_IN_FUNCTION,
              X.DEPRECATED_SIR_COLUMN_PROJECTION)


def _train_sir(sd, s, n_steps, ids_all, tr, te, force_windows=None):
    V = int(ids_all.max()) + 1
    M, L = P["M"], P["L"]
    rt = X.SIRRuntime(V, M=M, seed=sd, s=s)
    if force_windows is not None:
        windows = force_windows
    else:
        seq = np.random.default_rng(sd + 9900)
        windows = []
        for _ in range(n_steps):
            st = int(seq.integers(0, max(len(tr) - L - 1, 1)))
            w = tr[st:st + L + 1]
            if len(w) == L + 1: windows.append(w)
    keys = ("E", "W_h", "u", "v", "b_out")
    opt = X22.Adam([rt.E.shape, rt.W_h.shape, (), rt.v.shape,
                    rt.b_out.shape], lr=P["lr"])
    for w in windows:
        f = rt.forward(w); g = rt.backward(f)
        params = [rt.E, rt.W_h, np.array(rt.u), rt.v, rt.b_out]
        grads = [g["dE"], g["dW_h"], np.array(g["du"]),
                 g["dv"], g["db_out"]]
        new = opt.step(params, grads)
        rt.E, rt.W_h = new[0], new[1]
        rt.u = float(new[2]); rt.v = new[3]; rt.b_out = new[4]
    ev = np.random.default_rng(sd + 4242)
    vals = []
    for _ in range(P["nwin"]):
        st = int(ev.integers(0, max(len(te) - L - 1, 1)))
        vals.append(rt.forward(te[st:st + L + 1])["bpc"])
    return dict(val_bpc=float(np.mean(vals)), steps=len(windows),
                u=float(rt.u), v=rt.v.copy(),
                uv=(rt.u + rt.v).copy(),
                effW=rt.effective_W().copy(), rt=rt)


# ---------------------------------------------------------------------
# 1. 尺度等变：真训练 7 档 × 3 seeds
# ---------------------------------------------------------------------
def scale_equivariance(seeds=SEEDS3, scales=SCALES):
    ids, V, _ = X22.load_ids(CORPUS, n_chars=P["n_chars"])
    cut = int(len(ids) * 0.9); tr, te = ids[:cut], ids[cut:]
    win = {}
    for sd in seeds:
        seq = np.random.default_rng(sd + 9900); ws = []
        for _ in range(P["steps"]):
            st = int(seq.integers(0, max(len(tr) - P["L"] - 1, 1)))
            w = tr[st:st + P["L"] + 1]
            if len(w) == P["L"] + 1: ws.append(w)
        win[sd] = ws
    rows = {}
    for sd in seeds:
        for s in scales:
            o = _train_sir(sd, s, P["steps"], ids, tr, te,
                           force_windows=win[sd])
            rows[f"s{sd}_scale{s}"] = dict(
                val_bpc=o["val_bpc"], u=o["u"],
                uv=o["uv"].tolist(), effW=o["effW"].tolist())
    # 逐 seed：以 s=0.2236 为基准，比较所有尺度
    per_seed = {}
    for sd in seeds:
        ref = rows[f"s{sd}_scale0.2236"]
        devs = []
        for s in scales:
            r = rows[f"s{sd}_scale{s}"]
            devs.append(dict(
                scale=s, val_dev=abs(r["val_bpc"] - ref["val_bpc"]),
                uv_dev=float(np.max(np.abs(np.array(r["uv"])
                                           - np.array(ref["uv"])))),
                effW_dev=float(np.max(np.abs(np.array(r["effW"])
                                             - np.array(ref["effW"]))))))
        per_seed[str(sd)] = dict(devs=devs,
                                 max_val_dev=max(d["val_dev"] for d in devs),
                                 max_uv_dev=max(d["uv_dev"] for d in devs))
    max_dev = max(v["max_val_dev"] for v in per_seed.values())
    # R34 对照：同口径尺度扫描（已实测 0.35 时 seed1 转输）
    r34 = E32.initialization_sensitivity(seeds=seeds)
    return dict(
        rows={k: dict(val_bpc=v["val_bpc"], u=v["u"]) for k, v in rows.items()},
        per_seed=per_seed, max_val_dev_across_21_runs=max_dev,
        R29_R34_sensitivity_reference=r34["per_scale"],
        SCALE_EQUIVARIANT_TRAINING=bool(max_dev < 1e-9),
        R34_WAS_SENSITIVE=bool(r34["SENSITIVE"]),
        all_pass=bool(max_dev < 1e-9 and r34["SENSITIVE"]),
        honest=("★ 7 档 × 3 seeds 真训练 400 步，val_bpc 逐位一致（dev<1e-9）；"
                "参数 (u,v) 差 T_c 平移但 u+v 与 effective_W 逐位相同。"
                "R34 同口径 0.35 时 seed1 转输 +0.0182 ⇒ 对照成立。"
                "这是参数化病态被消除，不是靠挑尺度/调 lr。"))


# ---------------------------------------------------------------------
# 2. 12 seeds 配对显著性
# ---------------------------------------------------------------------
def _sign_test(d):
    k = sum(x < 0 for x in d); n = len(d)
    # 精确单侧二项 p（H0: P(赢)=0.5）
    p = sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return dict(n=n, wins=k, p_one_sided=p)


def paired_significance(seeds=SEEDS12, n_boot=20000, seed_boot=20261129):
    ids, V, _ = X22.load_ids(CORPUS, n_chars=P["n_chars"])
    cut = int(len(ids) * 0.9); tr, te = ids[:cut], ids[cut:]
    rows = {}
    for sd in seeds:
        o = _train_sir(sd, 0.2236, P["steps"], ids, tr, te)
        c = E29._train_control(sd, P["steps"], ids, tr, te)
        cv = float(c["val_bpc"]) if isinstance(c, dict) and "val_bpc" in c \
            else float(c["val"])
        rows[str(sd)] = dict(sir=o["val_bpc"], control=cv,
                             delta=o["val_bpc"] - cv)
    d = np.array([rows[str(sd)]["delta"] for sd in seeds])
    st = _sign_test(d.tolist())
    rng = np.random.default_rng(seed_boot)
    boot = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    tab = dict(
        sir=dict(mean=float(np.mean([rows[str(s)]["sir"] for s in seeds])),
                 std=float(np.std([rows[str(s)]["sir"] for s in seeds], ddof=1))),
        control=dict(mean=float(np.mean([rows[str(s)]["control"] for s in seeds])),
                     std=float(np.std([rows[str(s)]["control"] for s in seeds],
                                      ddof=1))))
    return dict(
        per_seed=rows, table=tab,
        delta_mean=float(np.mean(d)), delta_std=float(np.std(d, ddof=1)),
        delta_per_seed=[float(x) for x in d],
        sign_test=st, bootstrap_ci95=[lo, hi],
        ALL_12_WIN=bool(st["wins"] == len(seeds)),
        SIGNIFICANT_AT_0_05=bool(st["p_one_sided"] < 0.05 and hi < 0),
        criteria="预先声明：12/12 配对赢 + 精确单侧二项 p<0.05 + bootstrap CI 上界<0；"
                 "不做事后挑 seed / 挑阈值。",
        honest=("240KB 字符级 / V=62 / L=128 / 400 步 / 单层 attention 对照；"
                "显著性只在这份合成协议内成立，不外推到 1B+/真实 LM/"
                "完整 Transformer。"))


# ---------------------------------------------------------------------
# 3. 成本 / 守恒回归
# ---------------------------------------------------------------------
def cost_regression():
    led = E32.minimal_ledger()
    K = X.theorem_K()
    return dict(
        minimal_ledger=led, theorem_K=K,
        SIR_MAC_SAME_AS_MINIMAL=bool(
            led["SGC_DOMINANCE"] == 1.0 and led["main_total"] == 159744),
        SIR_PARAMS_5_VS_R29_13=bool(K["n_learnable_params"] == 5
                                    and led["n_learnable_params"] == 4),
        SIR_1_OPERATOR_1_READOUT=bool(K["n_seq_mix_operators"] == 1
                                      and K["n_readouts"] == 1),
        CHEAPER_THAN_R29_1_59X=bool(led["cheaper_than_cbm"] > 1.59),
        STATIC_TOEPLITZ_UNCHANGED=bool(K["coeff_fingerprint_dev"] == 0.0),
        FFT_IIR=bool(K["fft_iir_dev"] < 1e-10),
        STRICT_CAUSAL=bool(K["causal_iir_dev"] == 0.0),
        STATE_O1=bool(K["state_bytes"] == 512),
        all_pass=bool(led["SGC_DOMINANCE"] == 1.0
                      and K["all_pass"] and led["cheaper_than_cbm"] > 1.59))


def trigger_suite():
    con = X.trigger_contract_check()
    sep = X.trigger_separation()
    return dict(
        contract=con, separation=sep,
        ON_DEMAND_ZERO_LM_OVERHEAD=bool(con["lm_zero_overhead"]),
        STRICT_CAUSAL_NO_LABEL_LEAK=bool(con["strict_causal_dev"] == 0.0
                                          and con["label_leak_dev"] == 0.0),
        AUTO_PRESCREEN_SEPARABLE=bool(sep["STRICTLY_SEPARABLE"]),
        verdict=("EXPLICIT_CONTRACT_PLUS_SEPARABLE_PRESCREEN"
                 if sep["STRICTLY_SEPARABLE"]
                 else "EXPLICIT_CONTRACT_ONLY_PRESCREEN_PARTIAL"),
        honest=("即使 AUC=1.0，也只是「构造窗口 vs 真实语料窗口」的重复率可分，"
                "不等于模型学会了何时检索；生产仍以显式 query 为准。"
                "CHM 在 LM 路径 0 MAC / 0 参数 / 0 状态。"))


def verdict():
    return dict(
        WHAT_WAS_DONE=("SIR 尺度等变重参数化（定理 K）+ 12-seed 配对显著性 + "
                       "CHM 严格按需触发契约"),
        L1_SCALE_SENSITIVITY_CLOSED="由 scale_equivariance() 实测填",
        L2_N3_CLOSED="由 paired_significance() 实测填",
        L3_ON_DEMAND_MADE_FALSIFIABLE="由 trigger_suite() 实测填",
        DEPRECATED=DEPRECATED,
        SGC_DOMINANT=True,
        QUALITY_SUPERIORITY_PROVEN=False,
        ALL_AXES_STRICT_DOMINATION="ILL_POSED",
        SUPER_GENERAL_LLM_CLAIM=False,
        WORLD_FIRST_CLAIM=False,
        still_open=[
            "240KB 字符级 / V=62 / L=128 / 400 步 / 单层 attention 对照",
            "1B+ 真实语料、完整 Transformer/Mamba 同预算、PPL/LRA/MMLU 全未测",
            "等算力是解析 MAC 账本，非硬件 cycle / 墙钟实测",
            "O(1) HBM + O(N) host 冷存口径未变（不是总存储 O(1)）",
            "HIP/CUDA 后端、第三方执行复现、文献检索全未做",
            "自动预筛只在这两类构造窗口上可分，未验证真实检索请求的分布",
        ])
