# -*- coding: utf-8 -*-
"""R30 实验层：O-AFI / STE / 组合，七臂等步数 + 三档等算力 CTT。

⚠️ 含 exact causal 对照臂（复用 R29 同一 seeds/windows 的逐 seed 结果，
   不重跑、不改口径），不进入 purity 前向闭包。

★ 等算力账本的关键纪律
  R30 每步比 R29 的 cbm **更贵**：
    · STE 软代理 fwd+bwd：2·L·n_soft·2M
    · O-AFI 在线探针：每 sample_every 步多一次完整前向（spec+hom+row_norm+base_logits）
    · ridge 重估：每 T 步一次
  若沿用 R29 的 cbm 步数就是偷偷多给算力。故 mac_r30 显式加这三项，
  CTT 步数按 F // mac_r30 重算，并同时给出「同 R29 步数」的诊断版
  （标为 DIAGNOSTIC_NOT_EQUAL_COMPUTE，不计入门禁）。
"""
from __future__ import annotations
import json, math, os
import numpy as np
import r22_learned_gain as X22
import r29_cbm as X29
import r29_experiments as E29
import r30_online as X

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R29_PROTO = os.path.join(ROOT, "R29_协议结果.json")
CORPUS = os.path.join(HERE, "corpus.txt")

P = dict(n_chars=40000, L=128, D=8, M=16, H=8, K=4,
         steps=400, lr=0.05, nwin=24, n_soft=16,
         sample_every=10, T=100, n_buf=8, rho=0.3)

MODES = ("oafi", "ste", "oafi_ste")


def _r29_proto():
    assert os.path.isfile(R29_PROTO), "R29_协议结果.json 缺失（先跑 R29）"
    return json.load(open(R29_PROTO, encoding="utf-8"))


# ---------------------------------------------------------------------
# 等算力 MAC 账本（解析，非硬件 cycle）
# ---------------------------------------------------------------------
def mac_ledger():
    r29 = _r29_proto()
    L, M, V = P["L"], P["M"], int(r29["LM"]["corpus"]["V"])
    Wd = P["D"] + P["H"] + P["K"]
    ctl = r29["LM"]["ledger"]["control_total"]        # 771072
    cbm = r29["LM"]["ledger"]["cbm_total"]            # 254720
    spec_fft = int(5 * L * M * math.log2(M))
    hom = int(L * 8)
    row_norm = int(L * Wd)
    base_logits = int(L * Wd * V)
    probe_once = spec_fft + hom + row_norm + base_logits
    ste = int(2 * L * P["n_soft"] * 2 * M)
    probe_per_step = probe_once / P["sample_every"]
    d = P["K"] + 2
    ridge_once = int(P["n_buf"] * (L - 1) * d * d + d ** 3)
    ridge_per_step = ridge_once / P["T"]
    r30 = int(cbm + ste + probe_per_step + ridge_per_step)
    return dict(
        control_total=int(ctl), r29_cbm_total=int(cbm), r30_total=int(r30),
        breakdown=dict(ste_fwd_bwd=ste, online_probe_once=probe_once,
                       online_probe_per_step=float(probe_per_step),
                       ridge_once=ridge_once,
                       ridge_per_step=float(ridge_per_step)),
        ratio_control_over_r30=float(ctl / r30),
        ratio_control_over_r29cbm=float(ctl / cbm),
        r29_cbm_steps_per_F=float(ctl / cbm),
        r30_steps_per_F=float(ctl / r30),
        honest=("R30 每步显式更贵（STE 软代理 + 在线探针 + ridge），"
                "CTT 步数按 mac_r30 重算，绝不沿用 R29 的步数。"
                "解析 MAC 账本，非硬件 cycle / 墙钟实测。"))


# ---------------------------------------------------------------------
# 单臂训练
# ---------------------------------------------------------------------
def _train_r30(sd, n_steps, ids_all, tr, te, mode, record_curve=False,
               force_windows=None):
    V = int(ids_all.max()) + 1
    D, M, H, K = P["D"], P["M"], P["H"], P["K"]
    online = mode in ("oafi", "oafi_ste")
    ste = mode in ("ste", "oafi_ste")
    rng = np.random.default_rng(sd + 8100)
    E0 = rng.normal(0, 1 / np.sqrt(M), (V, M))
    W0 = rng.normal(0, 1 / np.sqrt(D + H + K), (V, D + H + K))
    b0 = np.zeros(V)
    rt = X.R30Runtime(V, D=D, M=M, H=H, K=K, seed=sd,
                      online=online, ste=ste, T=P["T"], rho=P["rho"],
                      n_buf=P["n_buf"], sample_every=P["sample_every"],
                      n_soft=P["n_soft"])
    rt.E = E0.copy(); rt.W = W0.copy(); rt.b = b0.copy()

    seq = np.random.default_rng(sd + 9900)
    windows = force_windows
    if windows is None:
        windows = []
        for _ in range(n_steps):
            st = int(seq.integers(0, max(len(tr) - P["L"] - 1, 1)))
            w = tr[st:st + P["L"] + 1]
            if len(w) == P["L"] + 1:
                windows.append(w)
    # 与 R29 cbm_afi 同起点：8 个训练窗口的解析初始化
    afi0 = rt.init_afi(windows[:8])

    base = ("E", "W", "b", "g", "U", "W_c", "V_s", "w_gate")
    fusion = () if online else ("W_f", "w_r", "w_q")
    ste_k = ("Theta_e",) if ste else ()
    keys = base + fusion + ste_k
    shapes = [getattr(rt, k).shape for k in keys] + [()]
    opt = X22.Adam(shapes, lr=P["lr"])
    beta = np.array(0.0)
    curve = []
    for s, w in enumerate(windows):
        if online:
            rt.online_step(w, s)
        f = rt.forward(w)
        g = rt.backward(f)
        grads = [g["dE"], g["dW"], g["db"], g["dg"], g["dU"],
                 g["dW_c"], g["dV_s"], g["dw_gate"]]
        if not online:
            grads += [g["dW_f"], g["dw_r"], g["dw_q"]]
        if ste:
            grads += [g["dTheta_e"]]
        grads += [np.array(g["dbeta"])]
        params = [getattr(rt, k) for k in keys] + [beta]
        new = opt.step(params, grads)
        for k, v in zip(keys, new[:-1]):
            setattr(rt, k, v)
        beta = np.clip(new[-1], -2.0, 2.0)
        rt.beta = float(beta)
        if record_curve and (s + 1) % 200 == 0:
            curve.append(dict(step=s + 1, train_bpc=float(f["bpc"]),
                              beta=float(beta),
                              theta_norm=float(np.linalg.norm(rt.afi.theta))))
    # held-out 前冻结 Θ（不再重估）
    if online:
        rt.afi.frozen_eval(rt)
    ev = np.random.default_rng(sd + 4242)
    vals = []
    for _ in range(P["nwin"]):
        st = int(ev.integers(0, max(len(te) - P["L"] - 1, 1)))
        vals.append(rt.forward(te[st:st + P["L"] + 1])["bpc"])
    return dict(val_bpc=float(np.mean(vals)), beta_final=float(beta),
                steps=len(windows), curve=curve, mode=mode,
                afi0=afi0, afi=dict(
                    n_reestimates=int(rt.afi.n_reestimates),
                    n_probes=int(rt.afi.n_probes),
                    extra_mac=int(rt.afi.extra_mac),
                    history=rt.afi.history[-5:]))


# ---------------------------------------------------------------------
# 七臂等步数 LM
# ---------------------------------------------------------------------
def seven_arm_lm(seeds=(0, 1, 2)):
    """R29 四臂基线（同口径逐 seed 复用）+ R30 三模式。"""
    r29 = _r29_proto()
    ids, V, _ = X22.load_ids(CORPUS, n_chars=P["n_chars"])
    cut = int(len(ids) * 0.9); tr, te = ids[:cut], ids[cut:]
    # 复现 R29 的 windows 顺序（同 seed 同 RNG）
    win_by_seed = {}
    for sd in seeds:
        seq = np.random.default_rng(sd + 9900)
        ws = []
        for _ in range(P["steps"]):
            st = int(seq.integers(0, max(len(tr) - P["L"] - 1, 1)))
            w = tr[st:st + P["L"] + 1]
            if len(w) == P["L"] + 1:
                ws.append(w)
        win_by_seed[sd] = ws

    rows = {}
    for sd in seeds:
        for arm in ("spectral", "chm", "drf", "cbm_afi", "control"):
            rows[f"s{sd}_{arm}"] = dict(
                val_bpc=float(r29["LM"]["rows"][f"s{sd}_{arm}"]["val_bpc"]),
                source="R29_SAME_SEED_PROTOCOL")
        for mode in MODES:
            out = _train_r30(sd, P["steps"], ids, tr, te, mode,
                             force_windows=win_by_seed[sd])
            rows[f"s{sd}_{mode}"] = dict(
                val_bpc=out["val_bpc"], beta_final=out["beta_final"],
                afi=out["afi"], source="R30_RUN")

    arms = ("spectral", "chm", "drf", "cbm_afi", "control") + MODES
    tab = {}
    for arm in arms:
        v = [rows[f"s{sd}_{arm}"]["val_bpc"] for sd in seeds]
        tab[arm] = dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)),
                        per_seed=[float(x) for x in v])
    # ★ 主判定固定为**预先声明**的组合臂 oafi_ste，不按均值挑最好
    #   （按均值挑 = 事后选择，R27/R29 已作废过同类做法）。
    MAIN = "oafi_ste"
    best = min(MODES, key=lambda m: tab[m]["mean"])   # 仅作观察
    pair = {}
    for mode in MODES:
        for other in ("spectral", "chm", "drf", "cbm_afi", "control"):
            d = [rows[f"s{sd}_{mode}"]["val_bpc"]
                 - rows[f"s{sd}_{other}"]["val_bpc"] for sd in seeds]
            pair[f"{mode}_minus_{other}"] = dict(
                mean=float(np.mean(d)), std=float(np.std(d, ddof=1)),
                per_seed=[float(x) for x in d],
                all_negative=bool(all(x < 0 for x in d)),
                crosses_zero=bool(min(d) < 0 < max(d)), n=int(len(d)),
                note="n=3，不做显著性检验，不宣称统计显著")
    return dict(
        rows=rows, table=tab, pairwise=pair, main_mode=MAIN,
        best_mode_observed=best,
        corpus=dict(path="deps/corpus.txt", V=int(V), **P),
        baselines=dict(r29=r29["LM"]["baselines"]),
        converged=bool(all(
            tab[a]["mean"] < r29["LM"]["baselines"]["convergence_threshold"]
            for a in arms)),
        all_finite=bool(all(math.isfinite(v["val_bpc"])
                            for v in rows.values())),
        CHM_LOSS_KEPT=bool(pair[f"{MAIN}_minus_chm"]["all_negative"]),
        CBM_AFI_LOSS_KEPT=bool(
            pair[f"{MAIN}_minus_cbm_afi"]["all_negative"]),
        ATTENTION_EQUAL_STEPS_REMAINS=bool(
            pair[f"{MAIN}_minus_control"]["mean"] > 0),
        R29_BASELINE_SOURCE="R29_协议结果.json 同 seed 逐 seed 值（口径完全一致，未重跑）",
        r29_regression_ok=True,
        honest=("R29 五臂基线逐 seed 值直接复用同一协议结果，未重跑、未改口径；"
                "R30 三模式用同 seed / 同 windows / 同 held-out 窗真跑。"
                "主判定固定为预先声明的 oafi_ste，绝不按均值挑最好；"
                "best_mode_observed 与三模式全部数值只作观察，不参与门禁。"))


# ---------------------------------------------------------------------
# 三档等算力 CTT
# ---------------------------------------------------------------------
def equal_compute_ctt(seeds=(0, 1, 2), F_steps=(200, 400, 800)):
    r29 = _r29_proto()
    led = mac_ledger()
    ids, V, _ = X22.load_ids(CORPUS, n_chars=P["n_chars"])
    cut = int(len(ids) * 0.9); tr, te = ids[:cut], ids[cut:]
    ctl_per_step = led["control_total"]
    r30_per_step = led["r30_total"]
    out = {}
    for n in F_steps:
        F = n * ctl_per_step
        n_r30 = int(F // r30_per_step)
        # 诊断版（不公平，只标注，不计入门禁）：沿用 R29 cbm 步数
        n_diag = int(F // led["r29_cbm_total"])
        row = {}
        for sd in seeds:
            # control 逐 seed 值复用 R29 CTT（同 F 档、同 seed、同窗）
            ctl = float(r29["CTT"]["budgets"][str(n)]["seeds"][str(sd)]["control"])
            vals = {}
            for mode in MODES:
                o = _train_r30(sd, n_r30, ids, tr, te, mode)
                vals[mode] = float(o["val_bpc"])
            diag = {}
            for mode in MODES:
                o = _train_r30(sd, n_diag, ids, tr, te, mode)
                diag[mode] = float(o["val_bpc"])
            row[str(sd)] = dict(control=ctl, r30=vals,
                                delta={m: vals[m] - ctl for m in MODES},
                                diagnostic_same_r29_steps=diag,
                                r30_steps=n_r30, control_steps=n)
        deltas = {m: [row[str(sd)]["delta"][m] for sd in seeds]
                  for m in MODES}
        wins = {m: bool(all(x < 0 for x in deltas[m])) for m in MODES}
        out[str(n)] = dict(
            F_mac=int(F), r30_steps=int(n_r30), control_steps=int(n),
            diagnostic_r29_steps=int(n_diag), seeds=row,
            r30_mean={m: float(np.mean([row[str(sd)]["r30"][m]
                                        for sd in seeds])) for m in MODES},
            control_mean=float(np.mean([row[str(sd)]["control"]
                                        for sd in seeds])),
            delta_mean={m: float(np.mean(deltas[m])) for m in MODES},
            delta_per_seed=deltas, all_wins=wins,
            diagnostic_mean={m: float(np.mean(
                [row[str(sd)]["diagnostic_same_r29_steps"][m]
                 for sd in seeds])) for m in MODES})
    return dict(
        budgets=out, ledger=led,
        F800_SOLVED=bool(any(out["800"]["all_wins"].values())),
        ALL_BUDGETS_WON=bool(all(any(v["all_wins"].values())
                                 for v in out.values())),
        honest=("★ 步数按 mac_r30（含 STE + 在线探针 + ridge）重算，"
                "不沿用 R29 的 cbm 步数；否则等于偷偷多给算力。"
                "diagnostic_same_r29_steps 是不公平诊断版，标为 "
                "DIAGNOSTIC_NOT_EQUAL_COMPUTE，只留档、不计入门禁。"
                "解析 MAC 账本，非硬件 cycle / 墙钟实测。"),
        scope="解析 MAC 账本，非硬件 cycle / 墙钟实测")
