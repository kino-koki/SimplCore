# -*- coding: utf-8 -*-
"""R31 实验层：诊断驱动的 sidecar **证伪检验** + 等步数八臂 + 等算力 CTT。

⚠️ 含 exact causal 对照臂（逐 seed 值复用 R29 CTT，不重跑），不进 purity 闭包。

★ 诊断已先跑完（R31_诊断结果.json）：
    H_COPY=False, H_POS=False ⇒ H_CAP_or_optimization
    pooled 均值看起来像 H_COPY（repeat 0.0563 > novel −0.0035），
    但逐 seed 符号判据把它**否掉**（s1/s2 反号）。
  ⇒ 按预先声明的纪律，sidecar（针对 copy 轴）**不该有稳定增益**。
    本实验层就是把这个预测拿去实测：证伪检验，不是「再试一次碰运气」。

★ 算力纪律（R30 教训）
  额外浮点 MAC 恰为 L·5 = 640/步（occ 加权）；
  last-occurrence 是 O(L) 整数 host 查表，零浮点 MAC，落在既有
  「O(1) HBM + O(N) host」冷存口径内。
  r31_total = r29_cbm_total + 640 = 255,360；
  CTT 步数按 F // mac_r31 重算，绝不沿用 R29 步数。
"""
from __future__ import annotations
import json, math, os
import numpy as np
import r22_learned_gain as X22
import r28_experiments as E28
import r29_experiments as E29
import r31_diagnosis as X

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R29_PROTO = os.path.join(ROOT, "R29_协议结果.json")
CORPUS = os.path.join(HERE, "corpus.txt")

P = dict(n_chars=40000, L=128, D=8, M=16, H=8, K=4,
         steps=400, lr=0.05, nwin=24)
EXTRA_FLOAT_MAC = 640          # L·5，命题 I 实测
SEEDS = (0, 1, 2)
MAIN = "r31"                   # ★ 预先声明，只有一个干预臂，无挑选空间


def mac_ledger():
    r29 = json.load(open(R29_PROTO, encoding="utf-8"))
    ctl = int(r29["LM"]["ledger"]["control_total"])
    cbm = int(r29["LM"]["ledger"]["cbm_total"])
    r31 = int(cbm + EXTRA_FLOAT_MAC)
    return dict(
        control_total=ctl, r29_cbm_total=cbm, r31_total=r31,
        extra_float_mac_per_step=EXTRA_FLOAT_MAC,
        host_integer_ops="O(L) last-occurrence dict (zero float MAC, O(N) host cold store)",
        ratio_control_over_r29=float(ctl / cbm),
        ratio_control_over_r31=float(ctl / r31),
        r29_steps_per_F=float(ctl / cbm),
        r31_steps_per_F=float(ctl / r31),
        honest=("R31 只多 640 浮点 MAC/步（occ 加权），不重演 R30 的"
                "405,462 MAC / 1.90× 成本反噬；整数查表落在既有 O(N) host 口径。"
                "CTT 步数按 mac_r31 重算。解析账本，非硬件 cycle。"))


def _train_r31(sd, n_steps, ids_all, tr, te, force_windows=None,
               record_curve=False):
    """同 R29 cbm_afi 的训练循环；只多一个零初始化的 w_occ 参数。"""
    V = int(ids_all.max()) + 1
    D, M, H, K = P["D"], P["M"], P["H"], P["K"]
    rng = np.random.default_rng(sd + 8100)
    E0 = rng.normal(0, 1 / np.sqrt(M), (V, M))
    W0 = rng.normal(0, 1 / np.sqrt(D + H + K), (V, D + H + K))
    rt = X.R31Runtime(V, D=D, M=M, H=H, K=K, seed=sd)
    rt.E = E0.copy(); rt.W = W0.copy(); rt.b = np.zeros(V)

    if force_windows is not None:
        windows = force_windows
    else:
        seq = np.random.default_rng(sd + 9900)
        windows = []
        for _ in range(n_steps):
            st = int(seq.integers(0, max(len(tr) - P["L"] - 1, 1)))
            w = tr[st:st + P["L"] + 1]
            if len(w) == P["L"] + 1:
                windows.append(w)
    afi = rt.init_afi(windows[:8])

    # ★ 前 11 个 slot 顺序与 R29 cbm_afi 完全一致 ⇒ 起点轨迹逐位相同；
    #   w_occ 追加在末尾（零初始化），只在其梯度变非零后才开始分化。
    keys = ("E", "W", "b", "g", "U", "W_c", "V_s", "W_f",
            "w_r", "w_q", "w_gate", "w_occ")
    shapes = [getattr(rt, k).shape for k in keys] + [()]
    opt = X22.Adam(shapes, lr=P["lr"])
    beta = np.array(0.0)
    curve = []
    for s, w in enumerate(windows):
        f = rt.forward(w)
        g = rt.backward(f)
        grads = [g["dE"], g["dW"], g["db"], g["dg"], g["dU"],
                 g["dW_c"], g["dV_s"], g["dW_f"], g["dw_r"], g["dw_q"],
                 g["dw_gate"], g["dw_occ"], np.array(g["dbeta"])]
        params = [getattr(rt, k) for k in keys] + [beta]
        new = opt.step(params, grads)
        for k, v in zip(keys, new[:-1]):
            setattr(rt, k, v)
        beta = np.clip(new[-1], -2.0, 2.0)
        rt.beta = float(beta)
        if record_curve and (s + 1) % 200 == 0:
            curve.append(dict(step=s + 1, train_bpc=float(f["bpc"]),
                              beta=float(beta),
                              w_occ_norm=float(np.linalg.norm(rt.w_occ))))
    ev = np.random.default_rng(sd + 4242)
    vals = []
    for _ in range(P["nwin"]):
        st = int(ev.integers(0, max(len(te) - P["L"] - 1, 1)))
        vals.append(rt.forward(te[st:st + P["L"] + 1])["bpc"])
    return dict(val_bpc=float(np.mean(vals)), beta_final=float(beta),
                w_occ_final=[float(v) for v in rt.w_occ],
                w_occ_norm=float(np.linalg.norm(rt.w_occ)),
                steps=len(windows), curve=curve, afi=afi, rt=rt)


# ---------------------------------------------------------------------
# 八臂等步数 LM
# ---------------------------------------------------------------------
def eight_arm_lm(seeds=SEEDS):
    r29 = json.load(open(R29_PROTO, encoding="utf-8"))
    ids, V, _ = X22.load_ids(CORPUS, n_chars=P["n_chars"])
    cut = int(len(ids) * 0.9); tr, te = ids[:cut], ids[cut:]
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
        out = _train_r31(sd, P["steps"], ids, tr, te,
                         force_windows=win_by_seed[sd])
        rows[f"s{sd}_{MAIN}"] = dict(
            val_bpc=out["val_bpc"], beta_final=out["beta_final"],
            w_occ_norm=out["w_occ_norm"], source="R31_RUN")
    arms = ("spectral", "chm", "drf", "cbm_afi", "control", MAIN)
    tab = {}
    for arm in arms:
        v = [rows[f"s{sd}_{arm}"]["val_bpc"] for sd in seeds]
        tab[arm] = dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)),
                        per_seed=[float(x) for x in v])
    pair = {}
    for other in ("spectral", "chm", "drf", "cbm_afi", "control"):
        d = [rows[f"s{sd}_{MAIN}"]["val_bpc"]
             - rows[f"s{sd}_{other}"]["val_bpc"] for sd in seeds]
        pair[f"{MAIN}_minus_{other}"] = dict(
            mean=float(np.mean(d)), std=float(np.std(d, ddof=1)),
            per_seed=[float(x) for x in d],
            all_negative=bool(all(x < 0 for x in d)),
            crosses_zero=bool(min(d) < 0 < max(d)), n=int(len(d)),
            note="n=3，不做显著性检验，不宣称统计显著")
    return dict(
        rows=rows, table=tab, pairwise=pair, main_mode=MAIN,
        corpus=dict(path="deps/corpus.txt", V=int(V), **P),
        baselines=r29["LM"]["baselines"],
        converged=bool(all(tab[a]["mean"] <
                           r29["LM"]["baselines"]["convergence_threshold"]
                           for a in arms)),
        all_finite=bool(all(math.isfinite(v["val_bpc"])
                            for v in rows.values())),
        SIDECAR_EQUAL_STEPS_GAIN=bool(pair[f"{MAIN}_minus_cbm_afi"]["all_negative"]),
        CHM_WIN_KEPT=bool(pair[f"{MAIN}_minus_chm"]["all_negative"]),
        ATTENTION_EQUAL_STEPS_REMAINS=bool(
            pair[f"{MAIN}_minus_control"]["mean"] > 0),
        R29_BASELINE_SOURCE="R29_协议结果.json 同 seed 逐 seed 值（口径完全一致，未重跑）",
        honest=("诊断判 H_CAP_or_optimization ⇒ 预先预测 sidecar 无稳定增益；"
                "本臂是**证伪检验**，不是碰运气。主臂预先声明且唯一，"
                "不存在按均值挑选。R29 五臂逐 seed 值直接复用同一协议结果。"))


# ---------------------------------------------------------------------
# 三档等算力 CTT（control 逐 seed 值复用 R29，步数按 mac_r31 重算）
# ---------------------------------------------------------------------
def equal_compute_ctt(seeds=SEEDS, F_steps=(200, 400, 800)):
    r29 = json.load(open(R29_PROTO, encoding="utf-8"))
    led = mac_ledger()
    ids, V, _ = X22.load_ids(CORPUS, n_chars=P["n_chars"])
    cut = int(len(ids) * 0.9); tr, te = ids[:cut], ids[cut:]
    out = {}
    for n in F_steps:
        F = n * led["control_total"]
        n_r31 = int(F // led["r31_total"])
        n_r29 = int(F // led["r29_cbm_total"])
        row = {}
        for sd in seeds:
            ctl = float(r29["CTT"]["budgets"][str(n)]["seeds"][str(sd)]["control"])
            o = _train_r31(sd, n_r31, ids, tr, te, record_curve=True)
            row[str(sd)] = dict(control=ctl, r31=float(o["val_bpc"]),
                                delta=float(o["val_bpc"] - ctl),
                                w_occ_norm=float(o["w_occ_norm"]),
                                r31_steps=n_r31, control_steps=n)
        d = [row[str(sd)]["delta"] for sd in seeds]
        out[str(n)] = dict(
            F_mac=int(F), r31_steps=int(n_r31),
            r29_reference_steps=int(n_r29), control_steps=int(n),
            seeds=row,
            r31_mean=float(np.mean([row[str(sd)]["r31"] for sd in seeds])),
            control_mean=float(np.mean([row[str(sd)]["control"]
                                        for sd in seeds])),
            delta_mean=float(np.mean(d)), delta_per_seed=[float(x) for x in d],
            all_r31_wins=bool(all(x < 0 for x in d)),
            r29_all_wins=bool(r29["CTT"]["budgets"][str(n)]["all_cbm_wins"]))
    return dict(
        budgets=out, ledger=led,
        F800_SOLVED=bool(out["800"]["all_r31_wins"]),
        ALL_BUDGETS_WON=bool(all(v["all_r31_wins"] for v in out.values())),
        F200_F400_KEPT=bool(out["200"]["all_r31_wins"]
                            and out["400"]["all_r31_wins"]),
        honest=("步数按 mac_r31 = 255,360 重算（R29 是 254,720，仅差 5 步），"
                "不沿用 R29 步数。control 逐 seed 值复用 R29 CTT 同档同 seed，"
                "未重跑、未改口径。解析 MAC 账本，非硬件 cycle / 墙钟实测。"),
        scope="解析 MAC 账本，非硬件 cycle / 墙钟实测")


# ---------------------------------------------------------------------
# 诊断 → sidecar 的逐桶证伪检验：F=800 档 repeat 桶 gap 是否收窄
# ---------------------------------------------------------------------
def sidecar_bucket_check(seeds=SEEDS):
    """同一批 held-out 窗，比较 (cbm_afi−control) 与 (r31−control) 的逐桶 Δ。

    诊断预测：copy 轴不是瓶颈 ⇒ repeat 桶 gap 不应稳定收窄。
    判据预先声明：**逐 seed 符号一致**，不看 pooled 均值。
    """
    diag = json.load(open(os.path.join(ROOT, "R31_诊断结果.json"),
                          encoding="utf-8"))
    ids, V, _ = X22.load_ids(CORPUS, n_chars=P["n_chars"])
    cut = int(len(ids) * 0.9); tr, te = ids[:cut], ids[cut:]
    freq = np.bincount(tr, minlength=V).astype(np.int64)
    L, M = E29.P["L"], E29.P["M"]
    Wd = E29.P["D"] + E29.P["H"] + E29.P["K"]
    led = mac_ledger()
    F = 800 * led["control_total"]
    n_r31 = int(F // led["r31_total"])
    rows = {}
    for sd in seeds:
        ctl = X._train_control_with_model(sd, 800, ids, tr, te)
        o = _train_r31(sd, n_r31, ids, tr, te)
        rt = o["rt"]
        ev = np.random.default_rng(sd + 4242)
        sums = {k: np.zeros(5) for k in ("copy", "pos", "freq")}
        counts = {k: np.zeros(5, np.int64) for k in sums}
        ctl_sums = {k: np.zeros(5) for k in sums}
        for _ in range(P["nwin"]):
            st = int(ev.integers(0, max(len(te) - L - 1, 1)))
            w = te[st:st + L + 1]
            fr = rt.forward(w)
            fa = E28._control(ctl["E"], ctl["Wq"], ctl["Wk"], ctl["Wv"],
                              ctl["W"], ctl["b"], w, M, Wd)
            y = fr["y"]
            nll_r = -np.log(fr["p"][np.arange(len(y)), y] + 1e-12)
            nll_a = -np.log(fa["p"][np.arange(len(y)), y] + 1e-12)
            bk = X._buckets(w, freq)
            for name in sums:
                for i, lab in enumerate(bk[name]):
                    sums[name][lab] += nll_r[i]
                    ctl_sums[name][lab] += nll_a[i]
                    counts[name][lab] += 1
        delta_r31 = {}
        for name in sums:
            delta_r31[name] = [
                None if counts[name][k] == 0 else
                float((sums[name][k] - ctl_sums[name][k])
                      / counts[name][k] / math.log(2.0))
                for k in range(5)]
        # 诊断里已有 cbm_afi 的逐桶 delta
        delta_r29 = diag["per_seed"][str(sd)]["buckets"]["copy"]["delta"]
        rows[str(sd)] = dict(
            delta_r31_copy=delta_r31["copy"],
            delta_r29_copy=delta_r29,
            repeat_gap_r31=float(delta_r31["copy"][1]),
            repeat_gap_r29=float(delta_r29[1]),
            repeat_narrowed=bool(delta_r31["copy"][1] < delta_r29[1]),
            novel_gap_r31=float(delta_r31["copy"][0]),
            novel_gap_r29=float(delta_r29[0]),
            delta_r31_pos=delta_r31["pos"],
            delta_r31_freq=delta_r31["freq"])
    narrowed = all(rows[str(s)]["repeat_narrowed"] for s in seeds)
    return dict(
        per_seed=rows,
        COPY_GAP_NARROWED_3OF3=bool(narrowed),
        prediction_confirmed=bool(not narrowed),
        criteria=("预先声明：诊断判 H_CAP ⇒ 预测 repeat 桶 gap **不**稳定收窄；"
                  "判据用逐 seed 符号一致，不看 pooled 均值"
                  "（pooled 曾把 H_COPY 误判为成立，已被逐 seed 否掉）。"),
        honest=("这是对诊断预测力的独立检验，不是为 sidecar 找理由。"
                "若 sidecar 意外收窄了 copy gap，如实记为诊断分桶可能漏了信号。"))
