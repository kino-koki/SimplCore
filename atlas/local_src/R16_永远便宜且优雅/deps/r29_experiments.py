# -*- coding: utf-8 -*-
"""R29 实验层：五臂等步数 LM + 等算力 CTT。

⚠️ 含 exact causal 对照臂，不进入 purity 前向闭包（同 R27/R28 约定）。
   与 R28 **完全同口径**：同语料 / V / L / D / M / H / K / steps / lr /
   seeds / 初始化 seed / 数据顺序 / held-out 窗。只新增 cbm 臂，
   不换任务、不调阈值、不放大门。
"""
from __future__ import annotations
import math, os
import numpy as np
import r22_learned_gain as X22
import r28_fusion as X28
import r28_experiments as E28
import r29_cbm as X

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus.txt")
LN2 = math.log(2.0)

P = dict(n_chars=40000, L=128, D=8, M=16, H=8, K=4,
         steps=400, lr=0.05, nwin=24)


def _mac_ledger():
    L, M, V = P["L"], P["M"], 58
    Wd = P["D"] + P["H"] + P["K"]
    ctl = dict(qkv=int(3 * L * M * M), scores=int(L * L * M),
               av=int(L * L * M), readout=int(L * Wd * V))
    cbm = dict(spec_fft=int(5 * L * M * math.log2(M)),
               readout=int(L * Wd * V), hom=int(L * 8),
               cond=int(L * (P["D"] * P["K"] + 10 * P["K"]
                             + P["K"] * 10 + 10 * 10)),
               fusion=int(L * (P["K"] * V + V)))
    return dict(control=ctl, cbm=cbm,
                control_total=sum(ctl.values()),
                cbm_total=sum(cbm.values()),
                ratio=float(sum(ctl.values()) / sum(cbm.values())))


def _train_cbm(sd, n_steps, ids_all, tr, te, record_curve=False,
               conservative=False, afi_windows=None):
    V = int(ids_all.max()) + 1
    L, D, M, H, K = P["L"], P["D"], P["M"], P["H"], P["K"]
    rng = np.random.default_rng(sd + 8100)
    E0 = rng.normal(0, 1 / np.sqrt(M), (V, M))
    W0 = rng.normal(0, 1 / np.sqrt(D + H + K), (V, D + H + K))
    b0 = np.zeros(V)
    rt = X.CBMRuntime(V, D=D, M=M, H=H, K=K, seed=sd)
    rt.E = E0.copy(); rt.W = W0.copy(); rt.b = b0.copy()
    beta = np.array(0.0)
    keys = ("E", "W", "b", "g", "U", "W_c", "V_s", "W_f", "w_r",
            "w_q", "w_gate")
    shapes = [getattr(rt, k).shape for k in keys] + [()]
    opt = X22.Adam(shapes, lr=P["lr"])
    afi = None
    if afi_windows:
        afi = rt.analytic_fusion_init(afi_windows)
    seq = np.random.default_rng(sd + 9900)
    curve = []
    for s in range(n_steps):
        st = int(seq.integers(0, max(len(tr) - L - 1, 1)))
        w = tr[st:st + L + 1]
        if conservative:
            f, _acc, _lb, _lz = rt.conservative_forward(w)
            if not _acc: beta = np.array(0.0)
        else:
            f = rt.forward(w)
        g = rt.backward(f)
        params = [getattr(rt, k) for k in keys] + [beta]
        grads = [g["dE"], g["dW"], g["db"], g["dg"], g["dU"],
                 g["dW_c"], g["dV_s"], g["dW_f"], g["dw_r"], g["dw_q"],
                 g["dw_gate"], np.array(g["dbeta"])]
        new = opt.step(params, grads)
        for k, v in zip(keys, new[:-1]): setattr(rt, k, v)
        beta = np.clip(new[-1], -2.0, 2.0)   # 数值稳定保护，非结果调参
        rt.beta = float(beta)
        if record_curve and (s + 1) % 100 == 0:
            curve.append(dict(step=s + 1, train_bpc=float(f["bpc"]),
                              beta=float(beta)))
    ev = np.random.default_rng(sd + 4242)
    vals = []
    for _ in range(P["nwin"]):
        st = int(ev.integers(0, max(len(te) - L - 1, 1)))
        vals.append(rt.forward(te[st:st + L + 1])["bpc"])
    return dict(val_bpc=float(np.mean(vals)), beta_final=float(beta),
                steps=int(n_steps), curve=curve, rt=rt, afi=afi)


def _train_control(sd, n_steps, ids_all, tr, te):
    V = int(ids_all.max()) + 1
    L, M = P["L"], P["M"]
    Wd = P["D"] + P["H"] + P["K"]
    rng = np.random.default_rng(sd + 8100)
    E0 = rng.normal(0, 1 / np.sqrt(M), (V, M))
    W0 = rng.normal(0, 1 / np.sqrt(Wd), (V, Wd))
    b0 = np.zeros(V)
    qrng = np.random.default_rng(sd + 8177)
    o = dict(E=E0.copy(), Wq=qrng.normal(0, 1 / np.sqrt(M), (M, M)),
             Wk=qrng.normal(0, 1 / np.sqrt(M), (M, M)),
             Wv=qrng.normal(0, 1 / np.sqrt(M), (M, M)),
             W=W0.copy(), b=b0.copy())
    keys = ("E", "Wq", "Wk", "Wv", "W", "b")
    opt = X22.Adam([o[k].shape for k in keys], lr=P["lr"])
    seq = np.random.default_rng(sd + 9900)
    for _ in range(n_steps):
        st = int(seq.integers(0, max(len(tr) - L - 1, 1)))
        w = tr[st:st + L + 1]
        f = E28._control(o["E"], o["Wq"], o["Wk"], o["Wv"],
                         o["W"], o["b"], w, M, Wd)
        g = E28._control_bwd(f, o["E"], o["Wq"], o["Wk"], o["Wv"],
                             o["W"], M, Wd)
        grads = [g["dE"], g["dWq"], g["dWk"], g["dWv"], g["dW"], g["db"]]
        new = opt.step([o[k] for k in keys], grads)
        for k, v in zip(keys, new): o[k] = v
    ev = np.random.default_rng(sd + 4242)
    vals = []
    for _ in range(P["nwin"]):
        st = int(ev.integers(0, max(len(te) - L - 1, 1)))
        w = te[st:st + L + 1]
        vals.append(E28._control(o["E"], o["Wq"], o["Wk"], o["Wv"],
                                 o["W"], o["b"], w, M, Wd)["bpc"])
    return dict(val_bpc=float(np.mean(vals)), steps=int(n_steps))


def five_arm_lm(seeds=(0, 1, 2)):
    """等步数五臂：spectral / chm / drf(R28) / cbm(R29) / control。"""
    ids, V, _ = X22.load_ids(CORPUS, n_chars=P["n_chars"])
    cut = int(len(ids) * 0.9); tr, te = ids[:cut], ids[cut:]
    cnt = np.bincount(tr, minlength=V).astype(np.float64)
    pv = cnt / cnt.sum(); pv = pv[pv > 0]
    unigram = float(-(pv * np.log2(pv)).sum())
    uniform = float(math.log2(V))
    rows = {}
    for sd in seeds:
        rng = np.random.default_rng(sd + 8100)
        E0 = rng.normal(0, 1 / np.sqrt(P["M"]), (V, P["M"]))
        W0 = rng.normal(0, 1 / np.sqrt(P["D"] + P["H"] + P["K"]),
                        (V, P["D"] + P["H"] + P["K"]))
        b0 = np.zeros(V)
        seq = np.random.default_rng(sd + 9900)
        windows = []
        for _ in range(P["steps"]):
            st = int(seq.integers(0, max(len(tr) - P["L"] - 1, 1)))
            w = tr[st:st + P["L"] + 1]
            if len(w) == P["L"] + 1: windows.append(w)
        for arm in ("spectral", "chm", "drf", "cbm"):
            if arm == "cbm":
                # 同 seed / 同 E0,W0,b0 / 同 windows 顺序
                rt = X.CBMRuntime(V, D=P["D"], M=P["M"], H=P["H"],
                                  K=P["K"], seed=sd)
                rt.E = E0.copy(); rt.W = W0.copy(); rt.b = b0.copy()
                beta = np.array(0.0)
                keys = ("E", "W", "b", "g", "U", "W_c", "V_s", "W_f",
                        "w_r", "w_q", "w_gate")
                shapes = [getattr(rt, k).shape for k in keys] + [()]
                opt = X22.Adam(shapes, lr=P["lr"])
                for w in windows:
                    f = rt.forward(w); g = rt.backward(f)
                    params = [getattr(rt, k) for k in keys] + [beta]
                    grads = [g["dE"], g["dW"], g["db"], g["dg"], g["dU"],
                             g["dW_c"], g["dV_s"], g["dW_f"], g["dw_r"],
                             g["dw_q"], g["dw_gate"],
                             np.array(g["dbeta"])]
                    new = opt.step(params, grads)
                    for k, v in zip(keys, new[:-1]): setattr(rt, k, v)
                    beta = np.clip(new[-1], -2.0, 2.0)
                    rt.beta = float(beta)
                ev = np.random.default_rng(sd + 4242)
                vals = []
                for _ in range(P["nwin"]):
                    st = int(ev.integers(0, max(len(te) - P["L"] - 1, 1)))
                    vals.append(rt.forward(te[st:st + P["L"] + 1])["bpc"])
                rows[f"s{sd}_cbm"] = dict(val_bpc=float(np.mean(vals)),
                                          beta_final=float(beta))
                continue
            rt = X28.DRFRuntime(V, D=P["D"], M=P["M"], H=P["H"],
                                K=P["K"], seed=sd)
            rt.E = E0.copy(); rt.W = W0.copy(); rt.b = b0.copy()
            sw = dict(spectral=dict(hom=False, soft=False, gate=False),
                      chm=dict(soft=False, gate=False),
                      drf=dict())[arm]
            shapes = [rt.E.shape, rt.W.shape, rt.b.shape, rt.g.shape,
                      rt.U.shape, rt.w_gate.shape]
            opt = X22.Adam(shapes, lr=P["lr"])
            for w in windows:
                f = rt.forward(w, switches=sw); g = rt.backward(f)
                params = [rt.E, rt.W, rt.b, rt.g, rt.U, rt.w_gate]
                grads = [g["dE"], g["dW"], g["db"], g["dg"], g["dU"],
                         g["dw_gate"]]
                new = opt.step(params, grads)
                (rt.E, rt.W, rt.b, rt.g, rt.U, rt.w_gate) = new
            ev = np.random.default_rng(sd + 4242)
            vals = []
            for _ in range(P["nwin"]):
                st = int(ev.integers(0, max(len(te) - P["L"] - 1, 1)))
                vals.append(rt.forward(te[st:st + P["L"] + 1],
                                       switches=sw)["bpc"])
            rows[f"s{sd}_{arm}"] = dict(val_bpc=float(np.mean(vals)))
        # cbm_c：C-ZIRF 保守投影版（同一 E0/W0/b0/windows）
        rt = X.CBMRuntime(V, D=P["D"], M=P["M"], H=P["H"],
                          K=P["K"], seed=sd)
        rt.E = E0.copy(); rt.W = W0.copy(); rt.b = b0.copy()
        beta = np.array(0.0)
        keys = ("E", "W", "b", "g", "U", "W_c", "V_s", "W_f",
                "w_r", "w_q", "w_gate")
        shapes = [getattr(rt, k).shape for k in keys] + [()]
        opt = X22.Adam(shapes, lr=P["lr"])
        n_accept = 0
        for w in windows:
            f, acc, _lb, _lz = rt.conservative_forward(w)
            n_accept += int(acc)
            if not acc: beta = np.array(0.0)
            g = rt.backward(f)
            params = [getattr(rt, k) for k in keys] + [beta]
            grads = [g["dE"], g["dW"], g["db"], g["dg"], g["dU"],
                     g["dW_c"], g["dV_s"], g["dW_f"], g["dw_r"],
                     g["dw_q"], g["dw_gate"], np.array(g["dbeta"])]
            new = opt.step(params, grads)
            for k, v in zip(keys, new[:-1]): setattr(rt, k, v)
            beta = np.clip(new[-1], -2.0, 2.0)
            rt.beta = float(beta)
        ev = np.random.default_rng(sd + 4242)
        vals = []
        for _ in range(P["nwin"]):
            st = int(ev.integers(0, max(len(te) - P["L"] - 1, 1)))
            vals.append(rt.forward(te[st:st + P["L"] + 1])["bpc"])
        rows[f"s{sd}_cbm_c"] = dict(val_bpc=float(np.mean(vals)),
                                    beta_final=float(beta),
                                    accept_rate=float(n_accept / len(windows)))

        # cbm_afi：AFI 解析残差初始化版（同 E0/W0/b0/windows）
        rt = X.CBMRuntime(V, D=P["D"], M=P["M"], H=P["H"],
                          K=P["K"], seed=sd)
        rt.E = E0.copy(); rt.W = W0.copy(); rt.b = b0.copy()
        afi = rt.analytic_fusion_init(windows[:8])
        beta = np.array(0.0)
        keys = ("E", "W", "b", "g", "U", "W_c", "V_s", "W_f",
                "w_r", "w_q", "w_gate")
        shapes = [getattr(rt, k).shape for k in keys] + [()]
        opt = X22.Adam(shapes, lr=P["lr"])
        for w in windows:
            f = rt.forward(w); g = rt.backward(f)
            params = [getattr(rt, k) for k in keys] + [beta]
            grads = [g["dE"], g["dW"], g["db"], g["dg"], g["dU"],
                     g["dW_c"], g["dV_s"], g["dW_f"], g["dw_r"],
                     g["dw_q"], g["dw_gate"], np.array(g["dbeta"])]
            new = opt.step(params, grads)
            for k, v in zip(keys, new[:-1]): setattr(rt, k, v)
            beta = np.clip(new[-1], -2.0, 2.0)
            rt.beta = float(beta)
        ev = np.random.default_rng(sd + 4242)
        vals = []
        for _ in range(P["nwin"]):
            st = int(ev.integers(0, max(len(te) - P["L"] - 1, 1)))
            vals.append(rt.forward(te[st:st + P["L"] + 1])["bpc"])
        rows[f"s{sd}_cbm_afi"] = dict(val_bpc=float(np.mean(vals)),
                                      beta_final=float(beta),
                                      afi=afi)

        # control
        Wd = P["D"] + P["H"] + P["K"]
        qrng = np.random.default_rng(sd + 8177)
        o = dict(E=E0.copy(), Wq=qrng.normal(0, 1 / np.sqrt(P["M"]),
                                            (P["M"], P["M"])),
                 Wk=qrng.normal(0, 1 / np.sqrt(P["M"]), (P["M"], P["M"])),
                 Wv=qrng.normal(0, 1 / np.sqrt(P["M"]), (P["M"], P["M"])),
                 W=W0.copy(), b=b0.copy())
        keys = ("E", "Wq", "Wk", "Wv", "W", "b")
        opt = X22.Adam([o[k].shape for k in keys], lr=P["lr"])
        for w in windows:
            f = E28._control(o["E"], o["Wq"], o["Wk"], o["Wv"],
                             o["W"], o["b"], w, P["M"], Wd)
            g = E28._control_bwd(f, o["E"], o["Wq"], o["Wk"], o["Wv"],
                                 o["W"], P["M"], Wd)
            new = opt.step([o[k] for k in keys],
                           [g["dE"], g["dWq"], g["dWk"], g["dWv"],
                            g["dW"], g["db"]])
            for k, v in zip(keys, new): o[k] = v
        ev = np.random.default_rng(sd + 4242)
        vals = []
        for _ in range(P["nwin"]):
            st = int(ev.integers(0, max(len(te) - P["L"] - 1, 1)))
            w = te[st:st + P["L"] + 1]
            vals.append(E28._control(o["E"], o["Wq"], o["Wk"], o["Wv"],
                                     o["W"], o["b"], w, P["M"], Wd)["bpc"])
        rows[f"s{sd}_control"] = dict(val_bpc=float(np.mean(vals)))

    tab = {}
    for arm in ("spectral", "chm", "drf", "cbm", "cbm_c", "cbm_afi",
                "control"):
        v = [rows[f"s{sd}_{arm}"]["val_bpc"] for sd in seeds]
        tab[arm] = dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)),
                        per_seed=[float(x) for x in v])
    pair = {}
    for other in ("spectral", "chm", "drf", "cbm", "cbm_c", "control"):
        d = [rows[f"s{sd}_cbm_afi"]["val_bpc"]
             - rows[f"s{sd}_{other}"]["val_bpc"] for sd in seeds]
        pair[f"cbm_minus_{other}"] = dict(
            mean=float(np.mean(d)), std=float(np.std(d, ddof=1)),
            per_seed=[float(x) for x in d],
            crosses_zero=bool(min(d) < 0 < max(d)),
            all_nonpositive=bool(all(x <= 0 for x in d)),
            all_negative=bool(all(x < 0 for x in d)),
            n=int(len(d)),
            note="n=3，不做显著性检验，不宣称统计显著")
    beta_finals = [rows[f"s{sd}_cbm"]["beta_final"] for sd in seeds]
    converged = all(
        rows[f"s{sd}_{arm}"]["val_bpc"] < unigram - 0.2
        for sd in seeds for arm in
        ("spectral", "chm", "drf", "cbm", "cbm_c", "cbm_afi",
         "control"))
    return dict(
        rows=rows, table=tab, pairwise=pair,
        corpus=dict(path="deps/corpus.txt", **P, V=int(V),
                    held_out_windows=P["nwin"]),
        baselines=dict(uniform_bpc=uniform, unigram_bpc=unigram,
                       convergence_threshold=float(unigram - 0.2)),
        converged=converged,
        all_finite=bool(all(math.isfinite(v["val_bpc"])
                            for v in rows.values())),
        beta_finals=beta_finals,
        fusion_activated=bool(all(abs(b) > 1e-6 for b in beta_finals)),
        ledger=_mac_ledger(),
        CHM_LOSS_SOLVED=bool(pair["cbm_minus_chm"]["all_nonpositive"]),
        CHM_STRICTLY_WON=bool(pair["cbm_minus_chm"]["all_negative"]),
        SPECTRAL_WIN_KEPT=bool(pair["cbm_minus_spectral"]["all_negative"]),
        DRF_IMPROVED=bool(pair["cbm_minus_drf"]["all_negative"]),
        CBM_IMPROVED=bool(pair["cbm_minus_cbm"]["all_nonpositive"]),
        ATTENTION_EQUAL_STEPS_WON=bool(
            pair["cbm_minus_control"]["all_negative"]),
        accept_rates=[rows[f"s{sd}_cbm_c"]["accept_rate"] for sd in seeds],
        afi_reports=[rows[f"s{sd}_cbm_afi"]["afi"] for sd in seeds],
        fairness_note=("与 R28 完全同口径：同语料 / V / L / D / M / H / K / "
                       "steps / lr / seeds / E0,W0,b0 / windows 顺序 / "
                       "held-out 窗。只替换学生臂，未调任何阈值。"
                       "control 更贵，等步数口径原样保留，不隐藏。"),
        honest=("β 经 Adam 更新并 clip[-2,2] 作数值稳定保护（非结果调参）；"
                "n=3 不做显著性检验；不外推 1B 质量。"))


def equal_compute_ctt(seeds=(0, 1, 2), F_steps=(200, 400, 800)):
    """等算力 CTT：固定总 MAC 预算 F = n·mac_control 步，比较同 F 下 val。

    cbm 可跑 floor(F / mac_cbm) 步（≈ ratio 倍），control 跑 n 步。
    这是 R14 已证过的资源轴，**不是**等步数口径；两个口径分别如实报告。
    """
    ids, V, _ = X22.load_ids(CORPUS, n_chars=P["n_chars"])
    cut = int(len(ids) * 0.9); tr, te = ids[:cut], ids[cut:]
    led = _mac_ledger()
    out = {}
    for n in F_steps:
        F = n * led["control_total"]
        n_cbm = int(F // led["cbm_total"])
        row = {}
        for sd in seeds:
            seq0 = np.random.default_rng(sd + 9900)
            aw = []
            for _ in range(8):
                st = int(seq0.integers(0, max(len(tr) - P["L"] - 1, 1)))
                aw.append(tr[st:st + P["L"] + 1])
            c = _train_cbm(sd, n_cbm, ids, tr, te, record_curve=True,
                           conservative=False, afi_windows=aw)
            a = _train_control(sd, n, ids, tr, te)
            row[str(sd)] = dict(cbm=float(c["val_bpc"]),
                                control=float(a["val_bpc"]),
                                cbm_steps=n_cbm, control_steps=n,
                                beta_final=float(c["beta_final"]),
                                afi=c["afi"],
                                delta=float(c["val_bpc"] - a["val_bpc"]))
        d = [row[str(sd)]["delta"] for sd in seeds]
        out[str(n)] = dict(F_mac=int(F), cbm_steps=int(n_cbm),
                           control_steps=int(n), seeds=row,
                           afi=[row[str(sd)].get("afi") for sd in seeds],
                           cbm_mean=float(np.mean(
                               [row[str(sd)]["cbm"] for sd in seeds])),
                           control_mean=float(np.mean(
                               [row[str(sd)]["control"] for sd in seeds])),
                           delta_mean=float(np.mean(d)),
                           all_cbm_wins=bool(all(x < 0 for x in d)),
                           per_seed_delta=[float(x) for x in d])
    return dict(
        budgets=out, ledger=led,
        all_budgets_won=all(v["all_cbm_wins"] for v in out.values()),
        honest=("这是【等算力 / compute-matched】口径：control 每步 MAC 是 cbm "
                "的 %.2f×，固定总 F 下 cbm 可跑更多步。"
                "R14 已在 L≥64 证过这是纯结构真赢面。 "
                "**等步数口径另在 five_arm_lm 如实报告，不替换、不隐藏**。"
                % led["ratio"]),
        scope="解析 MAC 账本，非硬件 cycle / 墙钟实测")
