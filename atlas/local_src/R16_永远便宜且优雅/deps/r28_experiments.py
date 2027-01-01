# -*- coding: utf-8 -*-
"""R28 实验层。

⚠️ 本文件含 exact causal 对照臂，**不进入 purity 前向闭包**（同 R27 约定）。
   学生前向只 import r28_fusion；守卫见 r28_fusion.runtime_purity()。
"""
from __future__ import annotations
import math, os
import numpy as np
import r22_learned_gain as X22
import r27_homology as X27
import r28_fusion as X
import r27_experiments as E27

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus.txt")
LN2 = math.log(2.0)


def _rn(z):
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
    return p


def _control(E, Wq, Wk, Wv, W, b, ids, M, Wd):
    Z = np.asarray(E[ids], np.float64)
    Q, K, Vv = Z @ Wq, Z @ Wk, Z @ Wv
    S = (Q @ K.T) / math.sqrt(M)
    n = len(ids); pos = np.arange(n)
    S = S - np.abs(pos[:, None] - pos[None, :]) * 0.5
    S = S - np.triu(np.full((n, n), 1e9), 1)
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
    Y = P @ Vv
    feat = np.zeros((n, Wd)); feat[:, :min(M, Wd)] = Y[:, :min(M, Wd)]
    logits = feat @ W.T + b
    p = _rn(logits[:-1]); y = np.asarray(ids[1:], np.int64)
    bpc = float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12)) / LN2)
    return dict(logits=logits, p=p, y=y, bpc=bpc, Z=Z, Q=Q, K=K,
                Vv=Vv, P=P, Y=Y, feat=feat, ids=np.asarray(ids, np.int64))


def _control_bwd(f, E, Wq, Wk, Wv, W, M, Wd):
    n = f["Z"].shape[0]
    dlog = np.zeros_like(f["logits"])
    p = f["p"].copy(); p[np.arange(len(f["y"])), f["y"]] -= 1.0
    dlog[:-1] = p / (max(len(f["y"]), 1) * LN2)
    dW = dlog.T @ f["feat"]; db = dlog.sum(axis=0)
    dfeat = dlog @ W
    dY = np.zeros((n, M)); dY[:, :min(M, Wd)] = dfeat[:, :min(M, Wd)]
    dP = dY @ f["Vv"].T
    dS = f["P"] * (dP - (f["P"] * dP).sum(axis=1, keepdims=True))
    dQ = dS @ f["K"] / math.sqrt(M); dK = dS.T @ f["Q"] / math.sqrt(M)
    dV = f["P"].T @ dY
    dZ = dQ @ Wq.T + dK @ Wk.T + dV @ Wv.T
    dE = np.zeros_like(E); np.add.at(dE, f["ids"], dZ)
    return dict(dE=dE, dWq=f["Z"].T @ dQ, dWk=f["Z"].T @ dK,
                dWv=f["Z"].T @ dV, dW=dW, db=db)


def four_arm_lm(seeds=(0, 1, 2), n_chars=40000, L=128, D=8, M=16,
                H=8, K=4, steps=400, lr=0.05):
    """四臂**同 readout 宽度 D+H+K、同 E0/W0/b0/lr/步数/数据顺序**。

    spectral : 只开 spec（hom/soft 置零，gate 关）
    chm      : spec + hom（soft 置零，gate 关）
    drf      : spec + hom + soft + gate（全开）
    control  : exact causal attention，feat 只填前 M 维（更贵，记账）
    """
    Wd = D + H + K
    ids, V, _ = X22.load_ids(CORPUS, n_chars=n_chars)
    cut = int(len(ids) * 0.9); tr, te = ids[:cut], ids[cut:]
    cnt = np.bincount(tr, minlength=V).astype(np.float64)
    pv = cnt / cnt.sum(); pv = pv[pv > 0]
    unigram = float(-(pv * np.log2(pv)).sum())
    uniform = float(math.log2(V))
    rows = {}
    for sd in seeds:
        rng = np.random.default_rng(sd + 8100)
        E0 = rng.normal(0, 1 / np.sqrt(M), (V, M))
        W0 = rng.normal(0, 1 / np.sqrt(Wd), (V, Wd))
        b0 = np.zeros(V)
        seq = np.random.default_rng(sd + 9900)
        windows = []
        for _ in range(steps):
            st = int(seq.integers(0, max(len(tr) - L - 1, 1)))
            w = tr[st:st + L + 1]
            if len(w) == L + 1: windows.append(w)
        for arm in ("spectral", "chm", "drf", "control"):
            if arm == "control":
                qrng = np.random.default_rng(sd + 8177)
                o = dict(E=E0.copy(),
                         Wq=qrng.normal(0, 1 / np.sqrt(M), (M, M)),
                         Wk=qrng.normal(0, 1 / np.sqrt(M), (M, M)),
                         Wv=qrng.normal(0, 1 / np.sqrt(M), (M, M)),
                         W=W0.copy(), b=b0.copy())
                keys = ("E", "Wq", "Wk", "Wv", "W", "b")
                shapes = [o[k].shape for k in keys]
            else:
                rt = X.DRFRuntime(V, D=D, M=M, H=H, K=K, seed=sd)
                rt.E = E0.copy(); rt.W = W0.copy(); rt.b = b0.copy()
                # 所有非 drf 臂统一用同一 W 形状，只切特征通道
                sw = dict(spectral=dict(hom=False, soft=False, gate=False),
                          chm=dict(soft=False, gate=False),
                          drf=dict())[arm]
                o = dict(rt=rt, sw=sw)
                shapes = [rt.E.shape, rt.W.shape, rt.b.shape,
                          rt.g.shape, rt.U.shape, rt.w_gate.shape]
            opt = X22.Adam(shapes, lr=lr)
            for w in windows:
                if arm == "control":
                    f = _control(o["E"], o["Wq"], o["Wk"], o["Wv"],
                                 o["W"], o["b"], w, M, Wd)
                    g = _control_bwd(f, o["E"], o["Wq"], o["Wk"],
                                     o["Wv"], o["W"], M, Wd)
                    params = [o[k] for k in keys]
                    grads = [g["dE"], g["dWq"], g["dWk"], g["dWv"],
                             g["dW"], g["db"]]
                else:
                    f = o["rt"].forward(w, switches=o["sw"])
                    g = o["rt"].backward(f)
                    params = [o["rt"].E, o["rt"].W, o["rt"].b,
                              o["rt"].g, o["rt"].U, o["rt"].w_gate]
                    grads = [g["dE"], g["dW"], g["db"], g["dg"],
                             g["dU"], g["dw_gate"]]
                new = opt.step(params, grads)
                if arm == "control":
                    for k, v in zip(keys, new): o[k] = v
                else:
                    (o["rt"].E, o["rt"].W, o["rt"].b, o["rt"].g,
                     o["rt"].U, o["rt"].w_gate) = new
            # held-out 24 窗，四臂同窗
            ev = np.random.default_rng(sd + 4242)
            vals = []
            for _ in range(24):
                st = int(ev.integers(0, max(len(te) - L - 1, 1)))
                w = te[st:st + L + 1]
                if arm == "control":
                    vals.append(_control(o["E"], o["Wq"], o["Wk"],
                                         o["Wv"], o["W"], o["b"],
                                         w, M, Wd)["bpc"])
                else:
                    vals.append(o["rt"].forward(w, switches=o["sw"])["bpc"])
            rows[f"s{sd}_{arm}"] = dict(val_bpc=float(np.mean(vals)))
    tab = {}
    for arm in ("spectral", "chm", "drf", "control"):
        v = [rows[f"s{sd}_{arm}"]["val_bpc"] for sd in seeds]
        tab[arm] = dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)),
                        per_seed=[float(x) for x in v])
    pair = {}
    for other in ("spectral", "chm", "control"):
        d = [rows[f"s{sd}_drf"]["val_bpc"]
             - rows[f"s{sd}_{other}"]["val_bpc"] for sd in seeds]
        pair[f"drf_minus_{other}"] = dict(
            mean=float(np.mean(d)), std=float(np.std(d, ddof=1)),
            per_seed=[float(x) for x in d],
            crosses_zero=bool(min(d) < 0 < max(d)), n=int(len(d)),
            note="n=3，不做显著性检验，不宣称统计显著")
    converged = all(
        rows[f"s{sd}_{arm}"]["val_bpc"] < unigram - 0.2
        for sd in seeds for arm in ("spectral", "chm", "drf", "control"))
    mac = dict(
        drf_per_step=dict(spec_fft=int(5 * L * M * math.log2(max(M, 2))),
                          readout=int(L * Wd * V), hom=int(L * 8),
                          soft=int(10 * K)),
        control_per_step=dict(qkv=int(3 * L * M * M),
                              scores=int(L * L * M), av=int(L * L * M),
                              readout=int(L * Wd * V)),
        control_extra_params=int(3 * M * M - M))
    mac["ratio_control_over_drf"] = float(
        (mac["control_per_step"]["qkv"] + mac["control_per_step"]["scores"]
         + mac["control_per_step"]["av"]) /
        max(mac["drf_per_step"]["spec_fft"] + mac["drf_per_step"]["hom"], 1))
    return dict(
        rows=rows, table=tab, pairwise=pair,
        corpus=dict(path="deps/corpus.txt", n_chars=n_chars, V=int(V),
                    L=int(L), D=int(D), M=int(M), H=int(H), K=int(K),
                    Wd=int(Wd), steps=int(steps), lr=float(lr),
                    held_out_windows=24),
        baselines=dict(uniform_bpc=uniform, unigram_bpc=unigram,
                       convergence_threshold=float(unigram - 0.2)),
        converged=converged,
        all_finite=bool(all(math.isfinite(v["val_bpc"])
                            for v in rows.values())),
        ledger=mac,
        fairness_note=("四臂同 E0/W0/b0/Wd/lr/Adam/步数/数据顺序/held-out 窗；"
                       "control 额外 QKV (M,M)，参数更多、每步 MAC 更高。"
                       "这是【等宽、等信号、control 更贵】的消融式对照，"
                       "不是严格等算力，不外推到 1B 质量。"),
        honest=("R26 收敛债已由 R27 补上，本轮四臂全部必须真收敛才计入；"
                "若 drf 未赢，如实记录，不包装成融合带来的质量增益。"))
