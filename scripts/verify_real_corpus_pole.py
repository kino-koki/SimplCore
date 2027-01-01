# -*- coding: utf-8 -*-
"""非合成真实语料对照台：SGC 极点字典扩维（闭式系数拟合）vs 既有最强臂。

复用 ``real_corpus_sgc_bench`` 的语料切分、ridge 闭式读出头、逐窗配对
bootstrap CI 与 RoPE attention 参考臂；**不改既有臂的任何行为**，既有证据链
逐位不变。

动机
----
§11/§13/§14 的增益都来自**端到端梯度可学极点**。冻结随机极点的 numpy
机制对照台上，单纯把 M 个阻尼振荡基扩成 K=M·R 个并不自动赢（quick 探路
sgc-pole 6.5225 vs sgc 6.5113，见 artifacts/real_corpus_pole_quick.json）。
本脚本补上**闭式系数拟合**：用 train 窗的谱态逐通道回归下一个 token 的
嵌入，得到 (K,D) 个系数（无梯度、无优化器，仍属机制对照），再走同一个
ridge 读出头。于是两臂唯一差异就是谱容量 K vs M，特征维 D 与 λ 完全对齐。

预注册判据（实验前写死）
------------------------
  A. sgc-pole-fit 相对 sgc-fit 显著为正（逐窗配对 bootstrap CI 上界 < 0）；
  B. 相对 rope-attn 显著为正（CI 上界 < 0）；
  C. 相对 mamba（既有最强冻结臂）显著为正（CI 上界 < 0）；
  D. 状态仍 O(1) 与 L 无关（各 L 档 state_bytes 恒定），且相对 sgc-fit
     的状态倍数 = R（如实登记，不宣称状态免费）；
  E. 长度外推：固定训练 L=128，评估更大 L 时 A 仍成立（所有外推档 CI 上界 < 0）。

verdict `REAL_CORPUS_POLE_DOMINANT` 需 A–E 全过；任一不过记
`NOT_ALL_GATES`，失败读数不删不藏。

诚实边界：这是**真实文本 char 级、冻结极点基 + 闭式系数 + 闭式 ridge 读出头
的机制对照**，不是端到端梯度训练 LM；不等价于 350m/1b/3b 真训质量，
不与 §9–§14 的 torch 端到端口径互相冲抵；corpus.txt 不是 PG-19/LongBench-E
这类公开基准；CPU wall 为 2 vCPU 读数，不代表 GPU 成本比。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, ROOT)

import real_corpus_sgc_bench as R  # noqa: E402
import longctx_sgc_bench as B  # noqa: E402

OUT = "artifacts/sgc_real_corpus_pole_verdict.json"
LAM = 1e-2
COEF_LAM = 1e-2
RANK = 4


# --------------------------------------------------------------------------
# 极点字典谱态 + 闭式系数拟合
# --------------------------------------------------------------------------
def poles(codec, K):
    """K 个阻尼振荡极点（rho, theta），由 codec 的冻结基组确定性多分辨率派生。"""
    M = B.M
    reps = K // M
    rho, theta = [], []
    for r in range(reps):
        rho.append(1.0 - (1.0 - codec.rho) * (0.5 ** r))
        theta.append(codec.theta * (1.0 + 0.37 * r))
    return (np.concatenate(rho).astype(np.float32),
            np.concatenate(theta).astype(np.float32))


def spectral_states(codec, win, rho, theta):
    """逐 token 二阶 IIR 谱态 (L,K,D)；与 SGCArm.step 同一算子。"""
    K, D = len(rho), B.D
    a = (2 * rho * np.cos(theta))[:, None]
    b = (-(rho ** 2))[:, None]
    y1 = np.zeros((K, D), np.float32)
    y2 = np.zeros((K, D), np.float32)
    out = np.empty((len(win), K, D), np.float32)
    for t, tok in enumerate(win):
        yn = a * y1 + b * y2 + codec.E[tok][None, :]
        y2, y1 = y1, yn
        out[t] = yn
    return out


def fit_coef(codec, Ys, wins, lam=COEF_LAM):
    """逐通道闭式回归：Y[:,:,d] (K 个特征) → E[next, d]。参数 (K,D)，无梯度。"""
    K, D = Ys[0].shape[1], B.D
    W = np.zeros((K, D), np.float32)
    eye = lam * np.eye(K, dtype=np.float32)
    for d in range(D):
        A = np.concatenate([Y[:-1, :, d] for Y in Ys])       # (N,K)
        T = np.concatenate([codec.E[w[1:], d] for w in wins])  # (N,)
        W[:, d] = np.linalg.solve(A.T @ A + eye, A.T @ T)
    return W


def project(Y, W):
    return np.einsum("lkd,kd->ld", Y, W)


def state_bytes(K):
    return 2 * K * B.D * 4        # (y1,y2) 两个状态，与 SGCArm 同口径


def run_cell(codec, arm, corpus, L, n_train, n_eval, seed, L_eval=None):
    tr, ev = corpus.windows(L, n_train, n_eval, seed, L_eval=L_eval)
    t0 = time.perf_counter()
    if arm == "sgc-fit" or arm == "sgc-pole-fit":
        K = B.M if arm == "sgc-fit" else B.M * RANK
        rho, theta = poles(codec, K)
        Ytr = [spectral_states(codec, w, rho, theta) for w in tr]
        Wc = fit_coef(codec, Ytr, tr)
        Ftr = [project(Y, Wc) for Y in Ytr]
        W = R.fit_readout(Ftr, tr, corpus.V, LAM)
        ce_ev = []
        for w in ev:
            F = project(spectral_states(codec, w, rho, theta), Wc)
            ce_ev.append(R.eval_window(F, w, W))
        sb = state_bytes(K)
    else:
        attn = R.RopeAttn(B.D, B.M)
        Ftr = [R.features(codec, arm, w, attn, t0) for w in tr]
        W = R.fit_readout(Ftr, tr, corpus.V, LAM)
        ce_ev = [R.eval_window(R.features(codec, arm, w, attn, t0), w, W)
                 for w in ev]
        sb = R.state_bytes(arm, L_eval or L, attn)
    dt = (time.perf_counter() - t0) / (len(tr) * L + len(ev) * (L_eval or L))
    return dict(bpc=round(float(np.mean(ce_ev)), 4),
                ppl=round(float(2 ** np.mean(ce_ev)), 3),
                per_window=[round(float(x), 5) for x in ce_ev],
                us_per_token=round(dt * 1e6, 2), state_bytes=sb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus.txt")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()

    corpus = R.Corpus(os.path.join(ROOT, a.corpus))
    Ls = [128, 512] if a.quick else [128, 256, 512, 1024, 2048]
    n_train, n_eval = (12, 8) if a.quick else (36, 24)
    extrap = [(128, Le) for Le in [512, 1024, 2048, 4096]]
    grid = [(L, None) for L in Ls] + ([] if a.quick else extrap)
    arms = ["rope-attn", "sgc", "mamba", "sgc-h-long", "sgc-fit", "sgc-pole-fit"]

    rows = []
    for L, Le in grid:
        res = {}
        for arm in arms:
            cells = []
            for sd in range(a.seeds):
                codec = B.Codec(3000 + sd)
                codec.E = B.unitvec(np.random.default_rng(9000 + sd),
                                    corpus.V, B.D)
                cells.append(run_cell(codec, arm, corpus, L, n_train, n_eval,
                                      sd, L_eval=Le))
            pw = [x for c in cells for x in c["per_window"]]
            res[arm] = dict(bpc=round(float(np.mean([c["bpc"] for c in cells])), 4),
                            bpc_seeds=[c["bpc"] for c in cells],
                            ppl=round(float(np.mean([c["ppl"] for c in cells])), 3),
                            us_per_token=round(float(np.mean(
                                [c["us_per_token"] for c in cells])), 2),
                            state_bytes=cells[0]["state_bytes"], per_window=pw)
            print(f"L={L:5d}->{Le or L:<5d} {arm:14s} "
                  f"bpc={res[arm]['bpc']:.4f} state={res[arm]['state_bytes']}",
                  flush=True)
        # 配对差：pole-fit 相对每个对照臂
        base = np.array(res["sgc-pole-fit"]["per_window"])
        diffs = {}
        for arm in arms:
            if arm == "sgc-pole-fit":
                continue
            d = base - np.array(res[arm]["per_window"])
            lo, hi = R.boot_ci(list(d))
            diffs[arm] = dict(delta=round(float(d.mean()), 4),
                              ci95=[round(lo, 4), round(hi, 4)],
                              win_windows=int((d < 0).sum()),
                              n_windows=int(len(d)))
        rows.append(dict(L=L, L_eval=Le, res=res, paired=diffs))
        print("  -> " + "  ".join(
            f'{k}:Δ{v["delta"]:+.4f}[{v["ci95"][0]:+.3f},{v["ci95"][1]:+.3f}]'
            for k, v in diffs.items()), flush=True)

    # 预注册判据
    main_rows = [r for r in rows if r["L_eval"] is None]
    ext_rows = [r for r in rows if r["L_eval"] is not None]
    def sig(r, arm):
        return r["paired"][arm]["ci95"][1] < 0
    A = all(sig(r, "sgc-fit") for r in main_rows)
    B_ = all(sig(r, "rope-attn") for r in main_rows)
    C = all(sig(r, "mamba") for r in main_rows)
    sbs = {r["res"]["sgc-pole-fit"]["state_bytes"] for r in rows}
    sbf = {r["res"]["sgc-fit"]["state_bytes"] for r in rows}
    D = len(sbs) == 1 and len(sbf) == 1 and (
        next(iter(sbs)) / next(iter(sbf)) == RANK)
    E = bool(ext_rows) and all(sig(r, "sgc-fit") for r in ext_rows)
    checks = dict(A_beats_sgc_fit=A, B_beats_rope_attn=B_, C_beats_mamba=C,
                  D_state_O1_and_rank=D, E_length_extrap=E)
    verdict = ("REAL_CORPUS_POLE_DOMINANT" if all(checks.values())
               else "NOT_ALL_GATES")
    out = dict(
        protocol="真实文本 char 级、冻结极点基 + 闭式系数拟合 + 闭式 ridge 读出头",
        preregistered=dict(
            A="sgc-pole-fit vs sgc-fit 各 L 档配对 CI95 上界 < 0",
            B="vs rope-attn 各档 CI95 上界 < 0",
            C="vs mamba 各档 CI95 上界 < 0",
            D="两臂 state_bytes 各档恒定且倍数 = RANK",
            E="训练 L=128 外推到更大 L 时 A 仍成立（所有外推档 CI 上界 < 0）"),
        config=dict(corpus=os.path.basename(a.corpus), sha=corpus.sha,
                    V=corpus.V, chars=len(corpus.ids), D=B.D, M=B.M,
                    rank=RANK, K=B.M * RANK, lam=LAM, coef_lam=COEF_LAM,
                    Ls=Ls, n_train=n_train, n_eval=n_eval,
                    seeds=a.seeds, quick=a.quick, extrap=not a.quick,
                    n_boot=4000, arms=arms),
        grid=[dict(L=r["L"], L_eval=r["L_eval"],
                   res={k: {kk: vv for kk, vv in v.items() if kk != "per_window"}
                        for k, v in r["res"].items()}, paired=r["paired"])
              for r in rows],
        checks=checks, verdict=verdict,
        honest_boundaries=[
            "冻结极点基 + 闭式系数 + 闭式 ridge 读出头是机制对照，不是端到端",
            "  梯度训练 LM；不等于 350m/1b/3b 真训质量。",
            "不与 §9–§14 的 torch 端到端口径互相冲抵，不挑一张报。",
            "corpus.txt 是仓内真实英文戏剧文本，不是 PG-19 / LongBench-E 等",
            "  公开基准；quick 档只做机制探路，不作为正式判定。",
            "扩维臂状态是 sgc-fit 的 RANK 倍（仍 O(1) 与 L 无关），",
            "  如实登记，不宣称状态免费、不宣称跨环境便宜。",
            "CPU wall 为 2 vCPU 读数，不代表 GPU 成本比。",
            "未与 Mamba/Llama/HAX/Caracal 真训对照；不宣称超越任何基线、",
            "  不宣称 SOTA。",
        ])
    path = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nchecks:", checks)
    print("verdict:", verdict)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
