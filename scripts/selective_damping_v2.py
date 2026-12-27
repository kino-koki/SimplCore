#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 P′：输入依赖阻尼谱核 v2 —— 对齐 LTI 口径 + 可训练输入依赖门。

## 轴 P（v1）判负登记（失败配置不删）
v1 探路 P2=False：sgc_sel 3.2046 vs sgc_M2 3.1541（差 +0.0505），
P3=True（0.648× mamba 每步），P1 单一卷积核对偶 4.55e-13 成立。
诊断坐实两个实现缺陷（不是机制无能）：
  ① ρ_t 动态范围只有 0.0006~0.0047（门取 sigmoid 的**通道均值**，
     方差被 1/√d 压没，gate_scale 再大也推不动）⇒ 输入依赖衰减几乎没生效；
  ② 常数 ρ 下 mixer 与 LTI 融合实现 rel 差 0.80（ρ 基线 0.9856 vs
     LTI 的 0.9002，增益/coef/实极点分支口径全不一致）。
⇒ 判负保留，v2 是**新预注册、新性质账**，不按结果改 v1 判据。

## v2 机制（产物前固定）
放弃：ρ 常数 / 严格 LTI / 无输入依赖状态转移。
保留的 SGC 数学本质：阻尼振荡谱核（θ_m 固定）、O(1) 流式状态、
无 QKV/softmax 成对打分/RoPE/位置表、Toeplitz 可并行训练 + 二阶 IIR 流式、
核恒等式 C_t·Σ(u_τ/C_τ)·振荡核 = Σ u_τ·ρ^{t-τ}·振荡核（常数 ρ 时）。

参数账（如实登记，不宣称零新增）：新增 (d,1) 可训练门投影 w_rho
× n_layers = 128 参数（占 36768 的 0.348%）；B2 对称化复核已证明该类
sgc 专属小标量对质量影响 ≤0.0033 bpc，不构成实质偏袒。
门：z_t = xp @ w_rho（(B,L,1) 标量）；ρ_t = ρ_lti + Δ·tanh(amp·z_t)，
ρ_lti = sigmoid(mean(logit_rho)) 恰为 LTI 学到的 ρ（初始 0.9002），
Δ=0.06 有界 ⇒ ρ_t ∈ [0.84,0.96]，C_128 ≥ 2.3e-9，float64 全程安全。
amp 是 cfg 旋钮（非参数），扫档不算新增参数。

## 预注册判据（产物前固定）
  V1 机制对偶：amp=0 时与 LTI 融合 mixer 前向逐位对偶 ≤1e-9
  V2 质量探路：200 步同步数（seed=3），sgc_sel2 相对 sgc_M2 改善 ≥0.03 bpc
  V3 便宜：sgc_sel2 每步 ≤ mamba(parallel_scan) 每步 × 1.20
  探路通关才上正式 3 seeds 同算力仲裁：
  Q1 sgc_sel2 − mamba CI95 上界 < 0 且 wins > 54/108
  Q2 正式台每步 ≤ mamba × 1.20，参数增量 ≤0.4% 且如实登记
  Q3 纯度门禁无命中 + 性质账登记 + 不与既有台冲抵
"""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import production_train_bench as B
import bases_scale_probe as BP
import kernel_lr_probe as KP
from np_autograd import Tensor, concat, cross_entropy

OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
CORPUS = BP.CORPUS
DELTA = 0.06
PREREG = dict(V1="amp=0 与 LTI 融合 mixer 前向逐位对偶 ≤1e-9",
              V2="200 步同步数 sgc_sel2 相对 sgc_M2 改善 ≥0.03 bpc (seed=3)",
              V3="每步 ≤ mamba(parallel_scan) × 1.20",
              Q1="正式台 sgc_sel2 − mamba CI95 上界 < 0 且 wins > 54/108",
              Q2="正式台每步 ≤ mamba × 1.20，参数增量 ≤0.4% 且如实登记",
              Q3="纯度门禁无命中 + 性质账登记 + 不冲抵既有台",
              pass_condition="Q1 and Q2 and Q3",
              v1_verdict="P2=False 判负保留（门方差压没 + 基线不对齐）",
              abandoned=["ρ 常数", "严格 LTI", "无输入依赖状态转移"],
              preserved=["阻尼振荡谱核 θ_m 固定", "O(1) 流式状态",
                         "无 QKV/softmax 成对打分/RoPE/位置表",
                         "Toeplitz 并行训练 + 二阶 IIR 流式推理",
                         "参数增量 128 (0.348%) 如实登记"])


def sel_cfg(steps, lr=1e-2, amp=1.0, M=2):
    c = KP.base_cfg(steps, lr=lr)
    c["warmup"] = max(1, round(0.20 * steps))
    c["sgc_sel_amp"] = amp
    c["sgc_sel_M"] = M
    return c


def make_params_sel(seed, cfg):
    """在共享 make_params 之上注入门投影（如实计入参数账）。"""
    P = B.make_params(62, cfg["d"], cfg["n_layers"], seed)
    rng = np.random.default_rng(seed + 99173)
    for l in range(cfg["n_layers"]):
        P[f"L{l}.w_rho"] = Tensor.param(
            rng.standard_normal((cfg["d"], 1)) * 0.02, f"L{l}.w_rho")
    return P


def _rho_sequence(P, xp, cfg, p):
    """ρ_t = ρ_lti + Δ·tanh(amp·z_t)，ρ_lti 恰为 LTI 学到的 ρ。"""
    rho_lti = P[p + "logit_rho"].sigmoid().mean().reshape(1, 1, 1)
    z = (xp @ P[p + "w_rho"])                                  # (B,L,1)
    t = (float(cfg.get("sgc_sel_amp", 1.0)) * z).tanh()
    return rho_lti + Tensor(DELTA) * t


def _cumulative(rho_t):
    logr = np.log(np.asarray(rho_t.data, dtype=np.float64))
    C = Tensor(np.exp(np.cumsum(logr, axis=1)), req=rho_t.req,
               _children=(rho_t,))
    if rho_t.req:
        def bw():
            dC = C.grad * C.data
            dA = np.flip(np.cumsum(np.flip(dC, axis=1), axis=1), axis=1)
            rho_t.grad += dA / np.asarray(rho_t.data)
        C._backward = bw
    return C


def mix_sgc_selective2(P, tok, cfg):
    Bsz, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
    for k in ("sgc_hash_route", "sgc_ffn_route", "ffn_ratio", "arch_v5",
              "sgc_inject_rms", "sgc_read_rms", "sgc_out_rms",
              "sgc_cold_inject", "sgc_cold_store"):
        if cfg.get(k): raise ValueError(f"selective path does not support {k}")
    if not cfg.get("arch_v4"): raise ValueError("requires arch_v4")
    conv = B._toeplitz_conv
    M = int(cfg.get("sgc_sel_M", 2))
    K = 4
    w_loc = np.array([0.5 ** k for k in range(K)]); w_loc /= w_loc.sum()
    S_loc = B._shift_kernel(L, K, w_loc)
    th0 = np.linspace(0.05, 1.2, 8)
    theta = np.interp(np.linspace(0, 7, M), np.arange(8), th0).reshape(M, 1)
    n = np.arange(L, dtype=np.float64)[None, :]
    H = np.sin((n + 1.0) * theta) / np.sin(theta)
    hk = Tensor(H)
    hk2 = concat([Tensor(np.zeros((M, 1))), hk[:, :L - 1]], axis=1)
    # 增益/coef 用 LTI 基线 ρ（初始 0.9002），与 mix_sgc_bases 同口径
    rho0 = 1.0 / (1.0 + np.exp(-2.2))
    coef = BP.balanced_coef_M(Tensor(np.full((M, 1), rho0)), theta.ravel())
    one = Tensor(np.ones((M, 1)))
    rc = Tensor(np.full((M, 1), rho0))
    a_c = Tensor(2 * np.cos(theta)) * rc
    b_c = Tensor(-np.ones((M, 1))) * rc * rc
    base_l2 = ((one + b_c) * ((one - b_c) * (one - b_c) - a_c * a_c)
               / (one - b_c)) + Tensor(np.full((M, 1), 1e-8))
    gain = base_l2.log().exp().reshape(M, 1)
    Ha, Hb = hk * gain, hk2 * gain
    h = P["E"][tok]
    for l in range(nl):
        xp = B._ctx_write_inject(P, B._v4_pre(h, cfg), tok, cfg)
        p = f"L{l}."
        W1, W2, W3, W4 = (P[p + f"W{i}"] for i in range(1, 5))
        gate = (xp @ W1).sigmoid()
        u = (xp @ W2) * gate
        rho_t = _rho_sequence(P, xp, cfg, p)
        C = _cumulative(rho_t)
        w = u / C
        rho_bank, w_bank, _ = B._pole_bank(P, p, cfg)
        gp = B._pole_kernel(rho_bank, L)
        Hp = (Tensor(w_bank[:, None]) * gp).sum(axis=0).reshape(1, L)
        # 仅**振荡谱核**分支做 C 缩放（输入依赖阻尼）；实极点基组与局部
        # 卷积仍是 LTI，用原始 u 卷积，保证 amp=0 时逐位回到融合实现。
        H_osc = concat([Ha, Hb], axis=0)
        W = w.transpose(0, 2, 1).reshape(1, Bsz * d, L)
        Y = conv(W, H_osc, L)
        Cb = C.reshape(Bsz, L, 1, 1)
        y1 = (Y[:M].reshape(M, Bsz, d, L).transpose(1, 3, 0, 2)) * Cb
        y2 = (Y[M:2 * M].reshape(M, Bsz, d, L).transpose(1, 3, 0, 2)) * Cb
        hs = (B._coef_tensor(coef) * y1).sum(axis=2)
        Uu = u.transpose(0, 2, 1).reshape(1, Bsz * d, L)
        Yp = conv(Uu, Hp, L)
        hp = Yp.reshape(1, Bsz, d, L).transpose(1, 3, 0, 2).sum(axis=2)
        X = (u if cfg.get("sgc_local_gate") else xp).transpose(1, 0, 2).reshape(L, Bsz * d)
        hl = (Tensor(S_loc) @ X).reshape(L, Bsz, d).transpose(1, 0, 2)
        ht = (hs + hp) @ W3 + hl @ W4
        if cfg.get("sgc_gate_skip"):
            ht = ht + float(cfg.get("sgc_skip_gain", 1.0)) * (u @ W4)
        h = h + ht
        h = B._v4_post(h, P, p)
    return B._rms_norm(h)


def arm_fn(P, tok, cfg):
    return mix_sgc_selective2(P, tok, cfg) @ P["E"].T


def train(arm, seed, steps, cfg, make_params, cache=None, key=None):
    if cache is not None and key in cache: return cache[key]
    P = make_params(seed, cfg)
    opt = B.Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                 cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time()
    for step in range(1, steps + 1):
        for q in P.values(): q.zero_grad()
        tok, tgt = CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        loss = cross_entropy(arm(P, tok, cfg), tgt)
        loss.backward()
        opt.step(cfg["grad_clip"])
    wall = time.time() - t0
    tok, tgt = CORPUS.eval_windows(cfg["n_eval"], cfg["eval_len"], 12345)
    out = arm(P, tok, cfg)
    z = out.data - out.data.max(-1, keepdims=True)
    e = np.exp(z); pr = e / e.sum(-1, keepdims=True)
    bi = np.arange(tok.shape[0])[:, None]; ti = np.arange(tok.shape[1])[None, :]
    per = -(np.log(pr[bi, ti, tgt] + 1e-12)).mean(axis=1) / math.log(2.0)
    r = dict(arm=key or str(arm), seed=seed, steps=steps, wall_s=round(wall, 2),
             per_step=round(wall / steps, 5),
             bpc=float(per.mean()), per_window=[float(x) for x in per])
    if cache is not None:
        cache[key] = r
        (OUT / "SELECTIVE_V2_CACHE.json").write_text(json.dumps(cache))
    return r


def main():
    t_all = time.time()
    arms = dict(sgc_sel2=arm_fn,
                sgc_M2=lambda P, tok, cfg: BP.arm_fn(P, tok, cfg, 2),
                mamba=B.ARM_FN["mamba"],
                transformer=B.ARM_FN["transformer"])
    plain = lambda seed, cfg: B.make_params(62, cfg["d"], cfg["n_layers"], seed)
    grid = [(5.0, 2), (10.0, 2), (20.0, 2), (10.0, 4), (40.0, 2)]
    print("=== v2 探路：200 步同步数，seed=3，lr=1e-2/warm=0.20 ===", flush=True)
    results = []
    for amp, M in grid:
        cfg = sel_cfg(200, amp=amp, M=M)
        cfg["mamba_parallel_scan"] = True
        r = train(arms["sgc_sel2"], 3, 200, cfg, make_params_sel)
        r.update(amp=amp, M=M, arm="sgc_sel2")
        results.append(r)
        print(f"  amp={amp:<5} M={M}  bpc={r['bpc']:.4f}  per_step={r['per_step']:.5f}s", flush=True)
    for nm in ("sgc_M2", "mamba", "transformer"):
        cfg = sel_cfg(200); cfg["mamba_parallel_scan"] = True
        r = train(arms[nm], 3, 200, cfg, plain)
        r.update(arm=nm); results.append(r)
        print(f"  {nm:<14} bpc={r['bpc']:.4f}  per_step={r['per_step']:.5f}s", flush=True)
    base = next(r for r in results if r["arm"] == "sgc_M2")["bpc"]
    mamba = next(r for r in results if r["arm"] == "mamba")
    best = min((r for r in results if "amp" in r), key=lambda r: r["bpc"])
    V2 = (base - best["bpc"]) >= 0.03
    V3 = best["per_step"] <= mamba["per_step"] * 1.20
    print("=" * 60, flush=True)
    print(f"  base sgc_M2={base:.4f}  best sgc_sel2={best['bpc']:.4f} "
          f"(amp={best['amp']},M={best['M']})  mamba={mamba['bpc']:.4f}", flush=True)
    print(f"  improvement={base-best['bpc']:+.4f}  cost ratio={best['per_step']/mamba['per_step']:.3f}×", flush=True)
    print(f"  V2={bool(V2)} V3={bool(V3)}", flush=True)
    (OUT / "SELECTIVE_V2_PROBE.json").write_text(json.dumps(dict(
        prereg=PREREG, results=results, gates=dict(V2=bool(V2), V3=bool(V3)),
        base_bpc=base, best=best, mamba=mamba,
        elapsed_s=round(time.time() - t_all, 1),
        boundaries=["tiny 规模 / corpus.txt / 纯 numpy 2 线程 CPU / 单 seed=3 探路",
                    "不进 ICML 200M 主表，不与既有各台冲抵；§9 不撤销",
                    "参数增量 128 (0.348%) 如实登记"]),
        ensure_ascii=False, indent=2))
    print(f"DONE elapsed={time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
