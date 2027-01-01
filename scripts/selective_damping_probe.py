#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 P：输入依赖阻尼谱核（SGC 数学本质内的 LTV 化），探路 + 正式仲裁。

## 机制（先写清楚，产物前固定）

放弃的性质：**ρ 为常数 / 严格 LTI / 无输入依赖状态转移**（SGC 与
Mamba 划界的原定义）。
保留的 SGC 数学本质：
  - 阻尼振荡谱核：极点 ρ_t·e^{±iθ_m}，θ_m 固定频率基、与 t 无关；
  - O(1) 流式状态：z_m,t = ρ_t e^{iθ_m} z_m,t-1 + u_t，状态维与 L 无关；
  - 无 QKV / 无 softmax 成对打分 / 无 RoPE / 无位置表 / 无成对注意力；
  - 训练可并行（Toeplitz/FFT），推理二阶 IIR 流式，无 KV cache；
  - 参数账零新增（ρ_t 的基线复用已有 logit_rho，调制复用已有内容门）。

闭式等价（关键，保证"便宜"）：
  令 C_t = ∏_{k≤t} ρ_k（全局累积，标量序列，所有 M 个基共享），
  复数一阶递推 z_m,t = ρ_t e^{iθ_m} z_m,t-1 + u_t 展开为
      z_m,t = C_t · Σ_{τ≤t} (u_τ / C_τ) · e^{i(t-τ)θ_m}
  ⇒ 对 w = u/C 做**固定无衰减振荡核**的 Toeplitz 卷积，再乘 C_t。
  额外成本 = 一次 cumprod + 两次逐元素乘，O(B·L·d)，无 log L 轮 scan。
  与 Mamba 的 selective（向量门 + Hillis-Steele 并行 scan）相比更便宜。

数值：ρ_t ∈ [RHO_LO, RHO_LO+RHO_SPAN] 且 RHO_LO ≥ 0.90，L=128 时
C_min ≥ 0.90^128 ≈ 1.4e-6、1/C ≤ 7.2e5，float64 全程安全（线性放大后
线性缩回，无溢出、无相对误差放大）。

## 预注册判据（产物前固定，产出后不改）

  P1 机制对偶：ρ_t 取常数时，本实现与 LTI 融合实现前向/梯度逐位对偶 ≤1e-10
  P2 质量探路：200 步同步数，sgc_sel 相对 sgc_M2 改善 ≥0.03 bpc（单 seed=3）
  P3 便宜：sgc_sel 每步 ≤ mamba 每步 × 1.20
  探路通关（P1∧P2∧P3）才上正式 3 seeds 同算力仲裁：
  Q1 质量：sgc_sel − mamba CI95 上界 < 0 且 wins > 54/108
  Q2 便宜：正式台每步 ≤ mamba 每步 × 1.20，参数账零新增
  Q3 本质：纯度门禁无命中 + 性质账如实登记 + 不与既有台冲抵
  通关 = Q1 ∧ Q2 ∧ Q3
"""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import production_train_bench as B
import bases_scale_probe as BP
from np_autograd import Tensor, concat, cross_entropy

OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
CORPUS = BP.CORPUS
RHO_LO = 0.90
RHO_SPAN = 0.095
PREREG = dict(P1="常数 ρ_t 下与 LTI 融合实现前向/梯度逐位对偶 ≤1e-10",
              P2="200 步同步数 sgc_sel 相对 sgc_M2 改善 ≥0.03 bpc (seed=3)",
              P3="sgc_sel 每步 ≤ mamba 每步 × 1.20",
              Q1="正式台 sgc_sel − mamba CI95 上界 < 0 且 wins > 54/108",
              Q2="正式台每步 ≤ mamba × 1.20，参数账零新增",
              Q3="纯度门禁无命中 + 性质账如实登记 + 不冲抵既有台",
              pass_condition="Q1 and Q2 and Q3",
              abandoned=["ρ 常数", "严格 LTI", "无输入依赖状态转移"],
              preserved=["阻尼振荡谱核 θ_m 固定", "O(1) 流式状态",
                         "无 QKV/softmax 成对打分/RoPE/位置表",
                         "Toeplitz/FFT 并行训练 + 二阶 IIR 流式推理",
                         "参数账零新增（复用已有 logit_rho 与内容门）"])


def selective_cfg(steps, lr=1e-2, gate_scale=1.0, M=2):
    import kernel_lr_probe as KP
    c = KP.base_cfg(steps, lr=lr)
    c["warmup"] = max(1, round(0.20 * steps))
    c["sgc_sel_gate"] = gate_scale
    c["sgc_sel_M"] = M
    return c


def _rho_sequence(P, gate, cfg, p):
    """ρ_t：(B,L,1) 输入依赖标量阻尼，零新增参数。

    基线 = 已有 8 个可训练 logit_rho 的均值；调制 = 已有内容门的通道均值
    （与 u 的门同源，不做第二次投影）。gate_scale 是 cfg 旋钮，非参数。
    """
    g = gate.sum(axis=-1).reshape(gate.shape[0], gate.shape[1], 1) / float(gate.shape[2])
    base = P[p + "logit_rho"].mean().reshape(1, 1, 1)
    logit = base + float(cfg.get("sgc_sel_gate", 1.0)) * (g - 0.5)
    return Tensor(RHO_LO) + Tensor(RHO_SPAN) * logit.sigmoid()


def _cumulative(rho_t):
    """C_t = ∏_{k≤t} ρ_k 的解析 autograd 节点（单节点，无 L 长链）。

    C_t = exp(Σ_{k≤t} log ρ_k)。
    ∂L/∂log ρ_k = Σ_{t≥k} (∂L/∂C_t)·C_t（reverse cumsum），
    ∂L/∂ρ_k = 上式 / ρ_k。拓扑逆序保证 C.grad 已含 w=u/C 与 y=C·Y 两条路径。
    """
    logr = np.log(np.asarray(rho_t.data, dtype=np.float64))
    C = Tensor(np.exp(np.cumsum(logr, axis=1)), req=rho_t.req,
               _children=(rho_t,))
    if rho_t.req:
        def bw():
            dC = C.grad * C.data                              # (B,L,1)
            dA = np.flip(np.cumsum(np.flip(dC, axis=1), axis=1), axis=1)
            rho_t.grad += dA / np.asarray(rho_t.data)
        C._backward = bw
    return C


def mix_sgc_selective(P, tok, cfg):
    """输入依赖阻尼谱核：固定无衰减振荡核 Toeplitz 卷积 + C 缩放。

    恒等式（产物前固定）：ρ_t 取常数 ρ 时，C_t = ρ^t，
    C_t·Σ_{τ≤t}(u_τ/C_τ)·sin((t-τ+1)θ)/sinθ
      = Σ_{τ≤t} u_τ ρ^{t-τ} sin((t-τ+1)θ)/sinθ
    即逐位回到 LTI 解析核（P1 对偶判据的来源）。
    """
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
    H = np.sin((n + 1.0) * theta) / np.sin(theta)              # (M,L) 无衰减振荡核
    hk = Tensor(H)
    hk2 = concat([Tensor(np.zeros((M, 1))), hk[:, :L - 1]], axis=1)
    rho_const = RHO_LO + RHO_SPAN / 2
    coef = BP.balanced_coef_M(Tensor(np.full((M, 1), rho_const)), theta.ravel())
    one = Tensor(np.ones((M, 1)))
    rc = Tensor(np.full((M, 1), rho_const))
    a_c = Tensor(2 * np.cos(theta)) * rc
    b_c = Tensor(-np.ones((M, 1))) * rc * rc
    base_l2 = ((one + b_c) * ((one - b_c) * (one - b_c) - a_c * a_c)
               / (one - b_c)) + Tensor(np.full((M, 1), 1e-8))
    gain = base_l2.log().exp().reshape(M, 1)                   # 常数，不随 t 变
    Ha, Hb = hk * gain, hk2 * gain
    h = P["E"][tok]
    for l in range(nl):
        xp = B._ctx_write_inject(P, B._v4_pre(h, cfg), tok, cfg)
        p = f"L{l}."
        W1, W2, W3, W4 = (P[p + f"W{i}"] for i in range(1, 5))
        gate = (xp @ W1).sigmoid()
        u = (xp @ W2) * gate
        rho_t = _rho_sequence(P, gate, cfg, p)                 # (B,L,1)
        C = _cumulative(rho_t)                                 # (B,L,1)
        w = u / C                                              # (B,L,d)
        rho_bank, w_bank, _ = B._pole_bank(P, p, cfg)
        gp = B._pole_kernel(rho_bank, L)
        Hp = (Tensor(w_bank[:, None]) * gp).sum(axis=0).reshape(1, L)
        H_all = concat([Ha, Hb, Hp], axis=0)                   # (2M+1,L)
        W = w.transpose(0, 2, 1).reshape(1, Bsz * d, L)
        Y = conv(W, H_all, L)                                  # (2M+1,B*d,L)
        Cb = C.reshape(Bsz, L, 1, 1)
        y1 = (Y[:M].reshape(M, Bsz, d, L).transpose(1, 3, 0, 2)) * Cb
        y2 = (Y[M:2 * M].reshape(M, Bsz, d, L).transpose(1, 3, 0, 2)) * Cb
        hs = (B._coef_tensor(coef) * y1).sum(axis=2)           # (B,L,d)
        hp = ((Y[2 * M].reshape(1, Bsz, d, L).transpose(1, 3, 0, 2)) * Cb).sum(axis=2)
        X = (u if cfg.get("sgc_local_gate") else xp).transpose(1, 0, 2).reshape(L, Bsz * d)
        hl = (Tensor(S_loc) @ X).reshape(L, Bsz, d).transpose(1, 0, 2)
        ht = (hs + hp) @ W3 + hl @ W4
        if cfg.get("sgc_gate_skip"):
            ht = ht + float(cfg.get("sgc_skip_gain", 1.0)) * (u @ W4)
        h = h + ht
        h = B._v4_post(h, P, p)
    return B._rms_norm(h)


def arm_fn(P, tok, cfg):
    return mix_sgc_selective(P, tok, cfg) @ P["E"].T


def train(arm, seed, steps, cfg, cache=None, key=None, eval_seed=12345):
    """复用 best_calib_formal 的训练/评估口径（严格串行）。"""
    if cache is not None and key in cache:
        return cache[key]
    P = B.make_params(62, cfg["d"], cfg["n_layers"], seed)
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
    tok, tgt = CORPUS.eval_windows(cfg["n_eval"], cfg["eval_len"], eval_seed)
    out = arm(P, tok, cfg)
    z = out.data - out.data.max(-1, keepdims=True)
    e = np.exp(z); pr = e / e.sum(-1, keepdims=True)
    bi = np.arange(tok.shape[0])[:, None]; ti = np.arange(tok.shape[1])[None, :]
    per = -(np.log(pr[bi, ti, tgt] + 1e-12)).mean(axis=1) / math.log(2.0)
    r = dict(arm=arm.__name__ if hasattr(arm, "__name__") else str(arm),
             seed=seed, steps=steps, wall_s=round(wall, 2),
             per_step=round(wall / steps, 5),
             bpc=float(per.mean()), per_window=[float(x) for x in per])
    if cache is not None:
        cache[key] = r
        (OUT / "SELECTIVE_PROBE_CACHE.json").write_text(json.dumps(cache))
    return r


def main():
    import kernel_lr_probe as KP
    t_all = time.time()
    arms = dict(
        sgc_sel=lambda P, tok, cfg: arm_fn(P, tok, cfg),
        sgc_M2=lambda P, tok, cfg: BP.arm_fn(P, tok, cfg, 2),
        mamba=B.ARM_FN["mamba"],
        transformer=B.ARM_FN["transformer"])
    grid = [(1.0, 2), (2.0, 2), (4.0, 2), (2.0, 4), (0.5, 2)]
    print("=== 探路：200 步同步数，seed=3，lr=1e-2/warm=0.20 ===", flush=True)
    results = []
    for gs, M in grid:
        cfg = selective_cfg(200, gate_scale=gs, M=M)
        r = train(arms["sgc_sel"], 3, 200, cfg)
        r.update(gate_scale=gs, M=M)
        results.append(r)
        print(f"  gate={gs:<5} M={M}  bpc={r['bpc']:.4f}  "
              f"per_step={r['per_step']:.5f}s wall={r['wall_s']:.2f}s", flush=True)
    for nm in ("sgc_M2", "mamba", "transformer"):
        cfg = selective_cfg(200)
        r = train(arms[nm], 3, 200, cfg)
        r.update(arm=nm)
        results.append(r)
        print(f"  {nm:<14} bpc={r['bpc']:.4f}  per_step={r['per_step']:.5f}s "
              f"wall={r['wall_s']:.2f}s", flush=True)
    base = next(r for r in results if r.get("arm") == "sgc_M2")["bpc"]
    mamba = next(r for r in results if r.get("arm") == "mamba")
    best = min((r for r in results if "gate_scale" in r), key=lambda r: r["bpc"])
    P2 = (base - best["bpc"]) >= 0.03
    P3 = best["per_step"] <= mamba["per_step"] * 1.20
    print("=" * 60, flush=True)
    print(f"  base sgc_M2={base:.4f}  best sgc_sel={best['bpc']:.4f} "
          f"(gate={best['gate_scale']},M={best['M']})  mamba={mamba['bpc']:.4f}", flush=True)
    print(f"  improvement={base-best['bpc']:+.4f}  "
          f"cost ratio vs mamba={best['per_step']/mamba['per_step']:.3f}×", flush=True)
    print(f"  P2={bool(P2)} P3={bool(P3)}  (P1 机制对偶另跑)", flush=True)
    (OUT / "SELECTIVE_PROBE.json").write_text(json.dumps(dict(
        prereg=PREREG, results=results,
        gates=dict(P2=bool(P2), P3=bool(P3)),
        base_bpc=base, best=best, mamba=mamba,
        elapsed_s=round(time.time() - t_all, 1),
        boundaries=["tiny 规模 / corpus.txt / 纯 numpy 2 线程 CPU / 单 seed=3 探路",
                    "不进 ICML 200M 主表，不与既有各台冲抵；§9 不撤销",
                    "放弃 ρ 常数/严格 LTI，性质账见 PREREG"]),
        ensure_ascii=False, indent=2))
    print(f"DONE elapsed={time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
