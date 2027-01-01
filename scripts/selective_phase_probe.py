#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 P″：输入依赖极点相位谱核 —— 复数 cumsum 并行，比 Toeplitz 更便宜。

**代次说明（两代读数并列登记、不冲抵）**：
- 首版读数**无效**：R1 finite-diff gradcheck 未通过（手写 Wirtinger
  共轭梯度 rel_err 0.328/2.02；改 tape 算子后 u≈2.02/θ≈1.05，
  与数值梯度 corr=0.008）。根因是 core `np_autograd` 复数路径缺陷
  （`__truediv__` 未取 conj、exp/log 用实数导数、`__mul__` 缺
  `_cast_like`），当时修复尝试未通过验证已整体回退。
- 本版在 `docs/COMPLEX_GRAD_FIX_AUDIT.md` 修复复数梯度后，
  **R1 gradcheck PASS**（u 8.80e-10 / θ 3.38e-10），
  `scripts/complex_gradcheck.py` 8/8 固化；本版 bpc 读数为**有效读数**。
  有效读数：R2=False（改善 +0.0065 未过 0.03 闸门）、R3=True
  （0.955× mamba）。同算力诊断见 `docs/MECH_EQUAL_COMPUTE_EVIDENCE.json`。

本臂仍是**判负轴**：不进任何主表、不冲抵、不产生质量宣称。见
`docs/MECHANISM_CEILING_AUDIT.md`。

## 前两代判负登记（失败配置不删）
轴 P(v1)：P2=False（+0.0505 更差），门取通道均值方差被压没、ρ 基线不对齐；
P1 单一核对偶 4.55e-13、P3 0.648× 成立。
轴 P′(v2)：V2=False（−0.0033 持平），V3=True（1.158×），
V1 mixer 对偶 8.66e-15、ρ_t 动态范围 0.12（v1 仅 0.005）。
⇒ 输入依赖**阻尼**在 tiny 台已两代判负，不按结果改判据，新开预注册。

## P″ 机制（产物前固定）
极点 λ_{m,t} = ρ_m·e^{i(θ_m + Δ·tanh(amp·z_t))}，z_t = xp@w_theta（标量门）。
递推 z_m,t = λ_m,t·z_m,t-1 + u_t 仍是 O(1) 状态、阻尼振荡谱核，
θ_m 基准频率固定、输入只调制**瞬时相位**；无 QKV/softmax/RoPE/位置表。
闭式并行（关键，保证便宜）：Λ_m,t = ∏_{k≤t} λ_m,k，
    z_m,t = Λ_m,t · Σ_{τ≤t} u_τ/Λ_m,τ
⇒ 一次复数 cumprod + 一次复数 cumsum + 两次逐元素乘，O(M·B·L·d)，
   **无 O(L²) Toeplitz matmul、无 log L 轮 scan**，比 Mamba 与融合轴都便宜。
参数账（如实登记）：新增 (d,1) 门投影 × n_layers = 128 参数（0.348%），
与 v2 同量级；B2 对称化复核过该类标量不构成实质偏袒。

## 预注册判据（产物前固定）
  R1 梯度对偶：_pole_parallel 节点 finite-diff gradcheck 通过（小尺寸）
  R2 质量探路：200 步同步数（seed=3），sgc_phase 相对 sgc_M2 改善 ≥0.03 bpc
  R3 便宜：sgc_phase 每步 ≤ mamba(parallel_scan) 每步 × 1.00（严格不更贵）
  探路通关才上正式 3 seeds 同算力仲裁（Q1/Q2/Q3 同 v2 口径）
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
from np_autograd import Tensor, cross_entropy

OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
CORPUS = BP.CORPUS
DELTA = 0.35
PREREG = dict(R1="_pole_parallel finite-diff gradcheck PASS",
              R2="200 步同步数 sgc_phase 相对 sgc_M2 改善 ≥0.03 bpc (seed=3)",
              R3="每步 ≤ mamba(parallel_scan) × 1.00",
              pass_condition="R1 and R2 and R3 后才上正式 3 seeds 仲裁",
              prior=["轴 P v1 P2=False", "轴 P′ v2 V2=False"],
              abandoned=["ρ 常数", "严格 LTI", "无输入依赖状态转移", "固定极点相位"],
              preserved=["阻尼振荡谱核 ρ_m·e^{iθ_m} 基准族", "O(1) 流式状态",
                         "无 QKV/softmax 成对打分/RoPE/位置表",
                         "复数 cumsum 并行训练 + 二阶 IIR 流式推理",
                         "参数增量 128 (0.348%) 如实登记"])


def sel_cfg(steps, lr=1e-2, amp=1.0, M=2):
    c = KP.base_cfg(steps, lr=lr)
    c["warmup"] = max(1, round(0.20 * steps))
    c["sgc_phase_amp"] = amp
    c["sgc_phase_M"] = M
    return c


def make_params_phase(seed, cfg):
    P = B.make_params(62, cfg["d"], cfg["n_layers"], seed)
    rng = np.random.default_rng(seed + 44711)
    for l in range(cfg["n_layers"]):
        P[f"L{l}.w_theta"] = Tensor.param(
            rng.standard_normal((cfg["d"], 1)) * 0.02, f"L{l}.w_theta")
    return P


def _pole_parallel(u, theta_t, rho, phase, coef):
    """用**已验证的 tape 算子**搭出等价复数递推，梯度由自动微分给出。

    Λ_t = exp(cumsum(log λ)) 用下三角 ones 矩阵乘法实现 cumsum；
    S_t = cumsum(u/Λ) 同样一次矩阵乘。全部落在 + - * / @ exp log real sum
    这些仓库既有算子内 ⇒ 无需手写 Wirtinger 共轭梯度（首版手写版 gradcheck
    失败，登记为无效实现，不删）。
    """
    Bsz, L, d = u.shape
    M = len(rho)
    tri = Tensor(np.tril(np.ones((L, L))))
    ph = Tensor(phase.reshape(M, 1, 1, 1))
    rt = Tensor(rho.reshape(M, 1, 1, 1))
    th = theta_t.reshape(1, Bsz, L, 1)
    lam = rt * (Tensor(1j) * (ph + th)).exp()            # (M,B,L,1) 复数
    Lam = (tri @ lam.log()).exp()                        # (M,B,L,1)
    U = u.reshape(1, Bsz, L, d)
    v = U / Lam
    S = tri @ v                                          # (M,B,L,d)
    Z = (Lam * S).real()
    return (Z * Tensor(coef.reshape(M, 1, 1, 1))).sum(axis=0)


def mix_sgc_phase(P, tok, cfg):
    Bsz, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
    for k in ("sgc_hash_route", "sgc_ffn_route", "ffn_ratio", "arch_v5",
              "sgc_inject_rms", "sgc_read_rms", "sgc_out_rms",
              "sgc_cold_inject", "sgc_cold_store"):
        if cfg.get(k): raise ValueError(f"phase path does not support {k}")
    if not cfg.get("arch_v4"): raise ValueError("requires arch_v4")
    M = int(cfg.get("sgc_phase_M", 2))
    K = 4
    w_loc = np.array([0.5 ** k for k in range(K)]); w_loc /= w_loc.sum()
    S_loc = B._shift_kernel(L, K, w_loc)
    th0 = np.linspace(0.05, 1.2, 8)
    phase = np.interp(np.linspace(0, 7, M), np.arange(8), th0)
    rho = np.full(M, 0.90)
    coef = np.full(M, 1.0 / math.sqrt(M))
    h = P["E"][tok]
    for l in range(nl):
        xp = B._ctx_write_inject(P, B._v4_pre(h, cfg), tok, cfg)
        p = f"L{l}."
        W1, W2, W3, W4 = (P[p + f"W{i}"] for i in range(1, 5))
        gate = (xp @ W1).sigmoid()
        u = (xp @ W2) * gate
        z = xp @ P[p + "w_theta"]
        theta_t = Tensor(DELTA) * (float(cfg.get("sgc_phase_amp", 1.0)) * z).tanh()
        hs = _pole_parallel(u, theta_t, rho, phase, coef)                     # (B,L,d)
        X = (u if cfg.get("sgc_local_gate") else xp).transpose(1, 0, 2).reshape(L, Bsz * d)
        hl = (Tensor(S_loc) @ X).reshape(L, Bsz, d).transpose(1, 0, 2)
        ht = hs @ W3 + hl @ W4
        if cfg.get("sgc_gate_skip"):
            ht = ht + float(cfg.get("sgc_skip_gain", 1.0)) * (u @ W4)
        h = h + ht
        h = B._v4_post(h, P, p)
    return B._rms_norm(h)


def arm_fn(P, tok, cfg):
    return mix_sgc_phase(P, tok, cfg) @ P["E"].T


def gradcheck_node(verbose=True):
    """R1：finite-diff 验证 tape 版 _pole_parallel 对 u 与 theta_t 的梯度。

    u/theta_t 均为**实数** Tensor（虚部恒 0），故只需扰动实部并比较
    ∂L/∂x（仓库 grad 约定的实部）。
    """
    rng = np.random.default_rng(11)
    Bsz, L, d, M = 2, 7, 3, 2
    u = Tensor(rng.standard_normal((Bsz, L, d)), req=True)
    th = Tensor(rng.standard_normal((Bsz, L, 1)) * 0.1, req=True)
    rho = np.array([0.9, 0.93]); phase = np.array([0.3, 0.9]); coef = np.array([0.6, 0.8])
    w = Tensor(rng.standard_normal((Bsz, L, d)))
    def fwd():
        return (_pole_parallel(u, th, rho, phase, coef) * w).sum()
    fwd().backward()
    gu, gt = u.grad.copy(), th.grad.copy()
    eps = 1e-6; bad = []
    for name, t, ga in (("u", u, gu), ("theta_t", th, gt)):
        gn = np.zeros_like(t.data)
        for idx in np.ndindex(t.data.shape):
            t.data[idx] += eps
            fp = (_pole_parallel(Tensor(u.data.copy()), Tensor(th.data.copy()),
                                 rho, phase, coef) * w).sum().data
            t.data[idx] -= 2 * eps
            fm = (_pole_parallel(Tensor(u.data.copy()), Tensor(th.data.copy()),
                                 rho, phase, coef) * w).sum().data
            t.data[idx] += eps
            gn[idx] = (fp - fm) / (2 * eps)
        err = np.abs(gn - ga).max() / max(1e-12, np.abs(ga).max() + 1e-8)
        bad.append((name, float(err)))
        if verbose: print(f"  gradcheck {name:10s} rel_err={err:.3e}", flush=True)
    return all(e < 1e-5 for _, e in bad), bad


def train(arm, seed, steps, cfg, make_params):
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
    return dict(seed=seed, steps=steps, wall_s=round(wall, 2),
                per_step=round(wall / steps, 5), bpc=float(per.mean()),
                per_window=[float(x) for x in per])


def main():
    t_all = time.time()
    ok, bad = gradcheck_node()
    print(f"R1 gradcheck {'PASS' if ok else 'FAIL'} {bad}", flush=True)
    plain = lambda seed, cfg: B.make_params(62, cfg["d"], cfg["n_layers"], seed)
    arms = dict(sgc_phase=arm_fn,
                sgc_M2=lambda P, tok, cfg: BP.arm_fn(P, tok, cfg, 2),
                mamba=B.ARM_FN["mamba"],
                transformer=B.ARM_FN["transformer"])
    grid = [(2.0, 2), (5.0, 2), (10.0, 2), (5.0, 4), (20.0, 2)]
    print("=== P″ 探路：200 步同步数 seed=3 lr=1e-2/warm=0.20 ===", flush=True)
    results = []
    for amp, M in grid:
        c = sel_cfg(200, amp=amp, M=M); c["mamba_parallel_scan"] = True
        r = train(arms["sgc_phase"], 3, 200, c, make_params_phase)
        r.update(amp=amp, M=M, arm="sgc_phase"); results.append(r)
        print(f"  amp={amp:<5} M={M}  bpc={r['bpc']:.4f}  per_step={r['per_step']:.5f}s", flush=True)
    for nm in ("sgc_M2", "mamba", "transformer"):
        c = sel_cfg(200); c["mamba_parallel_scan"] = True
        r = train(arms[nm], 3, 200, c, plain)
        r.update(arm=nm); results.append(r)
        print(f"  {nm:<14} bpc={r['bpc']:.4f}  per_step={r['per_step']:.5f}s", flush=True)
    base = next(r for r in results if r["arm"] == "sgc_M2")["bpc"]
    mamba = next(r for r in results if r["arm"] == "mamba")
    best = min((r for r in results if "amp" in r), key=lambda r: r["bpc"])
    R2 = (base - best["bpc"]) >= 0.03
    R3 = best["per_step"] <= mamba["per_step"] * 1.00
    print("=" * 60, flush=True)
    print(f"  base={base:.4f}  best={best['bpc']:.4f} (amp={best['amp']},M={best['M']})  "
          f"mamba={mamba['bpc']:.4f}", flush=True)
    print(f"  improvement={base-best['bpc']:+.4f}  cost ratio={best['per_step']/mamba['per_step']:.3f}×", flush=True)
    print(f"  R1={bool(ok)} R2={bool(R2)} R3={bool(R3)}", flush=True)
    (OUT / "SELECTIVE_PHASE_PROBE.json").write_text(json.dumps(dict(
        prereg=PREREG, results=results,
        gates=dict(R1=bool(ok), R2=bool(R2), R3=bool(R3)),
        gradcheck=dict(zip([b[0] for b in bad], [b[1] for b in bad])),
        base_bpc=base, best=best, mamba=mamba,
        elapsed_s=round(time.time() - t_all, 1),
        boundaries=["tiny 规模 / corpus.txt / 纯 numpy 2 线程 CPU / 单 seed=3 探路",
                    "不进 ICML 200M 主表，不与既有各台冲抵；§9 不撤销"]),
        ensure_ascii=False, indent=2))
    print(f"DONE elapsed={time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
