# Copyright 2026 (C) kino-koki
# -*- coding: utf-8 -*-
"""折叠/触发主张的数学自检（纯 numpy，**不是主判据、不是质量宣称**）。

对应 docs/SGC_DIFFUSION_FOLD_AND_GATE_PREREG.md 的 C1 / C2 / C4：

* 纯度守卫 ⇒ ρ/θ/a/φ 构造期常数 ⇒ 双边谱读出 A 是 LTI 线性算子；
* 三形式对偶 ⇒ 一次双边 IIR 即给出全局双向信息（DUAL_PASS, 误差 0）；
* T 步线性迭代 `cur_{k+1} = β·A(cur_k) + (1−β)u` 的不动点满足
  `x* = (I − βA)^{-1}(1−β)u`；A 为 M 个一阶复极点的有理谱 ⇒
  `(I − βA)^{-1}` 仍可用 M 阶状态空间作用，与 T 无关、与 L 线性。

自检只回答「折叠在数值上是否等价于迭代、复杂度前提是否成立」，
不回答「模型是否更强 / 是否更便宜」。后者见预注册 §5 主判据。
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

BOUND = 4e-05  # 沿用 docs/SGC_DIFFUSION_DUALITY.json 的 fp32_bound


def pole_params(num_bases: int):
    """与 simplcore/core/arch/sgc_diffusion.py 的构造期常数逐位对齐。"""
    idx = np.arange(num_bases, dtype=np.float64)
    rho = 1.0 - 0.1 * (idx + 1.0) / num_bases
    theta = 0.05 + 1.15 * idx / num_bases
    phi = np.zeros(num_bases)
    a = np.ones(num_bases) / np.sqrt(num_bases)
    return rho, theta, phi, a


def dense_kernel(L: int, rho, theta, phi, a):
    """双边谱核稠密矩阵：前向 IIR + 反时间 IIR − k0·u（对齐 arch 的 spectral_readout）。

    F 为下三角、F^T 为上三角，二者对角 c(0)=k0 重复计一次，
    故 F + F^T − k0·I 恰等于以 |t−s| 构造的对称 Toeplitz（对角只计一次）。
    """
    d = np.abs(np.subtract.outer(np.arange(L), np.arange(L)))
    K = np.zeros((L, L), dtype=np.float64)
    for m in range(len(rho)):
        K += a[m] * (rho[m] ** d) * np.cos(theta[m] * d + phi[m])
    return K


def state_space_action(u, rho, theta, phi, a, scale=1.0):
    """M 阶状态空间作用 A(u)，与稠密矩阵同构但 O(M·L)、常驻状态与 L 无关。"""
    L = u.shape[0]
    M = len(rho)
    alpha = rho * np.exp(1j * theta)
    zf = np.zeros(M, dtype=np.complex128)
    zb = np.zeros(M, dtype=np.complex128)
    fwd = np.empty(L, dtype=np.float64)
    bwd = np.empty(L, dtype=np.float64)
    for t in range(L):
        zf = alpha * zf + u[t]
        fwd[t] = np.real((a * np.exp(1j * phi) * zf).sum())
    for t in range(L - 1, -1, -1):
        zb = alpha * zb + u[t]
        bwd[t] = np.real((a * np.exp(1j * phi) * zb).sum())
    k0 = float((a * np.cos(phi)).sum())
    return (fwd + bwd - k0 * u) / scale


def trajectory(u, rho, theta, phi, a, steps: int, beta: float, carry: float, scale=1.0):
    """T 步线性化迭代；carry 类比 arch 的 diffusion_carry（跨步谱态衰减）。

    scale 为谱半径归一因子，保证 β·A 收缩（不动点迭代的收敛前提）。
    """
    cur = u.copy()
    for _ in range(steps):
        cur = beta * carry * state_space_action(cur, rho, theta, phi, a, scale) + (1.0 - beta) * u
    return cur


def fixed_point_dense(u, K, beta: float):
    """不动点 x* = (I − βK)^{-1}(1−β)u；仅用于小 L 数值对照，不作实现主张。"""
    L = u.shape[0]
    return np.linalg.solve(np.eye(L) - beta * K, (1.0 - beta) * u)


def neumann_series_dense(u, K, beta: float, steps: int):
    """Σ_{j=0}^{T−1}(βK)^j (1−β)u + (βK)^T u 的截断级数形式。"""
    cur = u.copy()
    acc = np.zeros_like(u)
    for _ in range(steps):
        acc += cur
        cur = beta * (K @ cur)
    return (1.0 - beta) * acc + cur


def run(args):
    rho, theta, phi, a = pole_params(args.bases)
    rng = np.random.default_rng(args.seed)
    rows = []
    for L in args.lengths:
        u = rng.standard_normal(L)
        K = dense_kernel(L, rho, theta, phi, a)
        scale = float(np.max(np.abs(np.linalg.eigvalsh(K))))
        A = K / scale
        ss = state_space_action(u, rho, theta, phi, a, scale)
        dense = A @ u
        e_ss = float(np.max(np.abs(ss - dense)))
        xstar = fixed_point_dense(u, A, args.beta)
        e_series = float(np.max(np.abs(neumann_series_dense(u, A, args.beta, args.steps) - xstar)))
        traj = {}
        for T in (args.steps, args.steps * 8):
            t = trajectory(u, rho, theta, phi, a, T, args.beta, 1.0, scale)
            traj[str(T)] = float(np.max(np.abs(t - xstar)))
        decay = float(np.max(np.abs(
            trajectory(u, rho, theta, phi, a, args.steps, args.beta, 0.9, scale) - xstar)))
        rows.append(dict(
            L=L,
            state_space_vs_dense=e_ss,
            within_bound=bool(e_ss <= BOUND),
            truncated_series_vs_fixed_point=e_series,
            trajectory_vs_fixed_point=traj,
            carry09_vs_fixed_point=decay,
            state_bytes=int(2 * args.bases * 16),  # 两路复数一阶态, M×D, D=1 标量通道, complex128
        ))
    return dict(
        kind="math_selfcheck",
        not_main_criterion=True,
        generated_by="scripts/diffusion_fold_gate_probe.py",
        prereg="docs/SGC_DIFFUSION_FOLD_AND_GATE_PREREG.md",
        claims_checked=["C1_purity_as_linearity", "C2_duality_as_free_bidirectional", "C4_spectral_gap_premise"],
        boundaries=[
            "纯 numpy / fp64 数学自检，非 torch/GPU 运行时对偶",
            "(I−βA)^{-1} 的稠密求解为 O(L^3)；便宜结论依赖 C4 有理谱/低秩实现成立",
            "非主判据、非质量宣称、不参与预注册 §5 判定",
            "carry=0.9 仍为未验证假设，仅登记偏差",
        ],
        params=dict(bases=args.bases, beta=args.beta, steps=args.steps,
                    lengths=args.lengths, seed=args.seed, bound=BOUND),
        rows=rows,
        all_within_bound=all(r["within_bound"] for r in rows),
        state_space_complexity="O(M·L), M=构造期常数, 与 L 无关; 与 T 无关",
        dense_complexity="O(L^2) 作用 / O(L^3) 稠密不动点求解",
    )


def main():
    p = argparse.ArgumentParser(description="折叠/触发主张的数学自检（非主判据）")
    p.add_argument("--bases", type=int, default=16)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--seed", type=int, default=20270102)
    p.add_argument("--lengths", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    p.add_argument("--out", default="docs/SGC_DIFFUSION_FOLD_GATE_SELFCHECK.json")
    args = p.parse_args()
    result = run(args)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("math_selfcheck:", "ALL_WITHIN_BOUND" if result["all_within_bound"] else "OUT_OF_BOUND")
    for r in result["rows"]:
        print("  L=%-5d ss_vs_dense=%.3e  traj->x*: %s  carry09=%.3e" % (
            r["L"], r["state_space_vs_dense"],
            ", ".join("%s:%.3e" % (k, v) for k, v in r["trajectory_vs_fixed_point"].items()),
            r["carry09_vs_fixed_point"]))
    print("evidence:", args.out)


if __name__ == "__main__":
    main()
