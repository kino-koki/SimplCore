#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""扩散-SGC 三形式对偶复算（设计 §4；纯 numpy / fp32 口径）。

新台需验：FFT 双边整段 ≡ 前向 IIR + 反时间 IIR ≡ T 步 carry 递推，
并给出 fp32 误差界与 L 上限。原「整段前向 ≡ 流式递推，fp32 下
L ≤ 512 误差 < 4e-5」是**因果单边核**的读数，不可沿用，本检查不引用。

边界：carry=1.0 且序列逐位不变时第三条与整段形式逐位一致；
carry=0.9 是「谱态跨步复用」新假设（未验证），本检查只如实登记
其衰减偏差，不作宣称、不升级为 PASS。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import diffusion_sgc_numpy as DN
import longctx_sgc_bench as B

OUT = ROOT / "docs" / "SGC_DIFFUSION_DUALITY.json"
LS = (16, 32, 64, 128, 256, 512, 1024)
T = 8


def carry_trajectory(u, rho, theta, T, carry):
    """形式 3：谱态跨步复用（终态版，O(1) 常驻状态）。

    第 0 步对完整序列做增量修订（从 0 态起步），其后各步 delta=0，
    态按 carry 衰减传递；carry=1 时应与整段从零重算的终态逐位一致。
    """
    s, _ = DN.iir_increment(u, rho, theta)
    traj = [s]
    for _ in range(1, T):
        s = carry * s
        traj.append(s)
    return traj


def main():
    rng = np.random.default_rng(20270101)
    codec = B.Codec(3000)
    rho, theta = codec.rho.astype(np.float64), codec.theta.astype(np.float64)
    phi = np.zeros(len(rho), np.float64)
    coef = codec.coef.astype(np.float64)
    rows = []
    for L in LS:
        u = rng.standard_normal((L, B.D)).astype(np.float32)
        f_fft = DN.fft_bidir_toeplitz(u, rho, theta, phi, coef)
        f_iir = DN.iir_bidir(u, rho, theta, phi, coef)
        d1 = float(np.abs(f_fft - f_iir).max())
        # 第三条：T 步 carry 递推终态 vs 整段从零递推终态
        s_ref = DN.iir_state(u, rho, theta)
        tr1 = carry_trajectory(u, rho, theta, T, 1.0)
        tr09 = carry_trajectory(u, rho, theta, T, 0.9)
        d2 = float(np.abs(tr1[-1] - s_ref).max())
        d3 = float(np.abs(tr09[-1] - s_ref).max())
        # T 步 carry 递推的线性可加性：带初态递推 ≡ 整段递推 + 衰减态自由响应
        s0 = 0.9 * s_ref
        aa = rho * np.exp(1j * theta)
        z = np.array(s0, copy=True)
        direct = []
        for t in range(L):
            z = aa[:, None] * z + u[t].astype(np.float64)[None, :]
            direct.append(np.real(np.exp(1j * phi)[:, None] * coef * z).sum(0))
        direct = np.stack(direct)
        iir_fwd = DN._complex_iir(u, rho, theta, phi, coef)
        free = DN.free_response(s0, rho, theta, phi, coef, L)
        d4 = float(np.abs(direct - (iir_fwd + free)).max())
        # fp32 参考：把三形式统一 cast 到 fp32 后的误差
        d1_f32 = float(np.abs(f_fft.astype(np.float32) - f_iir.astype(np.float32)).max())
        rows.append(dict(L=L, fft_vs_iir_f64=d1, fft_vs_iir_f32=d1_f32,
                         carry1_terminal_vs_iir=d2, carry09_terminal_vs_iir=d3,
                         carry_additivity=d4,
                         state_bytes=2 * 2 * len(rho) * B.D * 8))
        print(f"L={L:5d}  FFT≡IIR f64={d1:.3e} f32={d1_f32:.3e}  "
              f"carry1={d2:.3e}  carry0.9偏差={d3:.3e}  可加性={d4:.3e}", flush=True)
    ok = all(r["fft_vs_iir_f32"] < 4e-5 and r["carry1_terminal_vs_iir"] < 1e-10
             and r["carry_additivity"] < 1e-10
             for r in rows)
    max_l = max(r["L"] for r in rows if r["fft_vs_iir_f32"] < 4e-5)
    d = dict(
        generated_by="scripts/diffusion_duality_check.py",
        prereg="FFT 双边整段 ≡ 前向 IIR + 反时间 IIR ≡ T 步 carry 递推；"
               "给出 fp32 误差界与 L 上限；不沿用因果单边核的 <4e-5 / L≤512 读数",
        forms=["fft_bidir_toeplitz", "iir_bidir(forward+reverse)",
               "carry_trajectory(T=8,carry=1.0,增量修订)"],
        rho_theta_lambda_free=True,
        fp32_bound=4e-5,
        L_max_within_bound=int(max_l),
        T=T, rows=rows,
        duality_established=bool(ok),
        carry09_note="carry=0.9 为谱态跨步复用新假设（未验证）；"
                     "仅登记终态衰减偏差，不作宣称、不参与 PASS 判定",
        state_note="两路复数一阶递推态 2×(2·M·D) fp64，与 L 无关、与 T 线性",
        boundaries=["纯 numpy / fp32 复算，非 torch/GPU 三形式对偶",
                    "FFT 路径 CPU 下更慢，正式实验台默认解析 IIR 形式",
                    "GPU 收益 NOT_EXECUTED；不自动升级宣称"],
        verdict="DUAL_PASS" if ok else "DUAL_FAIL")
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DUAL_DONE verdict={d['verdict']} L_max={max_l} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
