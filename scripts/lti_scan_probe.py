#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 E 原型：常数系数 LTI 关联扫描（A 与 t 无关 ⇒ A^k 解析预计算）。

仓库轴 7 给 Mamba 补了 Hillis-Steele associative scan（LTV，α_t 输入依赖），
却从未给 SGC 补对称实现。SGC 的二阶 IIR 是 LTV scan 的 LTI 特例：
A_t = A 常数 ⇒ A^k 与 n 无关、可解析闭式预计算，组合步只需标量乘加，
无 O(L²) Toeplitz matmul、无复数 FFT、无 17 份 U 复制。

先做纯 numpy 前向原型：与 _toeplitz_conv 逐位对偶 + 壁钟，判断值不值得落地。
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import production_train_bench as B
from np_autograd import Tensor, concat


def hk_analytic(rho, theta, N):
    n = np.arange(N, dtype=np.float64)[None, :]
    return rho ** n * np.sin((n + 1) * theta) / np.sin(theta)


def lti_scan_np(u, rho, theta, gain, rho_bank, w_bank, L):
    """u (Q,L) → Y (2M+1,Q,L)，与 _toeplitz_conv(U,H_all,L) 逐位等价。

    rho,theta,gain: (M,1); rho_bank: (Kp,1); w_bank: (Kp,)
    """
    M = rho.shape[0]
    Qn = u.shape[0]
    K = 1 << (L - 1).bit_length()          # >= L 的最小 2 次幂
    b = -rho ** 2
    h = hk_analytic(rho, theta, K + 1)     # (M,K+1)，h[-1] 用不到
    # ---- 二阶 IIR 关联扫描：Q[m,q,n,:] = 状态贡献 [c_n, c_{n-1}] ----
    Q = np.zeros((M, Qn, L, 2))
    Q[..., 0] = u[None, :, :]              # q^{(1)}_n = [u_n, 0]
    k = 1
    while k < L:
        # A^k = [[h_k, b*h_{k-1}], [h_{k-1}, b*h_{k-2}]]（常数，解析闭式）
        hk = h[:, k:k + 1]
        hk1 = h[:, k - 1:k]
        hk2 = h[:, k - 2:k - 1] if k >= 2 else np.zeros((M, 1))
        Ak = np.stack([np.concatenate([hk, b * hk1], axis=1),
                       np.concatenate([hk1, b * hk2], axis=1)], axis=1)  # (M,2,2)
        Qn2 = Q.copy()
        # Qnew[:, :, k:, i] = Q[:, :, k:, i] + Σ_j Ak[m,i,j] * Q[:, :, :L-k, j]
        Qn2[:, :, k:, :] += np.einsum('mij,mqnj->mqni', Ak, Q[:, :, :L - k, :])
        Q = Qn2
        k *= 2
    y1 = gain[:, None] * Q[..., 0]                       # (M,Q,L)
    y2 = np.zeros_like(y1)
    y2[..., 1:] = gain[:, None] * Q[..., :-1, 0]        # hk2 = shift(hk)
    # ---- 实极点基组：一阶 IIR 关联扫描 ----
    Kp = rho_bank.shape[0]
    R = np.zeros((Kp, Qn, L))
    R[:] = ((1 - rho_bank)[:, None] * u[None, :, :])
    k = 1
    while k < L:
        rk = rho_bank ** k                                # (Kp,1) 常数
        R[:, :, k:] += rk[:, None] * R[:, :, :L - k]
        k *= 2
    yp = (w_bank[:, None, None] * R).sum(axis=0)[None]    # (1,Q,L)
    return np.concatenate([y1, y2, yp], axis=0)


def lti_scan_np_fast(u, rho, theta, gain, rho_bank, w_bank, L):
    """优化版：状态两维拆成两个 3 维数组，纯切片乘加，无 einsum / 4 维张量。"""
    M = rho.shape[0]
    Qn = u.shape[0]
    K = 1 << (L - 1).bit_length()
    b = -rho ** 2
    h = hk_analytic(rho, theta, K + 1)
    q0 = np.broadcast_to(u[None, :, :], (M, Qn, L)).copy()
    q1 = np.zeros((M, Qn, L))
    k = 1
    while k < L:
        hk = h[:, k]
        hk1 = h[:, k - 1]
        hk2 = h[:, k - 2] if k >= 2 else np.zeros(M)
        bb = b.ravel()
        A00, A01 = hk, bb * hk1
        A10, A11 = hk1, bb * hk2
        s0 = q0[:, :, :L - k].copy()
        s1 = q1[:, :, :L - k].copy()
        q0[:, :, k:] += A00[:, None, None] * s0 + A01[:, None, None] * s1
        q1[:, :, k:] += A10[:, None, None] * s0 + A11[:, None, None] * s1
        k *= 2
    y1 = gain[:, None] * q0
    y2 = np.zeros_like(y1)
    y2[:, :, 1:] = gain[:, None] * q0[:, :, :-1]
    Kp = rho_bank.shape[0]
    R = (1 - rho_bank)[:, None] * u[None, :, :]
    R = np.broadcast_to(R, (Kp, Qn, L)).copy()
    k = 1
    while k < L:
        rk = (rho_bank ** k).ravel()
        R[:, :, k:] += rk[:, None, None] * R[:, :, :L - k].copy()
        k *= 2
    yp = (w_bank[:, None, None] * R).sum(axis=0)[None]
    return np.concatenate([y1, y2, yp], axis=0)


def reference(P, tok, cfg):
    """融合版 _toeplitz_conv 的 H_all 与 U（直接取仓库代码路径的中间量）。"""
    # 复用仓库落地实现，抓出 conv 输入：临时替换 _toeplitz_conv 记录参数
    import production_train_bench as B
    rec = {}
    orig = B._toeplitz_conv

    def spy(U, h, L):
        rec['U'] = U.data.copy(); rec['h'] = h.data.copy(); rec['L'] = L
        return orig(U, h, L)
    B._toeplitz_conv = spy
    try:
        out = B.ARM_FN['sgc'](P, tok, cfg).data
    finally:
        B._toeplitz_conv = orig
    return out, rec


def build_knobs(P, p, cfg):
    M = 8
    _rl = P[p + 'logit_rho']
    rho = (1 / (1 + np.exp(-_rl.data.reshape(M, 1))))
    theta = P[p + 'theta'].data.reshape(M, 1)
    a = 2 * np.cos(theta) * rho
    b = -np.ones((M, 1)) * rho * rho
    one = np.ones((M, 1))
    base_l2 = ((one + b) * ((one - b) * (one - b) - a * a) / (one - b)) + 1e-8
    pw = float(cfg.get('sgc_gain_power', 1.0))
    gain = (base_l2 ** pw)
    # _balanced_coef 需要 rho Tensor，这里只要 gain；极点 bank 固定
    bank = np.array(B.POLE_BANK)[:, None]
    w = (np.arange(bank.shape[0], dtype=float) + 1.0) ** -0.5
    w = w / w.sum()
    return rho, theta, gain, bank, w


def main():
    c = B.Corpus(ROOT / 'corpus.txt', 62)
    rng = np.random.default_rng(7)
    tok, _ = c.batch(rng, 128, 8)
    P = B.make_params(62, 64, 2, 0)
    cfg = dict(B.DEFAULT)
    cfg.update(dict(V=62, d=64, n_layers=1, seq=128, batch=8, steps=5,
                    lr=3e-3, warmup=1, n_eval=36, eval_len=128,
                    arch_v4=True, sgc_analytic_norm=True, sgc_norm_power=1.0,
                    sgc_gain_mode='l2', sgc_gain_power=1.0,
                    sgc_read_balance=True, sgc_gate_skip=True,
                    sgc_fft_train=True, sgc_kernel_path='toeplitz',
                    sgc_kernel_fuse=True))
    out, rec = reference(P, tok, cfg)
    print('captured U', rec['U'].shape, 'H_all', rec['h'].shape, 'L', rec['L'])
    rho, theta, gain, bank, w = build_knobs(P, 'L0.', cfg)
    print('rho', rho.ravel().round(4), 'gain', gain.ravel().round(4))
    U = rec['U']; H = rec['h']; L = rec['L']
    # 参考卷积输出
    Yref = B._toeplitz_conv(Tensor(U), Tensor(H), L).data
    # scan 原型
    t0 = time.time()
    Ys = lti_scan_np(U[0], rho, theta, gain, bank, w, L)
    t_scan = time.time() - t0
    t0 = time.time()
    for _ in range(3):
        B._toeplitz_conv(Tensor(U), Tensor(H), L)
    t_conv = (time.time() - t0) / 3
    d = float(np.abs(Ys - Yref).max())
    print(f'MAX_DIFF scan vs toeplitz = {d:.6e}')
    print(f'wall: toeplitz {t_conv:.5f}s  scan {t_scan:.5f}s  ratio {t_conv/t_scan:.3f}x')
    # 多次稳定计时
    t0 = time.time()
    for _ in range(5):
        lti_scan_np(U[0], rho, theta, gain, bank, w, L)
    t_scan5 = (time.time() - t0) / 5
    print(f'stable: toeplitz {t_conv:.5f}s  scan {t_scan5:.5f}s  ratio {t_conv/t_scan5:.3f}x')
    # 优化版（排除 einsum / 4 维张量的实现偷懒）
    Yf = lti_scan_np_fast(U[0], rho, theta, gain, bank, w, L)
    df = float(np.abs(Yf - Yref).max())
    t0 = time.time()
    for _ in range(5):
        lti_scan_np_fast(U[0], rho, theta, gain, bank, w, L)
    t_fast = (time.time() - t0) / 5
    print(f'fast: max_diff {df:.6e}  toeplitz {t_conv:.5f}s  scan_fast {t_fast:.5f}s  ratio {t_conv/t_fast:.3f}x')
    return dict(max_diff=d, max_diff_fast=df, wall_toeplitz=t_conv,
                wall_scan=t_scan5, wall_scan_fast=t_fast,
                speedup_fast=t_conv / t_fast)


if __name__ == '__main__':
    main()
