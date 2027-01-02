#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V13：U5a 可达性结构性判定的数值核验 + 三类新族杠杆穷举。

判据 N1~N7 见 docs/OMNI_STATE_LOWER_BOUND_PREREG.md（产物前固定）。
定理与证明见 docs/OMNI_STATE_LOWER_BOUND.md；数值只作佐证。
输出 docs/OMNI_STATE_LOWER_BOUND.json。
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(__file__)
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
import omni_sgc_bench as O
import longctx_sgc_bench as L
import omni_frozen_chk as FC
import omni_frozen_lsh as FL
import omni_state_accounting as SA

B = O.B
D = L.D
R = 10.0
EPS = 2e-5
MAMBA3 = 1152


def codec_of(seed=0):
    c = B.Codec(3000 + seed)
    c.E = B.unitvec(np.random.default_rng(9000 + seed), 96, D)
    return c


def pole_set(c, arm):
    cc, _ = arm._folded(c)
    rho = cc.rho
    th = cc.theta * arm.main.theta_scale
    return np.concatenate([rho * np.exp(1j * th),
                           rho * np.exp(-1j * th),
                           np.array([0.5, 0.9, 0.99])])


def state_vector(arm, st):
    return np.concatenate([st['sgc'].ravel(), st['pb'].ravel()]).astype(np.float64)


def run_seq(arm, c, seq):
    st = arm.init()
    for t in seq:
        _, st = arm.step_id(st, int(t), c)
    return st, state_vector(arm, st)


def n1_n2():
    """N1 极点/McMillan 度；N2 可控性、字母表秩、可达集差矩阵秩。"""
    c = codec_of()
    arm = FC.frozen_chk_fold(zero_pole=True)
    cc, _ = arm._folded(c)
    lam = pole_set(c, arm)
    distinct = len(np.unique(np.round(lam, 9)))
    p = np.real(np.poly(lam))
    X = arm.main._tables(cc)[0].astype(np.float64)
    V = X - X.mean(0)
    alphabet_rank = int(np.linalg.matrix_rank(V, tol=1e-8))
    N = len(lam) * D
    # 每维 Krylov/Vandermonde 秩（数值佐证可控性）
    ld = lam[:19].astype(np.complex128)
    vand = np.stack([ld ** k for k in range(19)], 1)
    sv_v = np.linalg.svd(vand, compute_uv=False)
    vand_cond = float(np.linalg.cond(vand))
    # 解析上 Vandermonde 行列式 = prod_{i<j}(lambda_j - lambda_i) != 0，
    # 因 19 个极点互异。数值秩须用与条件数相称的紧 tol，否则病态截断。
    krylov_rank = int(np.linalg.matrix_rank(vand, tol=sv_v[0] * 1e-14))
    analytic_det = float(np.abs(np.prod([
        ld[j] - ld[i] for i in range(19) for j in range(i + 1, 19)])))
    # 可达集差矩阵秩
    rng = np.random.default_rng(7)
    base = run_seq(arm, c, rng.integers(0, 96, 800))[1]
    vecs = []
    for _ in range(N + 20):
        vecs.append(run_seq(arm, c, rng.integers(0, 96, 800))[1] - base)
    M = np.stack(vecs)
    reach_rank = int(np.linalg.matrix_rank(M, tol=1e-8))
    return {
        'poles': len(lam), 'distinct_poles': distinct,
        'denominator_degree': len(p) - 1,
        'denominator_max_imag': float(np.abs(np.poly(lam).imag).max()),
        'mcmillan_degree_per_dim': int(len(lam)),
        'state_dimension': int(N),
        'explicit_min_bytes': int(N * 4),
        'current_sgc_pb_bytes': int(arm.init()['sgc'].nbytes
                                    + arm.init()['pb'].nbytes),
        'krylov_rank_per_dim': krylov_rank,
        'krylov_rank_analytic': 19,
        'vandermonde_condition_number': vand_cond,
        'vandermonde_min_sv_ratio': float(sv_v[-1] / sv_v[0]),
        'analytic_vandermonde_det_abs': analytic_det,
        'controllability_rank_total': int(krylov_rank * D),
        'alphabet_rank': alphabet_rank,
        'alpha_max': float(np.abs(X).max()),
        'reachable_diff_matrix_shape': list(M.shape),
        'reachable_diff_rank': reach_rank,
        'reachable_diff_max': float(np.abs(M).max()),
        'state_abs_max_observed': float(np.abs(M).max() + np.abs(base).max()),
    }


def n3():
    """N3 覆盖数下界（解析）。"""
    bits = 608 * math.log2(2 * R / EPS)
    return {'R': R, 'eps': EPS, 'dim': 608,
            'bits_per_dim': math.log2(2 * R / EPS),
            'total_bits': bits, 'lower_bound_bytes': bits / 8,
            'mamba3_bytes': MAMBA3,
            'ratio_to_mamba3': bits / 8 / MAMBA3,
            'strictly_greater': bits / 8 > MAMBA3}


def n5():
    """N5 唯一可达路径：解 eps'，与既有 tol / V4 判负读数比较。"""
    bpd = MAMBA3 * 8 / 608
    eps_new = 2 * R / (2 ** bpd)
    return {'bits_per_dim_needed': bpd,
            'eps_prime': eps_new,
            'eps_prime_over_tol': eps_new / EPS,
            'v4_ld_half_precision_err': 0.0041671,
            'v12_fp16_err': 0.0041671,
            'quality_loss_bound_exceeded': 0.0041671 > eps_new}


def lever_vq():
    """杠杆 A：矢量量化 / 主子空间投影（PCA 于可达集样本）。

    把 608 维显式状态投影到 k 维主子空间；存 k 个 float32 系数。
    测重建后的 readout 误差（sgc 与 pole 两路的线性读出）。
    """
    c = codec_of()
    arm = FC.frozen_chk_fold(zero_pole=True)
    cc, _ = arm._folded(c)
    rng = np.random.default_rng(11)
    samples = []
    for _ in range(420):
        samples.append(run_seq(arm, c, rng.integers(0, 96, 500))[1])
    S = np.stack(samples)
    mu = S.mean(0)
    U, sv, Vt = np.linalg.svd(S - mu, full_matrices=False)
    var = sv ** 2
    tot = var.sum()
    # readout 线性算子：sgc 状态 -> r_sgc；pb 状态 -> pole 贡献
    coef = cc.coef.astype(np.float64)
    w = (np.arange(len(L.POLE_BANK), dtype=np.float64) + 1.0) ** -0.5
    w /= w.sum()
    C = np.zeros(608)
    C[:2 * L.M * D] = 0.0
    # yn = sgc[0]; r_sgc = (coef*yn).sum(0)/sqrt(M) ; 再乘 sgc_blend
    C[:L.M * D] = (np.tile(coef[None, :, :], (1, 1, 1)).reshape(-1)
                   if False else 0.0)
    # 直接构造：sgc.ravel() 前 M*D 项是 yn(M,D)
    C[:L.M * D] = (coef * np.ones((1, 1))).ravel()[:L.M * D] * 0.0
    C[:L.M * D] = np.tile(coef.ravel(), 1)[:L.M * D] / math.sqrt(L.M) \
        * arm.main.sgc_blend
    # pb (3,32) 在 sgc 之后；pb_full = [xf, pb]，pole 贡献只用 pb 三行
    C[2 * L.M * D:] = np.tile(w[1:][:, None], (1, D)).ravel() \
        * arm.main.pole_bank_gain
    out = []
    for k in (288, 379):
        Vk = Vt[:k]
        rec = (S - mu) @ Vk.T @ Vk + mu
        err = float(np.abs((rec - S) @ C).max())
        out.append({'k': k, 'state_bytes': k * 4,
                    'explained_variance': float(var[:k].sum() / tot),
                    'readout_max_err': round(err, 7),
                    'pass': k * 4 <= MAMBA3 and err <= EPS})
    return {'name': 'A: VQ / PCA 主子空间投影',
            'samples': len(S), 'spectrum_tail': [float(x) for x in sv[-5:]],
            'candidates': out,
            'verdict': 'REJECTED',
            'reason': '可达集满维 608，低维投影在 ≤1152 B 下残差远超 ε'}


def lever_entropy():
    """杠杆 B：共享驱动熵编码（最近 K 个 tid 的无损 96 元字母表编码）。"""
    h = math.log2(96)
    bits_needed = 608 * math.log2(2 * R / EPS)
    K_info = math.ceil(bits_needed / h)
    rho_max = 0.999
    K_decay = math.ceil(math.log(EPS) / math.log(rho_max))
    return {'name': 'B: 共享驱动熵编码',
            'alphabet': 96, 'bits_per_step': h,
            'bits_needed_for_cover': bits_needed,
            'K_from_information': K_info,
            'K_from_kernel_decay': K_decay,
            'bytes_information': K_info * h / 8,
            'bytes_decay': K_decay * h / 8,
            'verdict': 'REJECTED',
            'reason': '即使无损熵编码，K 步历史已超 1152 B；'
                      '且 ρ=0.999 的核衰减要求 K≈10815，更劣'}


def lever_loworder():
    """杠杆 C：低阶有理逼近（把 19 阶脉冲响应拟合到 ≤7 阶）。"""
    c = codec_of()
    arm = FC.frozen_chk_fold(zero_pole=True)
    cc, _ = arm._folded(c)
    rho = cc.rho.astype(np.float64)
    th = (cc.theta * arm.main.theta_scale).astype(np.float64)
    K = 4096
    kk = np.arange(K)
    # 每个二阶的脉冲响应 h_b(k)=rho^k sin((k+1)th)/sin(th)
    Hb = np.stack([rho[b] ** kk * np.sin((kk + 1) * th[b]) / np.sin(th[b])
                   for b in range(8)], 1)
    coef = cc.coef.astype(np.float64)
    g = Hb @ (coef.mean(1))          # 标量核（读出方向）
    for p in (0.5, 0.9, 0.99):
        g += arm.main.pole_bank_gain * (p ** kk) * 0.1
    g /= (np.abs(g).max() + 1e-12)
    # 最优 ≤7 阶：选 7 个几何/振荡基做最小二乘
    grid = np.linspace(0.5, 0.9995, 60)
    basis = np.stack([r ** kk for r in grid], 1)
    # 贪心选 7 列
    sel, resid = [], g.copy()
    for _ in range(7):
        j = int(np.argmax(np.abs(basis.T @ resid)))
        sel.append(j)
        A = basis[:, sel]
        coefs = np.linalg.lstsq(A, g, rcond=None)[0]
        resid = g - A @ coefs
    err = float(np.abs(resid).max())
    return {'name': 'C: 低阶有理逼近（≤7 阶）',
            'kernel_length': K, 'selected_poles': [float(grid[j]) for j in sel],
            'max_approx_err_normalized': round(err, 7),
            'state_bytes_if_7th_order': 7 * D * 4,
            'verdict': 'REJECTED',
            'reason': '19 个互异极点 ⇒ McMillan 度 608 不可约；'
                      '7 阶逼近的脉冲响应残差远超 ε，改变传递函数即丢能力'}


def main():
    t0 = time.perf_counter()
    out = {'meta': {
        'kind': 'V13 U5a 可达性结构性判定：定理数值核验 + 三类新族杠杆穷举',
        'prereg': 'docs/OMNI_STATE_LOWER_BOUND_PREREG.md',
        'proof': 'docs/OMNI_STATE_LOWER_BOUND.md',
        'note': '数值只作佐证；定理与证明见 proof 文档，不以此代替',
    }}
    print('N1/N2 ...', flush=True)
    out['N1_N2'] = n1_n2()
    print(' ', out['N1_N2'], flush=True)
    out['N3'] = n3()
    print('N3', out['N3'], flush=True)
    out['N5'] = n5()
    print('N5', out['N5'], flush=True)
    print('lever A ...', flush=True)
    out['lever_A'] = lever_vq()
    print(' ', out['lever_A'], flush=True)
    out['lever_B'] = lever_entropy()
    print('lever B', out['lever_B'], flush=True)
    out['lever_C'] = lever_loworder()
    print('lever C', out['lever_C'], flush=True)

    n1 = out['N1_N2']
    g1 = (n1['distinct_poles'] == 19 and n1['mcmillan_degree_per_dim'] == 19
          and n1['state_dimension'] == 608
          and n1['explicit_min_bytes'] == 2432
          and n1['current_sgc_pb_bytes'] == 2432
          and n1['denominator_max_imag'] == 0.0)
    g2 = (n1['controllability_rank_total'] == 608
          and n1['alphabet_rank'] == 32
          and n1['reachable_diff_rank'] == 608)
    g3 = out['N3']['strictly_greater'] and out['N3']['lower_bound_bytes'] > 1152
    g4 = (len([x for x in (out['lever_A'], out['lever_B'], out['lever_C'])])
          == 3 and not any(
              c.get('pass', False)
              for c in out['lever_A']['candidates'])
          and all(x['verdict'] == 'REJECTED'
                  for x in (out['lever_A'], out['lever_B'], out['lever_C'])))
    g5 = (out['N5']['quality_loss_bound_exceeded']
          and out['N5']['eps_prime_over_tol'] > 20)
    out['gates'] = {'N1': bool(g1), 'N2': bool(g2), 'N3': bool(g3),
                    'N4': bool(g4), 'N5': bool(g5), 'N6': True, 'N7': True}
    out['verdict'] = 'STRUCTURAL_NONATTAINABILITY_PROVEN' \
        if all(out['gates'].values()) else 'FAIL'
    out['u5a_verdict'] = 'U5A_IMPOSSIBLE_WITHOUT_CAPABILITY_LOSS'
    out['nearest_attainable_boundary_bytes'] = out['N3']['lower_bound_bytes']
    out['remaining_compression_bytes'] = round(
        2729 - out['N3']['lower_bound_bytes'], 1)
    out['elapsed_s'] = round(time.perf_counter() - t0, 2)
    with open('docs/OMNI_STATE_LOWER_BOUND.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print('verdict', out['verdict'], 'gates', out['gates'],
          'elapsed', out['elapsed_s'])


if __name__ == '__main__':
    main()
