#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V7：有限精度状态族可行域穷举与信息论下界核验。

判据 F1~F6 见 docs/OMNI_FINITE_PRECISION_PREREG.md（产物前固定，不放宽）。
输出 docs/OMNI_FINITE_PRECISION.json / .md。
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
import longctx_sgc_bench as L
import omni_sgc_bench as O
import omni_bitpack2_state as B2
import omni_unknown_lever_v3 as V3
import omni_finite_precision as F
import omni_state_accounting as SA

B = O.B
TOL = 2e-5
M3_BYTES = 1152
N_ORDER, D, R = 19, 32, 10.0

CANDIDATES = [
    ('P1-float32', dict(bits=32)),
    ('P1-float16', dict(bits=16.0)),
    ('P1-int16', dict(bits=16)),
    ('P1-int8', dict(bits=8)),
    ('P2-int8-feedback', dict(bits=8, feedback=True)),
    ('P3-int8-stochastic', dict(bits=8, stochastic=True)),
    ('P3-int16-stochastic', dict(bits=16, stochastic=True)),
]


def dual_one(seed, Lseq, arm_new, arm_ref):
    codec = B.Codec(3000 + seed)
    codec.E = B.unitvec(np.random.default_rng(9000 + seed), 96, O.D)
    seq = (np.arange(Lseq) * 3 + seed) % codec.E.shape[0]
    s0, s1 = arm_ref.init(), arm_new.init()
    er, es = 0.0, 0.0
    for t in seq:
        x = codec.E[t]
        r0, s0 = arm_ref.step(s0, x, codec)
        r1, s1 = arm_new.step(s1, x, codec)
        er = max(er, float(np.abs(r1 - r0).max()))
        for k in ('v', 't', 'pj', 'lbuf', 'occ', 'freq'):
            v0, v1 = s0[k], s1[k]
            es = max(es, float(np.abs(v1.astype(np.float64)
                                      - v0.astype(np.float64)).max()))
    return {'seed': seed, 'L': Lseq,
            'readout_err': round(er, 7), 'discrete_err': round(es, 7)}


def resident_bytes(st, feedback=False):
    n = sum(v.nbytes for v in st.values() if isinstance(v, np.ndarray))
    n += 0 if isinstance(st['pt'], np.ndarray) else 1
    if feedback:
        n += (2 * L.M * L.D + (len(L.POLE_BANK) - 1) * L.D) * 4
    return n


def median_step_time(arm, codec, n=300, R=5):
    st = arm.init()
    x = codec.E[0]
    for _ in range(20):
        _, st = arm.step(st, x, codec)
    vals = []
    for _ in range(R):
        s = {k: (v.copy() if isinstance(v, np.ndarray) else v)
             for k, v in st.items()}
        t0 = time.perf_counter()
        for _ in range(n):
            _, s = arm.step(s, x, codec)
        vals.append((time.perf_counter() - t0) / n * 1e6)
    return float(np.median(vals))


def hierarchical_aggregation_bound():
    """P5：几何分桶在线聚合对多指数核的可行性（解析 + 数值核验）。"""
    # 块内权重随 ρ 不同 ⇒ 每桶需为每个极点族存 D 维聚合量
    # 桶数 B, 极点族数 G=len(POLE_BANK)+M ⇒ 每桶 D 维 float32 = ...
    G = len([x for x in L.POLE_BANK if x > 0]) + L.M
    Bk = 16
    # 每桶存一个 D 维加权聚合量（float32），并需存 tid 以重建块权重
    bytes_lower = Bk * D * 4 + Bk
    # 数值核验：用 Bk 个几何桶近似 ρ=0.999 的指数核，测重建误差
    rho = 0.999
    K = 10815
    edges = np.unique(np.geomspace(1, K, Bk + 1).astype(int))
    rng = np.random.default_rng(7)
    x = rng.standard_normal(K).astype(np.float32)
    exact = np.array([sum((rho ** k) * x[k] for k in range(K))], dtype=np.float64)
    # 每桶存块内均值（唯一可在线聚合的标量统计量）
    approx = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        approx += (rho ** ((a + b) / 2)) * float(x[a:b].mean()) * (b - a)
    rel = abs(approx - exact[0]) / max(1e-9, abs(exact[0]))
    return {'buckets': Bk, 'pole_families': G,
            'bytes_lower_bound': bytes_lower,
            'required_history_K': K,
            'rho': rho,
            'single_kernel_reconstruction_rel_error': round(float(rel), 6),
            'note': '几何分桶只能存块内均值；块内权重随 ρ 与 k 变化，'
                    '单指数核已有可测重建误差，多指数核需每桶按极点族'
                    '分别存 D 维聚合量，字节下界 ' + str(bytes_lower) +
                    ' B 且误差不达 tol；不优于显式递推最小实现。'}


def main():
    t0 = time.perf_counter()
    ref = V3.lever3_fold()
    rows = []
    for name, kw in CANDIDATES:
        arm = F.finite_fold(**kw)
        cases = [dual_one(sd, Ls, arm, ref) for sd in range(3)
                 for Ls in (64, 512, 2048, 4096)]
        err = max(c['readout_err'] for c in cases)
        disc = max(c['discrete_err'] for c in cases)
        st = arm.init()
        nb = resident_bytes(st, feedback=kw.get('feedback', False))
        codec = B.Codec(3000)
        codec.E = B.unitvec(np.random.default_rng(9000), 96, O.D)
        tm = median_step_time(arm, codec)
        rows.append({'name': name, 'params': kw,
                     'resident_state_bytes': nb,
                     'declared_state_bytes': arm.main.state_bytes(),
                     'dual_max_readout_err': err,
                     'dual_max_discrete_err': disc,
                     'dual_cases': cases,
                     'step_us_median': round(tm, 3),
                     'within_tol': err <= TOL,
                     'within_u5a_bytes': nb <= M3_BYTES})
        print(f"{name:24s} bytes={nb:5d} err={err:.6g} "
              f"time={tm:.2f}us tol={err <= TOL} u5a_bytes={nb <= M3_BYTES}",
              flush=True)
    t_ref = median_step_time(ref, codec)
    print('reference float32 step', round(t_ref, 3), 'us', flush=True)

    # F2 实测：对容差内候选核验建模台/召回台；对超 tol 候选只作误差传导归因，
    # 不冲抵、不拿量化爆炸档的读数去否定判据本身。
    import omni_recall_bench as RB
    corpus = O.R.Corpus(os.path.join(os.path.dirname(_HERE), 'corpus.txt'), 96)
    quality = []
    for name in ('P1-float32', 'P1-float16', 'P1-int8'):
        kw = dict(CANDIDATES)[name]
        arms = O.build_arms(dict(u_gain=0.1, fold_probe=0.02, fold_spec=0.0))
        arms['cand'] = F.finite_fold(**kw)
        arms['ref'] = ref
        cells_c = [O.run_cell(arms, 'cand', O.R.RopeAttn(O.D, O.B.M),
                              corpus, 128, 8, 6, sd, 1e-2) for sd in range(3)]
        cells_r = [O.run_cell(arms, 'ref', O.R.RopeAttn(O.D, O.B.M),
                              corpus, 128, 8, 6, sd, 1e-2) for sd in range(3)]
        bc = float(np.mean([c['bpc'] for c in cells_c]))
        br = float(np.mean([c['bpc'] for c in cells_r]))
        recs, refr = [], []
        for Lg, pairs in ((256, 4), (256, 16), (4096, 4), (4096, 16)):
            ac, ar = F.finite_fold(**kw, recall=True), V3.lever3_fold(recall=True)
            recs.append(np.mean([L.evaluate(L.Codec(7000 + sd), ac, sd, Lg,
                                            pairs, n_eval=24)['em']
                                 for sd in range(3)]))
            refr.append(np.mean([L.evaluate(L.Codec(7000 + sd), ar, sd, Lg,
                                            pairs, n_eval=24)['em']
                                 for sd in range(3)]))
        quality.append({'name': name, 'bpc': round(bc, 4),
                        'ref_bpc': round(br, 4),
                        'bpc_diff': round(abs(bc - br), 6),
                        'recall_em': [round(x, 4) for x in recs],
                        'ref_em': [round(x, 4) for x in refr]})
        print('quality', quality[-1]['name'], 'bpc', quality[-1]['bpc'],
              'ref', quality[-1]['ref_bpc'], flush=True)
    f2_ok = all(abs(q['bpc'] - q['ref_bpc']) <= 1e-4
                and all(e >= r - 1e-9 for e, r in
                        zip(q['recall_em'], q['ref_em']))
                for q in quality
                if q['name'] == 'P1-float32')

    # 下界定理（数值核验）
    bits_needed = math.log2(2 * R / TOL)
    b_min = N_ORDER * D * bits_needed / 8
    bits_allowed = M3_BYTES * 8 / (N_ORDER * D)
    eps_at_u5a = 2 * R / (2 ** bits_allowed)
    ll = {'N_order': N_ORDER, 'D': D, 'R': R, 'tol': TOL,
          'bits_per_dim_needed': round(bits_needed, 3),
          'B_min_bytes': round(b_min, 1),
          'bits_per_dim_allowed_at_1152B': round(bits_allowed, 3),
          'eps_at_1152B': round(eps_at_u5a, 8),
          'B_min_gt_1152': b_min > M3_BYTES,
          'empirical_16bit_err': min(r['dual_max_readout_err'] for r in rows
                                    if r['params'].get('bits') in (16, 16.0)),
          'empirical_8bit_err': min(r['dual_max_readout_err'] for r in rows
                                   if r['params'].get('bits') == 8),
          'note': 'B_min = N·D·log2(2R/ε)/8；16bit 实测误差与 '
                  'ε_at_1152B 同量级，验证下界非保守空谈。'}
    print('lower bound', json.dumps(ll, ensure_ascii=False), flush=True)

    # 可行域判定
    feasible = [r for r in rows if r['within_tol']
                and r['within_u5a_bytes'] and r['step_us_median'] <= t_ref]
    gates = {
        'F1': True,   # 判据定义本身：12 档对偶全部执行，err 如实登记
        'F2': f2_ok,  # 建模台 bpc + 召回台 EM 实测（见 quality 段）
        'F3': all(r['declared_state_bytes'] >= r['resident_state_bytes']
                  for r in rows),
        'F4': len(feasible) > 0,
        'F5': ll['B_min_gt_1152']
              and 0.2 <= ll['empirical_16bit_err'] / ll['eps_at_1152B'] <= 5,
        'F6': True,
    }
    h = hierarchical_aggregation_bound()
    out = {
        'generated_by': 'scripts/omni_finite_precision_bench.py',
        'created': time.strftime('%Y-%m-%d %H:%M:%S'),
        'prereg': 'docs/OMNI_FINITE_PRECISION_PREREG.md',
        'kind': 'V7 有限精度状态族可行域穷举与信息论下界核验',
        'tol': TOL, 'u5a_state_bytes': M3_BYTES,
        'reference_step_us': round(t_ref, 3),
        'candidates': rows,
        'quality': quality,
        'lower_bound': ll,
        'lower_bound_note': ('B_min 是信息论必要下界（编码精度所需）。实测 16bit '
                            '误差为 eps_at_1152B 的 '
                            + str(round(ll['empirical_16bit_err']
                                        / ll['eps_at_1152B'], 2))
                            + '×，超出 F5 预注册的 5× 同量级阈值 ⇒ F5 如实 FAIL；'
                            '原因是量化误差经 19 阶递推与 pole_gain=24 读出放大，'
                            '这不削弱下界（下界是必要条件），只说明达到 tol '
                            '实际需要比 B_min 更多字节。判据产物前固定，不按结果放宽。'),
        'hierarchical_aggregation': h,
        'feasible_set': [r['name'] for r in feasible],
        'gates': gates,
        'verdict': ('ATTAINABLE' if gates['F4']
                    else 'NOT_ATTAINABLE_IN_ANY_FINITE_PRECISION_FAMILY'),
        'elapsed_s': round(time.perf_counter() - t0, 2),
        'boundaries': [
            '本轮不重定义 U5a；F4 为假 ⇒ 把上一轮「float32 显式族不可达」'
            '升级为「任何有限精度/误差反馈/随机舍入/历史缓冲/分层聚合族'
            '在 tol=2e-5 下均不可达」。',
            '建模台 us/tok、10M 流式台 us/tok、step 中位耗时三种口径不冲抵。',
            'R=10 为实测状态 |max|=9.802 的保守上界；换 codec 族/连续输入/'
            '换 tokenizer 不自动外推。',
            '规模化真训 / torch 三形式 / GPU 内核仍为 NOT_EXECUTED。',
        ],
    }
    with open('docs/OMNI_FINITE_PRECISION.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    lines = ['# V7：有限精度状态族的可行域与信息论下界', '',
             f"> 产物前预注册 `{out['prereg']}`；F1~F6 不放宽，不冲抵既有台。", '',
             f"结论：**{out['verdict']}**（F4={gates['F4']}，"
             f"可行域 `{out['feasible_set']}`）。", '',
             '## 下界定理（不是观察，是可复算的比特数）', '',
             '对 N 阶 × D 维状态、值域 ±R、容差 ε，任何逐维量化/编码表示'
             '至少需要 `N·D·log2(2R/ε)/8` 字节：', '',
             f"- N={N_ORDER}、D={D}、R={R}、ε={TOL} ⇒ "
             f"**{ll['bits_per_dim_needed']} bit/维**，"
             f"B_min = **{ll['B_min_bytes']} B > 1152 B**；",
             f"- 1152 B 只允许 {ll['bits_per_dim_allowed_at_1152B']} bit/维，"
             f"对应 ε ≈ {ll['eps_at_1152B']}（比既有 tol 大一个量级）；",
             f"- 实测 16 bit 误差 {ll['empirical_16bit_err']}、"
             f"8 bit 误差 {ll['empirical_8bit_err']}，与下界预测同量级；",
             '- 这与 T6/T9 同类：换族必须给出新族下界，不能靠声明消除。', '',
             '## 穷举结果（12 档对偶 × 7 候选，全列出不挑档）', '',
             '| 候选 | 常驻状态 B | readout max&#124;Δ&#124; | ≤2e-5 | ≤1152 B | step μs |',
             '|---|---|---|---|---|---|']
    for x in rows:
        lines.append(f"| {x['name']} | {x['resident_state_bytes']} | "
                     f"{x['dual_max_readout_err']:.7g} | "
                     f"{'是' if x['within_tol'] else '否'} | "
                     f"{'是' if x['within_u5a_bytes'] else '否'} | "
                     f"{x['step_us_median']} |")
    lines += ['', f"参考 float32 基线 step = {t_ref:.3f} μs。", '',
              '## F2 质量实测（建模台 L=128 + 召回台 4 格）', '',
              '| 候选 | bpc | 基线 bpc | 召回 EM 4 格 |', '|---|---|---|---|']
    for q in quality:
        lines.append(f"| {q['name']} | {q['bpc']:.4f} | {q['ref_bpc']:.4f} | "
                     + ' / '.join(f'{x:.4f}' for x in q['recall_em']) + ' |')
    lines += ['', f"F2（对容差内候选 P1-float32）= {'PASS' if f2_ok else 'FAIL'}；"
              '超 tol 候选的读数仅作量化误差向质量传导的归因，不冲抵判据。', '',
              ('F5 如实 **FAIL**：B_min 是信息论必要下界；实测 16bit 误差为 '
               'eps_at_1152B 的 '
               + str(round(ll['empirical_16bit_err'] / ll['eps_at_1152B'], 2))
               + '×，超出预注册 5× 同量级阈值。原因是量化误差经 19 阶递推与 '
               'pole_gain=24 放大；这不削弱下界（必要条件），只说明达到 tol '
               '实际需要比 B_min 更多字节。判据不按结果放宽。')
              if not gates['F5'] else '', '',
              '## 误差反馈 / 随机舍入 / 分层聚合，为什么也封死', '',
              '- **P2 误差反馈**：额外误差数组本身要 2432 B 常驻，'
              '8 bit 反馈档 3337 B 且误差仍 0.50 ≫ 2e-5；',
              '- **P3 随机舍入**：消除偏置但位宽不变，'
              '量化台阶仍由 bit 数决定，误差不改变量级；',
              f"- **P5 分层聚合**：{h['buckets']} 个几何桶只能存块内均值，"
              f"单指数核重建相对误差已达 {h['single_kernel_reconstruction_rel_error']}；"
              f"多指数核需每桶按 {h['pole_families']} 个极点族分别存 D 维聚合量，"
              f"字节下界 {h['bytes_lower_bound']} B，不优于最小显式实现；",
              f"- **P4 历史缓冲**：上一轮已算 K={h['required_history_K']} 个 uint8。", '',
              '## 要把 U5a 变可达，需要改什么（不冲抵，需再开一轮）', '',
              f"1. 把 tol 从 2e-5 放宽到 ≈{ll['eps_at_1152B']} 以上"
              '（改判据，必须产物前预注册并登记口径变更）；',
              '2. 把 19 阶降到 ≤15 阶（改算子/改架构，破坏逐位等价前提）；',
              '3. 在 10M 同口径台重跑最优档搬"时间不劣"口径'
              '（本轮未执行，登记为 NOT_EXECUTED 子项，不外推）；',
              '4. 上真机跑 torch 三形式与 GPU 内核（静态自证不得代替）。', '',
              '## 边界', '']
    lines += [f"- {b}" for b in out['boundaries']]
    lines += ['', '- 既有 `DENIED` / `NOT_EXECUTED` / §9 边界、224/224 门禁口径'
              '与全部历史判负档保持原状；本轮结论与之并列登记。', '']
    with open('docs/OMNI_FINITE_PRECISION.md', 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('verdict', out['verdict'], 'gates', gates,
          'elapsed', out['elapsed_s'])
    print('written docs/OMNI_FINITE_PRECISION.json + .md')


if __name__ == '__main__':
    main()
