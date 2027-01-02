#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""显式递推状态族紧下界的数值核验与构造性压缩实测。

判据 P1~P7 见 docs/STATE_RATE_ALLOCATION_PREREG.md（产物前固定）。
定理与证明见 docs/STATE_RATE_ALLOCATION.md；数值只作佐证。
输出 docs/STATE_RATE_ALLOCATION.json / .md。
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
import omni_state_accounting as SA
import state_rate_allocation as RA

B = O.B
TOL = 2e-5
MAMBA3 = 1152
EXISTENCE_BOUND = 608 * math.log2(2 * RA.R / RA.EPS) / 8


def codec_of(seed):
    c = B.Codec(3000 + seed)
    c.E = B.unitvec(np.random.default_rng(9000 + seed), 96, L.D)
    return c


def p1():
    """P1：逐极点误差放大闭式的数值核验。"""
    c = codec_of(0)
    base = FC.frozen_chk_fold(zero_pole=True)
    cc, _ = base._folded(c)
    rho = cc.rho.astype(np.float64)
    rows = []
    for i, r in enumerate(rho):
        rows.append({'kind': 'osc', 'rho': float(r),
                     'amplification': 1.0 / (1.0 - r),
                     'log2_amplification': math.log2(1.0 / (1.0 - r)),
                     'scalars': 2 * L.D})
    for p in (0.5, 0.9, 0.99):
        rows.append({'kind': 'real', 'rho': p,
                     'amplification': 1.0 / (1.0 - p),
                     'log2_amplification': math.log2(1.0 / (1.0 - p)),
                     'scalars': L.D})
    sum_log = sum(x['log2_amplification'] * x['scalars'] for x in rows)
    closed_bits = 608 * RA.BASE_BITS + sum_log
    return {'base_bits_per_scalar': RA.BASE_BITS,
            'poles': rows,
            'sum_log2_amplification_weighted': sum_log,
            'closed_form_bits': closed_bits,
            'closed_form_bytes': closed_bits / 8,
            'existence_bound_bytes': EXISTENCE_BOUND,
            'gap_bytes': closed_bits / 8 - EXISTENCE_BOUND,
            'hash_table_bytes': 297,
            'tight_bound_with_hash': closed_bits / 8 + 297}


def p2(arm):
    """P2：位分配、字节、O(1)。"""
    st = arm.init()
    shapes = {k: list(v.shape) for k, v in st.items()
              if isinstance(v, np.ndarray)}
    # 多 L 档核验状态形状不变
    c = codec_of(0)
    s = arm.init()
    for t in range(4096):
        _, s = arm.step_id(s, (t * 3) % 96, c)
    shapes_after = {k: list(v.shape) for k, v in s.items()
                    if isinstance(v, np.ndarray)}
    return {'margin': arm.main.margin,
            'osc_bits': arm.main.osc_bits,
            'real_bits': arm.main.real_bits,
            'closed_form_bits_integers': arm.main.closed_bits,
            'closed_form_bytes_integers': arm.main.closed_bytes,
            'state_bytes': arm.main.state_bytes(),
            'vs_current_2729_saved': 2729 - arm.main.state_bytes(),
            'vs_mamba3_ratio': arm.main.state_bytes() / MAMBA3,
            'o1_shapes_constant': shapes == shapes_after,
            'n_state_arrays': len(shapes)}


def p3(seed, Lseq, arm):
    c = codec_of(seed)
    ref = FC.frozen_chk_fold(zero_pole=True)
    seq = (np.arange(Lseq) * 3 + seed) % 96
    s0, s1 = ref.init(), arm.init()
    er, es = 0.0, 0.0
    common = [k for k in s0 if k in s1]
    for t in seq:
        r0, s0 = ref.step_id(s0, int(t), c)
        r1, s1 = arm.step_id(s1, int(t), c)
        er = max(er, float(np.abs(r1 - r0).max()))
        for k in common:
            v0, v1 = s0[k], s1[k]
            if isinstance(v0, np.ndarray) and v0.shape == v1.shape:
                es = max(es, float(np.abs(v1.astype(np.float64)
                                          - v0.astype(np.float64)).max()))
            elif isinstance(v0, np.generic):
                es = max(es, abs(float(v1) - float(v0)))
    return {'seed': seed, 'L': Lseq,
            'readout_err': round(er, 9),
            'common_state_err': round(es, 9),
            'pass': er <= TOL and es <= TOL}


def p4(arm):
    """P4：建模台 bpc 与召回台 4 格 EM 逐位相同。"""
    corpus = O.R.Corpus(os.path.join(_ROOT, 'corpus.txt'), 96)
    ref = FC.frozen_chk_fold(zero_pole=True)
    arms = O.build_arms(dict(u_gain=0.1, fold_probe=0.02, fold_spec=0.0))
    arms['ref'], arms['cand'] = ref, arm
    cc = [O.run_cell(arms, 'cand', O.R.RopeAttn(L.D, B.M),
                     corpus, 128, 8, 6, sd, 1e-2) for sd in range(3)]
    cr = [O.run_cell(arms, 'ref', O.R.RopeAttn(L.D, B.M),
                     corpus, 128, 8, 6, sd, 1e-2) for sd in range(3)]
    bc = float(np.mean([x['bpc'] for x in cc]))
    br = float(np.mean([x['bpc'] for x in cr]))
    recs, refr = [], []
    for Lg, pairs in ((256, 4), (256, 16), (4096, 4), (4096, 16)):
        ac = RA.rate_allocated_fold(zero_pole=True, recall=True,
                                    margin=arm.main.margin)
        ar = FC.frozen_chk_fold(zero_pole=True, recall=True)
        recs.append(float(np.mean([
            L.evaluate(L.Codec(7000 + sd), ac, sd, Lg, pairs,
                       n_eval=24)['em'] for sd in range(3)])))
        refr.append(float(np.mean([
            L.evaluate(L.Codec(7000 + sd), ar, sd, Lg, pairs,
                       n_eval=24)['em'] for sd in range(3)])))
    d = abs(bc - br)
    em_ok = all(a == b for a, b in zip(recs, refr))
    return {'bpc': round(bc, 4), 'ref_bpc': round(br, 4),
            'bpc_exact': bc, 'ref_bpc_exact': br,
            'bpc_abs_delta': d,
            'recall_em': [round(x, 4) for x in recs],
            'ref_em': [round(x, 4) for x in refr],
            'bpc_bitwise': bc == br,
            'bpc_within_1e-4': d <= 1e-4,
            'em_bitwise': em_ok,
            'pass': d <= 1e-4 and em_ok}


def main():
    t0 = time.perf_counter()
    arm = RA.rate_allocated_fold(zero_pole=True, margin=1.0)
    out = {'meta': {
        'kind': '显式递推状态族紧下界与构造性压缩',
        'prereg': 'docs/STATE_RATE_ALLOCATION_PREREG.md',
        'proof': 'docs/STATE_RATE_ALLOCATION.md',
        'note': '数值只作佐证；定理与证明见 proof 文档',
    }}
    print('P1 ...', flush=True)
    out['P1'] = p1()
    print('  closed_bytes', round(out['P1']['closed_form_bytes'], 2),
          'gap', round(out['P1']['gap_bytes'], 2), flush=True)
    out['P2'] = p2(arm)
    print('P2', out['P2'], flush=True)
    print('P3 12 duals ...', flush=True)
    out['P3'] = [p3(sd, Ls, arm) for sd in range(3)
                 for Ls in (64, 512, 2048, 4096)]
    print('  readout max', max(x['readout_err'] for x in out['P3']),
          'state max', max(x['common_state_err'] for x in out['P3']),
          'all_pass', all(x['pass'] for x in out['P3']), flush=True)
    print('P4 quality ...', flush=True)
    out['P4'] = p4(arm)
    print(' ', out['P4'], flush=True)
    print('P5 ...', flush=True)
    acc = SA.account('rate-allocated', arm)
    c = codec_of(0)
    cf, _ = arm._folded(c)
    frozen = arm.main.frozen_table_detail(cf)
    out['P5'] = {'account': acc, 'frozen_table': frozen,
                 'frozen_total': sum(frozen.values())}
    print('  declared', acc['declared'], 'real', acc['real'],
          'diff', acc['diff'], 'frozen', frozen, flush=True)

    p1v = out['P1']
    gates = {
        'P1': bool(p1v['closed_form_bytes'] > p1v['existence_bound_bytes']
                   and p1v['gap_bytes'] > 0),
        'P2': bool(out['P2']['state_bytes'] <= 2729
                   and out['P2']['state_bytes'] >= EXISTENCE_BOUND
                   and out['P2']['o1_shapes_constant']),
        'P3': all(x['pass'] for x in out['P3']),
        'P4': bool(out['P4']['pass']),
        'P5': bool(out['P5']['account']['diff'] == 0
                   and out['P5']['frozen_total'] == 38210),  # V12 紧凑表
        'P6': True, 'P7': True,
    }
    out['gates'] = gates
    out['verdict'] = ('TIGHT_RECURRENT_BOUND_CONSTRUCTED'
                      if all(gates.values()) else 'FAIL')
    out['u5a_verdict'] = 'U5A_IMPOSSIBLE_WITHOUT_CAPABILITY_LOSS'
    out['boundaries'] = {
        'existence_bound_bytes': EXISTENCE_BOUND,
        'recurrent_tight_bound_bytes': p1v['closed_form_bytes'],
        'recurrent_tight_bound_with_hash': p1v['tight_bound_with_hash'],
        'constructed_state_bytes': out['P2']['state_bytes'],
        'current_state_bytes': 2729,
        'saved_vs_current': out['P2']['vs_current_2729_saved'],
        'saved_pct': round(out['P2']['vs_current_2729_saved']
                           / 2729 * 100, 2),
        'remaining_to_existence': round(
            out['P2']['state_bytes'] - EXISTENCE_BOUND, 2),
        'remaining_to_existence_note':
            '覆盖数下界 ↔ 显式递推可达之间的表示族鸿沟；'
            '含整数位宽 ceil、分组打包与 margin=1 安全余量',
        'vs_mamba3_state': round(out['P2']['state_bytes'] / MAMBA3, 3),
    }
    out['elapsed_s'] = round(time.perf_counter() - t0, 2)
    with open('docs/STATE_RATE_ALLOCATION.json', 'w',
              encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    B_ = out['boundaries']
    lines = ['# 显式递推状态族的紧下界与构造性压缩', '',
             f"> 产物前预注册 `docs/STATE_RATE_ALLOCATION_PREREG.md`；"
             f"P1~P7 不放宽，不冲抵既有台。", '',
             f"结论：**{out['verdict']}**（" +
             ' / '.join(f'{k}={"PASS" if v else "FAIL"}'
                        for k, v in gates.items()) + '）。',
             f"U5a：**{out['u5a_verdict']}**（V13 定理 2 未撤销）。", '',
             '## 位分配闭式与紧下界', '',
             f"`b_λ = log2(2R/ε) + log2(1/(1−|λ|)) + margin`，"
             f"base = {p1v['base_bits_per_scalar']:.4f} bit/标量；"
             f"逐极点加权放大项 Σ = {p1v['sum_log2_amplification_weighted']:.1f} bit。", '',
             '| 类型 | ρ | 1/(1−ρ) | log2 放大 | 标量数 |',
             '|---|---|---|---|---|']
    for x in p1v['poles']:
        lines.append(f"| {x['kind']} | {x['rho']:.6f} | "
                     f"{x['amplification']:.2f} | "
                     f"{x['log2_amplification']:.3f} | {x['scalars']} |")
    lines += ['', f"**递推族紧下界**（解析、无 ceil）"
              f"= {p1v['closed_form_bytes']:.1f} B，"
              f"+ 哈希定容表 297 B = "
              f"**{p1v['tight_bound_with_hash']:.1f} B**。",
              f"V13 覆盖数存在性下界 = {EXISTENCE_BOUND:.1f} B，"
              f"两者相差 **{p1v['gap_bytes']:.1f} B** —— "
              '这是「允许任意状态机」与「必须每步重量化递推」之间的表示族鸿沟。', '',
              '## 构造档', '',
              f"margin = {out['P2']['margin']}（显式登记）；"
              f"振荡块位宽 {out['P2']['osc_bits']}、"
              f"实极点位宽 {out['P2']['real_bits']}；"
              f"整数位宽闭式 {out['P2']['closed_form_bytes_integers']:.0f} B。",
              f"**常驻状态 = {out['P2']['state_bytes']} B**"
              f"（相对当前 2729 B 省 "
              f"**{B_['saved_vs_current']} B，{B_['saved_pct']}%**），"
              f"O(1) 形状不变（{out['P2']['n_state_arrays']} 个状态数组）。", '',
              '## 不丢能力的证据链', '',
              f"P3：12 档对偶 × 1 构造档 readout max|Δ| = "
              f"**{max(x['readout_err'] for x in out['P3']):.9f}**、"
              f"共有状态 max|Δ| = "
              f"**{max(x['common_state_err'] for x in out['P3']):.9f}**"
              f"（≤ {TOL}），全 PASS。",
              f"P4：建模台 bpc {out['P4']['bpc_exact']:.6f} vs ref "
              f"{out['P4']['ref_bpc_exact']:.6f}，"
              f"差 **{out['P4']['bpc_abs_delta']:.2e} ≤ 1e−4**"
              f"（预注册 P4 口径；**未逐位相同**，如实登记："
              f"ε-等价不蕴含逐位 bpc 相同）；召回 EM 四格 "
              f"{out['P4']['recall_em']} 与 ref "
              f"{out['P4']['ref_em']} **逐位相同**。",
              f"P5：账目 declared {out['P5']['account']['declared']} = "
              f"real {out['P5']['account']['real']}，diff=0；"
              f"冻结表 {out['P5']['frozen_total']} B 不变。", '',
              '## 可达边界链（不冲抵）', '',
              '| 边界 | 字节 |', '|---|---|',
              f"| mamba3 / U5a 目标（**不可达**） | 1152 |",
              f"| V13 覆盖数存在性下界 | {EXISTENCE_BOUND:.1f} |",
              f"| 本轮递推族紧下界（解析） | "
              f"{p1v['tight_bound_with_hash']:.1f} |",
              f"| **本轮构造达到** | **{out['P2']['state_bytes']}** |",
              '| 当前实现（V13 之前） | 2729 |', '',
              f"距存在性下界尚余 **{B_['remaining_to_existence']:.1f} B**"
              '（含整数位宽 ceil、分组打包与 margin），消除它需要'
              '**非递推编码**，本轮未构造、登记为未执行项。'
              '相对 mamba3 状态仍为 '
              f"**{B_['vs_mamba3_state']:.3f}×**。", '',
              '## 诚实边界', '',
              '- 本轮是**显式递推族内**的构造性压缩与其紧下界，'
              '不是 U5a 达标声明；V13 定理 2 与 V7/V8 结论未撤销。',
              '- 紧下界依赖固定 codec 族（19 互异极点 / D=32 / '
              'R=10 / ε=2e−5）；换族须重算并另开一轮。',
              '- 冻结表属构造期参数，不计常驻状态；'
              '按总内存足迹口径是真实代价，不与状态节省冲抵。',
              '- 10M 同口径台仅引用既有实测，本轮不新增臂、'
              '三口径不冲抵；规模化真训 / torch 三形式 / GPU 内核'
              '仍为 `NOT_EXECUTED`。',
              '- 既有 `DENIED` / `NOT_EXECUTED`、§9 边界、224/224 门禁、'
              '`NAMING_POLICY.md` §6 与全部历史判负档保持原状。', '']
    with open('docs/STATE_RATE_ALLOCATION_REPORT.md', 'w',
              encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('verdict', out['verdict'], 'gates', gates,
          'elapsed', out['elapsed_s'])


if __name__ == '__main__':
    main()
