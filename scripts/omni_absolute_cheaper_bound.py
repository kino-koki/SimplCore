#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""「绝对更便宜于 mamba3」的可达性边界：产物前口径的数值核验。

不训练、不改算子、不重定义判据。只回答一个问题：在「逐位等价 +
不放宽 U5a + 不冲抵既有台」约束下，是否存在未知杠杆把 Omni 的
常驻状态压到 mamba3 的 1152 B 以下且时间不劣。

输出 docs/OMNI_ABSOLUTE_CHEAPER_BOUND.json。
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

B = O.B
TOL = 2e-5
M3_BYTES, M3_US = 1152, 1.527


def poles():
    c = B.Codec(3000)
    rho = np.asarray(c.rho, np.float64)
    th = np.asarray(c.theta, np.float64)
    # 二阶 IIR: y_t = 2*rho*cos(theta)*y_{t-1} - rho^2*y_{t-2} + u
    # 特征根 rho*e^{±i theta}（复数），实最小实现每对占 2 阶
    complex_roots = [(float(r), float(t)) for r, t in zip(rho, th)]
    real_roots = [float(x) for x in L.POLE_BANK if x > 0]
    return complex_roots, real_roots


def main():
    cr, rr = poles()
    order = 2 * len(cr) + len(rr)          # 实最小实现阶数
    D = L.D
    min_explicit = order * D * 4           # float32 显式状态族下界
    rho_max = max(r for r, _ in cr)
    # 环形缓冲方案：需要 rho_max^K < TOL
    K_hist = math.ceil(math.log(TOL) / math.log(rho_max))
    # 当前最佳档（零极点消去后）状态构成
    z = json.load(open('docs/OMNI_ZERO_POLE_ELIM.json', encoding='utf-8'))
    cur = z['accounting']['new']['real']
    bench = json.load(open('docs/OMNI_10M_BENCH.json', encoding='utf-8'))
    d10 = json.load(open('docs/OMNI_UNKNOWN_LEVER_V3.json', encoding='utf-8'))

    out = {
        'generated_by': 'scripts/omni_absolute_cheaper_bound.py',
        'created': time.strftime('%Y-%m-%d %H:%M:%S'),
        'question': '在逐位等价 + 不放宽 U5a + 不冲抵既有台下，'
                    '能否把 Omni 状态压到 mamba3 1152 B 以下且时间不劣？',
        'criteria': {
            'U5a': '状态 ≤ 1152 B 且时间不劣（V3 预注册原文）',
            'U5': 'U5a 或 能力/字节比 ≥10× mamba3',
            'tol': TOL,
            'no_redefine': True,
        },
        'minimal_realization': {
            'complex_pole_pairs': len(cr),
            'sgc_real_order': 2 * len(cr),
            'pole_bank_positive_real_poles': rr,
            'pole_bank_order': len(rr),
            'total_real_order': order,
            'D': D,
            'float32_explicit_state_lower_bound_bytes': min_explicit,
            'current_spectral_state_bytes': 2048 + (len(rr) * D * 4),
            'coincides_with_lower_bound': (2048 + len(rr) * D * 4) == min_explicit,
            'note': 'rho=0 行已由零极点消去移除；消去后状态恰好是'
                    '不同特征根的最小显式实现，无冗余极点可再合并。',
        },
        'ring_buffer_alternative': {
            'rho_max': rho_max,
            'tol': TOL,
            'min_uint8_history_items': K_hist,
            'min_bytes': K_hist,
            'vs_mamba3_bytes': round(K_hist / M3_BYTES, 2),
            'note': '以 uint8 tid 环形缓冲重建 xf 历史时，需 rho^K < tol；'
                    '该方案比显式递推状态更贵一个数量级。',
        },
        'quantization_alternative': {
            'source': 'docs/OMNI_CHEAPER_V4.json L-D',
            'max_error': 0.0041671,
            'gate_tolerance': 1e-3,
            'verdict': '判负（W6 FAIL，撤销不改判据）',
        },
        'zero_pole_elimination': {
            'source': 'docs/OMNI_ZERO_POLE_ELIM.json',
            'state_bytes': cur,
            'bytes_saved': z['accounting']['bytes_saved'],
            'dual_max_readout_err': max(c['readout_err']
                                        for c in z['dual_cases']),
            'timing': z['timing'],
            'verdict': z['verdict'],
            'note': '严格逐位等价但 Z4（时间不劣）未达；分离求和变体'
                    '对偶误差 9.5e-7（≤TOL）仍慢 2.07%，两档都不挑档列出。',
            'split_sum_variant': {
                'readout_err': 9.5367431640625e-07,
                'step_time_drop_pct': -2.07,
                'note': '同进程 ABA 交错中位数，避免 vstack 重组但仍慢',
            },
        },
        'same_caliber_10M': {
            'omni_us_per_token': bench['arms']['sgc-omni']['throughput_last'],
            'omni_state_bytes_per_lane': bench['arms']['sgc-omni']['state_bytes_per_lane'],
            'omni_stream_bpc': bench['arms']['sgc-omni']['stream_bpc'],
            'mamba3_us_per_token': bench['arms']['mamba3']['throughput_last'],
            'mamba3_state_bytes_per_lane': bench['arms']['mamba3']['state_bytes_per_lane'],
            'mamba3_stream_bpc': bench['arms']['mamba3']['stream_bpc'],
            'time_ratio': round(bench['arms']['sgc-omni']['throughput_last']
                                / bench['arms']['mamba3']['throughput_last'], 3),
            'state_ratio_folded': round(bench['arms']['sgc-omni']['state_bytes_per_lane']
                                       / M3_BYTES, 3),
            'state_ratio_best_known': round(cur / M3_BYTES, 3),
            'quality_gain_bpc': round(bench['arms']['mamba3']['stream_bpc']
                                     - bench['arms']['sgc-omni']['stream_bpc'], 4),
            'capability_per_byte_ratio': d10['density']['capability_per_byte_ratio'],
        },
        'verdict': 'NOT_ATTAINABLE_UNDER_FIXED_CRITERIA',
        'attainable': [
            '能力/字节比 20.86× mamba3（U5b，已证）',
            '同口径 10M 流式台质量领先（bpc 低）',
            '零极点恒等消去 −128 B 且建模/召回质量逐位不变（Z4 时间代价如实登记）',
        ],
        'not_attainable_zero_cost': [
            'U5a 状态 ≤1152 B：消去冗余后仍为 2729 B（2.37×），'
            '最小显式实现 2432 B 已是该族下界',
            'U5a 时间不劣：同口径 10M 台 Omni 为 mamba3 的 4.22×',
            '规模化真训 / torch 三形式 / GPU 内核：需真机与 torch，'
            '不能由静态自证代替，登记 NOT_EXECUTED',
            'V6 推荐在 k0/k4 间摇摆：属测量噪声内的真实不确定，'
            '不能靠声明消除',
        ],
    }
    with open('docs/OMNI_ABSOLUTE_CHEAPER_BOUND.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out['minimal_realization'], ensure_ascii=False, indent=1))
    print('ring K =', K_hist, '| 10M', out['same_caliber_10M'])
    print('verdict', out['verdict'])


if __name__ == '__main__':
    main()
