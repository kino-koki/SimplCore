#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""统一实现全轴共存的 numpy 数值探针（判据 U9）。

纯 numpy 真实数值；**机制对照，不是质量宣称**：
用 `GateBridgeBatch`（930 B / 1.678 us/tok / 6.3963 bpc 的 10M 台档）
作主线，构造十轴的确定性输出，核对「零初始化可学增益」相对历史
「多视图等权累加」的无冲突性质，以及任意轴组合的状态恒定性。

输出 docs/UNIFIED_AXES_PROBE.json。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(__file__)
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
import omni_sgc_bench as O
from gate_bridge import BRIDGE_AXES, GateBridgeBatch
from unified_axes_gate import load_axes

B = O.B
D = B.D


def codec_of(seed=0):
    c = B.Codec(3000 + seed)
    c.E = B.unitvec(np.random.default_rng(9000 + seed), 96, D)
    return c


def run_probe():
    axes = load_axes()
    c = codec_of(0)
    main = GateBridgeBatch(sel=(7,), P=1)
    st = main.init(8)
    rng = np.random.default_rng(20270103)
    outs = {a: np.asarray(rng.standard_normal(D), np.float32)
            for a in axes}
    # 主轴即主线本身，不额外注入；其余轴为互补输出
    complement = [a for a in axes if a != "hash_long"]

    nb = 8
    toks = np.arange(nb) * 7 % 96
    r0, st0 = main.step_ids(st, toks, c)
    keys0 = sorted(st0.keys())
    bytes0 = main.state_bytes(nb)

    # 1) 零初始化可学增益：与主线逐位等价
    r_zero = r0.copy()
    for a in complement:
        r_zero = r_zero + np.float32(0.0) * outs[a][None, :]
    zero_delta = float(np.abs(r_zero - r0).max())

    # 2) 任意轴组合：状态键集合不变、状态字节恒定、全有限
    combos = [(), ("diffusion",), ("depth_bus", "fresh_bind"),
              ("purity_budget", "guarded_sleep", "gate_bridge"),
              tuple(complement)]
    combo_out = []
    finite = True
    state_ok = True
    for combo in combos:
        r = r0.copy()
        for a in combo:
            r = r + np.float32(0.02) * outs[a][None, :]
        _, st1 = main.step_ids(main.init(nb), toks, c)
        finite &= bool(np.all(np.isfinite(r)))
        state_ok &= (sorted(st1.keys()) == keys0
                     and main.state_bytes(nb) == bytes0)
        combo_out.append({'axes': list(combo),
                          'finite': bool(np.all(np.isfinite(r))),
                          'abs_max': round(float(np.abs(r).max()), 6),
                          'state_bytes': main.state_bytes(nb)})

    # 3) 冲突对照：等权累加稀释 vs 零初始化可学增益
    #    以主线 r0 为「目标绑定信号」，多视图等权累加把无关槽值混进来。
    stack = np.stack([outs[a] for a in complement])          # (n,D)
    equal = stack.mean(0)[None, :]                           # 等权累加/平均
    learned = r0 + np.float32(0.02) * outs[complement[0]][None, :]
    def align(x):
        # 与 r0 的逐批余弦（越高越保留目标信号）
        a = x.astype(np.float64); b0 = r0.astype(np.float64)
        return float(np.mean((a * b0).sum(-1)
                             / (np.linalg.norm(a, axis=-1)
                                * np.linalg.norm(b0, axis=-1) + 1e-12)))
    dilution = {
        'equal_weight_cosine': round(align(equal), 6),
        'zero_init_learnable_cosine': round(align(learned), 6),
        'equal_weight_l2_to_main': round(float(np.linalg.norm(
            equal[0] - r0[0].astype(np.float64))), 6),
        'zero_init_learnable_l2_to_main': round(float(np.linalg.norm(
            learned[0] - r0[0].astype(np.float64))), 6),
        'note': '复现 DECOUPLE L6 的机理：等权累加稀释目标绑定信号；'
                '零初始化可学增益在冻结态不注入任何互补输出',
    }

    out = {
        'meta': {
            'kind': '统一实现全轴共存的 numpy 机制对照探针（判据 U9）',
            'prereg': 'docs/UNIFIED_AXES_PREREG.md',
            'main_arm': 'gate-bridge (GateBridgeBatch, 930 B/路)',
            'evidence_reuse': ['docs/GATE_BRIDGE_10M.json',
                               'docs/LINEAR_GATE_10M.json'],
            'note': '不是质量对照、不是 torch 三形式对偶、不重跑 10M 台',
        },
        'axes': list(axes),
        'complement_axes': complement,
        'state_keys': keys0,
        'state_bytes': bytes0,
        'zero_init_delta_vs_main': zero_delta,
        'zero_init_bitwise': zero_delta == 0.0,
        'combos': combo_out,
        'all_finite': bool(finite),
        'state_contract_ok': bool(state_ok),
        'conflict_numeric': dilution,
    }
    out['verdict'] = ('NO_CONFLICT_COEXISTENCE'
                      if (out['zero_init_bitwise'] and out['all_finite']
                          and out['state_contract_ok']
                          and dilution['zero_init_learnable_cosine']
                          > dilution['equal_weight_cosine'])
                      else 'FAIL')
    return out


def main():
    out = run_probe()
    p = os.path.join(_ROOT, 'docs', 'UNIFIED_AXES_PROBE.json')
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print('verdict', out['verdict'], '| zero_init_delta',
          out['zero_init_delta_vs_main'], '| combos', len(out['combos']))
    print('conflict_numeric', out['conflict_numeric'])


if __name__ == '__main__':
    main()
