#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""和谐互补型全新 Omni-SGC：建模台 / 召回台 / 前置门 P1~P5 综合核验。

判据产物前固定于 docs/OMNI_DIFFUSION_HARMONY_PREREG.md。
复用上一轮 diffusion_canvas_bench 的台架函数（逐式同口径），
前置门检查器针对本轮新臂重写（产物前固定，不按结果改）。
输出 docs/OMNI_DIFFUSION_HARMONY_BENCH.json。
"""
from __future__ import annotations

import ast
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(__file__)
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
import diffusion_canvas_bench as P
import omni_sgc_bench as O
from linear_gate_readout import LinearGateBatch, LinearGateAdapter
from omni_diffusion_harmony_readout import (OmniDiffusionHarmonyBatch,
                                            STATE_BYTES_PER_LANE)

B = O.B
D = B.D
TOL = 2e-5
FOLD_TOL = 4e-5


def p2_folding(arm):
    c = P.codec_of(0)
    G, A = arm._bundle(c)['Gfold'], arm._bundle(c)['A']
    rng = np.random.default_rng(20270103)
    u = rng.standard_normal((arm.C, D)).astype(np.float32)
    folded = G @ u
    rows = []
    for T in (8, 64):
        cur, acc = u.copy(), np.zeros_like(u)
        for _ in range(T):
            acc += cur
            cur = arm.beta * (A @ cur)
        traj = (1 - arm.beta) * acc + cur
        rows.append({'T': T, 'max_abs_delta': round(float(
            np.max(np.abs(traj - folded))), 9)})
    return {'rows': rows, 'max_delta': max(r['max_abs_delta'] for r in rows),
            'pass': max(r['max_abs_delta'] for r in rows) <= FOLD_TOL}


def p3_purity():
    p = os.path.join(_HERE, 'omni_diffusion_harmony_readout.py')
    src = open(p, encoding='utf-8').read()
    tr = ast.parse(src)
    calls, attrs, names = set(), set(), set()
    for n in ast.walk(tr):
        if isinstance(n, ast.Call):
            f = n.func
            calls.add(f.attr if isinstance(f, ast.Attribute)
                      else getattr(f, 'id', ''))
        if isinstance(n, ast.Attribute):
            attrs.add(n.attr)
        if isinstance(n, ast.Name):
            names.add(n.id)
    gates = {
        'G1_no_softmax_routing': not (calls & {'softmax', 'scaled_dot_product_attention'}),
        'G2_no_qkv_projections': not (attrs & {'q_proj', 'k_proj', 'v_proj', 'qkv'}),
        'G3_no_kv_cache_rope': not (attrs & {'kv_cache', 'rope', 'RoPE', 'o_proj'}),
        'G4_fold_matrix_construction_only': ('_bundle_cache' in src and 'np.linalg.solve' in src),
        'G5_poles_constants_only': ('alpha = np.array' in src and 'np.linalg.eigvalsh' in src),
        'G6_no_input_in_poles': 'tok' not in src.split('def _bundle')[1].split('def frozen_table_detail')[0],
        # 精确检查「极点数组 α 的定义段」不含 λ；构造期增益键名 'lam_g'
        # 含子串 lam，曾被子串审计误判（与仓库 purity.py 命名坑同类）
        'G7_no_lambda_in_poles': 'lam' not in src.split('alpha = np.array')[1].split('a = np.full')[0],
        'G8_gate_and_frozen_gain': 'np.quantile' in src and "'lam_g': 2.0" in src,
        'G9_no_zv_frozen': 'ZV' not in src and "'X': np.asarray(X" in src,
    }
    return {'gates': gates, 'all_green': all(gates.values()),
            'banned_calls_found': sorted(calls & {'softmax', 'scaled_dot_product_attention'})}


def p4_wiring():
    p = os.path.join(_HERE, 'omni_diffusion_harmony_readout.py')
    src = open(p, encoding='utf-8').read()
    checks = {
        'W1_gram_gate_read': "u = (G[key] * G[tid[:, None]]).sum(-1) - gb" in src,
        'W2_instant_zv_folding': "b['Zt'][v[idx, jj].astype(np.int64)]" in src
                                 and "@ b['val_proj']" in src,
        'W3_no_zv_construction': "_zproj" not in src and "'ZV'" not in src,
        'W4_lti_pole_state': "z = st['z'] * alpha[None, :]" in src,
        'W5_sigma_free_write': 'wg[:, 0] > 0' in src,
        'W6_sc_every_step': "self.gamma * (st['sc'].real @ Pout.T)" in src,
        'W7_canvas_ring_write': "st['canvas'][:, p] = tu" in src,
        'W8_fold_operator': "np.einsum('cd,bde->bce', b['Gfold'], H)" in src,
        'W9_sc_update_and_refine': "st['sc'] = ((F * gate).mean(1) @ Pin)" in src
                                   and 'r + self.refine_gain * ref' in src,
    }
    return {'checks': checks, 'all_green': all(checks.values())}

def main():
    t0 = time.perf_counter()
    arm = OmniDiffusionHarmonyBatch()
    adapter = arm.uad
    base = LinearGateAdapter(LinearGateBatch(sel=(7,), P=1))
    out = {'meta': {
        'kind': '和谐互补型全新 Omni-SGC：建模台 / 召回台 / P1~P5',
        'prereg': 'docs/OMNI_DIFFUSION_HARMONY_PREREG.md',
        'baseline': 'linear-gate（云端 main @ 2568681 最新完成态）',
        'state_bytes_per_lane': STATE_BYTES_PER_LANE,
        'note': '冻结混合器 + 闭式 ridge readout 机制对照；与真训/10M 台不冲抵',
    }}
    print('P1 duality ...', flush=True)
    out['P1'] = P.p1_duality(arm, adapter)
    print(' ', {k: v for k, v in out['P1'].items() if k != 'duals'}, flush=True)
    out['P2'] = p2_folding(arm); print('P2', out['P2'], flush=True)
    out['P3'] = p3_purity(); print('P3', out['P3']['gates'], flush=True)
    out['P4'] = p4_wiring(); print('P4', out['P4']['checks'], flush=True)
    out['P5'] = P.p5_account(arm); print('P5', out['P5'], flush=True)
    print('modeling bench ...', flush=True)
    out['modeling'] = P.modeling_bench(adapter, base)
    print(' ', {k: v for k, v in out['modeling'].items()
                if k not in ('per_seed_cand', 'per_seed_base')}, flush=True)
    print('recall bench ...', flush=True)
    out['recall'] = P.recall_bench(adapter, base)
    print(' ', out['recall'], flush=True)
    c = P.codec_of(0)
    out['frozen_table'] = arm.frozen_table_detail(c)
    out['frozen_table_total'] = sum(out['frozen_table'].values())
    out['frozen_table_baseline'] = sum(
        LinearGateBatch(sel=(7,), P=1).frozen_table_detail(c).values())
    out['front_gates_pass'] = all([out['P1']['pass'], out['P2']['pass'],
                                   out['P3']['all_green'], out['P4']['all_green'],
                                   out['P5']['pass']])
    out['criteria'] = {
        'H1_modeling_strict': bool(out['modeling']['ci95'][1] < 0
                                   and out['modeling']['delta_bpc'] < 0),
        'H1_recall': bool(out['recall']['not_worse']),
        'H3_front_gates': bool(out['front_gates_pass']),
        'H2_state_registered': bool(out['P5']['pass']),
        'H2_footprint_registered': out['frozen_table_total'] <= out['frozen_table_baseline'],
    }
    out['elapsed_s'] = round(time.perf_counter() - t0, 2)
    with open(os.path.join(_ROOT, 'docs/OMNI_DIFFUSION_HARMONY_BENCH.json'),
              'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print('criteria', out['criteria'], 'elapsed', out['elapsed_s'])


if __name__ == '__main__':
    main()
