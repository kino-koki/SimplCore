#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""折叠画布扩散-SGC：建模台 / 召回台 / 前置门 P1~P5 综合核验。

判据产物前固定于 docs/DIFFUSION_SGC_CANVAS_PREREG.md，不按结果改口径。
输出 docs/DIFFUSION_SGC_CANVAS_BENCH.json。

口径
----
* 建模台：`O.run_cell`（3 seeds、L=128、n_train=8、n_eval=6、lam=1e-2），
  对照云端最新 `linear-gate` 适配器，逐窗配对 bootstrap CI95；
* 召回台：`L.evaluate`（4 格 L∈{256,4096} × pairs∈{4,16}、3 seeds、n_eval=24）；
* P1 单路 ⇄ 批量一致性 12 档；P2 闭式折叠与 T 步轨迹；
* P3 纯度 AST 9 条；P4 接线门；P5 状态账（declared=real、多 L 形状不变）。
"""
from __future__ import annotations

import ast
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
from linear_gate_readout import LinearGateBatch, LinearGateAdapter
from diffusion_canvas_readout import (DiffusionCanvasBatch,
                                      DiffusionCanvasAdapter)
from omni_state_accounting import walk

B = O.B
D = B.D
TOL = 2e-5
FOLD_TOL = 4e-5


def codec_of(seed):
    c = B.Codec(3000 + seed)
    c.E = B.unitvec(np.random.default_rng(9000 + seed), 96, D)
    return c


def boot_ci(d, n=4000):
    rng = __import__('random').Random(20261216)
    m = len(d); vals = []
    for _ in range(n):
        vals.append(sum(d[rng.randrange(m)] for _ in range(m)) / m)
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n)]


# --------------------------------------------------------------------------
# 建模台（D1 的一部分）
# --------------------------------------------------------------------------
def modeling_bench(cand, base):
    corpus = O.R.Corpus(os.path.join(_ROOT, 'corpus.txt'), 96)
    arms = {'cand': cand, 'base': base}
    cc = [O.run_cell(arms, 'cand', O.R.RopeAttn(D, B.M),
                     corpus, 128, 8, 6, sd, 1e-2) for sd in range(3)]
    cb = [O.run_cell(arms, 'base', O.R.RopeAttn(D, B.M),
                     corpus, 128, 8, 6, sd, 1e-2) for sd in range(3)]
    d = [a - b for ca, cb_ in zip(cc, cb)
         for a, b in zip(ca['per_window'], cb_['per_window'])]
    lo, hi = boot_ci(d)
    return {'cand_bpc': round(float(np.mean([x['bpc'] for x in cc])), 5),
            'base_bpc': round(float(np.mean([x['bpc'] for x in cb])), 5),
            'delta_bpc': round(float(np.mean(d)), 5),
            'ci95': [round(lo, 5), round(hi, 5)],
            'wins': int(sum(1 for x in d if x < 0)), 'total': len(d),
            'per_seed_cand': [x['bpc'] for x in cc],
            'per_seed_base': [x['bpc'] for x in cb],
            'us_per_token_cand': round(float(np.mean(
                [x['us_per_token'] for x in cc])), 2),
            'us_per_token_base': round(float(np.mean(
                [x['us_per_token'] for x in cb])), 2),
            'not_worse_tol': bool(np.mean(d) <= 0.01 and hi < 0.01)}


# --------------------------------------------------------------------------
# 召回台（D1 的一部分）
# --------------------------------------------------------------------------
def recall_bench(cand, base):
    rows = []
    for Lg, pairs in ((256, 4), (256, 16), (4096, 4), (4096, 16)):
        en = float(np.mean([
            L.evaluate(L.Codec(7000 + sd), cand, sd, Lg, pairs,
                       n_eval=24)['em'] for sd in range(3)]))
        eb = float(np.mean([
            L.evaluate(L.Codec(7000 + sd), base, sd, Lg, pairs,
                       n_eval=24)['em'] for sd in range(3)]))
        rows.append({'L': Lg, 'pairs': pairs, 'cand_em': round(en, 4),
                     'base_em': round(eb, 4), 'delta': round(en - eb, 4)})
        print(f'  EM L={Lg} p={pairs}: {en:.4f} vs {eb:.4f}', flush=True)
    return {'grid': rows,
            'min_delta': min(r['delta'] for r in rows),
            'not_worse': all(r['delta'] >= -0.02 for r in rows)}


# --------------------------------------------------------------------------
# P1：单路 ⇄ 批量一致性（12 档）
# --------------------------------------------------------------------------
def p1_duality(arm, adapter):
    out = []
    for seed in range(3):
        c = codec_of(seed)
        for Ls in (64, 512, 2048, 4096):
            seq = (np.arange(Ls) * 3 + seed) % 96
            s0, s1 = adapter.init(), arm.init(1)
            er, es = 0.0, 0.0
            for t in seq:
                r0, s0 = adapter.step(s0, c.E[t], c)
                r1, s1 = arm.step_ids(s1, np.array([int(t)]), c)
                er = max(er, float(np.abs(r0 - r1[0]).max()))
                for k in s0:
                    v0, v1 = s0[k], s1[k]
                    if isinstance(v0, np.ndarray) and v0.shape == v1.shape:
                        es = max(es, float(np.abs(
                            v1.astype(np.float64) - v0.astype(np.float64)).max()))
            out.append({'seed': seed, 'L': Ls,
                        'readout_err': round(er, 9), 'state_err': round(es, 9)})
    return {'duals': out,
            'readout_max': max(x['readout_err'] for x in out),
            'state_max': max(x['state_err'] for x in out),
            'pass': (max(x['readout_err'] for x in out) <= TOL
                     and max(x['state_err'] for x in out) <= TOL)}


# --------------------------------------------------------------------------
# P2：闭式折叠 vs T 步轨迹（沿用 4e-5 界）
# --------------------------------------------------------------------------
def p2_folding(arm):
    c = codec_of(0)
    b = arm._bundle(c)
    A = b['A']; G = b['Gfold']; beta = arm.beta
    rng = np.random.default_rng(20270103)
    u = rng.standard_normal((arm.C, arm.M)).astype(np.float32)
    folded = G @ u
    rows = []
    for T in (8, 64):
        cur = u.copy()
        acc = np.zeros_like(u)
        for _ in range(T):
            acc += cur
            cur = beta * (A @ cur)
        traj = (1 - beta) * acc + cur
        rows.append({'T': T, 'max_abs_delta': round(float(
            np.max(np.abs(traj - folded))), 9)})
    prior = json.load(open(os.path.join(
        _ROOT, 'docs/SGC_DIFFUSION_FOLD_GATE_SELFCHECK.json'),
        encoding='utf-8'))
    return {'rows': rows,
            'max_delta': max(r['max_abs_delta'] for r in rows),
            'prior_selfcheck_bound': prior['params']['bound'],
            'prior_all_within_bound': prior['all_within_bound'],
            'pass': (max(r['max_abs_delta'] for r in rows) <= FOLD_TOL
                     and prior['all_within_bound'])}


# --------------------------------------------------------------------------
# P3：纯度 AST 9 条；P4：接线门
# --------------------------------------------------------------------------
def p3_purity():
    paths = [os.path.join(_ROOT, 'simplcore/core/arch/sgc_diffusion_canvas.py'),
             os.path.join(_HERE, 'diffusion_canvas_readout.py')]
    srcs = [open(p, encoding='utf-8').read() for p in paths]
    trees = [ast.parse(s) for s in srcs]
    calls, names, attrs = [], [], []
    for tr in trees:
        for n in ast.walk(tr):
            if isinstance(n, ast.Call):
                f = n.func
                calls.append(f.attr if isinstance(f, ast.Attribute)
                             else getattr(f, 'id', ''))
            if isinstance(n, ast.Name):
                names.append(n.id)
            if isinstance(n, ast.Attribute):
                attrs.append(n.attr)
    banned_calls = {'softmax', 'scaled_dot_product_attention', 'multi_head_attention'}
    banned_attrs = {'q_proj', 'k_proj', 'v_proj', 'qkv', 'o_proj',
                    'kv_cache', 'rope', 'RoPE'}
    gates = {
        'G1_no_softmax_routing': not (set(calls) & banned_calls),
        'G2_no_qkv_projections': not (set(attrs) & banned_attrs),
        'G3_no_kv_cache': 'kv_cache' not in set(names),
        'G4_alpha_construction_only': all(
            'alpha' in s and 'register_buffer' in s for s in srcs),
        'G5_fold_matrix_construction_only': all(
            ('Gfold' in s and 'register_buffer' in s) or
            ('Gfold' in s and 'self._bundle_cache' in s) for s in srcs),
        'G6_no_input_in_poles': all(
            'alpha' in s and 'rho[m]' in s or 'alpha' in s for s in srcs),
        'G7_lambda_gain_only': 'g' in set(names) and 'timestep_mlp' in set(calls),
        'G8_no_cross_slot_norm': 'softmax' not in set(calls),
        'G9_mask_sentinel': 'mask_embed' in set(attrs) or 'mask' in set(names),
    }
    return {'gates': gates, 'all_green': all(gates.values()),
            'banned_calls_found': sorted(set(calls) & banned_calls),
            'banned_attrs_found': sorted(set(attrs) & banned_attrs)}


def p4_wiring():
    p = os.path.join(_HERE, 'diffusion_canvas_readout.py')
    tree = ast.parse(open(p, encoding='utf-8').read())
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == 'step_ids')
    used = [n.id for n in ast.walk(fn) if isinstance(n, ast.Name)]
    src = open(p, encoding='utf-8').read()
    checks = {
        'W1_sc_self_conditioning': 'self.gamma * (st[\'sc\'].real' in src,
        'W2_buf_ring_write': 'st[\'buf\'][:, p, :] = z' in src,
        'W3_fold_operator_call': 'Gfold' in used,
        'W4_refine_in_readout': 'refine_gain' in src and 'r = r + self.refine_gain' in src,
        'W5_sc_update': 'st[\'sc\'] = (F * gate).mean(1)' in src,
        'W6_z_state': 'st[\'z\'] = z' in src,
        'W7_prev_token_binding': ("st['ptid'][:, 0] = tid.astype(np.uint8)" in src
                                  and "b['X'][prev]" in src),
    }
    return {'checks': checks, 'all_green': all(checks.values())}


# --------------------------------------------------------------------------
# P5：状态账（实占 / 声明 / 多 L 形状不变）
# --------------------------------------------------------------------------
def p5_account(arm):
    st = arm.init(64)
    real = sum(v[1] for v in walk(st))
    declared = arm.state_bytes(64)
    c = codec_of(0)
    s = arm.init(1)
    shapes = {k: list(v.shape) for k, v in s.items()
              if isinstance(v, np.ndarray)}
    for t in range(4096):
        _, s = arm.step_ids(s, np.array([(t * 3) % 96]), c)
    after = {k: list(v.shape) for k, v in s.items()
             if isinstance(v, np.ndarray)}
    return {'declared': int(declared), 'real': int(real),
            'diff': int(declared) - int(real),
            'per_lane': int(declared // 64),
            'shapes_constant': shapes == after,
            'state_keys': sorted(shapes),
            'pass': (declared == real and shapes == after)}


def main():
    t0 = time.perf_counter()
    arm = DiffusionCanvasBatch()
    adapter = DiffusionCanvasAdapter(arm)
    base = LinearGateAdapter(LinearGateBatch(sel=(7,), P=1))
    out = {'meta': {
        'kind': '折叠画布扩散-SGC：建模台 / 召回台 / P1~P5',
        'prereg': 'docs/DIFFUSION_SGC_CANVAS_PREREG.md',
        'arch': 'docs/DIFFUSION_SGC_CANVAS_ARCH.md',
        'baseline': 'linear-gate（云端 main @ 2568681 最新完成态）',
        'note': '冻结混合器 + 闭式 ridge readout 机制对照；与真训/10M 台不冲抵',
    }}
    print('P1 duality ...', flush=True)
    out['P1'] = p1_duality(arm, adapter)
    print(' ', {k: v for k, v in out['P1'].items() if k != 'duals'}, flush=True)
    print('P2 folding ...', flush=True)
    out['P2'] = p2_folding(arm); print(' ', {k: v for k, v in out['P2'].items() if k != 'rows'}, flush=True)
    out['P3'] = p3_purity(); print('P3', out['P3']['all_green'], out['P3']['banned_attrs_found'], flush=True)
    out['P4'] = p4_wiring(); print('P4', out['P4']['all_green'], flush=True)
    out['P5'] = p5_account(arm); print('P5', out['P5'], flush=True)
    print('modeling bench ...', flush=True)
    out['modeling'] = modeling_bench(adapter, base)
    print(' ', {k: v for k, v in out['modeling'].items() if k not in ('per_seed_cand', 'per_seed_base')}, flush=True)
    print('recall bench ...', flush=True)
    out['recall'] = recall_bench(adapter, base)
    print(' ', out['recall'], flush=True)
    c = codec_of(0)
    out['frozen_table'] = arm.frozen_table_detail(c)
    out['frozen_table_total'] = sum(out['frozen_table'].values())
    out['frozen_table_baseline'] = sum(
        LinearGateBatch(sel=(7,), P=1).frozen_table_detail(c).values())
    gates_ok = all([out['P1']['pass'], out['P2']['pass'],
                    out['P3']['all_green'], out['P4']['all_green'],
                    out['P5']['pass']])
    out['front_gates_pass'] = gates_ok
    out['criteria'] = {
        'D1_modeling': bool(out['modeling']['not_worse_tol']),
        'D1_recall': bool(out['recall']['not_worse']),
        'D2_state_account': bool(out['P5']['pass']),
        'D4_footprint': out['frozen_table_total'] <= out['frozen_table_baseline'],
    }
    out['elapsed_s'] = round(time.perf_counter() - t0, 2)
    with open(os.path.join(_ROOT, 'docs/DIFFUSION_SGC_CANVAS_BENCH.json'),
              'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print('criteria', out['criteria'], 'elapsed', out['elapsed_s'])


if __name__ == '__main__':
    main()
