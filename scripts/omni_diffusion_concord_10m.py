#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""收敛互补型全新 Omni-SGC：10M 同口径台（判据 K1~K5）。

与 scripts/linear_gate_10m.py **完全同口径**（10,000,000 token / 64 路 /
同 corpus / codec / ridge readout / 同批 token / 同负载 / 同 marks 与 CE 采样），
臂集合新增 ``diffusion-canvas``，保留全部云端臂（含判负档）作同轮对照，不删不改写。

新增（产物前固定，见 docs/DIFFUSION_SGC_CANVAS_PREREG.md）：
* 逐样本配对 CE（每 500 步 × 64 路）→ Δbpc / 配对 bootstrap CI95 / 赢样本数；
* 10 档 marks 的 us/tok 逐档比值 → R_t 的 CI 下界；
* 状态实占与冻结表逐项账目。

输出 docs/OMNI_DIFFUSION_CONCORD_10M.json。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np

_HERE = os.path.dirname(__file__)
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
import omni_sgc_bench as O
import omni_10m_bench as T
from omni_10m_vectorized_chk import BatchVectorizedSymmetricChk
from reduced_spectrum_batch import ReducedSpectrumBatch
from folded_readout import FoldedReadoutBatch
from gram_linearized_readout import GramLinearizedBatch
from linear_gate_readout import LinearGateBatch
from diffusion_canvas_readout import DiffusionCanvasBatch
from diffusion_canvas_unified_readout import DiffusionCanvasUnifiedBatch
from omni_diffusion_complement_readout import OmniDiffusionComplementBatch
from omni_diffusion_harmony_readout import OmniDiffusionHarmonyBatch
from omni_diffusion_concord_readout import (OmniDiffusionConcordBatch,
                                            STATE_BYTES_PER_LANE as CONCORD_STATE)
from omni_state_accounting import walk

B = O.B
D = B.D


def run_step(arm, st, x, tok, codec):
    if hasattr(arm, 'step_ids'):
        return arm.step_ids(st, tok, codec)
    return arm.step(st, x, codec)


def boot_ci(d, n=4000):
    rng = random.Random(20261216)
    m = len(d)
    if m == 0:
        return 0.0, 0.0
    vals = []
    for _ in range(n):
        vals.append(sum(d[rng.randrange(m)] for _ in range(m)) / m)
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokens', type=int, default=10_000_000)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--out', default='docs/OMNI_DIFFUSION_CONCORD_10M.json')
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    t_all = time.perf_counter()

    total, nb = a.tokens, a.batch
    steps = total // nb
    assert steps * nb == total
    if a.quick:
        total, steps = nb * 2000, 2000
    corpus = O.R.Corpus(os.path.join(_ROOT, 'corpus.txt'), 96)
    codec = B.Codec(3000)
    codec.E = B.unitvec(np.random.default_rng(9000), 96, D)
    ids = corpus.ids

    arms = {
        'mamba3': T.BatchMamba3(),
        'sgc-omni': T.BatchOmni(),
        'omni-unified-zp': BatchVectorizedSymmetricChk(zero_pole=True),
        'reduced-spectrum': ReducedSpectrumBatch(sel=(7,), P=1),
        'folded-readout': FoldedReadoutBatch(sel=(7,), P=1),
        'gram-linearized': GramLinearizedBatch(sel=(7,), P=1),
        'linear-gate': LinearGateBatch(sel=(7,), P=1),
        'diffusion-canvas': DiffusionCanvasBatch(),
        'diffusion-canvas-unified': DiffusionCanvasUnifiedBatch(),
        'omni-diffusion-complement': OmniDiffusionComplementBatch(),
        'omni-diffusion-harmony': OmniDiffusionHarmonyBatch(),
        'omni-diffusion-concord': OmniDiffusionConcordBatch(),
    }
    tr, _ = corpus.windows(128, 8, 6, 0)
    W_by_arm = {}
    for name, arm in arms.items():
        single = (arm.uad if hasattr(arm, 'uad')
                  else getattr(arm, 'single', None))
        Ftr = [O.features(name, single, codec, w,
                          O.R.RopeAttn(D, B.M), 0) for w in tr]
        W_by_arm[name] = O.R.fit_readout(Ftr, tr, corpus.V, 1e-2)
    print('readouts fitted', flush=True)

    out = {'meta': {
        'kind': '收敛互补型全新 Omni-SGC vs 云端最新 Omni：10M 同口径台',
        'prereg': 'docs/OMNI_DIFFUSION_CONCORD_PREREG.md',
        'arch': 'docs/DIFFUSION_SGC_CANVAS_ARCH.md',
        'tokens': total, 'batch': nb, 'steps_per_lane': steps,
        'corpus': 'corpus.txt 确定性循环扩展（非独立语料）',
        'corpus_sha': corpus.sha, 'D': D, 'V': corpus.V,
        'same_caliber_as': 'scripts/linear_gate_10m.py',
        'baseline': 'linear-gate（云端 main @ 2568681 最新完成态），取同轮重跑值',
        'note': '不是端到端梯度真训；建模台 / 10M 台 / step 中位三口径不冲抵',
    }, 'arms': {}}
    ce_vec = {name: [] for name in arms}
    for name, arm in arms.items():
        W = W_by_arm[name]
        st = arm.init(nb)
        t0 = time.perf_counter()
        marks, ce_samples = [], []
        for k in range(steps):
            tok = ids[(np.arange(nb) + k * 7) % len(ids)]
            x = codec.E[tok]
            r, st = run_step(arm, st, x, tok, codec)
            if (k + 1) % max(1, steps // 10) == 0:
                dt = time.perf_counter() - t0
                marks.append({'tokens': (k + 1) * nb,
                              'us_per_token': round(dt / ((k + 1) * nb) * 1e6, 3),
                              'state_bytes': arm.state_bytes(nb),
                              'finite': bool(np.all(np.isfinite(r))),
                              'abs_max': round(float(np.abs(r).max()), 5)})
            if (k + 1) % 500 == 0:
                logits = (r @ W)[:, :corpus.V]
                logits -= logits.max(-1, keepdims=True)
                lp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
                nxt = ids[(np.arange(nb) + k * 7 + 1) % len(ids)]
                ce = -lp[np.arange(nb), nxt] / math.log(2)
                ce_vec[name].append(ce.astype(np.float64))
                ce_samples.append(float(ce.mean()))
        wall = time.perf_counter() - t0
        us = [m['us_per_token'] for m in marks]
        out['arms'][name] = {
            'wall_s': round(wall, 2),
            'state_bytes_total': arm.state_bytes(nb),
            'state_bytes_per_lane': arm.state_bytes(nb) // nb,
            'state_constant': len({m['state_bytes'] for m in marks}) == 1,
            'throughput_first': us[0], 'throughput_last': us[-1],
            'throughput_ratio': round(us[-1] / us[0], 4),
            'all_finite': all(m['finite'] for m in marks),
            'stream_bpc': round(float(np.mean(ce_samples)), 4),
            'marks': marks}
        print(f"{name:20s} wall={wall:.1f}s "
              f"state={arm.state_bytes(nb)//nb} "
              f"us/tok {us[0]:.3f}->{us[-1]:.3f} "
              f"bpc={out['arms'][name]['stream_bpc']}", flush=True)

    A = out['arms']
    # ---- 配对 CE（同批 token、逐路逐样本） --------------------------------
    def paired(name_a, name_b):
        da = np.concatenate(ce_vec[name_a]); db = np.concatenate(ce_vec[name_b])
        assert da.shape == db.shape
        d = da - db
        lo, hi = boot_ci(d.tolist())
        return {'mean_delta_bpc': round(float(d.mean()), 5),
                'ci95': [round(lo, 5), round(hi, 5)],
                'wins': int((d < 0).sum()), 'total': int(d.size),
                'win_ratio': round(float((d < 0).mean()), 4)}
    # ---- 时间比序列（10 档 marks） ----------------------------------------
    ua = [m['us_per_token'] for m in A['omni-diffusion-concord']['marks']]
    ub = [m['us_per_token'] for m in A['linear-gate']['marks']]
    rt = [x / y for x, y in zip(ua, ub)]
    rt_lo, rt_hi = boot_ci(rt)
    # ---- 状态账（实占 vs 声明） -------------------------------------------
    st_check = arms['omni-diffusion-concord'].init(nb)
    real = sum(v[1] for v in walk(st_check))
    declared = arms['omni-diffusion-concord'].state_bytes(nb)
    frozen = arms['omni-diffusion-concord'].frozen_table_detail(codec)
    linear_frozen = arms['linear-gate'].frozen_table_detail(codec)

    new, base = A['omni-diffusion-concord'], A['linear-gate']
    out['comparison'] = {
        'paired_bpc_vs_linear_gate': paired('omni-diffusion-concord', 'linear-gate'),
        'paired_bpc_vs_mamba3': paired('omni-diffusion-concord', 'mamba3'),
        'time_ratio_last': round(new['throughput_last'] / base['throughput_last'], 4),
        'time_ratio_ci95': [round(rt_lo, 4), round(rt_hi, 4)],
        'time_ratio_series': [round(x, 4) for x in rt],
        'state_bytes': new['state_bytes_per_lane'],
        'state_ratio_to_linear_gate': round(new['state_bytes_per_lane'] / base['state_bytes_per_lane'], 4),
        'state_constant': new['state_constant'], 'all_finite': new['all_finite'],
        'state_account': {'declared': int(declared), 'real': int(real),
                          'diff': int(declared) - int(real),
                          'per_lane_declared': CONCORD_STATE},
        'frozen_table_canvas': frozen,
        'frozen_table_canvas_total': sum(frozen.values()),
        'frozen_table_linear_gate': linear_frozen,
        'frozen_table_linear_gate_total': sum(linear_frozen.values()),
        'stream_bpc': new['stream_bpc'],
        'stream_bpc_vs_linear_gate': round(new['stream_bpc'] - base['stream_bpc'], 5),
        'stream_bpc_vs_mamba3': round(new['stream_bpc'] - A['mamba3']['stream_bpc'], 5),
    }
    c = out['comparison']
    d1 = c['paired_bpc_vs_linear_gate']['ci95'][1] < 0
    d2 = (c['state_bytes'] < base['state_bytes_per_lane']
          and c['state_constant'] and c['all_finite'] and c['state_account']['diff'] == 0)
    d3 = c['time_ratio_last'] <= 1.00
    d4 = (c['frozen_table_canvas_total'] <= c['frozen_table_linear_gate_total'])
    out['cost_registration'] = {'state_cheaper_than_baseline': d2,
                              'time_not_worse_than_baseline': d3,
                              'frozen_table_not_worse_than_baseline': d4,
                              'note': 'K2 三成本口径逐项判定；新臂 347 B / 5864 B'}
    sgc = [n for n in A if n != 'mamba3' and n != 'omni-diffusion-concord']
    out['criteria'] = {'K1_stronger_10m': d1,
                       'K1_bpc_le_every_sgc': bool(
                           all(new['stream_bpc'] <= A[n]['stream_bpc'] + 1e-9
                               for n in sgc)),
                       'K2_state_cheaper': d2,
                       'K2_time_cheaper': d3,
                       'K2_footprint_cheaper': d4,
                       'best_sgc_stream_bpc': min(A[n]['stream_bpc'] for n in sgc)}
    denied = c['paired_bpc_vs_linear_gate']['ci95'][0] > 0
    out['verdict_10m'] = ('PASS_COMPLEMENT_10M' if d1 else 'DENIED_10M' if denied else 'PARTIAL_10M')
    out['elapsed_s'] = round(time.perf_counter() - t_all, 2)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print('comparison', json.dumps(c, ensure_ascii=False)[:1200])
    print('criteria', out['criteria'], 'verdict_10m', out['verdict_10m'],
          'elapsed', out['elapsed_s'])


if __name__ == '__main__':
    main()
