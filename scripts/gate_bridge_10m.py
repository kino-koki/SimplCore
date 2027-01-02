#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""冻结常量包桥接轮在 10M 同口径台上的实测（判据 B5）。

与 `linear_gate_10m.py` 完全同口径（10,000,000 token / 64 路 /
同 corpus / codec / ridge readout / 同批 token），臂集合新增
`gate-bridge`，保留全部既有臂（含 S6 判负档 `gram-linearized`）
作同轮对照，不删不改写。

输出 docs/GATE_BRIDGE_10M.json。
"""
from __future__ import annotations

import argparse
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
import omni_10m_bench as T
from omni_10m_vectorized_chk import BatchVectorizedSymmetricChk
from reduced_spectrum_batch import ReducedSpectrumBatch
from folded_readout import FoldedReadoutBatch
from gram_linearized_readout import GramLinearizedBatch
from linear_gate_readout import LinearGateBatch
from gate_bridge import GateBridgeBatch, GateBridgeAdapter

B = O.B
D = B.D


def run_step(arm, st, x, tok, codec):
    if hasattr(arm, 'step_ids'):
        return arm.step_ids(st, tok, codec)
    return arm.step(st, x, codec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokens', type=int, default=10_000_000)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--out', default='docs/GATE_BRIDGE_10M.json')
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
        'gate-bridge': GateBridgeBatch(sel=(7,), P=1),
    }
    tr, _ = corpus.windows(128, 8, 6, 0)
    W_by_arm = {}
    for name, arm in arms.items():
        # 桥接档的折叠落在批量档常量包上，故 readout 必须由同一实现的
        # 单路适配器拟合，保证 W 与流式路径 r 逐式同口径（非选档、非改判据）。
        single = (GateBridgeAdapter(GateBridgeBatch(sel=(7,), P=1))
                  if name == 'gate-bridge' else arm.single)
        Ftr = [O.features(name, single, codec, w,
                          O.R.RopeAttn(D, B.M), 0) for w in tr]
        W_by_arm[name] = O.R.fit_readout(Ftr, tr, corpus.V, 1e-2)
    print('readouts fitted', flush=True)

    out = {'meta': {
        'kind': '冻结常量包桥接轮 10M 同口径台',
        'prereg': 'docs/GATE_BRIDGE_PREREG.md',
        'tokens': total, 'batch': nb, 'steps_per_lane': steps,
        'corpus': 'corpus.txt 确定性循环扩展（非独立语料）',
        'corpus_sha': corpus.sha, 'D': D, 'V': corpus.V,
        'same_caliber_as': 'docs/LINEAR_GATE_10M.json',
        'note': '不是端到端梯度真训；建模台 / 10M 台 / step 中位三口径不冲抵',
    }, 'arms': {}}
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
                ce_samples.append(float(-lp[np.arange(nb), nxt].mean()
                                        / math.log(2)))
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
    m3 = A['mamba3']['throughput_last']
    omni = A['sgc-omni']['throughput_last']
    gate = A['linear-gate']['throughput_last']
    new = A['gate-bridge']
    out['comparison'] = {
        'mamba3_us_per_token': m3,
        'sgc_omni_us_per_token': omni,
        'linear_gate_us_per_token': gate,
        'gate_bridge_us_per_token': new['throughput_last'],
        'time_ratio_to_mamba3': round(new['throughput_last'] / m3, 4),
        'time_not_worse_than_mamba3': new['throughput_last'] <= m3,
        'time_vs_omni': round(new['throughput_last'] / omni, 4),
        'omni_speedup': round(omni / new['throughput_last'], 4),
        'time_vs_linear_gate': round(new['throughput_last'] / gate, 4),
        'time_ratio_to_folded': round(
            new['throughput_last']
            / A['folded-readout']['throughput_last'], 4),
        'time_ratio_to_failed_gram': round(
            new['throughput_last']
            / A['gram-linearized']['throughput_last'], 4),
        'state_bytes': new['state_bytes_per_lane'],
        'state_ratio_to_mamba3': round(
            new['state_bytes_per_lane'] / 1152, 4),
        'state_ratio_to_omni': round(
            new['state_bytes_per_lane'] / A['sgc-omni']['state_bytes_per_lane'], 4),
        'state_within_u5a': new['state_bytes_per_lane'] <= 1152,
        'stream_bpc': new['stream_bpc'],
        'stream_bpc_vs_mamba3': round(
            new['stream_bpc'] - A['mamba3']['stream_bpc'], 4),
        'stream_bpc_vs_omni': round(
            new['stream_bpc'] - A['sgc-omni']['stream_bpc'], 4),
        'stream_bpc_vs_v12': round(
            new['stream_bpc'] - A['omni-unified-zp']['stream_bpc'], 4),
        'stream_bpc_vs_gate': round(
            new['stream_bpc'] - A['linear-gate']['stream_bpc'], 4),
        'state_constant': new['state_constant'],
        'all_finite': new['all_finite'],
    }
    out['verdict'] = ('BRIDGE_LEVER_ATTAINABLE'
                      if (out['comparison']['time_vs_omni'] <= 0.5
                          and out['comparison']['time_vs_linear_gate'] <= 1.10
                          and out['comparison']['state_within_u5a']
                          and out['comparison']['state_constant']
                          and out['comparison']['all_finite'])
                      else 'FAIL')
    out['elapsed_s'] = round(time.perf_counter() - t_all, 2)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print('comparison', out['comparison'], 'verdict', out['verdict'],
          'elapsed', out['elapsed_s'])


if __name__ == '__main__':
    main()
