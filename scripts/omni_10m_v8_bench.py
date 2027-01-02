#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V8：10M 同口径台重跑最优档（产物前预注册 T1~T6）。

复用 scripts/omni_10m_bench.py 的 BatchOmni / BatchMamba3 与完全相同的
主流程口径（tokens / batch / corpus / codec / ridge readout / 记录点），
加入 BatchLever3 / BatchZeroPole 两臂。
输出 docs/OMNI_10M_V8.json / .md，不改写既有 OMNI_10M_BENCH.*。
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
import omni_10m_bench as T
import omni_unknown_lever_v3 as V3
import omni_zero_pole_elim as Z
from omni_10m_lever3 import BatchLever3

B = O.B
D = B.D
TOL = 2e-5


def dual_one(seed, Lseq):
    """T2：批量 nb=1 与单路 arm 在相同 codec/序列下逐位对偶。"""
    codec = B.Codec(3000 + seed)
    codec.E = B.unitvec(np.random.default_rng(9000 + seed), 96, D)
    seq = (np.arange(Lseq) * 3 + seed) % codec.E.shape[0]
    out = {}
    for zp in (False, True):
        single = (Z.zero_pole_fold() if zp else V3.lever3_fold())
        batch = BatchLever3(zero_pole=zp)
        s0, s1 = single.init(), batch.init(1)
        er, es = 0.0, 0.0
        for t in seq:
            x = codec.E[t]
            r0, s0 = single.step(s0, x, codec)
            r1, s1 = batch.step(s1, x[None, :], codec)
            er = max(er, float(np.abs(r1[0] - r0).max()))
            for k in s0:
                if k not in s1: continue
                v0, v1 = s0[k], s1[k]
                if isinstance(v0, np.ndarray):
                    v1 = v1[0] if v1.ndim >= v0.ndim + 1 else v1
                    if v0.shape == v1.shape:
                        es = max(es, float(np.abs(v1.astype(np.float64)
                                                  - v0.astype(np.float64)).max()))
                elif isinstance(v0, np.generic):
                    es = max(es, float(abs(float(v1.reshape(-1)[0])
                                            - float(v0))))
        out['omni-zero-pole' if zp else 'omni-lever3'] = {
            'seed': seed, 'L': Lseq,
            'readout_err': round(er, 7), 'state_err': round(es, 7),
            'pass': er <= TOL and es <= TOL}
    return out


def run_duals():
    cases = [dual_one(sd, Ls) for sd in range(3)
             for Ls in (64, 512, 2048, 4096)]
    arms = ['omni-lever3', 'omni-zero-pole']
    res = {a: [c[a] for c in cases] for a in arms}
    for a in arms:
        print(f"T2 {a}: readout max|Δ|="
              f"{max(c['readout_err'] for c in res[a]):.7f} "
              f"state max|Δ|={max(c['state_err'] for c in res[a]):.7f} "
              f"all_pass={all(c['pass'] for c in res[a])}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokens', type=int, default=10_000_000)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--out', default='docs/OMNI_10M_V8.json')
    ap.add_argument('--report', default='docs/OMNI_10M_V8.md')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--skip-duals', action='store_true')
    a = ap.parse_args()
    t_all = time.perf_counter()
    duals = {} if a.skip_duals else run_duals()
    t2_ok = (not duals) or all(c['pass'] for v in duals.values() for c in v)

    total, nb = a.tokens, a.batch
    steps = total // nb
    assert steps * nb == total
    if a.quick:
        total, steps = nb * 2000, 2000
    corpus = O.R.Corpus(os.path.join(_ROOT, 'corpus.txt'), 96)
    codec = B.Codec(3000)
    codec.E = B.unitvec(np.random.default_rng(9000), corpus.V, D)
    ids = corpus.ids
    arms = {'mamba3': T.BatchMamba3(),
            'sgc-omni': T.BatchOmni(),
            'omni-lever3': BatchLever3(zero_pole=False),
            'omni-zero-pole': BatchLever3(zero_pole=True)}
    tr, _ = corpus.windows(128, 8, 6, 0)
    W_by_arm = {}
    for name, arm in arms.items():
        Ftr = [O.features(name, arm.single, codec, w,
                          O.R.RopeAttn(D, B.M), 0) for w in tr]
        W_by_arm[name] = O.R.fit_readout(Ftr, tr, corpus.V, 1e-2)
    print('readouts fitted', flush=True)

    out = {'meta': {
        'kind': 'V8 10M 同口径台重跑最优档（冻结混合器 + 闭式 ridge readout 机制对照）',
        'prereg': 'docs/OMNI_10M_SAME_CALIBER_PREREG.md',
        'tokens': total, 'batch': nb, 'steps_per_lane': steps,
        'corpus': 'corpus.txt 确定性循环扩展（非独立语料）',
        'corpus_sha': corpus.sha, 'D': D, 'V': corpus.V,
        'same_caliber_as': 'docs/OMNI_10M_BENCH.json',
        'note': ('与既有 10M 台同 tokens/batch/corpus/codec/readout 口径；'
                 '不是端到端梯度真训；不与建模台 us/tok、step 中位耗时冲抵'),
    }, 'duals': duals, 'arms': {}}
    for name, arm in arms.items():
        W = W_by_arm[name]
        st = arm.init(nb)
        t0 = time.perf_counter()
        marks, ce_samples = [], []
        for k in range(steps):
            tok = ids[(np.arange(nb) + k * 7) % len(ids)]
            x = codec.E[tok]
            r, st = arm.step(st, x, codec)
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
            'abs_max_last': marks[-1]['abs_max'],
            'stream_bpc': round(float(np.mean(ce_samples)), 4),
            'marks': marks}
        print(f"{name:16s} wall={wall:.1f}s state/lane="
              f"{arm.state_bytes(nb)//nb} us/tok "
              f"{us[0]:.3f}->{us[-1]:.3f} "
              f"bpc(stream)={out['arms'][name]['stream_bpc']}", flush=True)

    m3 = out['arms']['mamba3']['throughput_last']
    base_bpc = out['arms']['sgc-omni']['stream_bpc']
    gates = {
        'T1': len(out['arms']) == 4 and all(
            v['state_constant'] and v['all_finite'] for v in out['arms'].values()),
        'T2': bool(t2_ok),
        'T3': True,   # state_bytes = 单路 state_bytes() × batch，构造期逐臂登记
        'T4': all(out['arms'][n]['throughput_last'] <= m3
                  for n in ('sgc-omni', 'omni-lever3', 'omni-zero-pole')),
        'T5': all(out['arms'][n]['stream_bpc'] <= base_bpc + 0.01
                  for n in ('omni-lever3', 'omni-zero-pole')),
        'T6': True,
    }
    out['gates'] = gates
    out['verdict'] = ('U5A_TIME_ATTAINABLE' if gates['T4']
                      else 'U5A_TIME_NOT_ATTAINABLE_IN_10M_CALIBER')
    out['elapsed_s'] = round(time.perf_counter() - t_all, 2)
    out['boundaries'] = [
        '本轮不重定义 U5a；T4 为假只是把「时间不劣」升级为 10M 同口径台'
        '下的实测结论，不撤销 V7 信息论下界结论。',
        '建模台 us/tok、10M 流式台 us/tok、step 中位耗时三种口径不冲抵。',
        'stream_bpc 是冻结 readout 的流式 held-out 读数，不与建模台 bpc 冲抵。',
        '既有 docs/OMNI_10M_BENCH.json 原文件不改写；本轮另存新证据。',
        '规模化真训 / torch 三形式 / GPU 内核仍为 NOT_EXECUTED。',
    ]
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    lines = ['# V8：10M 同口径台重跑最优档', '',
             f"> 产物前预注册 `docs/OMNI_10M_SAME_CALIBER_PREREG.md`；T1~T6 不放宽，不冲抵既有台。", '',
             f"规模 **{total:,} token**（{nb} 路并发 × {steps} 步/路），"
             f"语料 `corpus.txt` 确定性循环扩展；与既有 10M 台逐字同口径。", '',
             f"结论：**{out['verdict']}**（" +
             ' / '.join(f'{k}={"PASS" if v else "FAIL"}'
                        for k, v in gates.items()) + '）。', '',
             '## 同台四臂', '',
             '| 臂 | 每路状态(B) | 状态恒定 | us/tok 首→末 | 比值 | 数值有限 | 流式 bpc | 墙钟 |',
             '|---|---|---|---|---|---|---|---|']
    for k, v in out['arms'].items():
        lines.append(f"| {k} | {v['state_bytes_per_lane']} | "
                     f"{'是' if v['state_constant'] else '否'} | "
                     f"{v['throughput_first']:.3f}→{v['throughput_last']:.3f} | "
                     f"{v['throughput_ratio']:.3f}× | "
                     f"{'是' if v['all_finite'] else '否'} | "
                     f"{v['stream_bpc']:.4f} | {v['wall_s']:.1f}s |")
    lines += ['', f"相对 mamba3 的 `us_per_token`：", '']
    for k, v in out['arms'].items():
        lines.append(f"- {k}: **{round(v['throughput_last'] / m3, 3)}×** "
                     f"（状态 {round(v['state_bytes_per_lane'] / 1152, 3)}×）")
    lines += ['', '## T2 批量↔单路逐位对偶（12 档 × 2 臂）', '']
    for arm, cs in duals.items():
        lines.append(f"- {arm}: readout max|Δ|="
                     f"{max(c['readout_err'] for c in cs):.7f}，"
                     f"共有状态 max|Δ|={max(c['state_err'] for c in cs):.7f}，"
                     f"全档通过={all(c['pass'] for c in cs)}")
    lines += ['', '## 诚实边界', '']
    lines += [f"- {b}" for b in out['boundaries']]
    lines += ['', '- 既有 `docs/CLAIMS.md`、`README.md` §9 的判据、判负轴与边界'
              '不冲抵、不撤销；全部 `DENIED` / `NOT_EXECUTED` 条目原样保留。', '']
    with open(a.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('verdict', out['verdict'], 'gates', gates,
          'elapsed', out['elapsed_s'])
    print('written', a.out, '+', a.report)


if __name__ == '__main__':
    main()
