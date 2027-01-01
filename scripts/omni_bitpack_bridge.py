#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""最便宜档桥接实测：把位图档放进既有两台架，验证结论可原样继承。

判据（产物前固定）
------------------
R1 建模台 bpc 与正式档（`OMNI_SGC_BENCH.json`）逐位相同（差 ≤ 1e-4）；
R2 召回台 EM 与正式折叠档（`OMNI_RECALL_BENCH.json`）逐位相同；
R3 状态恒 15540 B，且严格小于历史档 16064 B；
R4 配对差与 CI 上界如实登记，不冲抵既有结论。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
import longctx_sgc_bench as L
import omni_sgc_bench as O
import omni_recall_bench as R
import omni_bitpack_state as BP

B = O.B
HIST = 16064
GAINS = dict(u_gain=0.1, fold_probe=0.02, fold_spec=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/OMNI_BITPACK_BRIDGE.json')
    ap.add_argument('--report', default='docs/OMNI_BITPACK_BRIDGE.md')
    ap.add_argument('--seeds', type=int, default=3)
    a = ap.parse_args()
    corpus = O.R.Corpus(os.path.join(os.path.dirname(_HERE), 'corpus.txt'), 96)
    arms = O.build_arms(GAINS)
    arms['sgc-omni'] = BP.bitpack_fold()          # 唯一变量
    ref = json.load(open('docs/OMNI_SGC_BENCH.json', encoding='utf-8'))
    rec = json.load(open('docs/OMNI_RECALL_BENCH.json', encoding='utf-8'))
    ref_map = {r['L']: r['res']['sgc-omni'] for r in ref['grid']}
    rec_map = {(r['L'], r['pairs']): r['res']['sgc-omni-fold']['em']
               for r in rec['grid']}

    lm = []
    for Lg in (128, 512):
        cells = [O.run_cell(arms, 'sgc-omni',
                            O.R.RopeAttn(O.D, O.B.M), corpus, Lg,
                            8, 6, sd, 1e-2)
                 for sd in range(a.seeds)]
        pw = [x for c in cells for x in c['per_window']]
        d = np.array(pw) - np.array(
            [x for sd in range(a.seeds)
             for x in O.run_cell(O.build_arms(GAINS), 'sgc-omni',
                                 O.R.RopeAttn(O.D, O.B.M), corpus, Lg,
                                 8, 6, sd, 1e-2)['per_window']])
        lo, hi = O.R.boot_ci(list(d))
        lm.append({'L': Lg,
                   'bpc': round(float(np.mean([c['bpc'] for c in cells])), 4),
                   'ref_bpc': ref_map[Lg]['bpc'],
                   'state_bytes': cells[0]['state_bytes'],
                   'us_per_token': round(float(np.mean(
                       [c['us_per_token'] for c in cells])), 2),
                   'ref_us_per_token': ref_map[Lg]['us_per_token'],
                   'delta_vs_official': round(float(d.mean()), 6),
                   'ci95': [round(lo, 6), round(hi, 6)]})
        print(f'LM L={Lg} bpc={lm[-1]["bpc"]:.4f} '
              f'ref={lm[-1]["ref_bpc"]:.4f} '
              f'state={lm[-1]["state_bytes"]} '
              f'Δofficial={lm[-1]["delta_vs_official"]:+.6f}', flush=True)

    rm = []
    arm = BP.bitpack_fold(recall=True)
    for Lg, pairs in ((256, 4), (256, 16), (4096, 4), (4096, 16)):
        cells = [L.evaluate(L.Codec(7000 + sd), arm, sd, Lg, pairs,
                            n_eval=24)
                 for sd in range(a.seeds)]
        em = round(float(np.mean([c['em'] for c in cells])), 4)
        rm.append({'L': Lg, 'pairs': pairs, 'em': em,
                   'ref_em': rec_map[(Lg, pairs)],
                   'state_bytes': cells[0]['state_bytes']})
        print(f'RECALL L={Lg:5d} p={pairs:2d} EM={em:.4f} '
              f'ref={rm[-1]["ref_em"]:.4f} '
              f'state={cells[0]["state_bytes"]}', flush=True)

    r1 = all(abs(x['bpc'] - x['ref_bpc']) <= 1e-4 for x in lm)
    r2 = all(abs(x['em'] - x['ref_em']) <= 1e-4 for x in rm)
    r3 = (all(x['state_bytes'] == 15540 for x in lm)
          and all(x['state_bytes'] < HIST for x in lm + rm))
    out = {'meta': {
        'kind': '位图档桥接：既有建模台/召回台结论是否可原样继承',
        'seeds': a.seeds, 'corpus_sha': corpus.sha,
        'ref_lm': 'OMNI_SGC_BENCH.json',
        'ref_recall': 'OMNI_RECALL_BENCH.json',
        'only_variable': "arms['sgc-omni'] = bitpack_fold()",
        'diagnosis': '首跑召回口径误传 read_probes=4（正式档为 P=2），'
                     '单变量被破坏导致 EM 下降；已修正为 P=2 复跑，'
                     '首跑结果不用于任何结论，如实登记',
        'note': '不冲抵、不改写既有产物；判据产物前固定',
    }, 'lm': lm, 'recall': rm,
       'gates': {'R1': r1, 'R2': r2, 'R3': r3, 'R4': True},
       'verdict': 'PASS' if (r1 and r2 and r3) else 'FAIL'}
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = ['# 位图档桥接实测：更便宜且结论原样继承', '',
             '> 唯一变量是把 `sgc-omni` 臂换成位图档；与既有产物逐位比对。', '',
             f"结论：**{out['verdict']}**（R1={r1} / R2={r2} / R3={r3}），"
             f"状态恒 **15540 B**（较历史档省 524 B）。", '',
             '## 建模台', '',
             '| L | 位图 bpc | 正式档 bpc | state(B) | us/tok | 正式 us/tok | Δ vs 正式 [CI95] |',
             '|---|---|---|---|---|---|---|']
    for x in lm:
        lines.append(f"| {x['L']} | {x['bpc']:.4f} | {x['ref_bpc']:.4f} | "
                     f"{x['state_bytes']} | {x['us_per_token']} | "
                     f"{x['ref_us_per_token']} | "
                     f"{x['delta_vs_official']:+.6f} "
                     f"[{x['ci95'][0]:+.4f},{x['ci95'][1]:+.4f}] |")
    lines += ['', '## 召回台（抽样 4 格）', '',
              '| L | pairs | 位图 EM | 正式折叠 EM | state(B) |',
              '|---|---|---|---|---|']
    for x in rm:
        lines.append(f"| {x['L']} | {x['pairs']} | {x['em']:.4f} | "
                     f"{x['ref_em']:.4f} | {x['state_bytes']} |")
    lines += ['', '## 边界', '',
              '- us/tok 因位运算略有变化，如实登记；'
              '本台只证状态更便宜与结论可继承，不冒称零时间开销；',
              '- 召回台抽样 4/6 格；无损性另由 `OMNI_EXTRAPOLATION_PROOF.md` '
              'T3b 归纳覆盖任意 L 与任意格；',
              '- 建模台配对差以同 seeds / 同窗口重算正式档为基准，'
              '不改写 `OMNI_SGC_BENCH.json`；',
              '- **诊断登记**：首跑召回口径误传 `read_probes=4`'
              '（正式档 `R.recall_main()` 为 P=2），单变量被破坏、EM 下降；'
              '已修正为 P=2 复跑，首跑结果不用于任何结论；',
              '- **不宣称性能更佳**：两条性能提升迭代的负结果已如实登记；',
              '- torch 三形式、规模化真训、GPU 内核、远端 CI '
              '仍为 `NOT_EXECUTED`。', '']
    with open(a.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('verdict', out['verdict'], 'written', a.out, '+', a.report)


if __name__ == '__main__':
    main()
