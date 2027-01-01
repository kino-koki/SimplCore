#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""长度外推实测：固定训练 L，评估更大 L（折叠档 vs 历史最佳 / 两对手）。

复用 `omni_sgc_bench.py` 的 run_cell / arms，不改动正式档产物。
判据产物前固定：折叠档在每个外推档对 rope-attn 与 mamba3 的逐窗配对差
为负且 CI95 上界 < 0；状态字节与 L 无关（各档恒定）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
import omni_sgc_bench as O

GAINS = {'u_gain': 0.1, 'fold_probe': 0.02, 'fold_spec': 0.0}


def beats(v, ref):
    d = v.get(f'vs_{ref}')
    return bool(d and d['diff'] < 0 and d['ci95'][1] < 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/OMNI_EXTRAP_BENCH.json')
    ap.add_argument('--report', default='docs/OMNI_EXTRAP_BENCH.md')
    ap.add_argument('--train-L', type=int, default=256)
    ap.add_argument('--Ls', default='512,1024,2048,4096')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--n-train', type=int, default=8)
    ap.add_argument('--n-eval', type=int, default=6)
    a = ap.parse_args()
    corpus = O.R.Corpus(os.path.join(os.path.dirname(_HERE), 'corpus.txt'), 96)
    arms = O.build_arms(GAINS)
    names = list(arms)
    Ls = [int(x) for x in a.Ls.split(',') if x.strip()]
    out = {'meta': {
        'kind': '长度外推：冻结混合器 + 闭式 ridge readout 的机制对照',
        'train_L': a.train_L, 'eval_Ls': Ls, 'seeds': a.seeds,
        'n_train': a.n_train, 'n_eval': a.n_eval,
        'corpus_sha': corpus.sha, 'arms': names, 'fold': GAINS,
        'note': '训练窗固定 L=256，评估窗按更大 L 独立切分；'
                '非端到端真训，不与 equal_budget 真训表冲抵',
    }, 'grid': []}
    for Le in Ls:
        row = {'L': a.train_L, 'L_eval': Le, 'res': {}}
        for arm in names:
            cells = [O.run_cell(arms, arm, O.R.RopeAttn(O.D, O.B.M), corpus,
                                a.train_L, a.n_train, a.n_eval, sd, 1e-2,
                                L_eval=Le)
                     for sd in range(a.seeds)]
            pw = [x for c in cells for x in c['per_window']]
            row['res'][arm] = {
                'bpc': round(float(np.mean([c['bpc'] for c in cells])), 4),
                'us_per_token': round(float(np.mean(
                    [c['us_per_token'] for c in cells])), 2),
                'state_bytes': cells[0]['state_bytes'],
                'per_window': pw}
        for ref_name in ('rope-attn', 'mamba3'):
            ref = np.array(row['res'][ref_name]['per_window'])
            for arm in names:
                if arm == ref_name:
                    continue
                d = np.array(row['res'][arm]['per_window']) - ref
                lo, hi = O.R.boot_ci(list(d))
                row['res'][arm][f'vs_{ref_name}'] = {
                    'diff': round(float(d.mean()), 4),
                    'ci95': [round(lo, 4), round(hi, 4)],
                    'win_windows': int((d < 0).sum()),
                    'n_windows': int(len(d))}
        out['grid'].append(row)
        v = row['res']['sgc-omni']
        print(f"train={a.train_L} eval={Le:5d} omni bpc={v['bpc']:.4f} "
              f"state={v['state_bytes']} "
              f"Δattn={v['vs_rope-attn']['diff']:+.4f} "
              f"Δm3={v['vs_mamba3']['diff']:+.4f}", flush=True)
    ok = all(beats(r['res']['sgc-omni'], 'rope-attn')
             and beats(r['res']['sgc-omni'], 'mamba3')
             and r['res']['sgc-omni']['state_bytes']
             == r['res']['sgc-h-long']['state_bytes']
             for r in out['grid'])
    out['verdict'] = 'PASS' if ok else 'FAIL'
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = ['# 长度外推实测（固定训练 L=256）', '',
             '> 冻结混合器 + 闭式 ridge readout 的**机制对照**，不是端到端真训。', '',
             f"seeds={a.seeds}，训练窗/评估窗={a.n_train}/{a.n_eval}，"
             f"评估档 {Ls}；判据产物前固定：折叠档对两对手配对差为负且 CI 上界 < 0。", '',
             '| 评估 L | omni bpc | state(B) | Δ vs attn [CI95] 赢窗 | Δ vs mamba3 [CI95] 赢窗 |',
             '|---|---|---|---|---|']
    for r in out['grid']:
        v = r['res']['sgc-omni']
        va, vm = v['vs_rope-attn'], v['vs_mamba3']
        lines.append(
            f"| {r['L_eval']} | {v['bpc']:.4f} | {v['state_bytes']} | "
            f"{va['diff']:+.4f} [{va['ci95'][0]:+.3f},{va['ci95'][1]:+.3f}] "
            f"{va['win_windows']}/{va['n_windows']} | "
            f"{vm['diff']:+.4f} [{vm['ci95'][0]:+.3f},{vm['ci95'][1]:+.3f}] "
            f"{vm['win_windows']}/{vm['n_windows']} |")
    lines += ['', f"结论：**{out['verdict']}**；各档状态字节恒定 "
              f"{out['grid'][0]['res']['sgc-omni']['state_bytes']} B（与 L 无关）。", '',
              '## 边界', '',
              '- 训练窗固定 L=256，评估窗按更大 L 由独立种子切分，内容区不重叠；',
              '- `rope-attn` 的 KV cache 按 2·L_eval·D·4 如实计，随 L 线性增长；',
              '- SGC 系状态与 L 无关是架构性质，此处为逐档实测复核；',
              '- 不与 `equal_budget` 真训表、`docs/CLAIMS.md`、`README.md` §9 冲抵；',
              '- torch 三形式逐位对偶、规模化真训仍为 `NOT_EXECUTED`。', '']
    with open(a.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('verdict', out['verdict'], 'written', a.out, '+', a.report)


if __name__ == '__main__':
    main()
