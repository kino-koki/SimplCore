#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单变量敏感性：跨 λ / 训练预算 / 随机初始化 / 词表宽度复跑折叠档。

口径（产物前固定，单变量逐项扫描，基线 `λ=1e-2, n_train=8, seeds=3, V=96`）
--------------------------------------------------------------------------
固定 `L=128、n_eval=6、D=32、语料 corpus.txt、同一套臂与折叠增益`；
每次只动一个量：λ ∈ {1e-3, 1e-2, 1e-1}、n_train ∈ {6, 8, 12}、
seeds ∈ {3, 5}、V ∈ {64, 96, 128}。

**V 口径如实说明**：corpus.txt 是 char 级，实际只有 62 个不同字符，
`Corpus` 的 itos 三档都是 63；V 变大只是给 one-hot 目标加未用列
（ridge 每列独立 ⇒ 不影响已用列解），因此这不是「跨词表规模」的证据，
只作数值一致性检查，不夸大。

判据
----
S1 所有格折叠档状态字节恒 16032 B；
S2 所有格折叠档 bpc ≤ 历史最佳 `sgc-h-long` + 0.001；
S3 逐格登记对 rope-attn / mamba3 的配对差与 CI95 上界；若某格
   上界 ≥ 0 则如实标 FAIL，不改判据、不挑档、不删读数。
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

GAINS = dict(u_gain=0.1, fold_probe=0.02, fold_spec=0.0)
BASE = dict(lam=1e-2, n_train=8, seeds=3, V=96)
GRID = [
    ('lambda=1e-3',   dict(lam=1e-3)),
    ('lambda=1e-2',   dict(lam=1e-2)),
    ('lambda=1e-1',   dict(lam=1e-1)),
    ('n_train=6',     dict(n_train=6)),
    ('n_train=8',     dict(n_train=8)),
    ('n_train=12',    dict(n_train=12)),
    ('seeds=5',       dict(seeds=5)),
    ('V=64',          dict(V=64)),
    ('V=96',          dict(V=96)),
    ('V=128',         dict(V=128)),
]
REF = ('rope-attn', 'mamba3')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/OMNI_SENSITIVITY_BENCH.json')
    ap.add_argument('--report', default='docs/OMNI_SENSITIVITY_BENCH.md')
    a = ap.parse_args()
    arms = O.build_arms(GAINS)
    out = {'meta': {
        'kind': '单变量敏感性：冻结混合器 + 闭式 ridge readout 的机制对照',
        'L': 128, 'n_eval': 6, 'D': O.D, 'base': BASE, 'gains': GAINS,
        'grid': [k for k, _ in GRID],
        'V_note': 'corpus.txt 实际仅 62 个不同字符；V 变化只加未用 one-hot 列，'
                  '非跨词表规模证据',
        'note': '非端到端真训；不与 equal_budget 真训表冲抵',
    }, 'cells': []}
    for name, over in GRID:
        cfg = dict(BASE); cfg.update(over)
        corpus = O.R.Corpus(os.path.join(os.path.dirname(_HERE), 'corpus.txt'),
                            cfg['V'])
        cells = {}
        for arm in ('sgc-omni', 'sgc-h-long') + REF:
            cells[arm] = [O.run_cell(
                arms, arm, O.R.RopeAttn(O.D, O.B.M), corpus, 128,
                cfg['n_train'], 6, sd, cfg['lam'])
                for sd in range(cfg['seeds'])]
        pw = {k: [x for c in v for x in c['per_window']]
              for k, v in cells.items()}
        rec = {'cfg': {k: (float(v) if isinstance(v, float) else v)
                       for k, v in cfg.items()},
               'bpc': round(float(np.mean(
                   [c['bpc'] for c in cells['sgc-omni']])), 4),
               'best_bpc': round(float(np.mean(
                   [c['bpc'] for c in cells['sgc-h-long']])), 4),
               'state_bytes': cells['sgc-omni'][0]['state_bytes'],
               'best_state_bytes': cells['sgc-h-long'][0]['state_bytes'],
               'n_windows': len(pw['sgc-omni'])}
        for ref in REF:
            d = np.array(pw['sgc-omni']) - np.array(pw[ref])
            lo, hi = O.R.boot_ci(list(d))
            rec[f'vs_{ref}'] = {
                'diff': round(float(d.mean()), 4),
                'ci95': [round(lo, 4), round(hi, 4)],
                'win_windows': int((d < 0).sum()),
                'n_windows': int(len(d))}
        rec['S2'] = bool(rec['bpc'] <= rec['best_bpc'] + 0.001)
        rec['S3'] = bool(all(rec[f'vs_{r}']['ci95'][1] < 0
                             and rec[f'vs_{r}']['diff'] < 0 for r in REF))
        out['cells'].append(dict(name=name, **rec))
        print(f"{name:14s} bpc={rec['bpc']:.4f} best={rec['best_bpc']:.4f} "
              f"state={rec['state_bytes']} "
              f"Δattn={rec['vs_rope-attn']['diff']:+.4f} "
              f"Δm3={rec['vs_mamba3']['diff']:+.4f} "
              f"S2={rec['S2']} S3={rec['S3']}", flush=True)
    s1 = all(c['state_bytes'] == 16064
             and c['state_bytes'] == c['best_state_bytes'] for c in out['cells'])
    s2 = all(c['S2'] for c in out['cells'])
    s3 = all(c['S3'] for c in out['cells'])
    out['gates'] = {'S1': s1, 'S2': s2, 'S3': s3}
    out['verdict'] = 'PASS' if (s1 and s2 and s3) else 'FAIL'
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = ['# 单变量敏感性扫描', '',
             '> 冻结混合器 + 闭式 ridge readout 的**机制对照**；每次只动一个量，'
             '判据产物前固定，FAIL 如实登记。', '',
             f"基线：λ=1e-2、n_train=8、seeds=3、V=96、L=128、n_eval=6、D={O.D}。", '',
             '| 格 | bpc | 历史最佳 | state(B) | Δ attn [CI95] 赢窗 | Δ m3 [CI95] 赢窗 | S2 | S3 |',
             '|---|---|---|---|---|---|---|---|']
    for c in out['cells']:
        va, vm = c['vs_rope-attn'], c['vs_mamba3']
        lines.append(
            f"| {c['name']} | {c['bpc']:.4f} | {c['best_bpc']:.4f} | "
            f"{c['state_bytes']} | {va['diff']:+.4f} "
            f"[{va['ci95'][0]:+.3f},{va['ci95'][1]:+.3f}] "
            f"{va['win_windows']}/{va['n_windows']} | "
            f"{vm['diff']:+.4f} [{vm['ci95'][0]:+.3f},{vm['ci95'][1]:+.3f}] "
            f"{vm['win_windows']}/{vm['n_windows']} | "
            f"{'PASS' if c['S2'] else 'FAIL'} | "
            f"{'PASS' if c['S3'] else 'FAIL'} |")
    lines += ['', f"总判据：S1={s1} / S2={s2} / S3={s3} ⇒ "
              f"**{out['verdict']}**（{len(out['cells'])} 格）。", '',
              '## 边界', '',
              '- **V 不是跨词表规模证据**：corpus.txt 仅 62 个不同字符，'
              'V=64/96/128 的 itos 都是 63，变大只加未用 one-hot 列；'
              'ridge 每列独立，已用列解不变。如实登记，不夸大；',
              '- `seeds=5` 是跨 5 个独立 codec/E 初始化的统计稳定检查；',
              '- 全部为机制对照，非端到端梯度真训；不与 '
              '`equal_budget` 真训表、`docs/CLAIMS.md`、`README.md` §9 冲抵；',
              '- torch 三形式逐位对偶、规模化真训仍为 `NOT_EXECUTED`。', '']
    with open(a.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('verdict', out['verdict'], 'written', a.out, '+', a.report)


if __name__ == '__main__':
    main()
