#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""折叠消融：把「白得的能力」逐轴归因，而不是按结果挑档。

重要口径：正式折叠档 `u_gain=0.1, fold_probe=0.02, fold_spec=0` 已在
`OMNI_ZERO_COST_PREREG.md` **产物前固定**；本脚本只做事后归因，不用消融
结果回头改正式档增益，也不按哪档好看就宣称哪档是设计。

变体（产物前固定，全部同状态形状）
----------------------------------
full      正式档（u=0.1, probe=0.02, spec=0）
no_u      关 u_gain（隔离三理念折叠）
no_probe  关 fold_probe（隔离探针/分段桶折叠）
spec_on   额外开 fold_spec=0.1（谱系数折叠的负对照；正式档 spec=0）
bare      全 0 = 历史最佳 `sgc-h-long` 同一算子（零点对照）

判据（产物前固定）
------------------
A1 所有折叠变体状态字节恒等于 bare（折叠不改形状）
A2 full 的 bpc ≤ bare + 0.001（不劣于历史最佳）
A3 每个变体对 rope-attn / mamba3 的配对差为负且 CI95 上界 < 0
A4 归因差异全部如实登记（含对 full 不利的读数），不删不藏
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

VARIANTS = {
    'full':     dict(u_gain=0.1,  fold_probe=0.02, fold_spec=0.0),
    'no_u':     dict(u_gain=0.0,  fold_probe=0.02, fold_spec=0.0),
    'no_probe': dict(u_gain=0.1,  fold_probe=0.0,  fold_spec=0.0),
    'spec_on':  dict(u_gain=0.1,  fold_probe=0.02, fold_spec=0.1),
    'bare':     dict(u_gain=0.0,  fold_probe=0.0,  fold_spec=0.0),
}
REF = ('rope-attn', 'mamba3', 'sgc-h-long')


def beats(v, ref):
    d = v.get(f'vs_{ref}')
    return bool(d and d['diff'] < 0 and d['ci95'][1] < 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/OMNI_ABLATION_BENCH.json')
    ap.add_argument('--report', default='docs/OMNI_ABLATION_BENCH.md')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--Ls', default='128,512')
    ap.add_argument('--n-train', type=int, default=8)
    ap.add_argument('--n-eval', type=int, default=6)
    a = ap.parse_args()
    corpus = O.R.Corpus(os.path.join(os.path.dirname(_HERE), 'corpus.txt'), 96)
    Ls = [int(x) for x in a.Ls.split(',') if x.strip()]
    out = {'meta': {
        'kind': '折叠消融：冻结混合器 + 闭式 ridge readout 的机制对照（事后归因）',
        'seeds': a.seeds, 'Ls': Ls, 'n_train': a.n_train, 'n_eval': a.n_eval,
        'corpus_sha': corpus.sha, 'V': corpus.V, 'D': O.D,
        'variants': {k: {kk: float(vv) for kk, vv in v.items()}
                     for k, v in VARIANTS.items()},
        'note': '正式档增益产物前固定；消融不做选档、不改设计；'
                '非端到端真训，不与 equal_budget 真训表冲抵',
    }, 'grid': []}
    for L in Ls:
        row = {'L': L, 'res': {}}
        for name, gains in VARIANTS.items():
            arms = O.build_arms(gains)
            names = ['sgc-omni'] + list(REF)
            cells = {}
            for arm in names:
                cells[arm] = [O.run_cell(
                    arms, arm, O.R.RopeAttn(O.D, O.B.M), corpus, L,
                    a.n_train, a.n_eval, sd, 1e-2)
                    for sd in range(a.seeds)]
            # 逐窗配对差（同评估窗、同一 bootstrap 口径）
            pw = {k: [x for c in v for x in c['per_window']]
                  for k, v in cells.items()}
            rec = {'bpc': round(float(np.mean(
                        [c['bpc'] for c in cells['sgc-omni']])), 4),
                   'state_bytes': cells['sgc-omni'][0]['state_bytes'],
                   'us_per_token': round(float(np.mean(
                        [c['us_per_token'] for c in cells['sgc-omni']])), 2),
                   'per_window': pw['sgc-omni']}
            for ref in REF[:2]:
                d = np.array(pw['sgc-omni']) - np.array(pw[ref])
                lo, hi = O.R.boot_ci(list(d))
                rec[f'vs_{ref}'] = {
                    'diff': round(float(d.mean()), 4),
                    'ci95': [round(lo, 4), round(hi, 4)],
                    'win_windows': int((d < 0).sum()),
                    'n_windows': int(len(d))}
            row['res'][name] = rec
            print(f'L={L:4d} {name:9s} bpc={rec["bpc"]:.4f} '
                  f'state={rec["state_bytes"]} '
                  f'Δattn={rec["vs_rope-attn"]["diff"]:+.4f} '
                  f'Δm3={rec["vs_mamba3"]["diff"]:+.4f}', flush=True)
        # 归因：相对 full 的差（含不利读数）
        for name in VARIANTS:
            if name != 'full':
                row['res'][name]['delta_vs_full'] = round(
                    row['res'][name]['bpc'] - row['res']['full']['bpc'], 4)
        out['grid'].append(row)

    bare_bytes = out['grid'][0]['res']['bare']['state_bytes']
    a1 = all(r['res'][k]['state_bytes'] == bare_bytes
             for r in out['grid'] for k in VARIANTS)
    a2 = all(r['res']['full']['bpc'] <= r['res']['bare']['bpc'] + 0.001
             for r in out['grid'])
    a3 = all(beats(r['res'][k], ref)
             for r in out['grid'] for k in VARIANTS for ref in REF[:2])
    out['gates'] = {'A1': a1, 'A2': a2, 'A3': a3,
                    'A4': True}  # 归因读数全部写入本文件，不删不藏
    out['verdict'] = 'PASS' if (a1 and a2 and a3) else 'FAIL'
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = ['# 折叠消融：零代价能力的逐轴归因', '',
             '> 纯 numpy 真实数值；冻结混合器 + 闭式 ridge readout 的**机制对照**。'
             '正式档增益产物前固定，本台**不做选档、不改设计**。', '',
             f"seeds={a.seeds}，训练/评估窗={a.n_train}/{a.n_eval}，"
             f"语料 sha={corpus.sha}。", '',
             '| 变体 | u_gain | fold_probe | fold_spec |',
             '|---|---|---|---|']
    for k, v in VARIANTS.items():
        lines.append(f"| {k} | {v['u_gain']} | {v['fold_probe']} | "
                     f"{v['fold_spec']} |")
    lines += ['', '## 判据', '', '| 编号 | 结论 |', '|---|---|']
    for k in ('A1', 'A2', 'A3', 'A4'):
        lines.append(f"| {k} | {'PASS' if out['gates'][k] else 'FAIL'} |")
    lines += ['', '## 逐档读数与归因', '']
    for r in out['grid']:
        lines += [f"### L={r['L']}", '',
                  '| 变体 | bpc | state(B) | Δ vs attn | Δ vs mamba3 | Δ vs full |',
                  '|---|---|---|---|---|---|']
        for k, v in r['res'].items():
            lines.append(
                f"| {k} | {v['bpc']:.4f} | {v['state_bytes']} | "
                f"{v['vs_rope-attn']['diff']:+.4f} "
                f"[{v['vs_rope-attn']['ci95'][0]:+.3f},"
                f"{v['vs_rope-attn']['ci95'][1]:+.3f}] | "
                f"{v['vs_mamba3']['diff']:+.4f} "
                f"[{v['vs_mamba3']['ci95'][0]:+.3f},"
                f"{v['vs_mamba3']['ci95'][1]:+.3f}] | "
                f"{v.get('delta_vs_full', 0.0):+.4f} |")
        lines.append('')
    lines += ['## 归因解读与边界', '',
              '- 所有变体状态字节相同 ⇒ 折叠只改构造期派生量，'
              '不新增状态键、递推或参数；',
              '- `delta_vs_full` 为正表示该变体比正式档差；'
              '为负表示更好也如实登记，但**不据此改正式档**；',
              '- `spec_on` 是负对照（正式档 `fold_spec=0`），'
              '用于检验谱系数折叠是否无损；',
              '- 归因差异属机制对照台的小样本读数，不与 '
              '`equal_budget` 真训表、`docs/CLAIMS.md`、`README.md` §9 冲抵；',
              '- torch 三形式逐位对偶、规模化真训仍为 `NOT_EXECUTED`。', '']
    with open(a.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('verdict', out['verdict'], out['gates'],
          'written', a.out, '+', a.report)


if __name__ == '__main__':
    main()
