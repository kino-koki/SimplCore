#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跨环境复现比对：本分支实跑读数 vs exp/depth-bus-open-sgc 原读数。

只读两份 RESULTS，逐位比对所有**读数类**字段（EM/bpc/state_bytes/
per_item/per_window/purity_account/meta）；`us_per_token` 是计时量，
按原台纪律**不参与逐位判定**，只登记差异量级。

    python3 compare.py
输出 REPRO.json；有读数不一致时退出码 1。
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
NEW = json.loads((HERE / 'RESULTS.json').read_text(encoding='utf-8'))
OLD = json.loads((HERE / 'vendor' / 'PURITY_RECLAIM_RESULTS.json').read_text(encoding='utf-8'))

diffs: list[dict] = []
checked = 0


def eq(path, a, b):
    global checked
    checked += 1
    if a != b:
        diffs.append(dict(path=path, old=a, new=b))


# --- meta ---
skip_meta = {'created', 'generated_by', 'note'}
for k in OLD['meta']:
    if k not in skip_meta and k in NEW['meta']:
        eq('meta.' + k, OLD['meta'][k], NEW['meta'][k])
eq('prereg', OLD['prereg'], NEW['prereg'])
eq('prereg_sha256', OLD['prereg_sha256'], NEW['prereg_sha256'])

# --- 纯度台账 ---
for arm in OLD['purity_account']:
    for k, v in OLD['purity_account'][arm].items():
        eq(f'purity_account.{arm}.{k}', v, NEW['purity_account'][arm][k])

# --- 读数：recall / quality 逐位 ---
for kind, keys in (('recall', ('L', 'pairs')), ('quality', ('L',))):
    old_rows = {(tuple(r[k] for k in keys)): r for r in OLD[kind]}
    new_rows = {(tuple(r[k] for k in keys)): r for r in NEW[kind]}
    eq(f'{kind}.n_rows', len(old_rows), len(new_rows))
    for key, orow in old_rows.items():
        nrow = new_rows.get(key)
        if nrow is None:
            diffs.append(dict(path=f'{kind}.{key}', old='row exists', new='missing'))
            continue
        for arm in orow['arms']:
            oa, na = orow['arms'][arm], nrow['arms'][arm]
            for f in ('em', 'bpc', 'state_bytes'):
                if f in oa:
                    eq(f'{kind}.{key}.{arm}.{f}', oa[f], na[f])
            for f in ('per_item', 'per_window'):
                if f in oa:
                    eq(f'{kind}.{key}.{arm}.{f}.len', len(oa[f]), len(na[f]))
                    for i, (x, y) in enumerate(zip(oa[f], na[f])):
                        eq(f'{kind}.{key}.{arm}.{f}[{i}]', x, y)

# --- 计时量：只登记，不判定位 ---
us_deltas = []
for kind, keys in (('recall', ('L', 'pairs')), ('quality', ('L',))):
    old_rows = {(tuple(r[k] for k in keys)): r for r in OLD[kind]}
    new_rows = {(tuple(r[k] for k in keys)): r for r in NEW[kind]}
    for key, orow in old_rows.items():
        if key not in new_rows:
            continue
        for arm in orow['arms']:
            o, n = orow['arms'][arm]['us_per_token'], new_rows[key]['arms'][arm]['us_per_token']
            us_deltas.append(dict(kind=kind, cell=list(key), arm=arm, old=o, new=n,
                                  ratio=round(n / o, 3) if o else None))

# --- 汇总 ---
summary = dict(
    u3_em=round(float(np.mean([r['arms']['u3-lti']['em'] for r in NEW['recall']])), 4),
    u3_em_old=round(float(np.mean([r['arms']['u3-lti']['em'] for r in OLD['recall']])), 4),
    p0_em=round(float(np.mean([r['arms']['p0-sgc']['em'] for r in NEW['recall']])), 4),
    u0_em=round(float(np.mean([r['arms']['p1-delta']['em'] for r in NEW['recall']])), 4),
    u3_purity=NEW['purity_account']['u3-lti'],
    u3_state_bytes=NEW['purity_account']['u3-lti']['state_bytes'],
)
verdict = 'BITWISE_REPRODUCED' if not diffs else 'DIFFERENT'
out = dict(
    generated_by='experiments/u3_lti_landing/compare.py',
    created=time.strftime('%Y-%m-%d %H:%M:%S'),
    baseline='vendor/PURITY_RECLAIM_RESULTS.json (exp/depth-bus-open-sgc)',
    replayed='RESULTS.json (本独立分支实跑)',
    checked_fields=checked,
    n_diffs=len(diffs), diffs=diffs[:80],
    timing_note='us_per_token 为台内计时量，按原台纪律不参与逐位判定；跨环境比值仅登记',
    us_deltas=us_deltas,
    max_us_ratio=max((x['ratio'] for x in us_deltas if x['ratio']), default=None),
    min_us_ratio=min((x['ratio'] for x in us_deltas if x['ratio']), default=None),
    summary=summary, verdict=verdict,
    boundaries=[
        '比对对象仅为读数与判据，不是 LM 质量结论',
        '冻结混合器 + 闭式 ridge 机制对照，非端到端梯度真训',
        '规模 L<=2048，2 vCPU / 无 torch / 无 GPU 口径不外推',
        '规模化真训仍 NOT_EXECUTED，是本候选落主线的唯一未关判定场',
    ])
(HERE / 'REPRO.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
print('checked_fields =', checked)
print('n_diffs =', len(diffs))
print('max/min us_ratio =', out['max_us_ratio'], out['min_us_ratio'])
print('summary =', json.dumps(summary, ensure_ascii=False))
print('REPRO', verdict, '-> REPRO.json')
sys.exit(0 if not diffs else 1)
