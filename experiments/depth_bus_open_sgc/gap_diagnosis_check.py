#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""收口后诊断：按 `GAP_DIAGNOSIS_PREREG.md` §4 复算证伪型判定（只读）。

不测量、不写实验读数；输出 `GAP_DIAGNOSIS_CHECK.json`。
SUPPORTED / NOT_SUPPORTED 都不是 PASS/FAIL 硬闸，不构成质量宣称。

    python3 gap_diagnosis_check.py
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    R = json.loads((HERE / 'GAP_DIAGNOSIS_RESULTS.json').read_text(encoding='utf-8'))
    prereg_sha = hashlib.sha256(
        (HERE / 'GAP_DIAGNOSIS_PREREG.md').read_bytes()).hexdigest()
    s = R['summary']
    c = dict(
        pa_false_accept_higher=bool(s['fa_port'] > s['fa_tag']),
        pb_gap_smaller=bool(s['gap_port'] < s['gap_tag']),
        pc_direction_not_same_family=bool(abs(s['cos_dir_tag']) < 0.3))
    supported = all(c.values())
    verdict = 'SUPPORTED' if supported else 'NOT_SUPPORTED'
    detail = dict(
        conditions=c,
        fa_tag=s['fa_tag'], fa_port=s['fa_port'],
        fa_ratio=round(s['fa_port'] / max(s['fa_tag'], 1e-9), 4),
        gap_tag=s['gap_tag'], gap_port=s['gap_port'],
        cos_dir_tag=s['cos_dir_tag'], cos_port_tag=s['cos_port_tag'],
        static_share=s['static_share'],
        mean_cos_tag=s['mean_cos_tag'], mean_cos_port=s['mean_cos_port'],
        q90_cos_tag=s['q90_cos_tag'], q90_cos_port=s['q90_cos_port'],
        per_seed=[dict(seed=r['seed'], fa_tag=r['fa_tag'], fa_port=r['fa_port'],
                       gap_tag=r['gap_tag'], gap_port=r['gap_port'],
                       cos_dir_tag=r['cos_dir_tag'], static_share=r['static_share'])
                  for r in R['per_seed']],
        action=('定性解释获实测支持，出口「判别输入需与 LSH tag 同族」有数字依据'
                if supported else
                '定性解释未获实测支持：不改写 FINAL_REPORT 原句、不新增架构结论、不重跑架构臂'),
        note='证伪型判定，不是 PASS/FAIL 硬闸；不改任何既有判据与读数')
    out = dict(generated_by='experiments/depth_bus_open_sgc/gap_diagnosis_check.py',
               prereg='GAP_DIAGNOSIS_PREREG.md', prereg_sha256=prereg_sha,
               results_prereg_sha256=R['prereg_sha256'],
               prereg_unchanged=bool(prereg_sha == R['prereg_sha256']),
               verdict=verdict, detail=detail, boundaries=R['boundaries'])
    (HERE / 'GAP_DIAGNOSIS_CHECK.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'GAP_DIAGNOSIS_CHECK {verdict} -> GAP_DIAGNOSIS_CHECK.json', flush=True)
    print('conditions:', c, flush=True)
    print('action:', detail['action'], flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
