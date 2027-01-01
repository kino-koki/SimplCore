#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P0 诊断：产物前固定判据的只读复算（不测量、不写读数）。

读 `WIRING_RANK_RESULTS.json`，按 `WIRING_RANK_PREREG.md` §3 原样复算
`mean_r90_main < 2`，输出 `WIRING_RANK_CHECK.json`。

    python3 wiring_rank_check.py
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    R = json.loads((HERE / 'WIRING_RANK_RESULTS.json').read_text(encoding='utf-8'))
    prereg_sha = hashlib.sha256(
        (HERE / 'WIRING_RANK_PREREG.md').read_bytes()).hexdigest()
    main = [s for s in R['samples'] if s['source'] == 'gate_proj_family']
    ctrl = [s for s in R['samples'] if s['source'] == 'codec_Wgate_control']
    r90 = [s['r90'] for s in main]
    mean_r90 = float(np.mean(r90))
    trigger = bool(mean_r90 < 2)
    detail = dict(
        n_main_samples=len(main), n_control_samples=len(ctrl),
        mean_r90_main=round(mean_r90, 6),
        r90_distribution={str(k): int(r90.count(k)) for k in sorted(set(r90))},
        mean_r90_control=round(float(np.mean([s['r90'] for s in ctrl])), 6),
        mean_port_cosine_distance_main=round(float(np.mean(
            [s['port_cosine_distance'] for s in main])), 6),
        mean_nontrivial_gate_fraction_main=round(float(np.mean(
            [s['nontrivial_gate_fraction'] for s in main])), 6),
        mean_bernoulli_entropy_over_ln2_main=round(float(np.mean(
            [s['bernoulli_entropy_over_ln2'] for s in main])), 6),
        trigger_condition='mean_r90_main < 2', trigger_fired=trigger,
        action=('在 docs/CLAIMS.md 追加一条「判负」条目'
                if trigger else '只登记读数、不写 CLAIMS.md'),
        note='纯测量诊断，不是质量判负轴；不改 G1–G7 结论')
    out = dict(generated_by='experiments/depth_bus_open_sgc/wiring_rank_check.py',
               prereg='WIRING_RANK_PREREG.md', prereg_sha256=prereg_sha,
               results_prereg_sha256=R['prereg_sha256'],
               prereg_unchanged=bool(prereg_sha == R['prereg_sha256']),
               verdict='TRIGGER' if trigger else 'NO_TRIGGER',
               detail=detail, boundaries=R['boundaries'])
    (HERE / 'WIRING_RANK_CHECK.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f"WIRING_RANK_CHECK {out['verdict']} mean_r90={mean_r90:.4f} "
          f"n={len(main)} -> WIRING_RANK_CHECK.json", flush=True)
    print('action:', detail['action'], flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
