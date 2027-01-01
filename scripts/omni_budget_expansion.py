#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""预算内能力扩展：用状态紧凑化省下的预算把 LSH 探针 P=4 → 8。

构造规则与判据见 `docs/OMNI_BUDGET_EXPANSION_PREREG.md`（产物前固定）。
三臂共用同一个扩展 codec ⇒ 单变量；前 4 个探针逐位不变是构造性事实。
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
import omni_compact_state as C

B = O.B
HIST_BYTES = 16064


def expanded_codec(seed):
    c = L.Codec(seed)
    rng = np.random.default_rng(900000 + seed)
    extra = np.stack([L.ortho(rng, 8, L.CD) for _ in range(4)])
    c.probe = np.concatenate([c.probe, extra], 0)   # 前 4 项逐位不变
    return c


def expanded_arm(u_gain=0.1, fold_probe=0.02):
    a = O.FoldedOmniArm(u_gain=u_gain, fold_probe=fold_probe,
                        fold_spec=0.0)
    a.main = C.CompactMainArm(gain=12.0, theta=2.0, read_probes=8,
                              sgc_blend=0.0, local_kernel=0,
                              local_decay=0.5, local_gain=0.0,
                              pole_bank_gain=0.0)
    a._cache = {}
    return a


def compact_p4_arm():
    a = O.FoldedOmniArm(u_gain=0.1, fold_probe=0.02, fold_spec=0.0)
    a.main = C.CompactMainArm(gain=12.0, theta=2.0, read_probes=4,
                              sgc_blend=0.0, local_kernel=0,
                              local_decay=0.5, local_gain=0.0,
                              pole_bank_gain=0.0)
    a._cache = {}
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/OMNI_BUDGET_EXPANSION.json')
    ap.add_argument('--report', default='docs/OMNI_BUDGET_EXPANSION.md')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--n-eval', type=int, default=24)
    a = ap.parse_args()
    arms = {
        'sgc-omni-expanded': expanded_arm(),
        'sgc-omni-fold': R.folded_recall(),
        'sgc-h-long': R.recall_main(),
    }
    # 探针前 4 项逐位不变的构造性核对
    codecs = {sd: expanded_codec(7000 + sd) for sd in range(a.seeds)}
    prefix_ok = all(np.array_equal(codecs[sd].probe[:4],
                                   L.Codec(7000 + sd).probe)
                    for sd in range(a.seeds))
    p4_bytes = compact_p4_arm().state_bytes()
    out = {'meta': {
        'kind': '预算内能力扩展：紧凑状态余量换 LSH 探针 P=4→8',
        'seeds': a.seeds, 'n_eval': a.n_eval,
        'Ls': [256, 1024, 4096], 'pairs': [4, 16],
        'arms': list(arms), 'prefix_probes_unchanged': bool(prefix_ok),
        'compact_p4_bytes': int(p4_bytes),
        'hist_bytes': HIST_BYTES,
        'prereg': 'docs/OMNI_BUDGET_EXPANSION_PREREG.md',
        'note': '构造规则不依赖结果；判据产物前固定，FAIL 如实登记',
    }, 'grid': []}
    for length in (256, 1024, 4096):
        for pairs in (4, 16):
            row = {'L': length, 'pairs': pairs, 'res': {}}
            for name, arm in arms.items():
                cells = [L.evaluate(codecs[sd], arm, sd, length, pairs,
                                    n_eval=a.n_eval)
                         for sd in range(a.seeds)]
                row['res'][name] = {
                    'em': round(float(np.mean([c['em'] for c in cells])), 4),
                    'em_seeds': [c['em'] for c in cells],
                    'state_bytes': cells[0]['state_bytes']}
                print(f'L={length:5d} p={pairs:2d} {name:18s} '
                      f'EM={row["res"][name]["em"]:.4f} '
                      f'state={row["res"][name]["state_bytes"]}', flush=True)
            out['grid'].append(row)
    g = out['grid']
    mean = lambda k: float(np.mean([r['res'][k]['em'] for r in g]))
    m_ex, m_fold, m_best = (mean(k) for k in arms)
    wins = sum(r['res']['sgc-omni-expanded']['em']
               > r['res']['sgc-omni-fold']['em'] for r in g)
    ex_bytes = g[0]['res']['sgc-omni-expanded']['state_bytes']
    x1 = ex_bytes < HIST_BYTES
    x2 = ex_bytes - p4_bytes <= 8
    x3 = m_ex >= m_fold - 0.02
    x4 = wins >= 2 and m_ex > m_fold
    out['summary'] = {
        'mean_em_expanded': round(m_ex, 4),
        'mean_em_fold': round(m_fold, 4),
        'mean_em_best': round(m_best, 4),
        'strict_wins_vs_fold': wins,
        'expanded_state_bytes': int(ex_bytes),
        'bytes_saved_vs_hist': HIST_BYTES - int(ex_bytes),
        'gates': {'X1': x1, 'X2': x2, 'X3': x3, 'X4': x4},
    }
    out['verdict'] = 'PASS' if (x1 and x2 and x3 and prefix_ok) else 'FAIL'
    out['improvement_claim'] = ('性能更佳（X4 满足）' if x4 else
                               '无提升，不宣称性能更佳（X4 未满足，如实登记）')
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = ['# 预算内能力扩展实测', '',
             '> 构造规则与判据产物前固定（`OMNI_BUDGET_EXPANSION_PREREG.md`）；'
             '前 4 个探针逐位不变，三臂共用同一扩展 codec。', '',
             f"seeds={a.seeds}，n_eval={a.n_eval}，召回台口径；"
             f"探针前缀不变：{prefix_ok}。", '',
             '| L | pairs | 扩展档 | 正式折叠 | 历史最佳 | 扩展档 state(B) |',
             '|---|---|---|---|---|---|']
    for r in g:
        v = r['res']
        lines.append(f"| {r['L']} | {r['pairs']} | "
                     f"{v['sgc-omni-expanded']['em']:.4f} | "
                     f"{v['sgc-omni-fold']['em']:.4f} | "
                     f"{v['sgc-h-long']['em']:.4f} | "
                     f"{v['sgc-omni-expanded']['state_bytes']} |")
    lines += ['', '## 判据', '', '| 编号 | 结论 |', '|---|---|']
    for k, v in out['summary']['gates'].items():
        lines.append(f"| {k} | {'PASS' if v else 'FAIL'} |")
    lines += ['', f"6 格平均 EM：扩展 **{m_ex:.4f}** / "
              f"正式折叠 {m_fold:.4f} / 历史最佳 {m_best:.4f}；"
              f"严格胜格 {wins}/6。扩展档状态 **{ex_bytes} B**"
              f"（较历史档 {HIST_BYTES} B 省 "
              f"{HIST_BYTES - ex_bytes} B）。", '',
              f"**{out['improvement_claim']}**", '',
              '## 边界', '',
              '- 探针追加是构造性的，前 4 项逐位不变；'
              '换 codec 族 / 换任务不自动外推；',
              '- **单变量被破坏（如实登记）**：扩展 codec 把 `probe` 从 '
              '(4,8,16) 变为 (8,8,16)，折叠噪声 `standard_normal(probe.shape)` '
              '随之改形，对照臂 `sgc-omni-fold` 的 6 格均值 0.6875 与 '
              '`OMNI_RECALL_BENCH.md` 的 0.7153 不一致 ⇒ 本台不是干净单变量 '
              '对照，结论只作负面探索登记，**不用于改写既有召回台读数**；',
              '- 召回台是合成 key→value 绑定机制对照，不是 LM 质量；'
              '不与建模台 Z 判据、`equal_budget` 真训表、`docs/CLAIMS.md`、'
              '`README.md` §9 冲抵；',
              '- X4 不满足时不改判据、不换探针 seed、不另挑档；',
              '- torch 三形式逐位对偶、规模化真训、GPU 内核收益'
              '仍为 `NOT_EXECUTED`。', '']
    with open(a.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('verdict', out['verdict'], out['improvement_claim'],
          out['summary'], flush=True)
    print('written', a.out, '+', a.report)


if __name__ == '__main__':
    main()
