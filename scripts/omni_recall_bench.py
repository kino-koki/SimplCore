#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""联想召回台：折叠档是否在长上下文精确取回上保持历史最佳能力。

复用 `longctx_sgc_bench.py` 的 make_task / evaluate（同预算 ridge readout
+ held-out EM），把折叠档与历史最佳主轴在**召回台口径**下对齐比较。

召回台口径（产物前固定，任务相关旋钮不挑档）
--------------------------------------------
既有文档规定：联想召回台 `local_kernel=0`、`pole_bank_gain=0`、
`sgc_blend=0`（真实语料建模台的旋钮不得冲抵到召回台）。因此本台把
`FoldedOmniArm.main` 换成同一份召回口径的 ``CollisionAwareHashArm``，
只保留构造期折叠（probe / coef / u_gain）；`fold_spec=0` 为正式档取值。

臂清单（全部产物前固定）：sgc-omni-fold（召回口径折叠）、sgc-h-long
（同一召回口径主轴，即历史最佳）、sgc-h、sgc、sgc-pole、mamba、mamba3。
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

B = O.B


def recall_main():
    """召回台口径的主轴：严格校验门 + 高频碰撞槽选择性淘汰，无台间旋钮。"""
    return B.CollisionAwareHashArm(gain=12.0, theta=2.0)


def folded_recall(u_gain=0.1, fold_probe=0.02, fold_spec=0.0):
    a = O.FoldedOmniArm(u_gain=u_gain, fold_probe=fold_probe,
                        fold_spec=fold_spec)
    a.main = recall_main()          # 召回台口径，状态/计算不增
    a._cache = {}
    return a


def build_arms():
    return {
        'sgc-omni-fold': folded_recall(),
        'sgc-omni-fold-u0': folded_recall(u_gain=0.0, fold_probe=0.02),
        'sgc-h-long': recall_main(),
        'sgc-h': B.HashArm(),
        'sgc': B.SGCArm(),
        'sgc-pole': B.PoleExpandedArm(rank=4),
        'mamba': B.MambaArm(),
        'mamba3': O.Mamba3Arm(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/OMNI_RECALL_BENCH.json')
    ap.add_argument('--report', default='docs/OMNI_RECALL_BENCH.md')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--Ls', default='256,1024,4096')
    ap.add_argument('--pairs', default='4,16')
    ap.add_argument('--n-eval', type=int, default=24)
    a = ap.parse_args()
    Ls = [int(x) for x in a.Ls.split(',') if x.strip()]
    pairs_list = [int(x) for x in a.pairs.split(',') if x.strip()]
    arms = build_arms()
    ok_all = None
    out = {'meta': {
        'kind': '联想召回台：冻结混合器 + 闭式 ridge readout 的机制对照',
        'Ls': Ls, 'pairs': pairs_list, 'seeds': a.seeds,
        'n_eval': a.n_eval, 'arms': list(arms),
        'knobs': 'local_kernel=0, pole_bank_gain=0, sgc_blend=0（召回台口径）',
        'note': '非真训 LM 质量结论；不与真实语料建模台或 equal_budget 真训表冲抵',
    }, 'grid': []}
    for length in Ls:
        for pairs in pairs_list:
            row = {'L': length, 'pairs': pairs, 'res': {}}
            for name, arm in arms.items():
                cells = [L.evaluate(L.Codec(7000 + sd), arm, sd, length,
                                    pairs, n_eval=a.n_eval)
                         for sd in range(a.seeds)]
                row['res'][name] = {
                    'em': round(float(np.mean([c['em'] for c in cells])), 4),
                    'em_seeds': [c['em'] for c in cells],
                    'us_per_token': round(float(np.mean(
                        [c['us_per_token'] for c in cells])), 2),
                    'state_bytes': cells[0]['state_bytes']}
                print(f'L={length:5d} p={pairs:2d} {name:16s} '
                      f'EM={row["res"][name]["em"]:.4f} '
                      f'state={row["res"][name]["state_bytes"]}', flush=True)
            out['grid'].append(row)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = ['# 联想召回台：折叠档能力保持实测', '',
             '> 冻结混合器 + 闭式 ridge readout 的**机制对照**；'
             '召回台口径 `local_kernel=0 / pole_bank_gain=0 / sgc_blend=0`，'
             '不与真实语料建模台互相冲抵。', '',
             f"seeds={a.seeds}，n_eval={a.n_eval}，臂清单产物前固定。", '']
    for row in out['grid']:
        lines += [f"### L={row['L']}, pairs={row['pairs']}", '',
                  '| 臂 | EM | state(B) | us/tok |', '|---|---|---|---|']
        for k, v in row['res'].items():
            lines.append(f"| {k} | {v['em']:.4f} | {v['state_bytes']} | "
                         f"{v['us_per_token']:.1f} |")
        lines.append('')
    # 判据（产物前固定式陈述，实测如实登记）
    ok = all(r['res']['sgc-omni-fold']['em']
             >= r['res']['sgc-h-long']['em'] - 0.02 for r in out['grid'])
    out['verdict'] = 'PASS' if ok else 'FAIL'
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines += ['## 判据与边界', '',
              f"- 折叠档相对召回台历史最佳主轴 EM 不低于 0.02："
              f"**{'PASS' if ok else 'FAIL'}**（全档逐格比较）；",
              '- 状态字节逐格相等即零状态增量；`sgc-omni-fold-u0` 为关闭 '
              '`u_gain` 的对照，用于区分折叠增益与台间旋钮；',
              '- `fold_spec=0`（正式档取值），谱系数折叠项为空操作；',
              '- 本台是合成 key→value 绑定的精确取回能力，不是 LM 质量；'
              'torch 三形式对偶、规模化真训仍为 `NOT_EXECUTED`；',
              '- 既有 `docs/CLAIMS.md` 与 `README.md` §9 的判据、判负轴'
              '不冲抵、不撤销。', '']
    with open(a.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('verdict', 'PASS' if ok else 'FAIL', 'written', a.out, '+', a.report)


if __name__ == '__main__':
    main()
