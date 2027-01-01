#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""解析折叠迭代：构造期换成「对 LSH 码位最敏感」的确定性方向。

构造规则与判据见 `docs/OMNI_ANALYTIC_FOLD_PREREG.md`（产物前固定）。
零运行时代价、零状态增量；台架为联想召回台，与 `omni_recall_bench.py`
同口径、同 seeds、同 n_eval。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
import longctx_sgc_bench as L
import omni_sgc_bench as O
import omni_recall_bench as R

B = O.B


def analytic_w(codec):
    """G = Σ_{p,n} (probe[p,n]@val_proj)⊗(...)，取最大特征值单位向量。"""
    g = np.einsum('pnc,cd->pnd', codec.probe, codec.val_proj)
    G = np.einsum('pnd,pne->de', g, g)
    vals, vecs = np.linalg.eigh(G)
    w = vecs[:, -1].astype(np.float32)
    # 符号确定化：首个绝对值最大分量为正
    k = int(np.argmax(np.abs(w)))
    if w[k] < 0:
        w = -w
    return w / np.linalg.norm(w)


class AnalyticFoldedArm(O.FoldedOmniArm):
    name = 'sgc-omni-analytic'

    def _folded(self, codec):
        base, _ = super()._folded(codec)   # 同一份 c（coef/probe 折叠不变）
        return base, analytic_w(codec)


def analytic_recall(u_gain=0.1, fold_probe=0.02):
    a = AnalyticFoldedArm(u_gain=u_gain, fold_probe=fold_probe,
                          fold_spec=0.0)
    a.main = R.recall_main()               # 召回台口径
    a._cache = {}
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/OMNI_ANALYTIC_FOLD_BENCH.json')
    ap.add_argument('--report', default='docs/OMNI_ANALYTIC_FOLD_BENCH.md')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--n-eval', type=int, default=24)
    a = ap.parse_args()
    arms = {
        'sgc-omni-analytic': analytic_recall(),
        'sgc-omni-fold': R.folded_recall(),
        'sgc-h-long': R.recall_main(),
    }
    out = {'meta': {
        'kind': '解析折叠迭代：冻结 LSH 谱主方向 vs 正式随机方向（召回台）',
        'seeds': a.seeds, 'n_eval': a.n_eval,
        'Ls': [256, 1024, 4096], 'pairs': [4, 16],
        'arms': list(arms), 'u_gain': 0.1, 'fold_probe': 0.02,
        'fold_spec': 0.0,
        'prereg': 'docs/OMNI_ANALYTIC_FOLD_PREREG.md',
        'note': '构造规则不依赖结果；判据产物前固定，FAIL 如实登记',
    }, 'grid': []}
    for length in (256, 1024, 4096):
        for pairs in (4, 16):
            row = {'L': length, 'pairs': pairs, 'res': {}}
            for name, arm in arms.items():
                cells = [L.evaluate(L.Codec(7000 + sd), arm, sd, length,
                                    pairs, n_eval=a.n_eval)
                         for sd in range(a.seeds)]
                row['res'][name] = {
                    'em': round(float(np.mean([c['em'] for c in cells])), 4),
                    'em_seeds': [c['em'] for c in cells],
                    'state_bytes': cells[0]['state_bytes'],
                    'us_per_token': round(float(np.mean(
                        [c['us_per_token'] for c in cells])), 2)}
                print(f'L={length:5d} p={pairs:2d} {name:18s} '
                      f'EM={row["res"][name]["em"]:.4f} '
                      f'state={row["res"][name]["state_bytes"]}', flush=True)
            out['grid'].append(row)
    g = out['grid']
    mean = lambda k: float(np.mean([r['res'][k]['em'] for r in g]))
    m_an, m_fold, m_best = (mean(k) for k in arms)
    strict_wins = sum(r['res']['sgc-omni-analytic']['em']
                      > r['res']['sgc-omni-fold']['em'] for r in g)
    f1 = all(r['res']['sgc-omni-analytic']['state_bytes']
             == r['res']['sgc-omni-fold']['state_bytes']
             == r['res']['sgc-h-long']['state_bytes'] for r in g)
    f2 = m_an >= m_fold - 0.02
    f3 = strict_wins >= 2 and m_an > m_fold
    f4 = m_an >= m_best - 0.02
    out['summary'] = {'mean_em_analytic': round(m_an, 4),
                      'mean_em_fold': round(m_fold, 4),
                      'mean_em_best': round(m_best, 4),
                      'strict_wins_vs_fold': strict_wins,
                      'gates': {'F1': f1, 'F2': f2, 'F3': f3, 'F4': f4}}
    out['verdict'] = 'PASS' if (f1 and f2 and f4) else 'FAIL'
    out['improvement_claim'] = ('性能更佳（预注册 F3 满足）' if f3
                               else '无提升，不宣称性能更佳（F3 未满足，如实登记）')
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = ['# 解析折叠迭代实测', '',
             '> 构造规则与判据产物前固定（`OMNI_ANALYTIC_FOLD_PREREG.md`）；'
             '纯构造期重参数化，零运行时代价、零状态增量。', '',
             f"seeds={a.seeds}，n_eval={a.n_eval}，召回台口径。", '',
             '| L | pairs | analytic | 正式折叠 | 历史最佳 | state(B) |',
             '|---|---|---|---|---|---|']
    for r in g:
        v = r['res']
        lines.append(f"| {r['L']} | {r['pairs']} | "
                     f"{v['sgc-omni-analytic']['em']:.4f} | "
                     f"{v['sgc-omni-fold']['em']:.4f} | "
                     f"{v['sgc-h-long']['em']:.4f} | "
                     f"{v['sgc-omni-analytic']['state_bytes']} |")
    lines += ['', '## 判据', '', '| 编号 | 结论 |', '|---|---|']
    for k, v in out['summary']['gates'].items():
        lines.append(f"| {k} | {'PASS' if v else 'FAIL'} |")
    lines += ['', f"6 格平均 EM：analytic **{m_an:.4f}** / "
              f"正式折叠 {m_fold:.4f} / 历史最佳 {m_best:.4f}；"
              f"严格胜格 {strict_wins}/6。", '',
              f"**{out['improvement_claim']}**", '',
              '## 边界', '',
              '- 解析方向由冻结 codec 的 LSH 谱结构决定，'
              '换 codec 族 / 换任务不自动外推；',
              '- 召回台是合成 key→value 绑定机制对照，不是 LM 质量；'
              '不与建模台 Z 判据、`equal_budget` 真训表、`docs/CLAIMS.md`、'
              '`README.md` §9 冲抵；',
              '- F3 不满足时不改判据、不换构造规则、不另挑 seed；',
              '- torch 三形式逐位对偶、规模化真训、GPU 内核收益'
              '仍为 `NOT_EXECUTED`。', '']
    with open(a.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('verdict', out['verdict'], out['improvement_claim'],
          out['summary'], flush=True)
    print('written', a.out, '+', a.report)


if __name__ == '__main__':
    main()
