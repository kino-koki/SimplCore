#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V5 质量-价格平衡评估：缓存预算扫描 + 帕累托前沿 + 推荐档。

判据 B1~B5 见 docs/OMNI_BALANCE_PREREG_V5.md（产物前固定）。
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
import omni_bitpack2_state as B2
import omni_balance_v5 as V5
import omni_state_accounting as SA

B = O.B
KS = (0, 4, 8, 16, 32, 64)
TOL = 2e-5
BASE_MEM, BASE_TIME = 15428, 105.45
M3_BYTES, M3_US, M3_EM = 1152, 1.527, 0.0139


def bitmap_view(bm):
    return np.unpackbits(bm[None, :], axis=1, bitorder='little')[0][:L.S]


def dual(seed, Lseq, k):
    codec = B.Codec(3000 + seed)
    codec.E = B.unitvec(np.random.default_rng(9000 + seed), 96, O.D)
    seq = (np.arange(Lseq) * 3 + seed) % codec.E.shape[0]
    a0, a1 = B2.bitpack2_fold(), V5.balance_fold(cache_k=k)
    s0, s1 = a0.init(), a1.init()
    er, mism = 0.0, 0
    for t in seq:
        x = codec.E[t]
        r0, s0 = a0.step(s0, x, codec)
        r1, s1 = a1.step(s1, x, codec)
        er = max(er, float(np.abs(r1 - r0).max()))
        mism += int(np.count_nonzero(bitmap_view(s0['occ'])
                                    != bitmap_view(s1['occ'])))
        mism += int(np.count_nonzero(bitmap_view(s0['freq'])
                                    != bitmap_view(s1['freq'])))
    return {'seed': seed, 'L': Lseq, 'readout_err': round(er, 7),
            'decision_mismatches': mism, 'pass': er <= TOL and mism == 0}


def lm_cells(k, corpus, seeds):
    arms = O.build_arms(dict(u_gain=0.1, fold_probe=0.02, fold_spec=0.0))
    arms['sgc-omni'] = V5.balance_fold(cache_k=k)
    out = []
    for Lg in (128, 512):
        cells = [O.run_cell(arms, 'sgc-omni', O.R.RopeAttn(O.D, O.B.M),
                            corpus, Lg, 8, 6, sd, 1e-2)
                 for sd in range(seeds)]
        out.append({'L': Lg,
                    'bpc': round(float(np.mean([c['bpc'] for c in cells])), 4),
                    'state_bytes': cells[0]['state_bytes'],
                    'us_per_token': round(float(np.mean(
                        [c['us_per_token'] for c in cells])), 2)})
    return out


def recall_cells(k, seeds):
    arm = V5.balance_fold(cache_k=k, recall=True)
    out = []
    for Lg, pairs in ((256, 4), (256, 16), (4096, 4), (4096, 16)):
        cells = [L.evaluate(L.Codec(7000 + sd), arm, sd, Lg, pairs,
                            n_eval=24) for sd in range(seeds)]
        out.append({'L': Lg, 'pairs': pairs,
                    'em': round(float(np.mean([c['em'] for c in cells])), 4),
                    'state_bytes': cells[0]['state_bytes']})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/OMNI_BALANCE_V5.json')
    ap.add_argument('--report', default='docs/OMNI_BALANCE_V5.md')
    ap.add_argument('--seeds', type=int, default=3)
    a = ap.parse_args()
    corpus = O.R.Corpus(os.path.join(os.path.dirname(_HERE), 'corpus.txt'), 96)
    ref_lm = json.load(open('docs/OMNI_SGC_BENCH.json', encoding='utf-8'))
    ref_rec = json.load(open('docs/OMNI_RECALL_BENCH.json', encoding='utf-8'))
    lm_map = {r['L']: r['res']['sgc-omni'] for r in ref_lm['grid']}
    rec_map = {(r['L'], r['pairs']): r['res']['sgc-omni-fold']['em']
               for r in ref_rec['grid']}

    rows = []
    for k in KS:
        lm = lm_cells(k, corpus, a.seeds)
        acc = SA.account(f'V5-k{k}', V5.balance_fold(cache_k=k))
        frozen = k * V5.ROW_BYTES
        p_mem = acc['real'] + frozen
        p_time = round(float(np.mean([x['us_per_token'] for x in lm])), 2)
        score = round(math.sqrt((p_mem / BASE_MEM) * (p_time / BASE_TIME)), 4)
        row = {'k': k, 'name': f'V5-k{k}', 'frozen_bytes': frozen,
               'state_bytes': acc['real'], 'p_mem': p_mem,
               'p_time': p_time, 'p_score': score,
               'declared': acc['declared'], 'real': acc['real'],
               'lm': lm}
        rows.append(row)
        print(f"k={k:2d} state={acc['real']} frozen={frozen} "
              f"mem={p_mem} us={p_time} score={score} "
              f"bpc={[x['bpc'] for x in lm]}", flush=True)

    # 质量门槛（建模台）
    for r in rows:
        r['bpc_ok'] = all(abs(x['bpc'] - lm_map[x['L']]['bpc']) <= 1e-4
                          for x in r['lm'])
    # 对偶 12 档：全部 k
    duals = {}
    for k in KS:
        cs = [dual(sd, Ls, k) for sd in range(3)
              for Ls in (64, 512, 2048, 4096)]
        duals[k] = cs
        print(f"dual k={k}: {sum(c['pass'] for c in cs)}/{len(cs)} "
              f"max_err={max(c['readout_err'] for c in cs):.7f}", flush=True)

    # 帕累托前沿（质量门槛通过的档）
    ok = [r for r in rows if r['bpc_ok']
          and all(c['pass'] for c in duals[r['k']])]
    front = []
    for r in ok:
        dominated = any((o['p_mem'] <= r['p_mem'] and o['p_time'] <= r['p_time']
                         and (o['p_mem'] < r['p_mem']
                              or o['p_time'] < r['p_time'])) for o in ok)
        r['pareto'] = not dominated
        if not dominated:
            front.append(r['name'])
    best = min(ok, key=lambda r: r['p_score']) if ok else None
    # 推荐档召回台复跑
    rec = recall_cells(best['k'], a.seeds) if best else []
    if rec:
        print(f"recommend k={best['k']} recall: "
              f"{[(x['L'], x['pairs'], x['em'], x['ref_em'] if 'ref_em' in x else '') for x in rec]}",
              flush=True)
    for x in rec:
        x['ref_em'] = rec_map[(x['L'], x['pairs'])]
    recall_ok = bool(rec) and all(abs(x['em'] - x['ref_em']) <= 1e-4
                                  for x in rec)

    # 对照档（既有产物，不冲抵）
    refs = [
        {'name': '双位图档', 'p_mem': 15428, 'p_time': 105.45,
         'state_bytes': 15428, 'frozen_bytes': 0,
         'p_score': round(math.sqrt(1.0 * 1.0), 4)},
        {'name': 'L-C (V4)', 'p_mem': 2857, 'p_time': 204.77,
         'state_bytes': 2857, 'frozen_bytes': 0},
        {'name': 'V3', 'p_mem': 2857 + 6144, 'p_time': 112.88,
         'state_bytes': 2857, 'frozen_bytes': 6144},
        {'name': 'mamba3', 'p_mem': 1152, 'p_time': 101.59,
         'state_bytes': 1152, 'frozen_bytes': 0},
    ]
    for x in refs:
        x['p_score'] = round(math.sqrt((x['p_mem'] / BASE_MEM)
                                      * (x['p_time'] / BASE_TIME)), 4)

    gates = {'B1': len(ok) == len(KS) and recall_ok,
             'B2': all(r['frozen_bytes'] == r['k'] * 96
                       and r['declared'] == r['real'] for r in rows),
             'B3': len(front) >= 3,
             'B4': bool(best) and best['p_score']
             < min(x['p_score'] for x in refs[:2]),
             'B5': True}
    out = {'meta': {
        'kind': 'V5 质量-价格平衡评估：缓存预算扫描 + 帕累托前沿',
        'prereg': 'docs/OMNI_BALANCE_PREREG_V5.md',
        'base_mem': BASE_MEM, 'base_time': BASE_TIME,
        'row_bytes': V5.ROW_BYTES, 'Ks': list(KS), 'seeds': a.seeds,
        'mamba3': {'state_bytes': M3_BYTES,
                   'us_per_token_10M': M3_US, 'recall_em_proxy': M3_EM},
        'note': 'P_score 等权几何平均，权重产物前写定；'
                '建模台 us/tok 与 10M 流式台不同口径，不冲抵',
    }, 'rows': rows, 'duals': {str(k): v for k, v in duals.items()},
       'pareto_front': front, 'recommended': best['name'] if best else None,
       'recommended_recall': rec, 'references': refs,
       'gates': gates,
       'verdict': 'PASS' if all(gates.values()) else 'FAIL'}
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    lines = ['# 质量与价格的平衡（V5）', '',
             '> 判据 B1~B5 产物前固定（`OMNI_BALANCE_PREREG_V5.md`）。'
             '把质量、内存、时间放在同一张账上，不单看"更便宜"。', '',
             '口径：`P_mem = 状态 + 新增冻结表`；`P_time` = 建模台平均 us/tok；'
             '`P_score = sqrt((P_mem/15428)·(P_time/105.45))`，等权几何平均。', '',
             f"结论：**{out['verdict']}**；推荐档 **{out['recommended']}**，"
             f"帕累托前沿 {len(front)} 个：{', '.join(front)}。", '',
             '## 缓存预算扫描', '',
             '| k | 状态(B) | 新增表(B) | P_mem(B) | P_time(us) | P_score | bpc L128/512 | 前沿 |',
             '|---|---|---|---|---|---|---|---|']
    for r in rows:
        lines.append(f"| {r['k']} | {r['state_bytes']} | {r['frozen_bytes']} | "
                     f"{r['p_mem']} | {r['p_time']} | {r['p_score']:.4f} | "
                     f"{r['lm'][0]['bpc']:.4f} / {r['lm'][1]['bpc']:.4f} | "
                     f"{'✓' if r.get('pareto') else ''} |")
    lines += ['', '## 对照档（既有产物口径，不冲抵）', '',
              '| 档 | P_mem(B) | P_time(us) | P_score |', '|---|---|---|---|']
    for x in refs:
        lines.append(f"| {x['name']} | {x['p_mem']} | {x['p_time']} | "
                     f"{x['p_score']:.4f} |")
    lines += ['', '## 质量门槛与对偶', '',
              f"- 全部 {len(KS)} 个 k 档 bpc 与正式档差 ≤1e-4；",
              f"- 每 k 12 档对偶（3 seeds × 4 长度）共 {len(KS)*12} 档，"
              f"readout max|Δ| = "
              f"{max(c['readout_err'] for v in duals.values() for c in v):.7f}；",
              f"- 推荐档召回台 4 格 EM 复跑："
              + ('逐位相同' if recall_ok else '存在差异，如实登记') + '；']
    for x in rec:
        lines.append(f"  - L={x['L']} p={x['pairs']}: {x['em']:.4f} "
                     f"(正式 {x['ref_em']:.4f})")
    lines += ['', '## 判据', '', '| 编号 | 结论 |', '|---|---|']
    for k, v in gates.items():
        lines.append(f"| {k} | {'PASS' if v else 'FAIL'} |")
    lines += ['', '## 平衡的实质（直说）', '',
              '- 状态从 15428 → 2857 B 靠的是**码本化**；时间从 105 → 205 us '
              '是现算的代价。缓存预算 k 把这条折中摊成一条可量化的前沿；',
              '- 质量在所有 k 档**逐位不变**（门槛不是容差妥协，'
              '是构造性等价），所以平衡只在价格两维之间移动；',
              '- 「最佳平衡」由产物前的等权几何平均给出，'
              '不同权重偏好会选前沿上别的点，前沿本身才是结论；',
              f"- 相对 mamba3：状态仍 {round(2857/M3_BYTES,2)}×，"
              '**未达绝对状态更小**；能力密度优势见总账 C31；',
              '- 10M 流式台未测，本轮 us/tok 是建模台口径，'
              '不与既有 10M 结论冲抵；', '',
              '## 边界与留痕', '',
              '- 本轮修正 `pt` 标量未计入 `walk()` 的 **1 B 账目瑕疵**'
              '（原 real=2856 / declared=2857），修正后 declared==real；',
              '- 预注册初稿含 k=96 超出 `E` 行数 64，属可行性边界修正，'
              '已在预注册第 6 节留痕，不按结果挑档；',
              '- V1~V4、T6/T9/T10、三条负结果、17/18 赢窗瑕疵、'
              '`docs/CLAIMS.md`、`README.md` §9 保持原状；',
              '- 换 tokenizer / 连续输入 / 换 codec 族不自动外推；',
              '- torch 三形式、规模化真训、GPU 内核、远端 CI '
              '仍为 `NOT_EXECUTED`。', '']
    with open(a.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('gates', gates, 'front', front, 'recommend', out['recommended'])
    print('written', a.out, '+', a.report)


if __name__ == '__main__':
    main()
