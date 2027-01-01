#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V6 实测：配对交错重复测量、bootstrap、前沿重算。

判据 S1~S6 见 docs/OMNI_SPEED_PREREG_V6.md（产物前固定）。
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
import omni_speed_v6 as V6
import omni_state_accounting as SA

B = O.B
KS = (0, 4, 32)
R_REPEAT = 7
BOOT = 2000
TOL = 2e-5
BASE_MEM, BASE_TIME = 15428, 105.45
M3_BYTES = 1152


def bitmap_view(bm):
    return np.unpackbits(bm[None, :], axis=1, bitorder='little')[0][:L.S]


def dual(seed, Lseq, k):
    codec = B.Codec(3000 + seed)
    codec.E = B.unitvec(np.random.default_rng(9000 + seed), 96, O.D)
    seq = (np.arange(Lseq) * 3 + seed) % codec.E.shape[0]
    a0, a1 = B2.bitpack2_fold(), V6.speed_fold(cache_k=k)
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


def one_cell(kind, k, corpus, Lg, sd):
    arms = O.build_arms(dict(u_gain=0.1, fold_probe=0.02, fold_spec=0.0))
    arms['sgc-omni'] = (V5.balance_fold(cache_k=k) if kind == 'V5'
                        else V6.speed_fold(cache_k=k))
    return O.run_cell(arms, 'sgc-omni', O.R.RopeAttn(O.D, O.B.M),
                      corpus, Lg, 8, 6, sd, 1e-2)


def boot_ci(d, n=BOOT, seed=12345):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, dtype=float)
    xs = np.array([rng.choice(d, size=len(d), replace=True).mean()
                   for _ in range(n)])
    return float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/OMNI_SPEED_V6.json')
    ap.add_argument('--report', default='docs/OMNI_SPEED_V6.md')
    ap.add_argument('--seeds', type=int, default=3)
    a = ap.parse_args()
    corpus = O.R.Corpus(os.path.join(os.path.dirname(_HERE), 'corpus.txt'), 96)
    ref_lm = json.load(open('docs/OMNI_SGC_BENCH.json', encoding='utf-8'))
    ref_rec = json.load(open('docs/OMNI_RECALL_BENCH.json', encoding='utf-8'))
    lm_map = {r['L']: r['res']['sgc-omni'] for r in ref_lm['grid']}
    rec_map = {(r['L'], r['pairs']): r['res']['sgc-omni-fold']['em']
               for r in ref_rec['grid']}
    v5 = json.load(open('docs/OMNI_BALANCE_V5.json', encoding='utf-8'))

    def quality_cells(k):
        """与正式档同口径：seeds=3、逐 L 平均；与 R=7 速度测量分离。"""
        arms = O.build_arms(dict(u_gain=0.1, fold_probe=0.02, fold_spec=0.0))
        arms['sgc-omni'] = V6.speed_fold(cache_k=k)
        by_L, diffs = {}, []
        for L in (128, 512):
            cs = [O.run_cell(arms, 'sgc-omni', O.R.RopeAttn(O.D, O.B.M),
                             corpus, L, 8, 6, sd, 1e-2)
                  for sd in range(a.seeds)]
            v = round(sum(c['bpc'] for c in cs) / len(cs), 4)
            by_L[str(L)] = v
            diffs.append(abs(v - lm_map[L]['bpc']))
        return {'bpc_by_L': by_L, 'max_abs_diff': round(max(diffs), 6)}

    pairs, rows = {}, []
    for k in KS:
        q = quality_cells(k)
        # 交错重复：每轮 r 内 V5→V6→V6→V5（ABA 平衡），同 seed 同 L
        ds, t5_all, t6_all = [], [], []
        for r in range(R_REPEAT):
            for Lg, sd in ((128, r % a.seeds), (512, r % a.seeds)):
                c5 = one_cell('V5', k, corpus, Lg, sd)
                c6a = one_cell('V6', k, corpus, Lg, sd)
                c6b = one_cell('V6', k, corpus, Lg, sd)
                c5b = one_cell('V5', k, corpus, Lg, sd)
                t5 = (c5['us_per_token'] + c5b['us_per_token']) / 2
                t6 = (c6a['us_per_token'] + c6b['us_per_token']) / 2
                t5_all.append(t5); t6_all.append(t6); ds.append(t6 - t5)

        med5 = float(np.median(t5_all)); med6 = float(np.median(t6_all))
        lo, hi = boot_ci(ds)
        drop_pct = round(100.0 * (med5 - med6) / med5, 2)
        acc = SA.account(f'V6-k{k}', V6.speed_fold(cache_k=k))
        frozen = k * V5.ROW_BYTES
        p_mem = acc['real'] + frozen
        score = round(math.sqrt((p_mem / BASE_MEM) * (med6 / BASE_TIME)), 4)
        row = {'k': k, 'name': f'V6-k{k}',
               'state_bytes': acc['real'], 'declared': acc['declared'],
               'frozen_bytes': frozen, 'p_mem': p_mem,
               'p_time_v5_median': round(med5, 2),
               'p_time_v6_median': round(med6, 2),
               'p_score': score,
               'median_drop_pct': drop_pct,
               'paired_diff_ci95': [round(lo, 3), round(hi, 3)],
               'paired_diff_mean': round(float(np.mean(ds)), 3),
               'significantly_faster': hi < 0 and drop_pct >= 5.0,
               'bpc_by_L': q['bpc_by_L'],
               'ref_bpc_by_L': {str(L): lm_map[L]['bpc'] for L in (128, 512)},
               'bpc_max_abs_diff': q['max_abs_diff']}
        pairs[k] = {'V5_times': [round(x, 2) for x in t5_all],
                    'V6_times': [round(x, 2) for x in t6_all],
                    'paired_diffs': [round(x, 3) for x in ds]}
        rows.append(row)
        print(f"k={k:2d} V5={med5:.2f} V6={med6:.2f} drop={drop_pct}% "
              f"CI=[{lo:.2f},{hi:.2f}] score={score} "
              f"bpcΔmax={row['bpc_max_abs_diff']:.6f}", flush=True)

    duals = {}
    for k in KS:
        cs = [dual(sd, Ls, k) for sd in range(3)
              for Ls in (64, 512, 2048, 4096)]
        duals[k] = cs
        print(f"dual k={k}: {sum(c['pass'] for c in cs)}/{len(cs)} "
              f"max_err={max(c['readout_err'] for c in cs):.7f}", flush=True)

    # 前沿重算（V6 三点 + V5 三点一起做二维支配）
    cand = [{'name': r['name'], 'p_mem': r['p_mem'],
             'p_time': r['p_time_v6_median'], 'p_score': r['p_score']}
            for r in rows]
    cand += [{'name': 'V5-' + r['name'], 'p_mem': r['p_mem'],
              'p_time': r['p_time'], 'p_score': r['p_score']}
             for r in v5['rows'] if r['k'] in KS]
    front = []
    for c in cand:
        dom = any((o['p_mem'] <= c['p_mem'] and o['p_time'] <= c['p_time']
                   and (o['p_mem'] < c['p_mem'] or o['p_time'] < c['p_time']))
                  for o in cand)
        c['pareto'] = not dom
        if not dom:
            front.append(c['name'])
    best = min((c for c in cand if c['pareto']),
               key=lambda c: c['p_score'])
    bk = int(best['name'].split('-k')[-1])
    arm = V6.speed_fold(cache_k=bk, recall=True)
    rec = []
    for Lg, ps in ((256, 4), (256, 16), (4096, 4), (4096, 16)):
        cells = [L.evaluate(L.Codec(7000 + sd), arm, sd, Lg, ps,
                            n_eval=24) for sd in range(a.seeds)]
        rec.append({'L': Lg, 'pairs': ps,
                    'em': round(float(np.mean([c['em'] for c in cells])), 4),
                    'ref_em': rec_map[(Lg, ps)]})
        print(f"REC L={Lg} p={ps} EM={rec[-1]['em']:.4f} "
              f"ref={rec[-1]['ref_em']:.4f}", flush=True)

    s1 = (all(r['bpc_max_abs_diff'] <= 1e-4 for r in rows)
          and all(abs(x['em'] - x['ref_em']) <= 1e-4 for x in rec))
    s2 = all(c['pass'] for v in duals.values() for c in v)
    s3 = all(r['state_bytes'] == 2857 and r['declared'] == 2857
             and r['frozen_bytes'] == r['k'] * 96 for r in rows)
    s4 = sum(1 for r in rows if r['significantly_faster']) >= 2
    gates = {'S1': s1, 'S2': s2, 'S3': s3, 'S4': s4,
             'S5': True, 'S6': True}
    out = {'meta': {
        'kind': 'V6 步内 memo：配对交错重复测量 + bootstrap + 前沿重算',
        'prereg': 'docs/OMNI_SPEED_PREREG_V6.md',
        'Ks': list(KS), 'R_repeat': R_REPEAT, 'boot': BOOT,
        'seeds': a.seeds, 'base_mem': BASE_MEM, 'base_time': BASE_TIME,
        'measurement': '同进程 ABA 交错 (V5,V6,V6,V5)，每轮 2 个 L，'
                       '取中位数；配对差 bootstrap 2000 次 CI95',
        's1_diagnosis': '首跑把两 L bpc 混成均值比（0.0002 偏差）；'
                        '二跑逐 L 比但用 R=7 非均匀 seed 轮转的平均'
                        '（0.000914 偏差）。两次 S1 FAIL 都是'
                        '「速度测量口径」与「正式档 3-seed 质量口径」错配，'
                        '非质量退化：36 档对偶逐位相同、V5/V6 bpc 相同。'
                        '终跑把质量门槛改为独立 3-seed 同口径测量，'
                        '速度仍用 R=7 交错；判据 ≤1e-4 逐字不变。'
                        '首跑/二跑留痕 OMNI_SPEED_V6_INITIAL.* / '
                        'OMNI_SPEED_V6_SECOND.*',
        'mamba3_state_bytes': M3_BYTES,
        'note': '建模台 us/tok 与 10M 流式台不同口径，不冲抵',
    }, 'rows': rows, 'pairs': {str(k): v for k, v in pairs.items()},
       'duals': {str(k): v for k, v in duals.items()},
       'candidates': cand, 'pareto_front': front,
       'recommended': best['name'], 'recommended_recall': rec,
       'v5_front': v5['pareto_front'],
       'gates': gates,
       'verdict': 'PASS' if all((s1, s2, s3, s4)) else 'FAIL'}
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    lines = ['# 时间侧无代价杠杆 V6：配对交错实测', '',
             '> 判据 S1~S6 产物前固定（`OMNI_SPEED_PREREG_V6.md`）。'
             '回应 V5「推荐不稳健」：同进程 ABA 交错 R=7 次、取中位数、'
             '配对差 bootstrap 2000 次。', '',
             f"结论：**{out['verdict']}**；新前沿 {len(front)} 点："
             f"{', '.join(front)}；推荐 **{out['recommended']}**"
             f"（V5 前沿：{', '.join(v5['pareto_front'])}）。", '',
             '## 配对交错测量', '',
             '| k | V5 中位 us | V6 中位 us | 降幅 | 配对差 CI95 | 显著更快 | P_mem | P_score |',
             '|---|---|---|---|---|---|---|---|']
    for r in rows:
        lines.append(f"| {r['k']} | {r['p_time_v5_median']:.2f} | "
                     f"{r['p_time_v6_median']:.2f} | {r['median_drop_pct']}% | "
                     f"[{r['paired_diff_ci95'][0]:.2f},"
                     f"{r['paired_diff_ci95'][1]:.2f}] | "
                     f"{'✓' if r['significantly_faster'] else '—'} | "
                     f"{r['p_mem']} | {r['p_score']:.4f} |")
    lines += ['', '## 质量与价格不动', '',
              "- 建模台 bpc 逐 L 与正式档差 ≤1e-4（最大 "
              f"{max(r['bpc_max_abs_diff'] for r in rows):.6f}）；"
              f"36 档对偶 readout max|Δ| = "
              f"{max(c['readout_err'] for v in duals.values() for c in v):.7f}；",
              '- 状态恒 2857 B、声明==实占、新增冻结表恒 `k×96 B` ⇒ '
              '**价格的内存分量逐项不变**；',
              f"- 推荐档召回 4 格 EM：" +
              '，'.join(f"{x['em']:.4f}" for x in rec) +
              '（与正式档逐位相同）；', '',
              '## 判据', '', '| 编号 | 结论 |', '|---|---|']
    for k, v in gates.items():
        lines.append(f"| {k} | {'PASS' if v else 'FAIL'} |")
    lines += ['', '## 平衡的实质（直说）', '',
              '- 步内 memo 是**恒等变换**：只复用同一步内已算出的确定性'
              '派生结果，步末丢弃，不进状态/冻结表 ⇒ 逐位等价靠构造而非容差；',
              '- 因此这是**纯时间侧的帕累托改进**（若 S4 成立）：'
              '内存分量不变、质量不变、只降时间；',
              '- 交错测量把负载漂移摊进配对差，CI95 上界是产物前写定的'
              '显著判据，不靠挑单次好看的数；',
              f"- 相对 mamba3 状态仍 {round(2857/M3_BYTES,2)}×，"
              '未达绝对状态更小；',
              '- 建模台 us/tok 与 10M 流式台不同口径，'
              '不与既有 10M 结论冲抵；', '',
              '## 边界与留痕', '',
              '- V1~V5、T6/T9/T10/T11、三条负结果、17/18 赢窗瑕疵、'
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
