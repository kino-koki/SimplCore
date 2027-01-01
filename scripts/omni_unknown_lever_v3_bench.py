#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""未知杠杆 V2 实测：判据 U1~U5 逐字沿用 V1（产物前固定）。"""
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
import omni_bitpack2_state as B2
import omni_unknown_lever_v3 as V2
import omni_state_accounting as SA

B = O.B
TOL = 2e-5
M3_BYTES, M3_US, M3_EM = 1152, 1.527, 0.0139


def bitmap_view(bm):
    return np.unpackbits(bm[None, :], axis=1, bitorder='little')[0][:L.S]


def dual_one(seed, Lseq):
    codec = B.Codec(3000 + seed)
    codec.E = B.unitvec(np.random.default_rng(9000 + seed), 96, O.D)
    _, w0 = B2.bitpack2_fold()._folded(codec)
    X, Z, T, Xext, Text = V2.effective_table(codec, 0.1, w0)
    seq = (np.arange(Lseq) * 3 + seed) % codec.E.shape[0]
    a0, a1 = B2.bitpack2_fold(), V2.lever3_fold()
    s0, s1 = a0.init(), a1.init()
    er, es, mism = 0.0, 0.0, 0
    common = [k for k in s0 if k in s1 and k not in
              ('v', 't', 'lbuf', 'pt', 'pj')]
    for t in seq:
        x = codec.E[t]
        r0, s0 = a0.step(s0, x, codec)
        r1, s1 = a1.step(s1, x, codec)
        er = max(er, float(np.abs(r1 - r0).max()))
        for k in common:
            v0, v1 = s0[k], s1[k]
            if isinstance(v0, np.ndarray):
                es = max(es, float(np.abs(v1.astype(np.float64)
                                          - v0.astype(np.float64)).max()))
        # 语义等价：Z[id]==原 v；T[id]==原 t；E[id]==原 lbuf 行；pt id 对应原 pt
        for jj in range(L.S):
            if B2.bget(s1['occ'], jj):
                if not np.array_equal(Z[int(s1['v'][jj])], s0['v'][jj]):
                    mism += 1
                if not np.array_equal(Text[T.shape[0] if int(s1['t'][jj]) == 255 else int(s1['t'][jj])], s0['t'][jj]):
                    mism += 1
        xf = x * (1.0 + 0.1 * w0)
        if int(s1['pt']) != V2.tid_exact(X, xf):
            mism += 1
        if int(s1['lbuf'][0]) != V2.tid_exact(X, xf):
            mism += 1
        mism += int(np.count_nonzero(bitmap_view(s0['occ'])
                                    != bitmap_view(s1['occ'])))
        mism += int(np.count_nonzero(bitmap_view(s0['freq'])
                                    != bitmap_view(s1['freq'])))
    return {'seed': seed, 'L': Lseq,
            'readout_err': round(er, 7), 'state_err': round(es, 7),
            'semantic_mismatches': mism,
            'pass': er <= TOL and es <= TOL and mism == 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/OMNI_UNKNOWN_LEVER_V3.json')
    ap.add_argument('--report', default='docs/OMNI_UNKNOWN_LEVER_V3.md')
    ap.add_argument('--seeds', type=int, default=3)
    a = ap.parse_args()
    cases = [dual_one(sd, Ls) for sd in range(3)
             for Ls in (64, 512, 2048, 4096)]
    acc0 = SA.account('bitpack2', B2.bitpack2_fold())
    acc1 = SA.account('lever3', V2.lever3_fold())
    _c0 = B.Codec(3000); _, _w0 = B2.bitpack2_fold()._folded(_c0)
    _X, Z, T, _Xe, _Te = V2.effective_table(_c0, 0.1, _w0)
    cb_bytes = int(sum(x.nbytes for x in (_X, Z, T, _Xe, _Te)))

    corpus = O.R.Corpus(os.path.join(os.path.dirname(_HERE), 'corpus.txt'), 96)
    arms = O.build_arms(dict(u_gain=0.1, fold_probe=0.02, fold_spec=0.0))
    arms['sgc-omni'] = V2.lever3_fold()
    ref_lm = json.load(open('docs/OMNI_SGC_BENCH.json', encoding='utf-8'))
    ref_rec = json.load(open('docs/OMNI_RECALL_BENCH.json', encoding='utf-8'))
    lm_map = {r['L']: r['res']['sgc-omni'] for r in ref_lm['grid']}
    rec_map = {(r['L'], r['pairs']): r['res']['sgc-omni-fold']['em']
               for r in ref_rec['grid']}
    lm = []
    for Lg in (128, 512):
        cells = [O.run_cell(arms, 'sgc-omni', O.R.RopeAttn(O.D, O.B.M),
                            corpus, Lg, 8, 6, sd, 1e-2)
                 for sd in range(a.seeds)]
        lm.append({'L': Lg,
                   'bpc': round(float(np.mean([c['bpc'] for c in cells])), 4),
                   'ref_bpc': lm_map[Lg]['bpc'],
                   'state_bytes': cells[0]['state_bytes'],
                   'us_per_token': round(float(np.mean(
                       [c['us_per_token'] for c in cells])), 2),
                   'ref_us_per_token': lm_map[Lg]['us_per_token']})
        print(f'LM L={Lg} bpc={lm[-1]["bpc"]:.4f} '
              f'ref={lm[-1]["ref_bpc"]:.4f} state={lm[-1]["state_bytes"]} '
              f'us={lm[-1]["us_per_token"]}', flush=True)
    arm = V2.lever3_fold(recall=True)
    rm = []
    for Lg, pairs in ((256, 4), (256, 16), (4096, 4), (4096, 16)):
        cells = [L.evaluate(L.Codec(7000 + sd), arm, sd, Lg, pairs,
                            n_eval=24) for sd in range(a.seeds)]
        rm.append({'L': Lg, 'pairs': pairs,
                   'em': round(float(np.mean([c['em'] for c in cells])), 4),
                   'ref_em': rec_map[(Lg, pairs)],
                   'state_bytes': cells[0]['state_bytes']})
        print(f'REC L={Lg:5d} p={pairs:2d} EM={rm[-1]["em"]:.4f} '
              f'ref={rm[-1]["ref_em"]:.4f} state={rm[-1]["state_bytes"]}',
              flush=True)

    u1 = (all(abs(x['bpc'] - x['ref_bpc']) <= 1e-4 for x in lm)
          and all(abs(x['em'] - x['ref_em']) <= 1e-4 for x in rm))
    u2 = all(c['pass'] for c in cases)
    u3 = acc1['real'] <= acc0['real'] / 4
    u4 = all(x['state_bytes'] < 16064 for x in rm) and u1
    lever_mean_em = float(np.mean([x['em'] for x in rm]))
    dens = (lever_mean_em / acc1['real']) / (M3_EM / M3_BYTES)
    u5a = acc1['real'] <= M3_BYTES and min(
        x['us_per_token'] for x in lm) <= M3_US * 1.1
    u5b = dens >= 10.0
    u5 = u5a or u5b
    out = {'meta': {
        'kind': '未知杠杆 V3：码本对齐折叠后输入',
        'prereg': 'docs/OMNI_UNKNOWN_LEVER_PREREG_V3.md',
        'v2_prereg': 'docs/OMNI_UNKNOWN_LEVER_PREREG_V2.md',
        'v1_prereg': 'docs/OMNI_UNKNOWN_LEVER_PREREG.md',
        'v1_result': 'docs/OMNI_UNKNOWN_LEVER.json (FAIL)',
        'v2_result': 'docs/OMNI_UNKNOWN_LEVER_V2.json (FAIL)',
        'seeds': a.seeds, 'tol': TOL,
        'mamba3': {'state_bytes': M3_BYTES,
                   'us_per_token_10M': M3_US, 'recall_em_proxy': M3_EM},
        'frozen_codebooks_bytes': cb_bytes,
        'note': '判据与 V1 逐字相同，不放宽；V1/V2 FAIL 完整保留',
        'total_memory_note': '冻结表按本项目口径不计入 state_bytes；'
                             '净总内存变化 = 冻结表字节 - 状态节省字节，'
                             '如实登记为正值（反而更贵）',
    }, 'dual_cases': cases, 'accounting': {
        'bitpack2': acc0, 'lever3': acc1,
        'bytes_saved': acc0['real'] - acc1['real'],
        'total_vs_hist': 16064 - acc1['real'],
        'pct_vs_hist': round(100.0 * (16064 - acc1['real']) / 16064, 3),
        'ratio_vs_mamba3': round(acc1['real'] / M3_BYTES, 3),
    }, 'lm': lm, 'recall': rm,
       'density': {'lever_mean_em': round(lever_mean_em, 4),
                   'mamba3_mean_em': M3_EM,
                   'capability_per_byte_ratio': round(dens, 2)},
       'gates': {'U1': u1, 'U2': u2, 'U3': u3, 'U4': u4,
                 'U5': u5, 'U5a': u5a, 'U5b': u5b},
       'verdict': 'PASS' if (u1 and u2 and u3 and u4) else 'FAIL'}
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = ['# 未知杠杆 V3 实测（判据与 V1 逐字相同）', '',
             '> V1 (`t=f(v)`) 与 V2 (`x∈{E[i]}`) 两次证伪，根因是 `FoldedOmniArm` 先算 `xf=x*(1+u_gain*w)` 再交给 main，输入已不在嵌入表内（见 '
             '`OMNI_UNKNOWN_LEVER_PREREG_V3.md`）。V3 把码本对齐 `X=E*(1+u_gain*w)`，逐位等价。', '',
             f"结论：**{out['verdict']}**；U5「相对 mamba3 显著优势」"
             f"= {u5}（U5a={u5a} / U5b={u5b}）。", '',
             f"状态 **{acc0['real']} → {acc1['real']} B**（省 "
             f"{out['accounting']['bytes_saved']} B）；相对历史档 16064 B "
             f"共省 **{out['accounting']['total_vs_hist']} B "
             f"（{out['accounting']['pct_vs_hist']}%）**；相对 mamba3 "
             f"1152 B 为 **{out['accounting']['ratio_vs_mamba3']}×**。", '',
             '## 质量保留', '', '| 台架 | V3 档 | 正式档 |', '|---|---|---|']
    for x in lm:
        lines.append(f"| 建模台 L={x['L']} bpc | {x['bpc']:.4f} | "
                     f"{x['ref_bpc']:.4f} |")
    for x in rm:
        lines.append(f"| 召回台 L={x['L']} p={x['pairs']} EM | "
                     f"{x['em']:.4f} | {x['ref_em']:.4f} |")
    lines += ['', '| 判据 | 结论 |', '|---|---|']
    for k, v in out['gates'].items():
        lines.append(f"| {k} | {'PASS' if v else 'FAIL'} |")
    lines += ['', f"12 档对偶：readout max|Δ|="
              f"{max(c['readout_err'] for c in cases):.7f}、"
              f"语义失配={sum(c['semantic_mismatches'] for c in cases)}。", '',
              '## 相对 mamba3：直说', '',
              f"- 状态仍为 mamba3 的 "
              f"**{out['accounting']['ratio_vs_mamba3']}×**，"
              f"U5a **{u5a}** ⇒ 未达成绝对状态更小；",
              f"- 能力密度（召回 EM / 状态字节）为 mamba3 的 "
              f"**{out['density']['capability_per_byte_ratio']}×**"
              f"（U5b={u5b}）；",
              f"- 冻结表合计 **{cb_bytes} B** 为冻结参数，仍占内存，"
              '只是不计入常驻状态；',
              f"- **净总内存足迹 +{cb_bytes - (acc0['real'] - acc1['real'])} B**"
              f"（冻结表 {cb_bytes} − 状态省 "
              f"{acc0['real'] - acc1['real']}）⇒ 按总内存口径"
              '**反而更贵**，「更便宜」只在常驻状态口径成立；',
              '- 建模台 us/tok：' +
              ' / '.join(f"L={x['L']} {x['us_per_token']} vs 正式档 "
                         f"{x['ref_us_per_token']}" for x in lm) +
              ' ⇒ 时间侧**变慢**，是真实代价，不冒称零时间开销；',
              '- 10M 流式台与建模台不同口径，时间侧不与既有 10M 结论冲抵；', '',
              '## 边界', '',
              '- 码本族前提是输入取自固定嵌入表；'
              '换 tokenizer / 连续输入不自动外推；',
              '- T6 下界未被推翻，V2 是**更换表示族**'
              '（状态/冻结参数重划分），新族下界见'
              '`OMNI_ARCH_OPTIMALITY.md` T9；',
              '- V1/V2 FAIL 与 V3 结果并存，不互相冲抵、不挑档呈现；'
              '三条负结果、17/18 赢窗瑕疵、既有判据与判负轴保持原状；',
              '- torch 三形式、规模化真训、GPU 内核、远端 CI '
              '仍为 `NOT_EXECUTED`。', '']
    with open(a.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    for c in cases:
        print(f"dual seed={c['seed']} L={c['L']:5d} r={c['readout_err']:.7f} "
              f"s={c['state_err']:.7f} mism={c['semantic_mismatches']} "
              f"{'PASS' if c['pass'] else 'FAIL'}", flush=True)
    print('gates', out['gates'], 'density', round(dens, 2))
    print('verdict', out['verdict'], 'written', a.out, '+', a.report)


if __name__ == '__main__':
    main()
