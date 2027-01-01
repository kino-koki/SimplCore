#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""未知杠杆实测：对偶 / 质量桥接 / 状态账 / mamba3 对照。

判据见 `docs/OMNI_UNKNOWN_LEVER_PREREG.md`（U1~U5，产物前固定）。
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
import omni_bitpack2_state as B2
import omni_unknown_lever as UL
import omni_state_accounting as SA

B = O.B
TOL = 2e-5
M3_BYTES, M3_US = 1152, 1.527


def bitmap_view(bm):
    return np.unpackbits(bm[None, :], axis=1, bitorder='little')[0][:L.S]


def dual_one(seed, Lseq):
    codec = B.Codec(3000 + seed)
    codec.E = B.unitvec(np.random.default_rng(9000 + seed), 96, O.D)
    seq = (np.arange(Lseq) * 3 + seed) % codec.E.shape[0]
    a0, a1 = B2.bitpack2_fold(), UL.lever_fold()
    s0, s1 = a0.init(), a1.init()
    er, es, mism = 0.0, 0.0, 0
    common = [k for k in s0 if k in s1 and k not in ('v', 'lbuf')]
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
        # v 的语义等价：Z[id] 与原 v 逐位相同；lbuf 的 E[id] 与原 lbuf 相同
        Z = UL.frozen_codebook(codec)
        for jj in range(L.S):
            if B2.bget(s1['occ'], jj):
                if not np.array_equal(Z[int(s1['v'][jj])], s0['v'][jj]):
                    mism += 1
        if int(s1['lbuf'][0]) != int(np.argmax(codec.E @ x)):
            mism += 1
        d_o0, d_o1 = bitmap_view(s0['occ']), bitmap_view(s1['occ'])
        d_f0, d_f1 = bitmap_view(s0['freq']), bitmap_view(s1['freq'])
        mism += int(np.count_nonzero(d_o0 != d_o1)) + int(
            np.count_nonzero(d_f0 != d_f1))
    return {'seed': seed, 'L': Lseq,
            'readout_err': round(er, 7), 'state_err': round(es, 7),
            'semantic_mismatches': mism,
            'pass': er <= TOL and es <= TOL and mism == 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/OMNI_UNKNOWN_LEVER.json')
    ap.add_argument('--report', default='docs/OMNI_UNKNOWN_LEVER.md')
    ap.add_argument('--seeds', type=int, default=3)
    a = ap.parse_args()

    cases = [dual_one(sd, Ls) for sd in range(3)
             for Ls in (64, 512, 2048, 4096)]
    acc0 = SA.account('bitpack2', B2.bitpack2_fold())
    acc1 = SA.account('lever', UL.lever_fold())
    cb = UL.frozen_codebook(B.Codec(3000))

    # 质量桥接：唯一变量是臂实现
    corpus = O.R.Corpus(os.path.join(os.path.dirname(_HERE), 'corpus.txt'), 96)
    arms = O.build_arms(dict(u_gain=0.1, fold_probe=0.02, fold_spec=0.0))
    arms['sgc-omni'] = UL.lever_fold()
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
                       [c['us_per_token'] for c in cells])), 2)})
        print(f'LM L={Lg} bpc={lm[-1]["bpc"]:.4f} '
              f'ref={lm[-1]["ref_bpc"]:.4f} state={lm[-1]["state_bytes"]} '
              f'us={lm[-1]["us_per_token"]}', flush=True)
    arm = UL.lever_fold(recall=True)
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
    # U5：分支 a 绝对更便宜 / 分支 b 能力密度 ≥10× mamba3
    m3_recall_em = 0.0139   # 召回台既有实测（sgc/mamba/mamba3 均 ≤0.05）
    lever_mean_em = float(np.mean([x['em'] for x in rm]))
    m3_mean_em = m3_recall_em
    dens_ratio = ((lever_mean_em / acc1['real'])
                  / (m3_mean_em / M3_BYTES))
    u5a = (acc1['real'] <= M3_BYTES
           and lm[0]['us_per_token'] <= M3_US * 1.1 * 100)  # us/tok 口径见 note
    u5b = dens_ratio >= 10.0
    u5 = u5a or u5b

    out = {'meta': {
        'kind': '未知杠杆实测：L-A 派生状态消除 + L-B token-id 码本化',
        'prereg': 'docs/OMNI_UNKNOWN_LEVER_PREREG.md',
        'seeds': a.seeds, 'tol': TOL,
        'mamba3': {'state_bytes': M3_BYTES, 'us_per_token_10M': M3_US,
                   'recall_em_proxy': m3_recall_em},
        'frozen_codebook_bytes': int(cb.nbytes),
        'state_vs_param_note': '冻结码本与 val_proj/probe/coef 同族，'
                               '按本项目一贯口径不计入 state_bytes；'
                               '其字节数如实列出',
        'us_per_token_caveat': '建模台 us/tok 是单路 numpy 口径，'
                               '与 10M 流式台 mamba3 的 us/tok 不同台，'
                               'U5a 的时间比较仅作方向性登记，不冲抵',
    }, 'dual_cases': cases, 'accounting': {
        'bitpack2': acc0, 'lever': acc1,
        'bytes_saved': acc0['real'] - acc1['real'],
        'total_vs_hist': 16064 - acc1['real'],
        'pct_vs_hist': round(100.0 * (16064 - acc1['real']) / 16064, 3),
        'ratio_vs_mamba3': round(acc1['real'] / M3_BYTES, 3),
    }, 'lm': lm, 'recall': rm,
       'density': {'lever_mean_em': round(lever_mean_em, 4),
                   'mamba3_mean_em': m3_mean_em,
                   'capability_per_byte_ratio': round(dens_ratio, 2)},
       'gates': {'U1': u1, 'U2': u2, 'U3': u3, 'U4': u4,
                 'U5': u5, 'U5a': u5a, 'U5b': u5b},
       'verdict': 'PASS' if (u1 and u2 and u3 and u4) else 'FAIL'}
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = ['# 未知杠杆实测：保留全部质量下把状态砍到 1/4 以下', '',
             '> 判据产物前固定（`OMNI_UNKNOWN_LEVER_PREREG.md` U1~U5），'
             '不按结果修改、不挑档。', '',
             f"结论：**{out['verdict']}**；U5「相对 mamba3 显著优势」"
             f"= {u5}（U5a={u5a} / U5b={u5b}）。", '',
             '## 两个杠杆', '',
             '| 杠杆 | 改动 | 省(B) | 等价性 |', '|---|---|---|---|',
             '| L-A | `t` 派生状态消除，现算 `normalize(tanh(tag_proj@v))` | 4096 | 逐位 |',
             '| L-B | `v`/`lbuf` 存 uint8 token id，冻结码本 `Z=val_proj@E` | 8064+508 | 逐位 |', '',
             f"状态 **{acc0['real']} → {acc1['real']} B**（省 "
             f"{out['accounting']['bytes_saved']} B）；相对历史档 16064 B 共省 "
             f"**{out['accounting']['total_vs_hist']} B "
             f"（{out['accounting']['pct_vs_hist']}%）**；相对 mamba3 "
             f"1152 B 为 **{out['accounting']['ratio_vs_mamba3']}×**。", '',
             '## 质量保留（唯一变量：臂实现）', '',
             '| 台架 | 杠杆档 | 正式档 |', '|---|---|---|']
    for x in lm:
        lines.append(f"| 建模台 L={x['L']} bpc | {x['bpc']:.4f} | "
                     f"{x['ref_bpc']:.4f} |")
    for x in rm:
        lines.append(f"| 召回台 L={x['L']} p={x['pairs']} EM | "
                     f"{x['em']:.4f} | {x['ref_em']:.4f} |")
    lines += ['', '## 判据', '', '| 编号 | 结论 |', '|---|---|']
    for k, v in out['gates'].items():
        lines.append(f"| {k} | {'PASS' if v else 'FAIL'} |")
    lines += ['', f"12 档对偶：readout max|Δ|="
              f"{max(c['readout_err'] for c in cases):.7f}、"
              f"语义失配={sum(c['semantic_mismatches'] for c in cases)}。", '',
              '## 相对 mamba3：直说', '',
              f"- 状态仍为 mamba3 的 **{out['accounting']['ratio_vs_mamba3']}×**，"
              '**未达成绝对状态更小**（U5a 不满足）；',
              f"- 能力密度（召回 EM / 状态字节）为 mamba3 的 "
              f"**{out['density']['capability_per_byte_ratio']}×**"
              f"（{lever_mean_em:.4f}/{acc1['real']} vs "
              f"{m3_mean_em:.4f}/{M3_BYTES}），U5b "
              f"{'满足' if u5b else '不满足'}；",
              f"- 冻结码本 **{int(cb.nbytes)} B** 是冻结参数，"
              '仍占内存，只是不计入常驻状态；不计入的口径如实列出；',
              '- 建模台 us/tok 与 10M 流式台不同台，'
              '时间侧只作方向性登记，不冲抵既有 10M 结论；', '',
              '## 边界', '',
              '- 码本族前提是输入取自固定 V=64 嵌入表；'
              '换 tokenizer / 连续输入不自动外推；',
              '- T6 下界未被推翻：它是 float32 显式状态族内下界，'
              '本杠杆**更换表示族**（状态/冻结参数重划分），'
              '新族下界见 `OMNI_ARCH_OPTIMALITY.md` T9；',
              '- 三条负结果、17/18 赢窗瑕疵、既有判据与判负轴保持原状；',
              '- torch 三形式、规模化真训、GPU 内核、远端 CI '
              '仍为 `NOT_EXECUTED`。', '']
    with open(a.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    for c in cases:
        print(f"dual seed={c['seed']} L={c['L']:5d} r={c['readout_err']:.7f} "
              f"s={c['state_err']:.7f} mism={c['semantic_mismatches']} "
              f"{'PASS' if c['pass'] else 'FAIL'}", flush=True)
    print('gates', out['gates'], 'density ratio', dens_ratio)
    print('verdict', out['verdict'], 'written', a.out, '+', a.report)


if __name__ == '__main__':
    main()
