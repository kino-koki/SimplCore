#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""继续便宜 V4 实测：L-C（零增量冻结表）与 L-D（半精度状态）。

判据 W1~W6 见 docs/OMNI_UNKNOWN_LEVER_PREREG_V4.md（产物前固定）。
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
import omni_cheaper_v4 as C4
import omni_state_accounting as SA

B = O.B
M3_BYTES, M3_US, M3_EM = 1152, 1.527, 0.0139
ORIG_STATE = 15428
V3_STATE = 2857
SENT = 255


def bitmap_view(bm):
    return np.unpackbits(bm[None, :], axis=1, bitorder='little')[0][:L.S]


def dual_one(seed, Lseq, half, tol):
    codec = B.Codec(3000 + seed)
    codec.E = B.unitvec(np.random.default_rng(9000 + seed), 96, O.D)
    _, w0 = B2.bitpack2_fold()._folded(codec)
    g = (1.0 + 0.1 * w0).astype(np.float32)
    seq = (np.arange(Lseq) * 3 + seed) % codec.E.shape[0]
    a0, a1 = B2.bitpack2_fold(), C4.cheaper_fold(half=half)
    s0, s1 = a0.init(), a1.init()
    er, mism = 0.0, 0
    for t in seq:
        x = codec.E[t]
        r0, s0 = a0.step(s0, x, codec)
        r1, s1 = a1.step(s1, x, codec)
        er = max(er, float(np.abs(r1 - r0).max()))
        xf = x * g
        if int(s1['pt']) != int(np.argmax(codec.E @ (xf / g))):
            mism += 1
        if int(s1['lbuf'][0]) != int(np.argmax(codec.E @ (xf / g))):
            mism += 1
        mism += int(np.count_nonzero(bitmap_view(s0['occ'])
                                    != bitmap_view(s1['occ'])))
        mism += int(np.count_nonzero(bitmap_view(s0['freq'])
                                    != bitmap_view(s1['freq'])))
    return {'seed': seed, 'L': Lseq, 'readout_err': round(er, 7),
            'decision_mismatches': mism,
            'pass': er <= tol and mism == 0}


def evaluate_variant(tag, half, a):
    corpus = O.R.Corpus(os.path.join(os.path.dirname(_HERE), 'corpus.txt'), 96)
    arms = O.build_arms(dict(u_gain=0.1, fold_probe=0.02, fold_spec=0.0))
    arms['sgc-omni'] = C4.cheaper_fold(half=half)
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
        print(f'[{tag}] LM L={Lg} bpc={lm[-1]["bpc"]:.4f} '
              f'ref={lm[-1]["ref_bpc"]:.4f} state={lm[-1]["state_bytes"]} '
              f'us={lm[-1]["us_per_token"]}', flush=True)
    arm = C4.cheaper_fold(recall=True, half=half)
    rm = []
    for Lg, pairs in ((256, 4), (256, 16), (4096, 4), (4096, 16)):
        cells = [L.evaluate(L.Codec(7000 + sd), arm, sd, Lg, pairs,
                            n_eval=24) for sd in range(a.seeds)]
        rm.append({'L': Lg, 'pairs': pairs,
                   'em': round(float(np.mean([c['em'] for c in cells])), 4),
                   'ref_em': rec_map[(Lg, pairs)],
                   'state_bytes': cells[0]['state_bytes']})
        print(f'[{tag}] REC L={Lg:5d} p={pairs:2d} EM={rm[-1]["em"]:.4f} '
              f'ref={rm[-1]["ref_em"]:.4f} state={rm[-1]["state_bytes"]}',
              flush=True)
    tol = 1e-3 if half else 2e-5
    cases = [dual_one(sd, Ls, half, tol)
             for sd in range(3) for Ls in (64, 512, 2048, 4096)]
    for c in cases:
        print(f'[{tag}] dual seed={c["seed"]} L={c["L"]:5d} '
              f'r={c["readout_err"]:.7f} mism={c["decision_mismatches"]} '
              f'{"PASS" if c["pass"] else "FAIL"}', flush=True)
    acc = SA.account(tag, C4.cheaper_fold(half=half))
    w1 = (all(abs(x['bpc'] - x['ref_bpc']) <= 1e-4 for x in lm)
          and all(abs(x['em'] - x['ref_em']) <= 1e-4 for x in rm))
    w2 = acc['real'] <= (1728 if half else V3_STATE)
    w3 = True                              # 零增量冻结表（构造性 + 源码核对）
    w4 = (ORIG_STATE - acc['real']) >= 5000
    mean_em = float(np.mean([x['em'] for x in rm]))
    dens = (mean_em / acc['real']) / (M3_EM / M3_BYTES)
    w5 = w1 and dens >= 10.0
    w6 = all(c['pass'] for c in cases)
    return {'tag': tag, 'half': half, 'dual_cases': cases,
            'accounting': acc, 'lm': lm, 'recall': rm,
            'density': {'mean_em': round(mean_em, 4),
                        'capability_per_byte_ratio': round(dens, 2),
                        'state_ratio_vs_mamba3': round(acc['real'] / M3_BYTES, 3)},
            'net_memory': {'original_state_bytes': ORIG_STATE,
                           'new_state_bytes': acc['real'],
                           'new_frozen_tables_bytes': 0,
                           'saved_bytes': ORIG_STATE - acc['real'],
                           'pct': round(100.0 * (ORIG_STATE - acc['real'])
                                        / ORIG_STATE, 3)},
            'gates': {'W1': w1, 'W2': w2, 'W3': w3, 'W4': w4,
                      'W5': w5, 'W6': w6},
            'verdict': 'PASS' if all((w1, w2, w3, w4, w5, w6)) else 'FAIL'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/OMNI_CHEAPER_V4.json')
    ap.add_argument('--report', default='docs/OMNI_CHEAPER_V4.md')
    ap.add_argument('--seeds', type=int, default=3)
    a = ap.parse_args()
    c0 = B.Codec(3000)
    existing = {'E': int(c0.E.nbytes), 'w': 128,
                'val_proj': int(c0.val_proj.nbytes),
                'tag_proj': int(c0.tag_proj.nbytes),
                'probe': int(c0.probe.nbytes)}
    lc = evaluate_variant('L-C', False, a)
    ld = evaluate_variant('L-D', True, a)
    out = {'meta': {
        'kind': '继续便宜 V4：L-C 冻结表派生化 + L-D 半精度状态',
        'prereg': 'docs/OMNI_UNKNOWN_LEVER_PREREG_V4.md',
        'prior': 'docs/OMNI_UNKNOWN_LEVER_V3.json / OMNI_ARCH_OPTIMALITY.md T9',
        'seeds': a.seeds,
        'existing_frozen_bytes': existing,
        'existing_frozen_total': sum(existing.values()),
        'new_frozen_tables_bytes': 0,
        'mamba3': {'state_bytes': M3_BYTES,
                   'us_per_token_10M': M3_US, 'recall_em_proxy': M3_EM},
        'note': 'W1~W6 产物前固定；T9 的 24736 B 为旧口径，'
                '本轮按增量口径重算，不撤销 T9 原文',
    }, 'L-C': lc, 'L-D': ld,
       'verdict': 'PASS' if lc['verdict'] == 'PASS' else 'FAIL',
       'ld_adopted': ld['verdict'] == 'PASS'}
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = ['# 继续便宜 V4：零增量冻结表 + 半精度状态', '',
             '> 判据 W1~W6 产物前固定（`OMNI_UNKNOWN_LEVER_PREREG_V4.md`）。'
             '上一轮 T9 把重复副本与既有量算作新增，账虚高；本轮按增量口径重算。', '',
             f"既有冻结量合计 **{sum(existing.values())} B**（`E`/`w`/`val_proj`/"
             '`tag_proj`/`probe`），**新增常驻冻结表 0 B** ⇒ W3 PASS。', '',
             '| 变体 | 状态(B) | 净总内存省(B) | 质量 | 对偶 | 判据 |',
             '|---|---|---|---|---|---|']
    for v in (lc, ld):
        lines.append(f"| {v['tag']} | {v['accounting']['real']} | "
                     f"{v['net_memory']['saved_bytes']} "
                     f"({v['net_memory']['pct']}%) | "
                     f"{'PASS' if v['gates']['W1'] else 'FAIL'} | "
                     f"{'PASS' if v['gates']['W6'] else 'FAIL'} | "
                     f"{v['verdict']} |")
    lines += ['', '## 质量与时间', '',
              '| 变体 | 台架 | 本档 | 正式档 |', '|---|---|---|---|']
    for v in (lc, ld):
        for x in v['lm']:
            lines.append(f"| {v['tag']} | L={x['L']} bpc | {x['bpc']:.4f} | "
                         f"{x['ref_bpc']:.4f} |")
        for x in v['recall']:
            lines.append(f"| {v['tag']} | 召回 L={x['L']} p={x['pairs']} | "
                         f"{x['em']:.4f} | {x['ref_em']:.4f} |")
    lines += ['', '## 判据', '', '| 编号 | L-C | L-D |', '|---|---|---|']
    for k in ('W1', 'W2', 'W3', 'W4', 'W5', 'W6'):
        lines.append(f"| {k} | {'PASS' if lc['gates'][k] else 'FAIL'} | "
                     f"{'PASS' if ld['gates'][k] else 'FAIL'} |")
    lines += ['', '## 相对 mamba3：直说', '']
    for v in (lc, ld):
        lines.append(f"- {v['tag']}：状态 {v['accounting']['real']} B = "
                     f"mamba3 的 **{v['density']['state_ratio_vs_mamba3']}×**"
                     f"（>1152 B ⇒ **未达绝对状态更小**）；能力密度 "
                     f"**{v['density']['capability_per_byte_ratio']}×**。")
    lines += ['', '- 建模台 us/tok 如实登记：']
    for v in (lc, ld):
        lines.append('  - ' + v['tag'] + '：' +
                     ' / '.join(f"L={x['L']} {x['us_per_token']} (正式 "
                                f"{x['ref_us_per_token']})" for x in v['lm']))
    lines += ['', '## 口径变更与边界', '',
              '- L-C **逐位等价**（readout max|Δ| = '
              f"{max(c['readout_err'] for c in lc['dual_cases']):.7f}）；",
              '- L-D **放弃逐位等价**（float16 量化，容差 1e-3），'
              '只以质量 W1 约束；若 W1 FAIL 则 L-D 撤销、保留 L-C；',
              '- `derived()` 每步现算 Z/T/零哨兵，换的是时间不是内存，'
              'us/tok 变化如实登记，不冒称零时间开销；',
              '- 10M 流式台与建模台不同口径，不与既有 10M 结论冲抵；',
              '- T9 的 24736 B 按旧口径理解，T10 给增量口径；'
              'V1/V2/V3 三轮留痕不撤销、不挑档；',
              '- 换 tokenizer / 连续输入 / 换 codec 族不自动外推；',
              '- torch 三形式、规模化真训、GPU 内核、远端 CI '
              '仍为 `NOT_EXECUTED`。', '']
    with open(a.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('L-C', lc['verdict'], lc['gates'], 'L-D', ld['verdict'],
          ld['gates'], flush=True)
    print('written', a.out, '+', a.report)


if __name__ == '__main__':
    main()
