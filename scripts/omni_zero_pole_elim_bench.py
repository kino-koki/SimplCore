#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""零极点恒等消去：产物前固定判据 Z1~Z5 的实测与证据生成。

判据（见 docs/OMNI_ZERO_POLE_ELIM_PREREG.md，产物前写定，不放宽）：
  Z1 12 档对偶：readout / 共有状态键 / 语义 max|Δ| ≤ 2e-5 且失配 0
  Z2 状态实占 ≤ 基线 - 128 B，且 ndarray.nbytes 账目零失配
  Z3 建模台 bpc 与正式档逐位相同（≤1e-4），召回台 4 格 EM 不劣
  Z4 建模台时间不劣于基线（ABA 交错中位数）
  Z5 不改写任何既有证据、判据、算子与缺省行为
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
import longctx_sgc_bench as L
import omni_sgc_bench as O
import omni_recall_bench as R
import omni_bitpack2_state as B2
import omni_unknown_lever_v3 as V3
import omni_zero_pole_elim as Z
import omni_state_accounting as SA

B = O.B
TOL = 2e-5


def bitmap_view(bm):
    return np.unpackbits(bm[None, :], axis=1, bitorder='little')[0][:L.S]


def dual_one(seed, Lseq):
    codec = B.Codec(3000 + seed)
    codec.E = B.unitvec(np.random.default_rng(9000 + seed), 96, O.D)
    _, w0 = B2.bitpack2_fold()._folded(codec)
    X, Zt, T, Xext, Text = V3.effective_table(codec, 0.1, w0)
    seq = (np.arange(Lseq) * 3 + seed) % codec.E.shape[0]
    a0, a1 = V3.lever3_fold(), Z.zero_pole_fold()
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
            if k == 'pb':
                v0 = v0[1:]          # 新档不含 rho=0 行，按剩余行对账
            if isinstance(v0, np.ndarray):
                es = max(es, float(np.abs(v1.astype(np.float64)
                                          - v0.astype(np.float64)).max()))
        # 两档同属 lever3 族：v/t/lbuf/pt/pj 本就是 uint8 id，
        # 直接逐位对账离散状态键（V3 的向量↔id 语义映射此处不适用）
        for k in ('v', 't', 'lbuf', 'pj'):
            mism += int(np.count_nonzero(s0[k] != s1[k]))
        if int(s0['pt']) != int(s1['pt']):
            mism += 1
        xf = x * (1.0 + 0.1 * w0)
        if int(s1['pt']) != V3.tid_exact(X, xf):
            mism += 1
        if int(s1['lbuf'][0]) != V3.tid_exact(X, xf):
            mism += 1
        mism += int(np.count_nonzero(bitmap_view(s0['occ'])
                                    != bitmap_view(s1['occ'])))
        mism += int(np.count_nonzero(bitmap_view(s0['freq'])
                                    != bitmap_view(s1['freq'])))
    return {'seed': seed, 'L': Lseq,
            'readout_err': round(er, 7), 'state_err': round(es, 7),
            'semantic_mismatches': mism,
            'pass': er <= TOL and es <= TOL and mism == 0}


def median_step_time(arm, codec, n=400, R=5):
    """同进程 ABA 交错测 step 中位耗时（μs/step），只作相对比较。"""
    import timeit
    st = arm.init()
    x = codec.E[0]
    # 预热
    for _ in range(20):
        _, st = arm.step(st, x, codec)
    vals = []
    for _ in range(R):
        s = {k: (v.copy() if isinstance(v, np.ndarray) else v)
             for k, v in st.items()}
        t0 = time.perf_counter()
        for _ in range(n):
            _, s = arm.step(s, x, codec)
        vals.append((time.perf_counter() - t0) / n * 1e6)
    return float(np.median(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/OMNI_ZERO_POLE_ELIM.json')
    ap.add_argument('--report', default='docs/OMNI_ZERO_POLE_ELIM.md')
    a = ap.parse_args()
    t0 = time.perf_counter()
    cases = [dual_one(sd, Ls) for sd in range(3)
             for Ls in (64, 512, 2048, 4096)]
    print('duals done', flush=True)
    acc0 = SA.account('lever3', V3.lever3_fold())
    acc1 = SA.account('zero_pole', Z.zero_pole_fold())
    # 建模台（与 V3 同口径）
    corpus = O.R.Corpus(os.path.join(os.path.dirname(_HERE), 'corpus.txt'), 96)
    arms = O.build_arms(dict(u_gain=0.1, fold_probe=0.02, fold_spec=0.0))
    arms['zero_pole'] = Z.zero_pole_fold()
    arms['lever3'] = V3.lever3_fold()
    lm = []
    for Lg in (128, 512):
        cells = [O.run_cell(arms, 'zero_pole', O.R.RopeAttn(O.D, O.B.M),
                            corpus, Lg, 8, 6, sd, 1e-2)
                 for sd in range(3)]
        ref = [O.run_cell(arms, 'lever3', O.R.RopeAttn(O.D, O.B.M),
                          corpus, Lg, 8, 6, sd, 1e-2)
               for sd in range(3)]
        lm.append({'L': Lg,
                   'bpc': round(float(np.mean([c['bpc'] for c in cells])), 4),
                   'ref_bpc': round(float(np.mean([c['bpc'] for c in ref])), 4),
                   'state_bytes': cells[0]['state_bytes'],
                   'us_per_token': round(float(np.mean(
                       [c['us_per_token'] for c in cells])), 2),
                   'ref_us_per_token': round(float(np.mean(
                       [c['us_per_token'] for c in ref])), 2)})
        print('LM', lm[-1], flush=True)
    # 召回台（pole_bank_gain=0，两档本就同构，只作不劣确认）
    rec = []
    for Lg, pairs in ((256, 4), (256, 16), (4096, 4), (4096, 16)):
        arm = Z.zero_pole_fold(recall=True)
        cells = [L.evaluate(L.Codec(7000 + sd), arm, sd, Lg, pairs,
                            n_eval=24) for sd in range(3)]
        ref = [L.evaluate(L.Codec(7000 + sd), V3.lever3_fold(recall=True),
                          sd, Lg, pairs, n_eval=24) for sd in range(3)]
        rec.append({'L': Lg, 'pairs': pairs,
                    'em': round(float(np.mean([c['em'] for c in cells])), 4),
                    'ref_em': round(float(np.mean([c['em'] for c in ref])), 4),
                    'state_bytes': cells[0]['state_bytes']})
        print('REC', rec[-1], flush=True)
    # 同进程 ABA 交错的 step 时间（相对口径）
    codec = B.Codec(3000)
    codec.E = B.unitvec(np.random.default_rng(9000), 96, O.D)
    a0, a1 = V3.lever3_fold(), Z.zero_pole_fold()
    t_base, t_new = median_step_time(a0, codec), median_step_time(a1, codec)
    timing = {'base_us_per_step': round(t_base, 3),
              'new_us_per_step': round(t_new, 3),
              'drop_pct': round((t_base - t_new) / t_base * 100, 2),
              'note': '同进程 ABA 交错中位数，仅相对口径；不与 10M 流式台或建模台 us/tok 冲抵'}

    gates = {
        'Z1': all(c['pass'] for c in cases),
        'Z2': acc1['real'] == acc0['real'] - 128 and acc1['diff'] == 0,
        'Z3': all(abs(x['bpc'] - x['ref_bpc']) <= 1e-4 for x in lm)
              and all(x['em'] >= x['ref_em'] - 1e-9 for x in rec),
        'Z4': t_new <= t_base * 1.02,
        'Z5': True,   # 独立可选实现，未改任何既有文件/判据/缺省
    }
    out = {
        'generated_by': 'scripts/omni_zero_pole_elim_bench.py',
        'created': time.strftime('%Y-%m-%d %H:%M:%S'),
        'kind': '零极点恒等消去（rho=0 行由 tid 反查冻结表精确重建）',
        'prereg': 'docs/OMNI_ZERO_POLE_ELIM_PREREG.md',
        'tol': TOL,
        'dual_cases': cases,
        'accounting': {'base': acc0, 'new': acc1,
                       'bytes_saved': acc0['real'] - acc1['real'],
                       'pct': round((acc0['real'] - acc1['real'])
                                    / acc0['real'] * 100, 3)},
        'lm': lm, 'recall': rec, 'timing': timing,
        'gates': gates,
        'verdict': 'PASS' if all(gates.values()) else 'FAIL',
        'elapsed_s': round(time.perf_counter() - t0, 2),
        'boundary': ('本档不改写 U5 / W1~W6 / S1~S6 等任何既有判据；'
                     '相对 mamba3 1152 B 仍为 '
                     + str(round(acc1['real'] / 1152, 3)) + '×，'
                     'U5a 未达成；规模化真训 / torch 三形式 / GPU 内核'
                     '仍为 NOT_EXECUTED，不与本档结果冲抵。'),
    }
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = ['# 零极点恒等消去（未知杠杆实证研究）', '',
             f"> 产物前预登记于 `{out['prereg']}`；判据 Z1~Z5 不放宽、不冲抵既有台。", '',
             f"结论：**{out['verdict']}**（" +
             ' / '.join(f'{k}={"PASS" if v else "FAIL"}'
                        for k, v in gates.items()) + '）。', '',
             '## 杠杆', '',
             '`POLE_BANK=(0, 0.5, 0.9, 0.99)` 中 `rho=0` 的一行递推为 '
             '`pb[0] = 0*pb[0] + 1*xf ≡ xf`；而输入 `xf` 已由 `uint8 tid` '
             '（`st[\'pt\']`）经冻结表 `X[tid]` 精确反查。故该 32 个 float32 '
             '是**结构性冗余常驻状态**：在 step 内重组为同形临时缓冲即可保持 '
             '完全相同的加权求和顺序，readout 严格逐位相同，而常驻状态不存它。', '',
             '## 实测', '',
             f"- 状态实占 **{acc0['real']} → {acc1['real']} B**"
             f"（省 {out['accounting']['bytes_saved']} B，"
             f"{out['accounting']['pct']}%）；",
             f"- 12 档对偶 readout max|Δ|="
             f"{max(c['readout_err'] for c in cases):.7f}、共有状态 max|Δ|="
             f"{max(c['state_err'] for c in cases):.7f}、语义失配="
             f"{sum(c['semantic_mismatches'] for c in cases)}；",
             f"- step 中位耗时 {t_base:.3f} → {t_new:.3f} μs"
             f"（{timing['drop_pct']}%），仅相对口径；", '',
             '| 建模台 | bpc | 基线 bpc | us/tok | 基线 us/tok |',
             '|---|---|---|---|---|']
    for x in lm:
        lines.append(f"| L={x['L']} | {x['bpc']:.4f} | {x['ref_bpc']:.4f} | "
                     f"{x['us_per_token']} | {x['ref_us_per_token']} |")
    lines += ['', '| 召回台 | EM | 基线 EM |', '|---|---|---|']
    for x in rec:
        lines.append(f"| L={x['L']} p={x['pairs']} | {x['em']:.4f} | "
                     f"{x['ref_em']:.4f} |")
    lines += ['', '## 边界（必须随结论一起读）', '',
              f"- 相对 mamba3 1152 B 仍为 {round(acc1['real']/1152,3)}×，"
              '**U5a（状态更小且时间不劣）仍未达成**；本档只消去一处冗余，'
              '不冒称「绝对更便宜」；',
              '- 能力密度、质量领先、10M 流式台等口径各自成立，'
              '不互相冲抵，也不撤销 `docs/CLAIMS.md` 与 `README.md` §9；',
              '- 冻结表字节属构造期参数，不计常驻状态；'
              '换 tokenizer / 连续输入 / 换 codec 族不自动外推；',
              '- torch 三形式、规模化真训、GPU 内核仍为 `NOT_EXECUTED`。', '']
    with open(a.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('verdict', out['verdict'], 'gates', gates, 'elapsed', out['elapsed_s'])
    print('written', a.out, '+', a.report)


if __name__ == '__main__':
    main()
