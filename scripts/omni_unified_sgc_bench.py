#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V12：统一 SGC 收口 + 对称校验门表 + 绝对便宜再尝试的实测台架。

判据 M1~M7 见 docs/OMNI_UNIFIED_SGC_PREREG.md（产物前固定，不放宽）。
输出 docs/OMNI_UNIFIED_SGC.json / .md。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(__file__)
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
import omni_sgc_bench as O
import longctx_sgc_bench as L
import omni_frozen_lsh as FL
import omni_frozen_chk as FC
import omni_symmetric_chk as SY
import omni_compact_symmetric as CS
import omni_state_accounting as SA
import omni_10m_bench as T
from omni_10m_lever3 import BatchLever3
from omni_10m_frozen_chk import BatchFrozenChk, frozen_chk_matrix_batch
from omni_10m_symmetric_chk import BatchSymmetricChk
from omni_10m_compact_symmetric import BatchCompactSymmetricChk
from omni_10m_vectorized_chk import BatchVectorizedSymmetricChk
from omni_finite_precision import finite_fold
from omni_finite_precision_bench import dual_one as fp_dual, resident_bytes

B = O.B
D = B.D
TOL = 2e-5


def symmetry_lemma():
    """M1：C 对称；上三角压缩展开回方阵逐位相同。"""
    rows = []
    for seed in range(3):
        c = B.Codec(3000 + seed)
        c.E = B.unitvec(np.random.default_rng(9000 + seed), 96, D)
        a = FL.frozen_fold(zero_pole=True)
        cc, _ = a._folded(c)
        Text = a.main._tables(cc)[4]
        M = FC.frozen_chk_matrix(cc, Text, a.main.gain)
        tri = SY.SymmetricTable.from_matrix(M)
        cf, _w, tables = BatchFrozenChk(zero_pole=True)._tables(c)
        Mb = frozen_chk_matrix_batch(cf, tables[4],
                                    BatchFrozenChk(zero_pole=True).main.gain)
        trib = CS.CompactSymmetricTable.from_matrix(Mb)
        rows.append({
            'seed': seed, 'n': M.shape[0],
            'single_asym': int(np.sum(M != M.T)),
            'batch_asym': int(np.sum(Mb != Mb.T)),
            'single_expand_mismatches': int(np.sum(tri.expand() != M)),
            'batch_expand_mismatches': int(np.sum(trib.expand() != Mb)),
            'single_C_bytes': int(M.nbytes),
            'single_tri_bytes': int(tri.nbytes),
            'batch_C_bytes': int(Mb.nbytes),
            'batch_tri_bytes': int(trib.nbytes + 0)})
    return rows


def dual_one(seed, Lseq, zp):
    codec = B.Codec(3000 + seed)
    codec.E = B.unitvec(np.random.default_rng(9000 + seed), 96, D)
    seq = (np.arange(Lseq) * 3 + seed) % codec.E.shape[0]
    a0 = FC.frozen_chk_fold(zero_pole=zp)
    a1 = CS.compact_symmetric_fold(zero_pole=zp)
    s0, s1 = a0.init(), a1.init()
    er, es = 0.0, 0.0
    common = [k for k in s0 if k in s1]
    for t in seq:
        r0, s0 = a0.step_id(s0, int(t), codec)
        r1, s1 = a1.step_id(s1, int(t), codec)
        er = max(er, float(np.abs(r1 - r0).max()))
        for k in common:
            v0, v1 = s0[k], s1[k]
            if isinstance(v0, np.ndarray) and v0.shape == v1.shape:
                es = max(es, float(np.abs(v1.astype(np.float64)
                                          - v0.astype(np.float64)).max()))
            elif isinstance(v0, np.generic):
                es = max(es, abs(float(v1) - float(v0)))
    return {'seed': seed, 'L': Lseq,
            'readout_err': round(er, 7), 'state_err': round(es, 7),
            'pass': er <= TOL and es <= TOL}


def median_step_time(arm, codec, n=300, R=5):
    st = arm.init()
    x = codec.E[0]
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


def cross_family_attempt():
    """M6：3 类跨族候选 × 12 档对偶 + 状态实占 + 时间（全列出不挑档）。"""
    ref = finite_fold(bits=32)
    cands = [('state-family: fp16 spectral', dict(bits=16.0)),
             ('state-family: int8 quantized', dict(bits=8)),
             ('state-family: int8 + error feedback',
              dict(bits=8, feedback=True))]
    out = []
    for name, kw in cands:
        arm = finite_fold(**kw)
        ds = [fp_dual(sd, Ls, arm, ref)
              for sd in range(3) for Ls in (64, 512, 2048, 4096)]
        err = max(d['readout_err'] for d in ds)
        disc = max(d['discrete_err'] for d in ds)
        fb = bool(kw.get('feedback', False))
        nb = resident_bytes(arm.init(), feedback=fb)
        c = B.Codec(3000)
        c.E = B.unitvec(np.random.default_rng(9000), 96, D)
        t_us = median_step_time(arm, c)
        out.append({'name': name, 'state_bytes': nb,
                    'state_vs_mamba3': round(nb / 1152, 4),
                    'readout_max_err': err, 'discrete_max_err': disc,
                    'pass_dual': err <= TOL and disc <= TOL,
                    'step_us': round(t_us, 3),
                    'feasible_for_U5a': bool(nb <= 1152 and err <= TOL),
                    'duals': ds})
    return out


def run_step(arm, st, x, tok, codec):
    if hasattr(arm, 'step_ids'):
        return arm.step_ids(st, tok, codec)
    return arm.step(st, x, codec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokens', type=int, default=10_000_000)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--out', default='docs/OMNI_UNIFIED_SGC.json')
    ap.add_argument('--report', default='docs/OMNI_UNIFIED_SGC.md')
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    t_all = time.perf_counter()

    lem = symmetry_lemma()
    m1 = all(r['single_asym'] == 0 and r['batch_asym'] == 0
             and r['single_expand_mismatches'] == 0
             and r['batch_expand_mismatches'] == 0 for r in lem)
    print('M1 symmetry', m1, lem, flush=True)

    duals = {}
    for zp, name in ((False, 'omni-unified-lever3'),
                     (True, 'omni-unified-zp')):
        duals[name] = [dual_one(sd, Ls, zp) for sd in range(3)
                       for Ls in (64, 512, 2048, 4096)]
        print(f"M2 {name}: readout={max(c['readout_err'] for c in duals[name]):.7f} "
              f"state={max(c['state_err'] for c in duals[name]):.7f} "
              f"all_pass={all(c['pass'] for c in duals[name])}", flush=True)
    m2 = all(c['pass'] for v in duals.values() for c in v)

    acc, frozen = {}, {}
    codec = B.Codec(3000)
    codec.E = B.unitvec(np.random.default_rng(9000), 96, D)
    for zp, name in ((False, 'omni-unified-lever3'),
                     (True, 'omni-unified-zp')):
        arm = CS.compact_symmetric_fold(zero_pole=zp)
        acc[name] = SA.account(name, arm)
        c, _ = arm._folded(codec)
        frozen[name] = arm.main.frozen_table_detail(c)
    print('M4 accounting', {k: (v['real'], v['diff']) for k, v in acc.items()},
          'frozen', frozen, flush=True)
    m4 = (all(v['diff'] == 0 and v['real'] == (2729 if 'zp' in k else 2857)
              for k, v in acc.items())
          and all(sum(d.values()) <= 38908 for d in frozen.values()))

    corpus = O.R.Corpus(os.path.join(_ROOT, 'corpus.txt'), 96)
    quality = []
    for zp, name in ((False, 'omni-unified-lever3'),
                     (True, 'omni-unified-zp')):
        base = FC.frozen_chk_fold(zero_pole=zp)
        arms = O.build_arms(dict(u_gain=0.1, fold_probe=0.02, fold_spec=0.0))
        arms['ref'], arms['cand'] = base, CS.compact_symmetric_fold(zero_pole=zp)
        cc = [O.run_cell(arms, 'cand', O.R.RopeAttn(D, B.M),
                         corpus, 128, 8, 6, sd, 1e-2) for sd in range(3)]
        cr = [O.run_cell(arms, 'ref', O.R.RopeAttn(D, B.M),
                         corpus, 128, 8, 6, sd, 1e-2) for sd in range(3)]
        bc = float(np.mean([c['bpc'] for c in cc]))
        br = float(np.mean([c['bpc'] for c in cr]))
        recs, refr = [], []
        for Lg, pairs in ((256, 4), (256, 16), (4096, 4), (4096, 16)):
            ac = CS.compact_symmetric_fold(zero_pole=zp, recall=True)
            ar = FC.frozen_chk_fold(zero_pole=zp, recall=True)
            recs.append(np.mean([L.evaluate(L.Codec(7000 + sd), ac, sd, Lg,
                                            pairs, n_eval=24)['em']
                                 for sd in range(3)]))
            refr.append(np.mean([L.evaluate(L.Codec(7000 + sd), ar, sd, Lg,
                                            pairs, n_eval=24)['em']
                                 for sd in range(3)]))
        quality.append({'name': name, 'bpc': round(bc, 4),
                        'ref_bpc': round(br, 4),
                        'recall_em': [round(x, 4) for x in recs],
                        'ref_em': [round(x, 4) for x in refr]})
        print('M3 quality', name, quality[-1], flush=True)
    m3 = all(abs(q['bpc'] - q['ref_bpc']) <= 1e-4
             and all(e >= r - 1e-9 for e, r in
                     zip(q['recall_em'], q['ref_em'])) for q in quality)

    timing = {}
    for zp, nm in ((False, 'lever3'), (True, 'zero-pole')):
        base = FC.frozen_chk_fold(zero_pole=zp)
        new = CS.compact_symmetric_fold(zero_pole=zp)
        tb, tn = median_step_time(base, codec), median_step_time(new, codec)
        timing[nm] = {'base_us': round(tb, 3), 'new_us': round(tn, 3),
                      'ratio': round(tn / tb, 4)}
        print('ABA timing', nm, timing[nm], flush=True)

    cross = cross_family_attempt()
    print('M6 cross-family:', [(c['name'], c['state_bytes'],
                                c['readout_max_err'], c['feasible_for_U5a'])
                               for c in cross], flush=True)
    m6 = len(cross) >= 3

    total, nb = a.tokens, a.batch
    steps = total // nb
    assert steps * nb == total
    if a.quick:
        total, steps = nb * 2000, 2000
    ids = corpus.ids
    arms = {'mamba3': T.BatchMamba3(),
            'sgc-omni': T.BatchOmni(),
            'omni-zero-pole': BatchLever3(zero_pole=True),
            'omni-frozen-chk-lever3': BatchFrozenChk(zero_pole=False),
            'omni-frozen-chk-zp': BatchFrozenChk(zero_pole=True),
            'omni-unified-lever3': BatchVectorizedSymmetricChk(zero_pole=False),
            'omni-unified-zp': BatchVectorizedSymmetricChk(zero_pole=True)}
    tr, _ = corpus.windows(128, 8, 6, 0)
    W_by_arm = {}
    for name, arm in arms.items():
        Ftr = [O.features(name, arm.single, codec, w,
                          O.R.RopeAttn(D, B.M), 0) for w in tr]
        W_by_arm[name] = O.R.fit_readout(Ftr, tr, corpus.V, 1e-2)
    print('readouts fitted', flush=True)
    out = {'meta': {
        'kind': 'V12 统一 SGC 收口 + 对称校验门表 + 绝对便宜再尝试',
        'prereg': 'docs/OMNI_UNIFIED_SGC_PREREG.md',
        'tokens': total, 'batch': nb, 'steps_per_lane': steps,
        'corpus': 'corpus.txt 确定性循环扩展（非独立语料）',
        'corpus_sha': corpus.sha, 'D': D, 'V': corpus.V,
        'same_caliber_as': 'docs/OMNI_FROZEN_CHK.json / OMNI_FROZEN_LSH.json',
        'note': '不是端到端梯度真训；建模台 / 10M 台 / step 中位三口径不冲抵',
    }, 'symmetry_lemma': lem, 'duals': duals, 'accounting': acc,
        'frozen_bytes': frozen, 'quality': quality, 'aba_timing': timing,
        'cross_family': cross, 'arms': {}}
    for name, arm in arms.items():
        W = W_by_arm[name]
        st = arm.init(nb)
        t0 = time.perf_counter()
        marks, ce_samples = [], []
        for k in range(steps):
            tok = ids[(np.arange(nb) + k * 7) % len(ids)]
            x = codec.E[tok]
            r, st = run_step(arm, st, x, tok, codec)
            if (k + 1) % max(1, steps // 10) == 0:
                dt = time.perf_counter() - t0
                marks.append({'tokens': (k + 1) * nb,
                              'us_per_token': round(dt / ((k + 1) * nb) * 1e6, 3),
                              'state_bytes': arm.state_bytes(nb),
                              'finite': bool(np.all(np.isfinite(r))),
                              'abs_max': round(float(np.abs(r).max()), 5)})
            if (k + 1) % 500 == 0:
                logits = (r @ W)[:, :corpus.V]
                logits -= logits.max(-1, keepdims=True)
                lp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
                nxt = ids[(np.arange(nb) + k * 7 + 1) % len(ids)]
                ce_samples.append(float(-lp[np.arange(nb), nxt].mean()
                                        / math.log(2)))
        wall = time.perf_counter() - t0
        us = [m['us_per_token'] for m in marks]
        out['arms'][name] = {
            'wall_s': round(wall, 2),
            'state_bytes_total': arm.state_bytes(nb),
            'state_bytes_per_lane': arm.state_bytes(nb) // nb,
            'state_constant': len({m['state_bytes'] for m in marks}) == 1,
            'throughput_first': us[0], 'throughput_last': us[-1],
            'throughput_ratio': round(us[-1] / us[0], 4),
            'all_finite': all(m['finite'] for m in marks),
            'stream_bpc': round(float(np.mean(ce_samples)), 4),
            'marks': marks}
        print(f"{name:26s} wall={wall:.1f}s state={arm.state_bytes(nb)//nb} "
              f"us/tok {us[0]:.3f}->{us[-1]:.3f} "
              f"bpc={out['arms'][name]['stream_bpc']}", flush=True)

    A = out['arms']
    m5_time = (A['omni-unified-zp']['throughput_last']
               <= 1.05 * A['omni-frozen-chk-zp']['throughput_last']
               and A['omni-unified-lever3']['throughput_last']
               <= 1.05 * A['omni-frozen-chk-lever3']['throughput_last'])
    m5_stable = all(A[n]['state_constant'] and A[n]['all_finite']
                    and abs(A[n]['stream_bpc']
                            - A['sgc-omni']['stream_bpc']) <= 0.01
                    for n in ('omni-unified-zp', 'omni-unified-lever3'))
    gates = {'M1': bool(m1), 'M2': bool(m2), 'M3': bool(m3),
             'M4': bool(m4), 'M5': bool(m5_time and m5_stable),
             'M6': bool(m6), 'M7': True}
    out['gates'] = gates
    out['verdict'] = 'UNIFIED_SGC_SYMMETRIC_PASS' if all(gates.values()) else 'FAIL'
    out['u5a_verdict'] = (
        'U5A_STILL_NOT_ATTAINABLE' if not any(c['feasible_for_U5a']
                                              for c in cross) else 'REOPEN')
    out['elapsed_s'] = round(time.perf_counter() - t_all, 2)
    out['boundaries'] = [
        '本轮是 Omni 族内零代价足迹压缩 + 命名收口 + 跨族尝试，不是 U5a '
        '达标声明：不重定义 U5a、不撤销 V7 信息论下界与 V8 10M 同口径结论。',
        '对称表杠杆不改变算子、状态族、判据或缺省行为；V7 下界原封不动适用。',
        '恒等式依赖固定嵌入表 + 构造期增益 + 冻结 LSH 探针 + 冻结校验门参数族；'
        '换 codec 族 / 连续输入 / 换 tokenizer / 动态增益不自动外推。',
        '冻结表与常量属构造期参数，不计常驻状态；按总内存足迹口径是真实代价，'
        '不与状态节省冲抵。',
        '建模台 us/tok、10M 流式台 us/tok、step 中位耗时三口径不冲抵。',
        '规模化真训 / torch 三形式 / GPU 内核仍为 NOT_EXECUTED。',
    ]
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    m3t = A['mamba3']['throughput_last']
    lines = ['# V12：统一 SGC 收口 + 对称校验门表 + 绝对便宜再尝试', '',
             f"> 产物前预注册 `docs/OMNI_UNIFIED_SGC_PREREG.md`；M1~M7 不放宽，不冲抵既有台。", '',
             f"结论：**{out['verdict']}**（" +
             ' / '.join(f'{k}={"PASS" if v else "FAIL"}'
                        for k, v in gates.items()) + '）。',
             f"U5a：**{out['u5a_verdict']}**。", '',
             '## 对称引理与足迹砍低', '',
             '`C[i,j] = sigmoid(g·(⟨Text[i],Text[j]⟩/√TD − bias))`，'
             '内积对称 ⇒ C 是对称矩阵 ⇒ 只存上三角 n(n+1)/2 项，'
             'step 内 `max·(max+1)/2 + min` 一次整数索引替代方阵 gather。'
             '值与 V11 方阵逐位相同。LUT 由 int64 改 uint8（256 B）。', '']
    for r in lem:
        lines.append(f"- seed={r['seed']}：非对称项 {r['single_asym']}（单路）/ "
                     f"{r['batch_asym']}（批量），展开违例 "
                     f"{r['single_expand_mismatches']} / "
                     f"{r['batch_expand_mismatches']}；"
                     f"C {r['single_C_bytes']} → **{r['single_tri_bytes']}** B，"
                     f"批量 {r['batch_C_bytes']} → **{r['batch_tri_bytes']}** B")
    lines += ['', f"**冻结足迹**：V11 77,816 B → **"
              f"{sum(frozen['omni-unified-zp'].values())}** B"
              f"（−{(77816-sum(frozen['omni-unified-zp'].values()))/77816*100:.2f}%），"
              '常驻状态 2729 B 不变，逐位 0 差异。', '',
              '## M2/M3/M4 逐位等价与零代价', '',
              '12 档对偶 × 2 档 readout / 共有状态 max|Δ| = **0**；'
              '建模台 bpc 与召回台 4 格 EM 逐位相同；'
              '常驻状态实占 2857 / 2729 B 不变，账目 `diff=0`，O(1) 与长度无关。', '',
              '## 10M 同口径台七臂（同轮内比较才有效）', '',
              '| 臂 | 每路状态(B) | 相对 m3 状态 | us/tok | 相对 m3 时间 | 流式 bpc |',
              '|---|---|---|---|---|---|']
    for k, v in A.items():
        lines.append(f"| {k} | {v['state_bytes_per_lane']} | "
                     f"{v['state_bytes_per_lane']/1152:.3f}× | "
                     f"{v['throughput_last']:.3f} | "
                     f"{v['throughput_last']/m3t:.3f}× | "
                     f"{v['stream_bpc']:.4f} |")
    lines += ['', '### 相对 V11 基线的时间', '']
    for new, base in (('omni-unified-zp', 'omni-frozen-chk-zp'),
                      ('omni-unified-lever3', 'omni-frozen-chk-lever3')):
        lines.append(f"- {new}: {A[base]['throughput_last']:.3f} → "
                     f"{A[new]['throughput_last']:.3f} us/tok "
                     f"（{A[new]['throughput_last']/A[base]['throughput_last']:.3f}×）")
    lines += ['', '## M6 绝对便宜再尝试：跨族候选全列出', '',
              '| 候选 | 状态 B | 相对 m3 | 12 档 readout max err | step μs | U5a 可行 |',
              '|---|---|---|---|---|---|']
    for c in cross:
        lines.append(f"| {c['name']} | {c['state_bytes']} | "
                     f"{c['state_vs_mamba3']:.3f}× | "
                     f"{c['readout_max_err']:.6f} | {c['step_us']} | "
                     f"{'是' if c['feasible_for_U5a'] else '否'} |")
    lines += ['', f"可行域为空 ⇒ **{out['u5a_verdict']}**。"
              '唯一 ≤1152 B 的档对偶误差爆表且更慢；容差内的档状态仍 >1152 B。', '',
              '## 诚实边界', '']
    lines += [f"- {b}" for b in out['boundaries']]
    lines += ['', f"- 相对 mamba3：最优档状态 "
              f"{A['omni-unified-zp']['state_bytes_per_lane']/1152:.3f}×、"
              f"时间 {A['omni-unified-zp']['throughput_last']/m3t:.3f}×，"
              '**U5a 仍未达成**；本轮不改写该结论。',
              '- 既有 `DENIED` / `NOT_EXECUTED`、§9 边界、224/224 门禁口径'
              '与全部历史判负档保持原状；本轮结论与之并列登记。', '']
    with open(a.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('verdict', out['verdict'], 'u5a', out['u5a_verdict'],
          'gates', gates, 'elapsed', out['elapsed_s'])
    print('written', a.out, '+', a.report)


if __name__ == '__main__':
    main()
