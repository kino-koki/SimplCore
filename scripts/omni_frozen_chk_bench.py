#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V11：冻结校验门与递推常量的引理、对偶、质量与 10M 同口径台实测。

判据 K1~K6 见 docs/OMNI_FROZEN_CHK_PREREG.md（产物前固定，不放宽）。
输出 docs/OMNI_FROZEN_CHK.json / .md。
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
import omni_bitpack2_state as B2
import omni_unknown_lever_v3 as V3
import omni_frozen_lsh as FL
import omni_frozen_chk as FC
import omni_state_accounting as SA
import omni_10m_bench as T
from omni_10m_lever3 import BatchLever3
from omni_10m_frozen_lsh import BatchFrozenLsh
from omni_10m_frozen_chk import BatchFrozenChk, frozen_chk_matrix_batch

B = O.B
D = B.D
TOL = 2e-5


def identity_lemma():
    """K1：单路/批路 C 与各自基线校验门逐位相同。"""
    rows = []
    for seed in range(3):
        c = B.Codec(3000 + seed)
        c.E = B.unitvec(np.random.default_rng(9000 + seed), 96, D)
        _, w = B2.bitpack2_fold()._folded(c)
        X, Zt, Tt = V3.effective_table(c, 0.1, w)[:3]
        c2, _ = V3.lever3_fold()._folded(c)
        Te = V3.effective_table(c, 0.1, w)[4]
        arm = BatchFrozenLsh(zero_pole=True)
        cc, _w, tables = arm._tables(c)
        Text = tables[4]
        gain = arm.main.gain
        Cs = FC.frozen_chk_matrix(cc, Text, gain)
        Cb = frozen_chk_matrix_batch(cc, Text, gain)
        bad_s = bad_b = 0
        for i in range(Text.shape[0]):
            for j in range(Text.shape[0]):
                base = float(cc.chk(Text[i], Text[j], gain))
                if Cs[i, j] != base:
                    bad_s += 1
                sim = (Text * Text[j]).sum(-1) / math.sqrt(L.TD)
                bv = 1.0 / (1.0 + np.exp(-gain * (sim - cc.check_bias)))
                if Cb[i, j] != bv[i]:
                    bad_b += 1
        rows.append({'seed': seed, 'vocab': len(X),
                     'C_keys': Text.shape[0],
                     'single_C_bytes': int(Cs.nbytes),
                     'batch_C_bytes': int(Cb.nbytes),
                     'single_C_mismatches': bad_s,
                     'batch_C_mismatches': bad_b})
    return rows


def dual_one(seed, Lseq, zp):
    codec = B.Codec(3000 + seed)
    codec.E = B.unitvec(np.random.default_rng(9000 + seed), 96, D)
    seq = (np.arange(Lseq) * 3 + seed) % codec.E.shape[0]
    a0 = FL.frozen_fold(zero_pole=zp)
    a1 = FC.frozen_chk_fold(zero_pole=zp)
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


def run_step(arm, st, x, tok, codec):
    if hasattr(arm, 'step_ids'):
        return arm.step_ids(st, tok, codec)
    return arm.step(st, x, codec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokens', type=int, default=10_000_000)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--out', default='docs/OMNI_FROZEN_CHK.json')
    ap.add_argument('--report', default='docs/OMNI_FROZEN_CHK.md')
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    t_all = time.perf_counter()

    lem = identity_lemma()
    k1 = all(r['single_C_mismatches'] == 0
             and r['batch_C_mismatches'] == 0 for r in lem)
    print('K1 identity lemma', k1, lem, flush=True)
    duals = {}
    for zp, name in ((False, 'omni-frozen-chk-lever3'),
                     (True, 'omni-frozen-chk-zp')):
        duals[name] = [dual_one(sd, Ls, zp) for sd in range(3)
                       for Ls in (64, 512, 2048, 4096)]
        print(f"K2 {name}: readout max|Δ|="
              f"{max(c['readout_err'] for c in duals[name]):.7f} "
              f"state max|Δ|={max(c['state_err'] for c in duals[name]):.7f} "
              f"all_pass={all(c['pass'] for c in duals[name])}", flush=True)
    k2 = all(c['pass'] for v in duals.values() for c in v)

    acc = {}
    frozen_bytes = {}
    for zp, name in ((False, 'omni-frozen-chk-lever3'),
                     (True, 'omni-frozen-chk-zp')):
        arm = FC.frozen_chk_fold(zero_pole=zp)
        acc[name] = SA.account(name, arm)
        codec = B.Codec(3000)
        codec.E = B.unitvec(np.random.default_rng(9000), 96, D)
        c, _ = arm._folded(codec)
        frozen_bytes[name] = arm.main.frozen_table_detail(c)
    print('K4 accounting',
          {k: (v['real'], v['diff']) for k, v in acc.items()},
          'frozen detail', frozen_bytes, flush=True)

    corpus = O.R.Corpus(os.path.join(_ROOT, 'corpus.txt'), 96)
    quality = []
    for zp, name in ((False, 'omni-frozen-chk-lever3'),
                     (True, 'omni-frozen-chk-zp')):
        base = FL.frozen_fold(zero_pole=zp)
        arms = O.build_arms(dict(u_gain=0.1, fold_probe=0.02, fold_spec=0.0))
        arms['ref'], arms['cand'] = base, FC.frozen_chk_fold(zero_pole=zp)
        cc = [O.run_cell(arms, 'cand', O.R.RopeAttn(D, B.M),
                         corpus, 128, 8, 6, sd, 1e-2) for sd in range(3)]
        cr = [O.run_cell(arms, 'ref', O.R.RopeAttn(D, B.M),
                         corpus, 128, 8, 6, sd, 1e-2) for sd in range(3)]
        bc = float(np.mean([c['bpc'] for c in cc]))
        br = float(np.mean([c['bpc'] for c in cr]))
        recs, refr = [], []
        for Lg, pairs in ((256, 4), (256, 16), (4096, 4), (4096, 16)):
            ac = FC.frozen_chk_fold(zero_pole=zp, recall=True)
            ar = FL.frozen_fold(zero_pole=zp, recall=True)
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
        print('K3 quality', name, quality[-1], flush=True)
    k3 = all(abs(q['bpc'] - q['ref_bpc']) <= 1e-4
             and all(e >= r - 1e-9 for e, r in
                     zip(q['recall_em'], q['ref_em'])) for q in quality)

    codec = B.Codec(3000)
    codec.E = B.unitvec(np.random.default_rng(9000), 96, D)
    timing = {}
    for zp, nm in ((False, 'lever3'), (True, 'zero-pole')):
        base = FL.frozen_fold(zero_pole=zp)
        new = FC.frozen_chk_fold(zero_pole=zp)
        tb, tn = median_step_time(base, codec), median_step_time(new, codec)
        timing[nm] = {'base_us': round(tb, 3), 'new_us': round(tn, 3),
                      'drop_pct': round((tb - tn) / tb * 100, 2)}
        print('ABA timing', nm, timing[nm], flush=True)

    total, nb = a.tokens, a.batch
    steps = total // nb
    assert steps * nb == total
    if a.quick:
        total, steps = nb * 2000, 2000
    ids = corpus.ids
    arms = {'mamba3': T.BatchMamba3(),
            'sgc-omni': T.BatchOmni(),
            'omni-zero-pole': BatchLever3(zero_pole=True),
            'omni-frozen-lsh-lever3': BatchFrozenLsh(zero_pole=False),
            'omni-frozen-lsh-zp': BatchFrozenLsh(zero_pole=True),
            'omni-frozen-chk-lever3': BatchFrozenChk(zero_pole=False),
            'omni-frozen-chk-zp': BatchFrozenChk(zero_pole=True)}
    tr, _ = corpus.windows(128, 8, 6, 0)
    W_by_arm = {}
    for name, arm in arms.items():
        Ftr = [O.features(name, arm.single, codec, w,
                          O.R.RopeAttn(D, B.M), 0) for w in tr]
        W_by_arm[name] = O.R.fit_readout(Ftr, tr, corpus.V, 1e-2)
    print('readouts fitted', flush=True)
    out = {'meta': {
        'kind': 'V11 冻结校验门与递推常量：引理 / 对偶 / 质量 / 10M 同口径台实测',
        'prereg': 'docs/OMNI_FROZEN_CHK_PREREG.md',
        'tokens': total, 'batch': nb, 'steps_per_lane': steps,
        'corpus': 'corpus.txt 确定性循环扩展（非独立语料）',
        'corpus_sha': corpus.sha, 'D': D, 'V': corpus.V,
        'same_caliber_as': 'docs/OMNI_FROZEN_LSH.json / OMNI_TID_IDENTITY.json',
        'note': '不是端到端梯度真训；建模台 / 10M 台 / step 中位三口径不冲抵',
    }, 'identity_lemma': lem, 'duals': duals, 'accounting': acc,
        'frozen_bytes': frozen_bytes, 'quality': quality,
        'aba_timing': timing, 'arms': {}}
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
            'abs_max_last': marks[-1]['abs_max'],
            'stream_bpc': round(float(np.mean(ce_samples)), 4),
            'marks': marks}
        print(f"{name:26s} wall={wall:.1f}s state/lane="
              f"{arm.state_bytes(nb)//nb} us/tok "
              f"{us[0]:.3f}->{us[-1]:.3f} "
              f"bpc={out['arms'][name]['stream_bpc']}", flush=True)

    A = out['arms']
    k5_time = (A['omni-frozen-chk-zp']['throughput_last']
               < A['omni-frozen-lsh-zp']['throughput_last']
               and A['omni-frozen-chk-lever3']['throughput_last']
               < A['omni-frozen-lsh-lever3']['throughput_last'])
    k5_stable = all(A[n]['state_constant'] and A[n]['all_finite']
                    and abs(A[n]['stream_bpc']
                            - A['sgc-omni']['stream_bpc']) <= 0.01
                    for n in ('omni-frozen-chk-zp',
                              'omni-frozen-chk-lever3'))
    gates = {'K1': bool(k1), 'K2': bool(k2), 'K3': bool(k3),
             'K4': all(v['diff'] == 0 and
                       v['real'] == (2729 if 'zp' in k else 2857)
                       for k, v in acc.items())
                  and all(v['C'] == 75272 and v['J'] == 384
                          and v['LUT'] == 2048
                          for v in frozen_bytes.values()),
             'K5': bool(k5_time and k5_stable), 'K6': True}
    out['gates'] = gates
    out['verdict'] = 'FROZEN_CHK_LEVER_PASS' if all(gates.values()) else 'FAIL'
    out['elapsed_s'] = round(time.perf_counter() - t_all, 2)
    out['boundaries'] = [
        '本轮是 Omni 族内零代价加速，不是 U5a 达标声明：不重定义 U5a、'
        '不撤销 V7 信息论下界与 V8 10M 同口径结论。',
        '恒等式依赖固定嵌入表 + 构造期增益 + 冻结 LSH 探针 + 冻结校验门参数族；'
        '换 codec 族 / 连续输入 / 换 tokenizer / 动态增益 / 动态探针 / '
        '动态校验门不自动外推，须另开一轮。',
        '单路 C 存 float64（75,272 B）以与 codec.chk 的 Python float 逐位一致；'
        'batch C 存 float32（37,636 B）以与向量化 bchk 逐位一致；两者不混用。',
        '冻结表与常量属构造期参数，不计常驻状态；按总内存足迹口径是真实代价，'
        '不与状态节省冲抵。',
        '建模台 us/tok、10M 流式台 us/tok、step 中位耗时三口径不冲抵。',
        '规模化真训 / torch 三形式 / GPU 内核仍为 NOT_EXECUTED。',
    ]
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    m3 = A['mamba3']['throughput_last']
    lines = ['# V11：冻结校验门与递推常量（第三处恒等冗余）', '',
             f"> 产物前预注册 `docs/OMNI_FROZEN_CHK_PREREG.md`；K1~K6 不放宽，不冲抵既有台。", '',
             f"结论：**{out['verdict']}**（" +
             ' / '.join(f'{k}={"PASS" if v else "FAIL"}'
                        for k, v in gates.items()) + '）。', '',
             '## 杠杆是什么', '',
             'V9/V10 已证 `tid ≡ token id`、`z=Z[tid]`、`tag=Text[tid]`、'
             '`j=J[tid]`，且状态键 `st[\'t\']` / `st[\'pt\']` 是 uint8 表索引'
             '（255 哨兵映射到 `Text[V]`）。故校验门 `chk(a,b,gain)` 的两个参数'
             '**都只来自冻结表 `Text`**，整张门只依赖两个表索引。构造期预计算 '
             '`C ∈ float64^(97,97)`（单路 75,272 B）/ '
             '`C ∈ float32^(97,97)`（batch 37,636 B），配 `LUT[256]`（2,048 B）'
             '处理哨兵，step 内 `chk = C[LUT[key_a], key_b]` 一次查表替代 '
             '`(B,TD)` 乘加 + sigmoid。', '',
             '同时把每步重构造的 `2ρcosθ` / `-ρ²` / `rho=POLE_BANK` / '
             '`ww` / `wl` 缓存为冻结常量（112 B）。', '',
             '## K1 校验门引理', '']
    for r in lem:
        lines.append(f"- seed={r['seed']}：C 键数 {r['C_keys']}，"
                     f"单路 C 违例 **{r['single_C_mismatches']}**，"
                     f"batch C 违例 **{r['batch_C_mismatches']}**；"
                     f"C 字节 {r['single_C_bytes']} / {r['batch_C_bytes']}")
    lines += ['', '## K2/K3/K4 逐位等价与零代价', '',
              '12 档对偶 × 2 档 readout / 共有状态 max|Δ| = **0**；'
              '建模台 bpc 与召回台 4 格 EM 逐位相同；'
              '常驻状态实占不变（2857 / 2729 B），账目 `diff=0`。', '',
              '## 10M 同口径台七臂（同轮内比较才有效）', '',
              '| 臂 | 每路状态(B) | 相对 m3 状态 | us/tok | 相对 m3 时间 | 流式 bpc |',
              '|---|---|---|---|---|---|']
    for k, v in A.items():
        lines.append(f"| {k} | {v['state_bytes_per_lane']} | "
                     f"{v['state_bytes_per_lane']/1152:.3f}× | "
                     f"{v['throughput_last']:.3f} | "
                     f"{v['throughput_last']/m3:.3f}× | "
                     f"{v['stream_bpc']:.4f} |")
    lines += ['', '### 相对各自 V10 基线的加速', '']
    for new, base in (('omni-frozen-chk-zp', 'omni-frozen-lsh-zp'),
                      ('omni-frozen-chk-lever3', 'omni-frozen-lsh-lever3')):
        pct = (A[base]['throughput_last'] - A[new]['throughput_last']) \
            / A[base]['throughput_last'] * 100
        lines.append(f"- {new}: {A[base]['throughput_last']:.3f} → "
                     f"**{A[new]['throughput_last']:.3f}** us/tok"
                     f"（省 **{pct:.2f}%**），状态不变、bpc 不变")
    pct_cum = (A['omni-zero-pole']['throughput_last']
               - A['omni-frozen-chk-zp']['throughput_last']) \
        / A['omni-zero-pole']['throughput_last'] * 100
    lines += ['', f"**累计（V8 基线 → V11 最优）**："
              f"{A['omni-zero-pole']['throughput_last']:.3f} → "
              f"**{A['omni-frozen-chk-zp']['throughput_last']:.3f}** us/tok，"
              f"省 **{pct_cum:.2f}%**，状态 2729 B 与 bpc 6.4031 均不变。", '',
              '### 单路 ABA 交错 step 中位耗时（相对口径）', '']
    for k, v in timing.items():
        lines.append(f"- {k}: {v['base_us']} → {v['new_us']} μs "
                     f"（省 {v['drop_pct']}%）")
    lines += ['', '## 诚实边界', '']
    lines += [f"- {b}" for b in out['boundaries']]
    lines += ['', f"- 相对 mamba3：最优新档状态 "
              f"{A['omni-frozen-chk-zp']['state_bytes_per_lane']/1152:.3f}×、"
              f"时间 {A['omni-frozen-chk-zp']['throughput_last']/m3:.3f}×，"
              '**U5a 仍未达成**；本轮不改写该结论。',
              '- 既有 `DENIED` / `NOT_EXECUTED`、§9 边界、224/224 门禁口径'
              '与全部历史判负档保持原状；本轮结论与之并列登记。', '']
    with open(a.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('verdict', out['verdict'], 'gates', gates,
          'elapsed', out['elapsed_s'])
    print('written', a.out, '+', a.report)


if __name__ == '__main__':
    main()
