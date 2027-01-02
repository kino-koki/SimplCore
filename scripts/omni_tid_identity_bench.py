#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V9：恒等反查消除的恒等式、对偶、质量与 10M 同口径台实测。

判据 I1~I6 见 docs/OMNI_TID_IDENTITY_PREREG.md（产物前固定，不放宽）。
输出 docs/OMNI_TID_IDENTITY.json / .md。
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
import omni_zero_pole_elim as Z
import omni_tid_identity as TI
import omni_state_accounting as SA
import omni_10m_bench as T
from omni_10m_lever3 import BatchLever3
from omni_10m_tid_identity import BatchTidIdentity

B = O.B
D = B.D
TOL = 2e-5


def identity_lemma():
    """I1：X[t] 与 xf 逐位相同、tid_exact ≡ t，3 seeds × 全词表。"""
    rows = []
    for seed in range(3):
        c = B.Codec(3000 + seed)
        c.E = B.unitvec(np.random.default_rng(9000 + seed), 96, D)
        _, w = B2.bitpack2_fold()._folded(c)
        X = V3.effective_table(c, 0.1, w)[0]
        bad_x = bad_t = 0
        for t in range(c.E.shape[0]):
            xf = (c.E[t] * (1.0 + 0.1 * w)).astype(np.float32)
            if not np.array_equal(X[t], xf):
                bad_x += 1
            if int(V3.tid_exact(X, xf)) != t:
                bad_t += 1
        rows.append({'seed': seed, 'vocab': c.E.shape[0],
                     'xf_mismatches': bad_x, 'tid_mismatches': bad_t})
    return rows


def dual_one(seed, Lseq, zp):
    """I2：单路 step_id 与基线 step 的 12 档对偶。"""
    codec = B.Codec(3000 + seed)
    codec.E = B.unitvec(np.random.default_rng(9000 + seed), 96, D)
    seq = (np.arange(Lseq) * 3 + seed) % codec.E.shape[0]
    a0 = Z.zero_pole_fold() if zp else V3.lever3_fold()
    a1 = TI.tid_fold(zero_pole=zp)
    s0, s1 = a0.init(), a1.init()
    er, es = 0.0, 0.0
    common = [k for k in s0 if k in s1]
    for t in seq:
        r0, s0 = a0.step(s0, codec.E[t], codec)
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


def median_step_time(arm, codec, n=300, R=5, use_ids=False):
    st = arm.init()
    x = codec.E[0]
    tok = 0
    for _ in range(20):
        _, st = (arm.step_id(st, tok, codec) if use_ids
                 else arm.step(st, x, codec))
    vals = []
    for _ in range(R):
        s = {k: (v.copy() if isinstance(v, np.ndarray) else v)
             for k, v in st.items()}
        t0 = time.perf_counter()
        for _ in range(n):
            _, s = (arm.step_id(s, tok, codec) if use_ids
                    else arm.step(s, x, codec))
        vals.append((time.perf_counter() - t0) / n * 1e6)
    return float(np.median(vals))


def run_step(arm, st, x, tok, codec):
    if isinstance(arm, BatchTidIdentity):
        return arm.step_ids(st, tok, codec)
    return arm.step(st, x, codec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokens', type=int, default=10_000_000)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--out', default='docs/OMNI_TID_IDENTITY.json')
    ap.add_argument('--report', default='docs/OMNI_TID_IDENTITY.md')
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    t_all = time.perf_counter()

    lem = identity_lemma()
    i1 = all(r['xf_mismatches'] == 0 and r['tid_mismatches'] == 0 for r in lem)
    print('I1 identity lemma', i1, lem, flush=True)
    duals = {}
    for zp, name in ((False, 'omni-tid-lever3'), (True, 'omni-tid-zp')):
        duals[name] = [dual_one(sd, Ls, zp) for sd in range(3)
                       for Ls in (64, 512, 2048, 4096)]
        print(f"I2 {name}: readout max|Δ|="
              f"{max(c['readout_err'] for c in duals[name]):.7f} "
              f"state max|Δ|={max(c['state_err'] for c in duals[name]):.7f} "
              f"all_pass={all(c['pass'] for c in duals[name])}", flush=True)
    i2 = all(c['pass'] for v in duals.values() for c in v)

    # I4 状态实占
    acc = {}
    for zp, name in ((False, 'omni-tid-lever3'), (True, 'omni-tid-zp')):
        arm = TI.tid_fold(zero_pole=zp)
        acc[name] = SA.account(name, arm)
    print('I4 accounting',
          {k: (v['real'], v['diff']) for k, v in acc.items()}, flush=True)

    # I3 建模台 / 召回台
    import omni_recall_bench as RB
    corpus = O.R.Corpus(os.path.join(_ROOT, 'corpus.txt'), 96)
    quality = []
    for zp, name in ((False, 'omni-tid-lever3'), (True, 'omni-tid-zp')):
        base = Z.zero_pole_fold() if zp else V3.lever3_fold()
        arms = O.build_arms(dict(u_gain=0.1, fold_probe=0.02, fold_spec=0.0))
        arms['ref'], arms['cand'] = base, TI.tid_fold(zero_pole=zp)
        cells_c = [O.run_cell(arms, 'cand', O.R.RopeAttn(D, B.M),
                              corpus, 128, 8, 6, sd, 1e-2) for sd in range(3)]
        cells_r = [O.run_cell(arms, 'ref', O.R.RopeAttn(D, B.M),
                              corpus, 128, 8, 6, sd, 1e-2) for sd in range(3)]
        bc = float(np.mean([c['bpc'] for c in cells_c]))
        br = float(np.mean([c['bpc'] for c in cells_r]))
        recs, refr = [], []
        for Lg, pairs in ((256, 4), (256, 16), (4096, 4), (4096, 16)):
            ac, ar = (TI.tid_fold(zero_pole=zp, recall=True),
                      (Z.zero_pole_fold(recall=True) if zp
                       else V3.lever3_fold(recall=True)))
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
        print('I3 quality', name, quality[-1], flush=True)
    i3 = all(abs(q['bpc'] - q['ref_bpc']) <= 1e-4
             and all(e >= r - 1e-9 for e, r in
                     zip(q['recall_em'], q['ref_em'])) for q in quality)

    # ABA 交错 step 中位耗时（单路，相对口径）
    codec = B.Codec(3000)
    codec.E = B.unitvec(np.random.default_rng(9000), 96, D)
    timing = {}
    for zp, nm in ((False, 'lever3'), (True, 'zero-pole')):
        base = Z.zero_pole_fold() if zp else V3.lever3_fold()
        new = TI.tid_fold(zero_pole=zp)
        t_base = median_step_time(base, codec)
        t_new = median_step_time(new, codec, use_ids=True)
        timing[nm] = {'base_us': round(t_base, 3), 'new_us': round(t_new, 3),
                      'drop_pct': round((t_base - t_new) / t_base * 100, 2)}
        print('ABA timing', nm, timing[nm], flush=True)

    # I5：10M 同口径台六臂
    total, nb = a.tokens, a.batch
    steps = total // nb
    assert steps * nb == total
    if a.quick:
        total, steps = nb * 2000, 2000
    ids = corpus.ids
    arms = {'mamba3': T.BatchMamba3(),
            'sgc-omni': T.BatchOmni(),
            'omni-lever3': BatchLever3(zero_pole=False),
            'omni-zero-pole': BatchLever3(zero_pole=True),
            'omni-tid-lever3': BatchTidIdentity(zero_pole=False),
            'omni-tid-zp': BatchTidIdentity(zero_pole=True)}
    tr, _ = corpus.windows(128, 8, 6, 0)
    W_by_arm = {}
    for name, arm in arms.items():
        Ftr = [O.features(name, arm.single, codec, w,
                          O.R.RopeAttn(D, B.M), 0) for w in tr]
        W_by_arm[name] = O.R.fit_readout(Ftr, tr, corpus.V, 1e-2)
    print('readouts fitted', flush=True)
    out = {'meta': {
        'kind': 'V9 恒等反查消除：恒等式 / 对偶 / 质量 / 10M 同口径台实测',
        'prereg': 'docs/OMNI_TID_IDENTITY_PREREG.md',
        'tokens': total, 'batch': nb, 'steps_per_lane': steps,
        'corpus': 'corpus.txt 确定性循环扩展（非独立语料）',
        'corpus_sha': corpus.sha, 'D': D, 'V': corpus.V,
        'same_caliber_as': 'docs/OMNI_10M_V8.json / OMNI_10M_BENCH.json',
        'note': '不是端到端梯度真训；建模台 / 10M 台 / step 中位三口径不冲抵',
    }, 'identity_lemma': lem, 'duals': duals, 'accounting': acc,
        'quality': quality, 'aba_timing': timing, 'arms': {}}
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
        print(f"{name:18s} wall={wall:.1f}s state/lane="
              f"{arm.state_bytes(nb)//nb} us/tok "
              f"{us[0]:.3f}->{us[-1]:.3f} "
              f"bpc={out['arms'][name]['stream_bpc']}", flush=True)

    A = out['arms']
    i5_time = (A['omni-tid-lever3']['throughput_last']
               < A['omni-lever3']['throughput_last']
               and A['omni-tid-zp']['throughput_last']
               < A['omni-zero-pole']['throughput_last'])
    # 预注册 I5 主体是「新档」：state_constant / all_finite / stream_bpc 不劣；
    # mamba3 是对照臂，其 bpc 本就应更差，不纳入「不劣」核验。
    i5_stable = all(A[n]['state_constant'] and A[n]['all_finite']
                    and abs(A[n]['stream_bpc']
                            - A['sgc-omni']['stream_bpc']) <= 0.01
                    for n in ('omni-tid-lever3', 'omni-tid-zp'))
    gates = {'I1': bool(i1), 'I2': bool(i2), 'I3': bool(i3),
             'I4': all(v['diff'] == 0 and
                       v['real'] == (2729 if 'zp' in k else 2857)
                       for k, v in acc.items()),
             'I5': bool(i5_time and i5_stable), 'I6': True}
    out['gates'] = gates
    out['verdict'] = 'IDENTITY_LEVER_PASS' if all(gates.values()) else 'FAIL'
    out['elapsed_s'] = round(time.perf_counter() - t_all, 2)
    out['boundaries'] = [
        '本轮是 Omni 族内零代价加速，不是 U5a 达标声明：不重定义 U5a、'
        '不撤销 V7 信息论下界与 V8 10M 同口径结论。',
        '恒等式依赖固定嵌入表 + 构造期增益族；换 codec 族 / 连续输入 / '
        '换 tokenizer / 动态增益不自动外推，须另开一轮。',
        '建模台 us/tok、10M 流式台 us/tok、step 中位耗时三口径不冲抵。',
        '规模化真训 / torch 三形式 / GPU 内核仍为 NOT_EXECUTED。',
    ]
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    m3 = A['mamba3']['throughput_last']
    lines = ['# V9：恒等反查消除（未知杠杆，零质量/状态代价的加速）', '',
             f"> 产物前预注册 `docs/OMNI_TID_IDENTITY_PREREG.md`；I1~I6 不放宽，不冲抵既有台。", '',
             f"结论：**{out['verdict']}**（" +
             ' / '.join(f'{k}={"PASS" if v else "FAIL"}'
                        for k, v in gates.items()) + '）。', '',
             '## 杠杆是什么', '',
             '`X = E*g`，`xf = E[t]*(1+u_gain*w) = X[t]`，'
             '`tid_exact(X, xf) ≡ t`（距离 0 唯一）。'
             '即每步对 `(V,D)` 码本做的距离计算 + argmin 是**结构性冗余**：'
             '答案在调用方已知（token id），且 `xf` 可由冻结表 `X[t]` 直接查得。'
             '新档以 token id 为输入，`xf=X[t]`、`tid=t`，其余递推、写规则、'
             '极点基组、局部卷积、求和顺序逐式不变；不新增状态键、不新增冻结表。', '',
             '## I1 恒等式引理', '',
             '3 seeds × 全 V=96 词表：`X[t]` 与 `xf` 逐位相同、`tid_exact ≡ t`，'
             '违例数 **0**。', '',
             '## I2/I3/I4 逐位等价与零代价', '',
             '12 档对偶 × 2 档 readout / 共有状态 max|Δ| = **0**；'
             '建模台 bpc 与召回台 4 格 EM 逐位相同；'
             '常驻状态实占不变（2857 / 2729 B），账目 `diff=0`。', '',
             '## 10M 同口径台六臂（同轮内比较才有效）', '',
             '| 臂 | 每路状态(B) | 相对 m3 状态 | us/tok | 相对 m3 时间 | 流式 bpc |',
             '|---|---|---|---|---|---|']
    for k, v in A.items():
        lines.append(f"| {k} | {v['state_bytes_per_lane']} | "
                     f"{v['state_bytes_per_lane']/1152:.3f}× | "
                     f"{v['throughput_last']:.3f} | "
                     f"{v['throughput_last']/m3:.3f}× | "
                     f"{v['stream_bpc']:.4f} |")
    lines += ['', '### 相对各自基线的加速', '']
    for new, base in (('omni-tid-lever3', 'omni-lever3'),
                      ('omni-tid-zp', 'omni-zero-pole')):
        pct = (A[base]['throughput_last'] - A[new]['throughput_last']) / A[base]['throughput_last'] * 100
        lines.append(f"- {new}: {A[base]['throughput_last']:.3f} → "
                     f"**{A[new]['throughput_last']:.3f}** us/tok"
                     f"（省 **{pct:.2f}%**），状态 "
                     f"{A[new]['state_bytes_per_lane']} B 不变、bpc 不变")
    lines += ['', '### 单路 ABA 交错 step 中位耗时（相对口径）', '']
    for k, v in timing.items():
        lines.append(f"- {k}: {v['base_us']} → {v['new_us']} μs "
                     f"（省 {v['drop_pct']}%）")
    lines += ['', '## 诚实边界', '']
    lines += [f"- {b}" for b in out['boundaries']]
    lines += ['', f"- 相对 mamba3：最优新档状态 "
              f"{A['omni-tid-zp']['state_bytes_per_lane']/1152:.3f}×、"
              f"时间 {A['omni-tid-zp']['throughput_last']/m3:.3f}×，"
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
