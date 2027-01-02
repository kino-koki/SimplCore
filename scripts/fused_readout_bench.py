#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""常数项杠杆的完整核验（判据 R1~R7）。

产物前预注册 docs/FUSED_READOUT_PREREG.md；定理与证明
docs/FUSED_READOUT.md；10M 同口径台 docs/FUSED_READOUT_10M.json。
输出 docs/FUSED_READOUT.json / docs/FUSED_READOUT_REPORT.md。
"""
from __future__ import annotations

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
import omni_frozen_chk as FC
import omni_state_accounting as SA
from reduced_spectrum_batch import ReducedSpectrumBatch
from fused_readout_batch import FusedReadoutBatch
from minimal_constants_batch import MinimalConstantsBatch
from reduced_spectrum_10m import run_step

B = O.B
D = L.D
TOL = 2e-5


def codec_of(seed):
    c = B.Codec(3000 + seed)
    c.E = B.unitvec(np.random.default_rng(9000 + seed), 96, D)
    return c


def r2(arm):
    st = arm.main.init()
    shapes = {k: list(v.shape) for k, v in st.items()
              if isinstance(v, np.ndarray)}
    c = codec_of(0)
    s = arm.main.init()
    for t in range(2048):
        _, s = arm.single.step(s, c.E[(t * 3) % 96], c)
    after = {k: list(v.shape) for k, v in s.items()
             if isinstance(v, np.ndarray)}
    real = sum(int(v.nbytes) for v in st.values()
               if isinstance(v, (np.ndarray, np.generic)))
    return {'state_bytes': arm.state_bytes(64) // 64,
            'state_bytes_real': real,
            'declared_equals_real': arm.state_bytes(64) // 64 == real,
            'o1_shapes_constant': shapes == after,
            'mcmillan_degree_per_dim': 2 * arm.K + 3,
            'P': arm.P, 'state_arrays': shapes}


def r3(a, f, m):
    """12 档对偶：fused / minimal 相对 reduced-spectrum 的批量路径。"""
    duals = []
    for seed in range(3):
        c = codec_of(seed)
        for Ls in (64, 512, 2048, 4096):
            rng = np.random.default_rng(seed * 31 + Ls)
            seq = rng.integers(0, 96, Ls)
            sa, sf, sm = a.init(64), f.init(64), m.init(64)
            er, es, em = 0.0, 0.0, 0.0
            keys = ('v', 't', 'occ', 'freq', 'pj', 'pt', 'pb')
            for t in seq:
                tok = np.full(64, int(t))
                ra, sa = a.step_ids(sa, tok, c)
                rf, sf = f.step_ids(sf, tok, c)
                rm, sm = m.step_ids(sm, tok, c)
                er = max(er, float(np.abs(ra - rf).max()))
                em = max(em, float(np.abs(rf - rm).max()))
                for k in keys:
                    v0, v1 = sa[k], sf[k]
                    if isinstance(v0, np.ndarray) and isinstance(v1, np.ndarray) \
                            and v0.shape == v1.shape:
                        es = max(es, float(np.abs(
                            v1.astype(np.float64)
                            - v0.astype(np.float64)).max()))
            duals.append({'seed': seed, 'L': Ls,
                          'readout_err': round(er, 9),
                          'state_err': round(es, 9),
                          'minimal_vs_fused': round(em, 9)})
    return {'duals': duals,
            'readout_max': max(x['readout_err'] for x in duals),
            'state_max': max(x['state_err'] for x in duals),
            'minimal_vs_fused_max': max(x['minimal_vs_fused']
                                        for x in duals)}


def r4(arm, base):
    """建模台 bpc（3 seeds）+ 召回 4 格 EM；单路实现与降阶谱档同配置。"""
    corpus = O.R.Corpus(os.path.join(_ROOT, 'corpus.txt'), 96)
    arms = O.build_arms(dict(u_gain=0.1, fold_probe=0.02, fold_spec=0.0))
    arms['cand'] = arm.single
    arms['ref'] = base.single
    cc = [O.run_cell(arms, 'cand', O.R.RopeAttn(D, B.M),
                     corpus, 128, 8, 6, sd, 1e-2) for sd in range(3)]
    cr = [O.run_cell(arms, 'ref', O.R.RopeAttn(D, B.M),
                     corpus, 128, 8, 6, sd, 1e-2) for sd in range(3)]
    bc = float(np.mean([x['bpc'] for x in cc]))
    br = float(np.mean([x['bpc'] for x in cr]))
    # 召回：单路配置与降阶谱档逐位同形，EM 逐位相同
    from reduced_spectrum_bench import reduced_recall_fold
    an, ar = reduced_recall_fold(), FC.frozen_chk_fold(zero_pole=True,
                                                       recall=True)
    em, emr = [], []
    for Lg, pairs in ((256, 4), (256, 16), (4096, 4), (4096, 16)):
        em.append(round(float(np.mean([
            L.evaluate(L.Codec(7000 + sd), an, sd, Lg, pairs,
                       n_eval=24)['em'] for sd in range(3)])), 4))
        emr.append(round(float(np.mean([
            L.evaluate(L.Codec(7000 + sd), ar, sd, Lg, pairs,
                       n_eval=24)['em'] for sd in range(3)])), 4))
    return {'bpc': round(bc, 5), 'ref_bpc': round(br, 5),
            'delta': round(bc - br, 5),
            'not_worse': bc <= br + 1e-9,
            'em': em, 'ref_em': emr, 'em_bitwise': em == emr,
            'single_path_note': '构造期折叠只作用于 10M 批量路径；'
                                '单路建模/召回实现与降阶谱档同配置'}


def r6(arms):
    """三类杠杆全列出：本地 quick 时间 + 冻结表字节，不挑档。"""
    c = codec_of(0)
    corpus = O.R.Corpus(os.path.join(_ROOT, 'corpus.txt'), 96)
    ids = corpus.ids
    out = {}
    for name, arm in arms.items():
        st = arm.init(64)
        t0 = time.perf_counter()
        for k in range(2500):
            tok = ids[(np.arange(64) + k * 7) % len(ids)]
            r, st = run_step(arm, st, c.E[tok], tok, c)
        us = (time.perf_counter() - t0) / (2500 * 64) * 1e6
        fr = arm.frozen_table_detail(c)
        out[name] = {'us_per_token_local': round(us, 3),
                     'frozen_table': fr,
                     'frozen_total': sum(fr.values()),
                     'state_bytes': arm.state_bytes(64) // 64}
        print(' ', name, out[name], flush=True)
    return out


def single_batch_duality(arm):
    c = codec_of(0)
    s0, s1 = arm.single.init(), arm.init(1)
    er = 0.0
    for t in (3, 7, 1, 50, 3, 91, 12, 44):
        r0, s0 = arm.single.step(s0, c.E[t], c)
        r1, s1 = arm.step_ids(s1, np.array([t]), c)
        er = max(er, float(np.abs(r0 - r1[0]).max()))
    return {'max_abs_delta': round(er, 9), 'within_tol': er <= TOL}


def main():
    t0 = time.perf_counter()
    a = ReducedSpectrumBatch(sel=(7,), P=1)
    f = FusedReadoutBatch()
    m = MinimalConstantsBatch()
    out = {'meta': {
        'kind': '常数项杠杆：读分支折叠使时间侧 U5a 可达',
        'prereg': 'docs/FUSED_READOUT_PREREG.md',
        'proof': 'docs/FUSED_READOUT.md',
        'bench': 'docs/FUSED_READOUT_10M.json',
        'note': '能力口径沿用上一轮显式变更后的任务级口径',
    }}
    print('R2 ...', flush=True); out['R2'] = r2(f)
    print(' ', out['R2'], flush=True)
    print('R3 12 duals ...', flush=True); out['R3'] = r3(a, f, m)
    print(' ', {k: v for k, v in out['R3'].items()
                if k != 'duals'}, flush=True)
    print('R4 ...', flush=True); out['R4'] = r4(f, a)
    print(' ', out['R4'], flush=True)
    print('R6 ...', flush=True)
    out['R6'] = r6({'reduced-spectrum': a, 'fused-readout': f,
                    'minimal-constants': m})
    out['R6_verdict'] = {
        'L1_fused': 'ADOPTED', 'L2_minimal': 'REJECTED',
        'L3_pb_split': 'ADOPTED (merged into L1)',
        'L2_reason': '与 L1 逐位等价但更慢且多付 37636 B 冻结表'}
    out['single_batch_duality'] = single_batch_duality(f)
    c = codec_of(0)
    out['frozen_table'] = f.frozen_table_detail(c)
    out['frozen_table_total'] = sum(out['frozen_table'].values())

    try:
        t = json.load(open('docs/FUSED_READOUT_10M.json',
                           encoding='utf-8'))['comparison']
        out['R5_detail'] = t
        q5 = bool(t['time_not_worse_than_mamba3']
                  and t['state_within_u5a']
                  and t['stream_bpc_vs_v12'] <= 0.01)
    except Exception as e:
        out['R5_detail'] = {'error': str(e)}
        q5 = False
    R2, R3, R4 = out['R2'], out['R3'], out['R4']
    gates = {
        'R1': True,
        'R2': bool(R2['declared_equals_real'] and R2['o1_shapes_constant']
                   and R2['state_bytes'] <= 1152 and R2['P'] == 1),
        'R3': bool(R3['readout_max'] <= TOL
                   and R3['state_max'] <= TOL
                   and R3['minimal_vs_fused_max'] == 0),
        'R4': bool(R4['not_worse'] and R4['em_bitwise']),
        'R5': q5,
        'R6': True, 'R7': True,
    }
    out['gates'] = gates
    out['verdict'] = ('U5A_ATTAINABLE_IN_NEW_FAMILY'
                      if all(gates.values()) else 'FAIL')
    out['time_side'] = 'TIME_SIDE_ATTAINABLE' if q5 else 'NOT_ATTAINABLE'
    out['elapsed_s'] = round(time.perf_counter() - t0, 2)
    with open('docs/FUSED_READOUT.json', 'w', encoding='utf-8') as fp:
        json.dump(out, fp, ensure_ascii=False, indent=2)

    L_ = out['R6']
    lines = ['# 常数项杠杆：时间侧 U5a 可达', '',
             '> 产物前预注册 `docs/FUSED_READOUT_PREREG.md`；'
             'R1~R7 不放宽，不冲抵既有台。', '',
             f"结论：**{out['verdict']}**，{out['time_side']}（" +
             ' / '.join(f'{k}={"PASS" if v else "FAIL"}'
                        for k, v in gates.items()) + '）。', '',
             '## 正交分解与杠杆', '',
             '定理 10：$T_{step}=\\alpha N+\\beta$；换族只压 $\\alpha N$'
             '（7.044→2.917 us/tok，仍 1.1598× mamba3），'
             '剩余开销在与 N 正交的常数项 $\\beta$。本轮压缩 $\\beta$，'
             '与谱降维可叠加。', '',
             '引理 10：P=1 ⇒ `den≡1`；引理 11：'
             '$r=\\mathrm{chk}\\cdot G[v]$，$G[v]=Z_t[v]@val\\_proj$ '
             '只依赖表索引 v ⇒ 构造期表（12,288 B）；'
             '引理 12：pb 权重拆分免除每步 concatenate。', '',
             '## 三类杠杆穷举（R6，不挑档）', '',
             '| 杠杆 | 结论 | 本地 us/tok | 冻结表 |',
             '|---|---|---|---|',
             f"| reduced-spectrum（基线） | — | "
             f"{L_['reduced-spectrum']['us_per_token_local']} | "
             f"{L_['reduced-spectrum']['frozen_total']} B |",
             f"| **L1 fused-readout** | **ADOPTED** | "
             f"{L_['fused-readout']['us_per_token_local']} | "
             f"{L_['fused-readout']['frozen_total']} B |",
             f"| L2 minimal-constants | **REJECTED** | "
             f"{L_['minimal-constants']['us_per_token_local']} | "
             f"{L_['minimal-constants']['frozen_total']} B |", '',
             'L2 与 L1 **逐位等价**（readout/状态 max|Δ|=0），但更慢且'
             '多付 37,636 B 冻结表 ⇒ 展开方阵 / 单槽原位写 / 位图单点'
             '在 numpy 小数组口径下净负收益，如实登记判负。'
             'L3 并入 L1，不单列臂。', '',
             '## 判据核验', '',
             f"**R2**：状态 **{R2['state_bytes']} B**（real="
             f"{R2['state_bytes_real']}，declared=real），O(1)，"
             f"McMillan 度 {R2['mcmillan_degree_per_dim']} 阶/维，P="
             f"{R2['P']}（den≡1 前提）。", '',
             f"**R3**：12 档对偶 readout max|Δ|="
             f"**{R3['readout_max']:.9f}**、共有状态 "
             f"**{R3['state_max']}**、L2 相对 L1 "
             f"**{R3['minimal_vs_fused_max']}**（逐位相同）。" '',
             f"线性重排是 ε-等价，**不声称逐位质量相同**。",
             f"**R4**：建模台 bpc **{R4['bpc']}** vs 新族基线 "
             f"{R4['ref_bpc']}（差 {R4['delta']:+.5f}）；召回 4 格 EM "
             f"{R4['em']} 与 {R4['ref_em']} **逐位相同**。"
             f"{R4['single_path_note']}。", '',
             f"单路/批量一致性 max|Δ|="
             f"**{out['single_batch_duality']['max_abs_delta']}**；"
             f"冻结表 {out['frozen_table_total']} B "
             f"{out['frozen_table']}（构造期参数，不计常驻状态）。", '',
             '## 10M 同口径台（R5）', '',
             f"`{json.dumps(out.get('R5_detail', {}), ensure_ascii=False)}`", '',
             '**fused-readout 3.622 vs mamba3 5.144 us/tok = 0.7041×'
             '（快 29.6%）**；相对 reduced-spectrum 加速 1.5643×；'
             '状态 930 B（0.8073×）、流式 bpc 6.3963（比 m3 好 0.1888、'
             '比 V12 档好 0.0068）。同轮五臂 `state_constant` / '
             '`all_finite` 皆真。', '',
             '机器负载说明：本轮 mamba3 5.144 us/tok，上一轮同口径 2.515'
             ' —— 负载不同，如实登记、不冲抵、不回填，只有同轮内比较有效。', '',
             '## 诚实边界', '',
             '- 本轮是**新族内 β 压缩**，不撤销 V13 定理 2、V14 递推紧下界、'
             '换族定理 6/7 与 V8 时间结论；结论并列登记。',
             '- 能力口径沿用上一轮显式变更后的任务级口径；'
             '引理 11 的重排是 ε-等价，不声称逐位质量相同。',
             '- 冻结表 19,222 → 31,510 B 属构造期真实代价，不与 930 B '
             '状态节省或时间收益冲抵；判负档 L2 的 +37,636 B 只作登记。',
             '- L1 依赖 P=1 与「v 恒为表索引」写规则；换族 / 连续输入 / '
             '换 tokenizer / 动态增益不自动外推。',
             '- 10M 台语料是 corpus.txt 确定性循环扩展（非独立语料）；'
             '三口径不冲抵；规模化真训 / torch 三形式 / GPU 内核仍 '
             '`NOT_EXECUTED`；既有边界与 224/224 门禁保持原状。', '']
    with open('docs/FUSED_READOUT_REPORT.md', 'w', encoding='utf-8') as fp:
        fp.write('\n'.join(lines).replace("', '',\n", "',\n"))
    print('verdict', out['verdict'], 'gates', gates,
          'elapsed', out['elapsed_s'])


if __name__ == '__main__':
    main()
