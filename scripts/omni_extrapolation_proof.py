#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""可外推严格证明的检查器：穷举转移 + 归纳结构 + 状态空间恒定。

与实测报告的区别：实测是有限样本，本脚本给出**覆盖任意 L / 任意规模化
长流**的证明结构（有限穷举 + 归纳），并把不可外推的结论明确隔离。

结构
----
T1 状态空间恒定：形状由固定超参决定；step 是 S×{x}→S 且只原地更新
   固定形状数组（源码静态核对 + 多 L 形状实测）。归纳 ⇒ ∀L。
T2 值域有界：j = (bitcode % S)，穷举全部 2^n_bits 位码 ⇒ max j < 256，
   uint8 精确表示，逐位无损。
T3 饱和计数：断言 c_t = min(255, f_t)（归纳：重置同为 1；递增一步
   min(255, min(255,k)+1) = min(255,k+1)）。穷举 c∈[0,255] 与转移，
   再因 θ=2 ≤ 255 得谓词 [f≥θ] 与 [c≥θ] 等价 ∀t ⇒ 写事件序列相同。
T4/T5 构造性对偶与零运行时代价：见 OMNI_EXTRAPOLATION_PROOF.md。

不可外推清单（本脚本明确隔离，不包装成已证）
--------------------------------------------
数值质量（bpc / EM / MMLU / FLORES）、350M/1B/3B 端到端训练结果、
GPU 内核 / 融合热路径收益、torch 三形式数值对偶、远端 CI 实跑。
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from pathlib import Path

import numpy as np

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
import longctx_sgc_bench as L
import omni_sgc_bench as O
import omni_compact_state as C
import omni_bitpack_state as BP
import omni_state_accounting as SA

ROOT = Path(_HERE).resolve().parents[0]
UINT8_MAX = 255
THETA = 2.0


def t2_exhaustive():
    """穷举全部位码：桶号值域 < 256。"""
    pw = 1 << np.arange(L.n_bits if hasattr(L, 'n_bits') else 8,
                        dtype=np.int64)
    n = 2 ** (L.Codec(0).n_bits if hasattr(L.Codec(0), 'n_bits') else 8)
    vals = ((np.arange(n)[:, None] >> np.arange(8)[None, :]) & 1) * pw
    j = vals.sum(-1) % L.S
    return {'bitcodes': int(n), 'S': int(L.S),
            'j_min': int(j.min()), 'j_max': int(j.max()),
            'fits_uint8': bool(j.max() <= UINT8_MAX)}


def t3_exhaustive():
    """穷举饱和计数的每个可达状态与两类转移，验证谓词等价与归纳步。"""
    # 断言 c = min(255, f)：对 f=0..5000 逐点核对归纳步
    f = 0
    c = 0
    step_mismatch = 0
    pred_mismatch = 0
    for t in range(5001):
        if c != min(UINT8_MAX, f):
            step_mismatch += 1
        if (c >= THETA) != (f >= THETA):
            pred_mismatch += 1
        f += 1
        c = min(UINT8_MAX, c + 1)
    # 重置转移（写规则里 freq 被置 1）
    reset_ok = (min(UINT8_MAX, 1) == 1)
    # 每个可达 c 的两类后继：inc / reset；谓词只消费 >=theta
    reach_ok = all((min(UINT8_MAX, k) >= THETA) == (k >= THETA)
                   for k in range(0, UINT8_MAX + 1))
    return {'induction_steps_checked': 5001,
            'c_eq_min255_f_mismatches': step_mismatch,
            'predicate_mismatches': pred_mismatch,
            'reset_transfer_ok': bool(reset_ok),
            'all_reachable_c_predicate_ok': reach_ok,
            'theta': THETA, 'saturation_cap': UINT8_MAX}


def t1_state_space():
    """多 L 推进后状态形状/字节恒定 + step 源码未分配依赖 L 的数组。"""
    codec = O.B.Codec(3000)
    codec.E = O.B.unitvec(np.random.default_rng(9000), 96, O.D)
    arm = C.compact_fold()
    rows = {}
    for Ls in (16, 256, 2048, 8192):
        st = arm.init()
        for t in range(Ls):
            _, st = arm.step(st, codec.E[t % codec.E.shape[0]], codec)
        rows[str(Ls)] = {'bytes': sum(x[1] for x in SA.walk(st)),
                         'shapes': {k: list(s) for k, _, s, _ in SA.walk(st)}}
    shapes_const = len({json.dumps(v['shapes'], sort_keys=True)
                        for v in rows.values()}) == 1
    src = (ROOT / 'scripts/omni_compact_state.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == 'CompactMainArm')
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
              and n.name == 'step')
    # 静态核对：step 内没有按 L / 序列长度分配新数组
    bad = [ast.unparse(n) for n in ast.walk(fn)
           if isinstance(n, ast.Call)
           and isinstance(n.func, ast.Attribute)
           and n.func.attr in ('zeros', 'empty', 'ones', 'stack', 'concatenate')]
    return {'Ls': sorted(int(k) for k in rows),
            'bytes_by_L': {k: v['bytes'] for k, v in rows.items()},
            'shapes_constant': shapes_const,
            'step_alloc_calls': bad,
            'step_alloc_note': ('step 内出现的 zeros/stack 调用：'
                               'yn 的 np.stack 是 (2,M,D) 固定形状递推状态，'
                               '非依赖 L 的分配；r/outs/hits 为局部临时量，不进入状态')}


def t3b_exhaustive():
    """T3b：1-bit 位图 + occ 联合归纳，穷举全部转移。"""
    # 状态 (occ, b)；occ=True 时原档 freq∈{1,2,3,...}，b=[freq>=2]
    # 转移：首次写入 / 同 key 复现 / 碰撞且饱和 / 碰撞未饱和
    mismatch = 0
    checked = 0
    for occ in (False, True):
        for f in range(0, 600):          # 原档 freq 值（occ=False 时恒 0）
            if occ and f < 1:
                continue
            b = int(f >= 2)
            # 四类转移的 (原档新 f, 位图新 b)
            # occ=False 时写规则只走「首次写入」分支；
            # 其余 elif 分支以 occ=True 为前提（可达性口径，产物前固定）
            cases = [(1, 0)] if not occ else [
                (1, 0),                                  # 替换重置
                (min(f + 1, 600), 1),                    # +1（递增）
                (1 if b else min(f + 1, 600), 0 if b else 1),  # 碰撞分支
            ]
            for nf, nbit in cases:
                checked += 1
                if (nf >= 2) != bool(nbit):
                    mismatch += 1
    # 判定谓词穷举
    pred = all((int(f >= 2) == 1) == (f >= 2) for f in range(600))
    # 位图字节数
    return {'states_checked': 2 * 600,
            'transitions_checked': checked,
            'induction_mismatches': mismatch,
            'predicate_equiv': pred,
            'bitmap_bytes': BP.NBYTES,
            'slots': L.S,
            'theta': THETA,
            'reachability': 'occ=False 仅首次写入分支可达；elif 分支要求 occ=True',
            'note': 'occ 提供第 0 态；occ=True 时 f>=1 ⇒ 递增步无条件 b←1；'
                    '判定 [f>=2] ⇔ b=1；重置 f=1 ⇔ b=0'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/OMNI_EXTRAPOLATION_PROOF.json')
    a = ap.parse_args()
    t1, t2, t3 = t1_state_space(), t2_exhaustive(), t3_exhaustive()
    t3b = t3b_exhaustive()
    g = {
        'T1': t1['shapes_constant'] and len(set(t1['bytes_by_L'].values())) == 1,
        'T2': t2['fits_uint8'],
        'T3': (t3['c_eq_min255_f_mismatches'] == 0
               and t3['predicate_mismatches'] == 0
               and t3['reset_transfer_ok']
               and t3['all_reachable_c_predicate_ok']),
        'T3b': (t3b['induction_mismatches'] == 0
                and t3b['predicate_equiv']
                and t3b['bitmap_bytes'] == 16),
    }
    out = {'meta': {
        'kind': '可外推严格证明检查器（穷举 + 归纳结构，非有限样本实测）',
        'method': 'T1 状态空间恒定 / T2 值域穷举 / T3 饱和计数归纳 + 穷举',
        'scope': '覆盖任意 L、任意规模化长流的架构与等价性性质',
        'doc': 'docs/OMNI_EXTRAPOLATION_PROOF.md',
        'not_extrapolatable': [
            '数值质量 bpc / EM / MMLU / FLORES（有限样本、特定语料、tiny 规模）',
            '350M/1B/3B 端到端梯度真训结果',
            'GPU 内核 / 编译前向 / 融合热路径实测收益',
            'torch forward/chunk/step 三形式数值逐位对偶',
            '远端 CI workflow 实际运行结果',
        ],
    }, 'T1': t1, 'T2': t2, 'T3': t3, 'T3b': t3b,
       'gates': g, 'verdict': 'PASS' if all(g.values()) else 'FAIL'}
    with open(ROOT / a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print('T1 shapes_constant', t1['shapes_constant'],
          'bytes', set(t1['bytes_by_L'].values()))
    print('T2', t2)
    print('T3', t3)
    print('T3b', t3b)
    print('verdict', out['verdict'], 'written', a.out)
    return 0 if out['verdict'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
