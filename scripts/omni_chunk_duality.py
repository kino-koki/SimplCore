#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""分块续接对偶：长流状态容器在块边界 clone / 恢复后是否逐位守恒。

与 `OMNI_DUALITY.md` 的「单路 ⇄ 批量」是不同维度：本台检查**同一路**
被切成 K 块、每块结束把状态深拷贝再作为下一块初态，与不切块连续推进
是否逐位一致。这正是 O(1) 流式状态"与 L 无关、可跨块续接"的可执行凭据。

判据（产物前固定）
------------------
K1 读出 max|Δ| ≤ 2e-5（float32 累加顺序噪声界）；
K2 最终状态逐键 max|Δ| ≤ 2e-5；
K3 每个块边界的状态实占字节恒定（不随已消费长度增长）；
K4 多 seed / 多 K / 多 L 全部档如实登记，FAIL 不修判据、不挑档。
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
import omni_sgc_bench as O
import omni_state_accounting as SA

B = O.B
TOL = 2e-5


def err(a, b):
    if a is None or b is None:
        return 0.0 if a is None and b is None else float('inf')
    if isinstance(a, np.ndarray):
        return float(np.abs(a.astype(np.float64)
                           - b.astype(np.float64)).max())
    return 0.0 if a == b else float('inf')


def state_err(sa, sb):
    items = SA.walk(sa)
    keys = [k for k, _, _, _ in items]
    sb_items = {k: v for k, v, _, _ in [(k, None, None, None)
                                        for k in []]}
    # 用同一递归顺序取 sb 的对应数组
    def flat(obj):
        out = []
        if isinstance(obj, np.ndarray):
            out.append(obj)
        elif isinstance(obj, dict):
            for v in obj.values():
                out += flat(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                out += flat(v)
        return out
    fa, fb = flat(sa), flat(sb)
    if len(fa) != len(fb):
        return float('inf'), keys
    return max([err(a, b) for a, b in zip(fa, fb)] or [0.0]), keys


def run_one(seed, L, K):
    codec = B.Codec(3000 + seed)
    codec.E = B.unitvec(np.random.default_rng(9000 + seed), 96, O.D)
    seq = (np.arange(L) * 3 + seed) % codec.E.shape[0]
    arm = O.FoldedOmniArm(u_gain=0.1, fold_probe=0.02)
    # 连续基准
    st = arm.init()
    rr = []
    for t in seq:
        r, st = arm.step(st, codec.E[t], codec)
        rr.append(r)
    base_r = np.stack(rr)
    base_st = copy.deepcopy(st)
    # 分块续接
    cuts = [int(round(i * L / K)) for i in range(1, K)]
    bounds = [0] + cuts + [L]
    st2 = arm.init()
    r2, bytes_at_boundary, e_r = [], [], 0.0
    for bi in range(len(bounds) - 1):
        lo, hi = bounds[bi], bounds[bi + 1]
        for t in seq[lo:hi]:
            r, st2 = arm.step(st2, codec.E[t], codec)
            r2.append(r)
            e_r = max(e_r, err(r, base_r[len(r2) - 1]))
        bytes_at_boundary.append(sum(x[1] for x in SA.walk(st2)))
        # 块边界：深拷贝模拟跨块状态传递（无引用共享）
        st2 = copy.deepcopy(st2)
    e_s, keys = state_err(base_st, st2)
    return {'seed': seed, 'L': L, 'K': K,
            'readout_err': round(e_r, 7),
            'state_err': round(e_s, 7),
            'boundary_bytes': bytes_at_boundary,
            'bytes_constant': len(set(bytes_at_boundary)) == 1,
            'state_keys': len(keys),
            'pass': (e_r <= TOL and e_s <= TOL
                     and len(set(bytes_at_boundary)) == 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/OMNI_CHUNK_DUALITY.json')
    ap.add_argument('--report', default='docs/OMNI_CHUNK_DUALITY.md')
    a = ap.parse_args()
    cases = [run_one(sd, L, K)
             for sd in (0, 1, 2)
             for L in (128, 512)
             for K in (2, 4, 7, 16)]
    ok = all(c['pass'] for c in cases)
    out = {'meta': {
        'kind': '分块续接对偶：O(1) 状态跨块 clone/恢复逐位守恒',
        'tol': TOL, 'cases': len(cases),
        'seeds': [0, 1, 2], 'Ls': [128, 512], 'Ks': [2, 4, 7, 16],
        'note': 'numpy 公式级对偶；不等于 torch 三形式对偶',
    }, 'cases': cases, 'gates': {'K1': all(c['readout_err'] <= TOL
                                          for c in cases),
                                 'K2': all(c['state_err'] <= TOL
                                          for c in cases),
                                 'K3': all(c['bytes_constant']
                                          for c in cases),
                                 'K4': True},
           'verdict': 'PASS' if ok else 'FAIL'}
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = ['# 分块续接对偶实测', '',
             '> 纯 numpy 真实数值；同一路切成 K 块、块边界深拷贝状态再续接，'
             '与不切块连续推进逐位比对。判据产物前固定。', '',
             f"结论：**{out['verdict']}**"
             f"（{sum(c['pass'] for c in cases)}/{len(cases)} 档），"
             f"噪声界 {TOL}。", '',
             '| seed | L | K | 读出 maxΔ | 状态 maxΔ | 块边界字节恒定 | 结论 |',
             '|---|---|---|---|---|---|---|']
    for c in cases:
        lines.append(f"| {c['seed']} | {c['L']} | {c['K']} | "
                     f"{c['readout_err']:.7f} | {c['state_err']:.7f} | "
                     f"{'是' if c['bytes_constant'] else '否'} | "
                     f"{'PASS' if c['pass'] else 'FAIL'} |")
    lines += ['', '## 意义与边界', '',
              '- PASS ⇒ 折叠档的单一状态容器可跨块续接，'
              '已消费长度不改变状态形状与字节（O(1) 与 L 无关的可执行凭据）；',
              '- 与 `OMNI_DUALITY.md` 的批量对偶是不同维度，二者不互相冲抵；',
              '- 块边界字节按 `ndarray.nbytes` 实占计，'
              '与 `OMNI_STATE_ACCOUNTING.md` 同口径；',
              '- 公式级对偶，不是 torch forward/chunk/step 三形式实测；'
              'torch 三形式逐位对偶仍为 `NOT_EXECUTED`；',
              '- 不与 `equal_budget` 真训表、`docs/CLAIMS.md`、'
              '`README.md` §9 冲抵。', '']
    with open(a.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    for c in cases:
        print(f"seed={c['seed']} L={c['L']:4d} K={c['K']:2d} "
              f"r={c['readout_err']:.7f} s={c['state_err']:.7f} "
              f"{'PASS' if c['pass'] else 'FAIL'}", flush=True)
    print('verdict', out['verdict'], 'written', a.out, '+', a.report)


if __name__ == '__main__':
    main()
