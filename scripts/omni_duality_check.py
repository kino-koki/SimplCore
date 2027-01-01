#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单路 ⇄ 批量逐位对偶实测：把 10M 流式实测的公式凭据钉死。

背景：`omni_10m_bench.py` 用批量向量化臂跑 10M token，`omni_sgc_bench.py`
用单路臂跑正式对照。若两者不是同一套公式，两份读数就不可互相引用。
本脚本对同一 codec、同一 token 序列、同一折叠档，逐步比较：

* 读出 r 的最大绝对差；
* 状态容器每个键（v / t / occ / freq / pj / pt / sgc / pb / lbuf）的最大绝对差；
* 多段窗口、多个 seed、多个 batch 形状（含 B=1 与 B=64）。

判据（产物前固定）：全部键 max|Δ| ≤ 2e-5（float32 累加顺序噪声界）。
FAIL 如实登记，不修判据、不挑档。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)

import omni_10m_bench as T
import omni_sgc_bench as O

B = O.B
TOL = 2e-5


def compare(name, single, batch, codec, seq, nb, seed):
    """返回逐键最大绝对差；nb 路各自与单路同序列推进。"""
    ss = single.init()
    bs = batch.init(nb)
    # nb 路使用同一条 token 序列 ⇒ 每路应逐位等于单路
    err = {}
    E = codec.E
    for t in seq:
        x = E[t]
        r1, ss = single.step(ss, x, codec)
        xb = np.repeat(x[None, :], nb, 0)
        rb, bs = batch.step(bs, xb, codec)
        e = float(np.abs(rb - r1[None, :]).max())
        err['readout'] = max(err.get('readout', 0.0), e)
        for k, v in ss.items():
            if v is None or not isinstance(v, np.ndarray):
                continue
            bv = bs[k]
            if bv is None:
                continue
            if k == 'pj':
                exp = np.repeat(v[None, :], nb, 0)
            elif k == 'pt':
                exp = np.repeat(v[None, :], nb, 0)
            else:
                exp = np.repeat(v[None], nb, 0)
            d = float(np.abs(bv.astype(np.float64)
                             - exp.astype(np.float64)).max())
            err[k] = max(err.get(k, 0.0), d)
    return name, err, seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/OMNI_DUALITY.json')
    ap.add_argument('--report', default='docs/OMNI_DUALITY.md')
    ap.add_argument('--steps', type=int, default=64)
    a = ap.parse_args()
    corpus = O.R.Corpus(os.path.join(os.path.dirname(_HERE), 'corpus.txt'), 96)
    cases = []
    for seed in (0, 1, 2):
        codec = B.Codec(3000 + seed)
        codec.E = B.unitvec(np.random.default_rng(9000 + seed), corpus.V, O.D)
        seq = corpus.ids[(np.arange(a.steps) * 3 + seed) % len(corpus.ids)]
        for nb in (1, 8, 64):
            cases.append(compare(
                f'omni seed={seed} nb={nb}',
                O.FoldedOmniArm(u_gain=0.1, fold_probe=0.02),
                T.BatchOmni(u_gain=0.1, fold_probe=0.02),
                codec, seq, nb, seed))
        cases.append(compare(
            f'mamba3 seed={seed} nb=8', O.Mamba3Arm(), T.BatchMamba3(),
            codec, seq, 8, seed))
    out = {'meta': {'kind': '单路 ⇄ 批量逐位对偶实测',
                    'tol': TOL, 'steps': a.steps,
                    'cases': len(cases),
                    'note': '10M 流式台与正式对照台共用同一套公式的凭据；'
                            '浮点累加顺序噪声界 2e-5'},
           'cases': [{'name': n, 'err': e, 'max_err': round(max(e.values()), 7),
                      'pass': max(e.values()) <= TOL}
                     for n, e, _ in cases]}
    ok = all(c['pass'] for c in out['cases'])
    out['verdict'] = 'PASS' if ok else 'FAIL'
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = ['# 单路 ⇄ 批量逐位对偶实测', '',
             '> 纯 numpy 真实数值；判据产物前固定：全部状态键与读出 '
             f'max|Δ| ≤ {TOL}（float32 累加顺序噪声界）。', '',
             f'结论：**{out["verdict"]}**（{sum(c["pass"] for c in out["cases"])}'
             f'/{len(out["cases"])} 档），每档 {a.steps} 步。', '',
             '| 用例 | max abs Δ | 结论 |',
             '|---|---|---|']
    for c in out['cases']:
        lines.append(f"| {c['name']} | {c['max_err']:.7f} | "
                     f"{'PASS' if c['pass'] else 'FAIL'} |")
    lines += ['', '## 最大误差分布（全部用例各键上界）', '',
              '| 键 | max abs Δ |', '|---|---|']
    for k in sorted({k for _, e, _ in cases for k in e}):
        lines.append(f"| {k} | "
                     f"{max(e[k] for _, e, _ in cases if k in e):.7f} |")
    lines += ['', '## 意义与边界', '',
              '- PASS ⇒ `OMNI_10M_BENCH.md` 的批量向量化臂与 '
              '`OMNI_SGC_BENCH.md` 的单路臂是同一套公式，两份读数可互引；',
              '- 状态字节仍按**每路**计（10M 台 64 路并发是吞吐测法，'
              '不是把状态乘 64 的架构代价）；',
              '- 本检查是公式级对偶，不是 torch 三形式（forward/chunk/step）'
              '逐位对偶：本机无 torch，该项仍为 `NOT_EXECUTED`；',
              '- 不与 `equal_budget` 真训表、`docs/CLAIMS.md`、'
              '`README.md` §9 互相冲抵。', '']
    with open(a.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    for c in out['cases']:
        print(f"{c['name']:28s} max={c['max_err']:.7f} "
              f"{'PASS' if c['pass'] else 'FAIL'}", flush=True)
    print('verdict', out['verdict'], 'written', a.out, '+', a.report)


if __name__ == '__main__':
    main()
