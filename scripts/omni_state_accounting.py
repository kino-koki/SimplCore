#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""状态账目实测：声明的 state_bytes 是否等于状态容器真实占用。

此前所有"便宜"结论都只用各臂自报的 ``state_bytes()`` 互相比，
没验过自报数是否少报 / 虚报。本脚本递归遍历 ``init()`` 返回的
状态容器里每一个 numpy 数组，按 ``ndarray.nbytes``（真实 dtype，
bool 1B、int64 8B）求和，与声明逐项对账并给出逐键分解。

判据（产物前固定）
------------------
M1 声明 ≥ 实占（不得少报，少报即"便宜"是假的）；
M2 声明 − 实占 ≤ 声明 × 5%（不得明显虚报）；
M3 折叠档实占 = 历史最佳主轴实占（逐位同形的硬凭据）；
M4 折叠档实占与序列长度 L 无关（多 L 档遍历，状态形状不变）。

attention 无状态容器可用，只给解析账 2·L·D·4 并明确标注为公式对照。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import sys, os
_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
import omni_sgc_bench as O
import omni_10m_bench as T

B = O.B
ROOT = Path(_HERE).resolve().parents[1]


def walk(obj, prefix=""):
    """递归收集 (路径, nbytes, shape, dtype)。"""
    out = []
    if isinstance(obj, np.ndarray):
        out.append((prefix or "root", int(obj.nbytes), tuple(obj.shape),
                    str(obj.dtype)))
    elif isinstance(obj, np.generic):
        # numpy 标量（如 np.uint8 的 pt）也占状态字节，必须计入
        out.append((prefix or "root", int(obj.nbytes), (), str(obj.dtype)))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out += walk(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out += walk(v, f"{prefix}[{i}]")
    return out


def account(name, arm, batch=False, nb=1):
    st = arm.init(nb) if batch else arm.init()
    items = walk(st)
    real = sum(x[1] for x in items)
    declared = (arm.state_bytes(nb) if batch else arm.state_bytes())
    return {"name": name, "declared": int(declared), "real": int(real),
            "diff": int(declared) - int(real),
            "ratio": round(declared / real, 5) if real else None,
            "n_arrays": len(items),
            "items": [{"key": k, "bytes": b, "shape": list(s), "dtype": d}
                      for k, b, s, d in items]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/OMNI_STATE_ACCOUNTING.json')
    ap.add_argument('--report', default='docs/OMNI_STATE_ACCOUNTING.md')
    ap.add_argument('--check', action='store_true', help='只读静默模式（CI 用）')
    a = ap.parse_args()

    arms = [
        ('sgc-omni (folded)', O.FoldedOmniArm(u_gain=0.1, fold_probe=0.02)),
        ('sgc-h-long (historical best)', B.CollisionAwareHashArm(
            gain=12.0, theta=2.0, read_probes=4, sgc_blend=0.1,
            local_kernel=4, local_decay=0.5, local_gain=4.0,
            pole_bank_gain=24.0)),
        ('sgc-omni-full (all axes)', O.OmniArm()),
        ('sgc-omni-full lean', O.OmniArm(active_axes=('hash_long',))),
        ('sgc', B.SGCArm()),
        ('sgc-pole', B.PoleExpandedArm(rank=4)),
        ('sgc-h', B.HashArm()),
        ('mamba', B.MambaArm()),
        ('mamba3', O.Mamba3Arm()),
        ('u-path', O.UnifiedPathArm()),
        ('product-key', O.ProductKeyArm()),
    ]
    rows = [account(n, arm) for n, arm in arms]
    # 批量臂实占（64 路），声明按 nb 缩放
    rows.append(account('sgc-omni batched nb=64',
                        T.BatchOmni(u_gain=0.1, fold_probe=0.02),
                        batch=True, nb=64))
    # M4：折叠档状态形状与 L 无关（推进不同 L 后重查）
    codec = B.Codec(3000)
    codec.E = B.unitvec(np.random.default_rng(9000), 96, O.D)
    shape_by_L = {}
    arm = O.FoldedOmniArm(u_gain=0.1, fold_probe=0.02)
    for L in (64, 256, 1024):
        st = arm.init()
        for t in range(L):
            x = codec.E[t % codec.E.shape[0]]
            _, st = arm.step(st, x, codec)
        shape_by_L[str(L)] = {
            'bytes': sum(x[1] for x in walk(st)),
            'shapes': {k: list(s) for k, _, s, _ in walk(st)}}

    folded = rows[0]
    best = rows[1]
    m1 = all(r['declared'] >= r['real'] for r in rows)
    m2 = all(r['declared'] - r['real'] <= r['declared'] * 0.05
             for r in rows)
    m3 = folded['real'] == best['real']
    m4 = len({v['bytes'] for v in shape_by_L.values()}) == 1
    out = {'meta': {
        'kind': '状态账目实测：声明值 vs ndarray.nbytes 真实占用',
        'method': '递归遍历 init() 状态容器全部 numpy 数组，按真实 dtype 计字节',
        'arms': len(rows), 'L_probe': sorted(shape_by_L),
        'attn_analytic': {str(L): int(2 * L * O.D * 4)
                          for L in (128, 512, 4096, 10_000_000)},
        'note': 'attention 为公式解析账，非状态容器实测；'
                '本地实测不与 equal_budget 真训表冲抵',
    }, 'rows': rows, 'shape_by_L': shape_by_L,
       'gates': {'M1': m1, 'M2': m2, 'M3': m3, 'M4': m4}}
    out['verdict'] = 'PASS' if (m1 and m2 and m3 and m4) else 'FAIL'

    if not a.check:
        with open(a.out, 'w', encoding='utf-8') as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        lines = ['# 状态账目实测：便宜主张的硬凭据', '',
                 '> 递归统计 ``init()`` 状态容器里每个 ``ndarray.nbytes``，'
                 '与各臂自报 ``state_bytes()`` 逐项对账。此前只比自报数，'
                 '本台第一次验自报是否少报 / 虚报。', '',
                 f"结论：**{out['verdict']}**（M1={m1} / M2={m2} / "
                 f"M3={m3} / M4={m4}）。", '',
                 '| 臂 | 声明(B) | 实占(B) | 差 | 数组数 |',
                 '|---|---|---|---|---|']
        for r in rows:
            lines.append(f"| {r['name']} | {r['declared']} | {r['real']} | "
                         f"{r['diff']:+d} | {r['n_arrays']} |")
        lines += ['', '## 折叠档逐键分解', '',
                  '| 状态键 | bytes | shape | dtype |', '|---|---|---|---|']
        for it in folded['items']:
            lines.append(f"| `{it['key']}` | {it['bytes']} | "
                         f"{it['shape']} | {it['dtype']} |")
        lines += ['', '## 与 L 无关（推进不同长度后重查）', '',
                  '| L | 实占(B) |', '|---|---|']
        for k, v in shape_by_L.items():
            lines.append(f"| {k} | {v['bytes']} |")
        lines += ['', '## 解析对照（非实测）', '',
                  f"`rope-attn` KV cache = 2·L·D·4："
                  f"L=128 → {out['meta']['attn_analytic']['128']:,} B，"
                  f"L=4096 → {out['meta']['attn_analytic']['4096']:,} B，"
                  f"L=10,000,000 → "
                  f"{out['meta']['attn_analytic']['10000000']:,} B；"
                  f"折叠档实占 {folded['real']:,} B 恒定。", '',
                  '## 边界', '',
                  '- 实占不含 Python dict / 对象头开销，只计 numpy 数组数据区；'
                  '与 `state_bytes()` 的口径一致；',
                  '- 批量臂 nb=64 是吞吐测法的并发路数，每路账仍为 '
                  f"{folded['real']} B，架构状态不随并发数变化；",
                  '- 状态账是数值实测，不是 torch 运行时内存实测；'
                  'torch 三形式逐位对偶、规模化真训仍为 `NOT_EXECUTED`；',
                  '- 不与 `equal_budget` 真训表、`docs/CLAIMS.md`、'
                  '`README.md` §9 冲抵。', '']
        with open(a.report, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        print('verdict', out['verdict'], 'written', a.out, '+', a.report)
    for r in rows:
        print(f"{r['name']:32s} declared={r['declared']:7d} "
              f"real={r['real']:7d} diff={r['diff']:+d}", flush=True)
    print('gates', out['gates'])
    return 0 if out['verdict'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
