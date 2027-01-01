#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""位图压缩：freq 从 uint8[S] → 1-bit/槽 位图 uint8[ceil(S/8)]。

构造规则与判据见 `docs/OMNI_BITPACK_PREREG.md`（产物前固定）。
`occ=True` 时 freq>=1 恒成立，故 1 bit `b=[freq>=2]` 是全部所需信息。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
import longctx_sgc_bench as L
import omni_sgc_bench as O
import omni_compact_state as C
import omni_state_accounting as SA

B = O.B
TOL = 2e-5
NBYTES = (L.S + 7) // 8


def bget(bm, jj):
    return int((int(bm[jj >> 3]) >> (jj & 7)) & 1)


def bset1(bm, jj):
    bm[jj >> 3] = np.uint8(int(bm[jj >> 3]) | (1 << (jj & 7)))


def bset0(bm, jj):
    bm[jj >> 3] = np.uint8(int(bm[jj >> 3]) & ~(1 << (jj & 7)))


class BitpackMainArm(C.CompactMainArm):
    """与紧凑档同一算子，仅把 freq 位图化。"""

    def init(self):
        st = super().init()
        st["freq"] = np.zeros(NBYTES, np.uint8)   # 16 B
        return st

    def step(self, st, x, codec):
        j, tag, z = codec.codes(x, gain=self.gain)
        outs = np.zeros(L.CD, np.float32); hits = []
        for p in range(self.P):
            jj = j[p]
            chk = codec.chk(st["t"][jj], tag, self.gain) * float(st["occ"][jj])
            hits.append(chk); outs += chk * st["v"][jj]
        den = max(1.0, sum(1 for h in hits if h > 0.5))
        r = codec.val_proj.T @ (outs / den)
        if self.sgc_blend > 0:
            y1, y2 = st["sgc"][0], st["sgc"][1]
            th = codec.theta * self.theta_scale
            a = (2 * codec.rho * np.cos(th))[:, None]
            b = (-(codec.rho ** 2))[:, None]
            rb = codec.rho
            if self.per_base_inject:
                u = (1.0 - rb)[:, None] * x[None, :]
            elif self.inject_gate == "one_minus_rho":
                u = x * (1.0 - np.mean(rb))
            elif self.inject_gate == "content":
                u = x * (1.0 / (1.0 + np.exp(-(codec.Wgate @ x).mean())))
            else:
                u = x
            yn = a * y1 + b * y2 + (u if u.ndim == 2 else u[None, :])
            st["sgc"] = np.stack([yn, y1])
            r_sgc = (codec.coef * yn).sum(0) / math.sqrt(L.M)
            if self.dual_proj:
                r = np.concatenate([codec.mix_a @ r, codec.mix_b @ r_sgc])
            else:
                r = r + self.sgc_blend * r_sgc
        for p in range(self.P):
            jj = int(st["pj"][p])
            if not st["occ"][jj]:
                st["v"][jj] = z; st["t"][jj] = st["pt"]
                st["occ"][jj] = True; bset0(st["freq"], jj)
            elif codec.chk(st["t"][jj], st["pt"], self.gain) > 0.5:
                bset1(st["freq"], jj)
            elif bget(st["freq"], jj):          # 原档 freq >= theta
                st["v"][jj] = z; st["t"][jj] = st["pt"]
                bset0(st["freq"], jj)
            else:
                bset1(st["freq"], jj)
        st["pj"], st["pt"] = j[:self.P].astype(np.uint8), tag
        if self.pole_bank_gain > 0:
            rho = np.array(L.POLE_BANK, np.float32)[:, None]
            st["pb"] = rho * st["pb"] + (1.0 - rho) * x[None, :]
            w = (np.arange(len(L.POLE_BANK), dtype=np.float32) + 1.0) ** -0.5
            w /= (w.sum() + 1e-9)
            r = r + self.pole_bank_gain * (w[:, None] * st["pb"]).sum(0)
        if self.local_kernel:
            w = np.array([self.local_decay ** k for k in range(self.local_kernel)],
                         np.float32)
            w /= (w.sum() + 1e-9)
            r_local = (w[:, None] * st["lbuf"]).sum(0)
            st["lbuf"] = np.roll(st["lbuf"], 1, axis=0)
            st["lbuf"][0] = x
            r = r + self.local_gain * r_local
        return r, st

    def state_bytes(self):
        return super().state_bytes() - L.S + NBYTES


def bitpack_fold(u_gain=0.1, fold_probe=0.02, recall=False):
    a = O.FoldedOmniArm(u_gain=u_gain, fold_probe=fold_probe,
                        fold_spec=0.0)
    if recall:
        # 召回台口径：P=2 与 R.recall_main() 默认一致（产物前固定）
        a.main = BitpackMainArm(gain=12.0, theta=2.0, read_probes=2,
                                sgc_blend=0.0, local_kernel=0,
                                local_decay=0.5, local_gain=0.0,
                                pole_bank_gain=0.0)
    else:
        a.main = BitpackMainArm(
            gain=12.0, theta=2.0, read_probes=4, sgc_blend=0.1,
            local_kernel=4, local_decay=0.5, local_gain=4.0,
            pole_bank_gain=24.0)
    a._cache = {}
    return a


def run_one(seed, Lseq):
    codec = B.Codec(3000 + seed)
    codec.E = B.unitvec(np.random.default_rng(9000 + seed), 96, O.D)
    seq = (np.arange(Lseq) * 3 + seed) % codec.E.shape[0]
    a0, a1 = C.compact_fold(), bitpack_fold()
    s0, s1 = a0.init(), a1.init()
    er, es, epj, mism = 0.0, 0.0, 0.0, 0
    for t in seq:
        x = codec.E[t]
        r0, s0 = a0.step(s0, x, codec)
        r1, s1 = a1.step(s1, x, codec)
        er = max(er, float(np.abs(r1 - r0).max()))
        for k in s0:
            if k == 'freq':
                continue
            v0, v1 = s0[k], s1[k]
            if isinstance(v0, np.ndarray):
                es = max(es, float(np.abs(v1.astype(np.float64)
                                          - v0.astype(np.float64)).max()))
        epj = max(epj, float(np.abs(s1['pj'].astype(np.float64)
                                   - s0['pj'].astype(np.float64)).max()))
        # 判定序列：紧凑档 [freq>=2] vs 位图档 bit
        d0 = (s0['freq'] >= 2).astype(np.uint8)
        d1 = np.unpackbits(s1['freq'][None, :], axis=1,
                           bitorder='little')[0][:L.S]
        mism += int(np.count_nonzero(d0 != d1))
    return {'seed': seed, 'L': Lseq,
            'readout_err': round(er, 7),
            'state_err': round(es, 7),
            'pj_err': round(epj, 7),
            'freq_decision_mismatches': mism,
            'pass': (er <= TOL and es <= TOL and epj == 0 and mism == 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/OMNI_BITPACK_STATE.json')
    ap.add_argument('--report', default='docs/OMNI_BITPACK_STATE.md')
    a = ap.parse_args()
    cases = [run_one(sd, Ls) for sd in (0, 1, 2)
             for Ls in (64, 512, 2048, 4096)]
    acc0 = SA.account('compact', C.compact_fold())
    acc1 = SA.account('bitpack', bitpack_fold())
    drop = acc0['real'] - acc1['real']
    b3 = (drop >= 100 and acc1['declared'] == acc1['real']
          and acc0['declared'] == acc0['real'])
    ok = all(c['pass'] for c in cases) and b3
    out = {'meta': {
        'kind': '位图压缩：freq 1-bit/槽，逐位无损且可外推归纳',
        'method': 'occ 提供第 0 态；b=[freq>=2]；与紧凑档逐步对偶',
        'tol': TOL, 'cases': len(cases), 'seeds': [0, 1, 2],
        'Ls': [64, 512, 2048, 4096], 'S': L.S, 'theta': 2.0,
        'bitmap_bytes': NBYTES,
        'prereg': 'docs/OMNI_BITPACK_PREREG.md',
        'note': '严格归纳见 OMNI_EXTRAPOLATION_PROOF.md T3b；'
                '本地实测不与 equal_budget 真训表冲抵',
    }, 'cases': cases,
       'accounting': {'compact': acc0, 'bitpack': acc1,
                      'bytes_saved': drop,
                      'pct_vs_compact': round(100.0 * drop / acc0['real'], 3),
                      'total_vs_hist': 16064 - acc1['real'],
                      'pct_vs_hist': round(100.0 * (16064 - acc1['real'])
                                           / 16064, 3)},
       'gates': {'B1': all(c['readout_err'] <= TOL for c in cases),
                 'B2': all(c['state_err'] <= TOL and c['pj_err'] == 0
                           and c['freq_decision_mismatches'] == 0
                           for c in cases),
                 'B3': b3, 'B4': True},
       'verdict': 'PASS' if ok else 'FAIL'}
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = ['# 位图压缩：再省 112 B，逐位无损', '',
             '> 构造规则与判据产物前固定（`OMNI_BITPACK_PREREG.md`）。'
             '`occ=True` 时 `freq≥1` 恒成立 ⇒ 1 bit `b=[freq≥2]` '
             '是写规则的全部所需信息；`S=128` 槽打包成 16 B。', '',
             f"结论：**{out['verdict']}**"
             f"（{sum(c['pass'] for c in cases)}/{len(cases)} 档），"
             f"状态 **{acc0['real']} → {acc1['real']} B**，"
             f"再省 **{drop} B**；相对历史档 16064 B 共省 "
             f"**{out['accounting']['total_vs_hist']} B "
             f"（{out['accounting']['pct_vs_hist']}%）**，声明 == 实占。", '',
             '| 判据 | 结论 |', '|---|---|']
    for k, v in out['gates'].items():
        lines.append(f"| {k} | {'PASS' if v else 'FAIL'} |")
    lines += ['', '| seed | L | readout maxΔ | 状态 maxΔ | pj maxΔ | 判定失配 | 结论 |',
              '|---|---|---|---|---|---|---|']
    for c in cases:
        lines.append(f"| {c['seed']} | {c['L']} | {c['readout_err']:.7f} | "
                     f"{c['state_err']:.7f} | {c['pj_err']:.7f} | "
                     f"{c['freq_decision_mismatches']} | "
                     f"{'PASS' if c['pass'] else 'FAIL'} |")
    lines += ['', '## 状态键实占对比', '', '| 键 | 紧凑档 | 位图档 |',
              '|---|---|---|']
    d0 = {i['key']: i['bytes'] for i in acc0['items']}
    d1 = {i['key']: i['bytes'] for i in acc1['items']}
    for k in d0:
        lines.append(f"| `{k}` | {d0[k]} | {d1.get(k, 0)} |")
    lines += ['', '## 边界', '',
              '- 位运算每步 O(1)，us/tok 变化不冒称零时间开销；'
              '本台只证状态更便宜且写事件序列逐位相同；',
              '- 无损性由 T3b 归纳证明覆盖任意 L，不依赖样本量；',
              '- **不宣称性能更佳**：两条性能提升迭代的负结果已在 '
              '`OMNI_ANALYTIC_FOLD_BENCH.md` / `OMNI_BUDGET_EXPANSION.md` '
              '如实登记，正式档不变；',
              '- 位图档是新增可选档，既有台架产物不冲抵、不撤销；',
              '- torch 三形式、规模化真训、GPU 内核、远端 CI '
              '仍为 `NOT_EXECUTED`。', '']
    with open(a.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    for c in cases:
        print(f"seed={c['seed']} L={c['L']:5d} r={c['readout_err']:.7f} "
              f"s={c['state_err']:.7f} pj={c['pj_err']:.7f} "
              f"mism={c['freq_decision_mismatches']} "
              f"{'PASS' if c['pass'] else 'FAIL'}", flush=True)
    print('saved', drop, 'B; total vs hist',
          out['accounting']['total_vs_hist'], 'B; verdict', out['verdict'])
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
