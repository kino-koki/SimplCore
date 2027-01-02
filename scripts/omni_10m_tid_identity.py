#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V9：恒等反查消除档的批量版（10M 同口径台）。

与 `omni_10m_lever3.BatchLever3` 同口径：(B,D) 一次推进、状态按 B 扩展
且每路形状与 L 无关。唯一差别：`tid = tok`（token id 恒等式），
`xf = X[tid]`，不再做 (V,D) 码本距离计算 + argmin；其余递推、写规则、
极点基组、局部卷积、求和顺序逐式不变。

见 docs/OMNI_TID_IDENTITY_PREREG.md（产物前预注册 I1~I6）。
独立可选研究实现，不改写任何既有算子、证据、判据与缺省行为。
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
import longctx_sgc_bench as L
import omni_sgc_bench as O
import omni_unknown_lever_v3 as V3
import omni_zero_pole_elim as Z
from omni_10m_lever3 import BatchLever3, _unpack, _pack

B = O.B
D, CD, TD, M, S = B.D, B.CD, B.TD, B.M, B.S


class BatchTidIdentity(BatchLever3):
    """token id 即 tid 的批量档；step_ids 接收 (B,) token id 数组。"""

    def __init__(self, zero_pole=True, u_gain=0.1, fold_probe=0.02):
        super().__init__(zero_pole=zero_pole, u_gain=u_gain,
                         fold_probe=fold_probe)
        self.name = ('omni-tid-zp' if zero_pole else 'omni-tid-lever3')

    def step_ids(self, st, tok, codec):
        c, w, (X, Zt, T, Xext, Text) = self._tables(codec)
        tid = np.asarray(tok, dtype=np.int64)
        nb = tid.shape[0]
        idx = np.arange(nb)
        xf = X[tid]                              # 恒等式：与 x*(1+u*w) 逐位相同
        z, tag = Zt[tid], T[tid]
        bits = np.einsum('pnc,bc->bpn', c.probe, z) > 0
        pw = 1 << np.arange(c.n_bits, dtype=np.int64)
        j = ((bits * pw).sum(-1) % S).astype(np.int64)
        ntables = T.shape[0]

        def btg(ids):
            return Text[np.where(ids == 255, ntables, ids)]

        def bchk(a, b, gain):
            sim = (a * b).sum(-1) / math.sqrt(TD)
            return 1.0 / (1.0 + np.exp(-gain * (sim - c.check_bias)))

        v, tt, pt = st['v'], st['t'], st['pt']
        occ, freq = _unpack(st['occ']), _unpack(st['freq'])
        outs = np.zeros((nb, CD), np.float32)
        hits = []
        for p in range(self.P):
            jj = j[:, p]
            chk = bchk(btg(tt[idx, jj]), tag, self.main.gain) * occ[idx, jj]
            hits.append(chk)
            outs += chk[:, None] * Zt[v[idx, jj].astype(np.int64)]
        den = np.maximum(1.0, np.stack([(h > 0.5) for h in hits], 1)
                              .sum(1))[:, None]
        r = (outs / den) @ c.val_proj
        y1, y2 = st['sgc'][:, 0], st['sgc'][:, 1]
        a = (2 * c.rho * np.cos(c.theta * self.main.theta_scale))[None, :, None]
        b = (-(c.rho ** 2))[None, :, None]
        yn = a * y1 + b * y2 + xf[:, None, :]
        st['sgc'] = np.stack([yn, y1], 1)
        r_sgc = (c.coef[None] * yn).sum(1) / math.sqrt(M)
        r = r + self.main.sgc_blend * r_sgc
        nv, nt = v.copy(), tt.copy()
        nocc, nfreq = occ.copy(), freq.copy()
        prev_tag = btg(pt)
        for p in range(self.P):
            jj = st['pj'][:, p].astype(np.int64)
            o = nocc[idx, jj]
            same = (o > 0) & (bchk(btg(nt[idx, jj]), prev_tag,
                                   self.main.gain) > 0.5)
            empty = o == 0
            hi = (o > 0) & (~same) & (nfreq[idx, jj] > 0)
            nv[idx, jj] = np.where(empty | hi, tid.astype(np.uint8), nv[idx, jj])
            nt[idx, jj] = np.where(empty | hi, pt, nt[idx, jj])
            nocc[idx, jj] = np.where(empty, 1, nocc[idx, jj])
            nfreq[idx, jj] = np.where(empty, 0,
                                      np.where(same, 1,
                                               np.where(hi, 0,
                                                        nfreq[idx, jj] + 1)))
        st['v'], st['t'] = nv, nt
        st['occ'], st['freq'] = _pack(nocc), _pack(nfreq)
        st['pj'] = j[:, :self.P].astype(np.uint8)
        st['pt'] = tid.astype(np.uint8)
        if self.main.pole_bank_gain > 0:
            rho = np.array(L.POLE_BANK, np.float32)[None, :, None]
            if self.zero_pole:
                st['pb'] = rho[:, 1:] * st['pb'] + (1 - rho[:, 1:]) * xf[:, None, :]
                pb_full = np.concatenate([xf[:, None, :], st['pb']], 1)
            else:
                st['pb'] = rho * st['pb'] + (1 - rho) * xf[:, None, :]
                pb_full = st['pb']
            ww = (np.arange(len(L.POLE_BANK), dtype=np.float32) + 1.0) ** -0.5
            ww /= ww.sum()
            r = r + self.main.pole_bank_gain * (ww[None, :, None] * pb_full).sum(1)
        if self.local_k:
            wl = np.array([self.main.local_decay ** k
                           for k in range(self.local_k)], np.float32)
            wl /= wl.sum()
            sel = np.where(st['lbuf'] == 255, X.shape[0],
                           st['lbuf']).astype(np.int64)
            r_local = (wl[None, :, None] * Xext[sel]).sum(1)
            st['lbuf'] = np.roll(st['lbuf'], 1, axis=1)
            st['lbuf'][:, 0] = tid.astype(np.uint8)
            r = r + self.main.local_gain * r_local
        return r, st

    def step(self, st, x, codec):
        raise NotImplementedError(
            'BatchTidIdentity 必须走 step_ids(st, tok, codec)；'
            '以 x 反推 tid 会重新引入本轮消除的冗余。')
