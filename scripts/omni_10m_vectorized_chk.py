#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V12 向量化紧凑对称档：把 8 次 C 查表合并成 2 次 (B,P) gather。

与 `omni_10m_frozen_chk.BatchFrozenChk` 的 step 公式**逐式相同**，
只在两处把 P 次标量/向量 gather 合并成一次 (B,P) gather：

- 读路径：`chk_p = C[LUT[tt[idx, j]], tid[:,None]][:, p]`
- 写路径：`same_p` 由 `C[LUT[nt[idx, jj]], prev[:,None]]` 一次算出

循环里的 `outs += chk[:, None] * Zt[...]` 累加顺序**完全不变**，
故 readout / 状态 / 质量逐位等价；只是把对称表的索引开销从 8 次
摊到 2 次，让 HBM 砍半不再付时间代价。

见 docs/OMNI_UNIFIED_SGC_PREREG.md（预注册 M1~M7）。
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
from omni_10m_lever3 import _unpack, _pack
from omni_frozen_chk import sentinel_lut
from omni_10m_compact_symmetric import BatchCompactSymmetricChk

B = O.B
D, CD, TD, M, S = B.D, B.CD, B.TD, B.M, B.S


class BatchVectorizedSymmetricChk(BatchCompactSymmetricChk):
    """一次 (B,P) gather 替代 8 次 C 查表。"""

    def __init__(self, zero_pole=True, u_gain=0.1, fold_probe=0.02):
        super().__init__(zero_pole=zero_pole, u_gain=u_gain,
                         fold_probe=fold_probe)
        self.name = ('omni-unified-zp' if zero_pole
                     else 'omni-unified-lever3')

    def step_ids(self, st, tok, codec):
        c, w, (X, Zt, T, Xext, Text) = self._tables(codec)
        J, C, K = self._jtable(codec), self._chk(codec), self._const(codec)
        LUT = sentinel_lut(Text.shape[0])
        tid = np.asarray(tok, dtype=np.int64)
        nb = tid.shape[0]
        idx = np.arange(nb)
        xf = X[tid]
        z = Zt[tid]
        j = J[tid].astype(np.int64)
        v, tt, pt = st['v'], st['t'], st['pt']
        occ, freq = _unpack(st['occ']), _unpack(st['freq'])
        # 读：一次 (B,P) gather；循环内取列，累加顺序不变
        chk_all = C[LUT[tt[idx[:, None], j]], tid[:, None]]
        outs = np.zeros((nb, CD), np.float32)
        hits = []
        for p in range(self.P):
            jj = j[:, p]
            chk = chk_all[:, p] * occ[idx, jj]
            hits.append(chk)
            outs += chk[:, None] * Zt[v[idx, jj].astype(np.int64)]
        den = np.maximum(1.0, np.stack([(h > 0.5) for h in hits], 1)
                              .sum(1))[:, None]
        r = (outs / den) @ c.val_proj
        y1, y2 = st['sgc'][:, 0], st['sgc'][:, 1]
        yn = K['a'] * y1 + K['b'] * y2 + xf[:, None, :]
        st['sgc'] = np.stack([yn, y1], 1)
        r_sgc = (c.coef[None] * yn).sum(1) / math.sqrt(M)
        r = r + self.main.sgc_blend * r_sgc
        # 写：一次 (B,P) gather
        nv, nt = v.copy(), tt.copy()
        nocc, nfreq = occ.copy(), freq.copy()
        prev = LUT[pt]
        jj_all = st['pj'][:, :self.P].astype(np.int64)
        same_all = C[LUT[nt[idx[:, None], jj_all]], prev[:, None]] > 0.5
        for p in range(self.P):
            jj = st['pj'][:, p].astype(np.int64)
            o = nocc[idx, jj]
            same = (o > 0) & same_all[:, p]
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
            rho = K['rho']
            if self.zero_pole:
                st['pb'] = rho[:, 1:] * st['pb'] \
                    + (1 - rho[:, 1:]) * xf[:, None, :]
                pb_full = np.concatenate([xf[:, None, :], st['pb']], 1)
            else:
                st['pb'] = rho * st['pb'] + (1 - rho) * xf[:, None, :]
                pb_full = st['pb']
            r = r + self.main.pole_bank_gain \
                * (K['ww'][None, :, None] * pb_full).sum(1)
        if self.local_k:
            sel = LUT[st['lbuf']]
            r_local = (K['wl'][None, :, None] * Xext[sel]).sum(1)
            st['lbuf'] = np.roll(st['lbuf'], 1, axis=1)
            st['lbuf'][:, 0] = tid.astype(np.uint8)
            r = r + self.main.local_gain * r_local
        return r, st
