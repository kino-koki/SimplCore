#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V10：冻结 LSH 桶号表档的批量版（10M 同口径台）。

与 `omni_10m_tid_identity.BatchTidIdentity` 同口径：(B,D) 一次推进、
状态按 B 扩展且每路形状与 L 无关。唯一差别：`j = J[tid]` 由构造期
冻结表查得，替代 `einsum('pnc,bc->bpn', c.probe, z)` + bit 打包 + 取模。

见 docs/OMNI_FROZEN_LSH_PREREG.md（产物前预注册 G1~G6）。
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
from omni_10m_tid_identity import BatchTidIdentity

B = O.B
D, CD, TD, M, S = B.D, B.CD, B.TD, B.M, B.S


class BatchFrozenLsh(BatchTidIdentity):
    """token id 即 tid、LSH 桶号由冻结表查得的批量档。"""

    def __init__(self, zero_pole=True, u_gain=0.1, fold_probe=0.02):
        super().__init__(zero_pole=zero_pole, u_gain=u_gain,
                         fold_probe=fold_probe)
        self.name = ('omni-frozen-lsh-zp' if zero_pole
                     else 'omni-frozen-lsh-lever3')
        self._jt = {}

    def _jtable(self, codec):
        if codec not in self._jt:
            from omni_frozen_lsh import frozen_bucket_table
            # _tables 返回 (折叠后 codec, w, (X,Z,T,Xext,Text))；
            # 桶号必须基于折叠后的 probe，且 Zt 是 effective_table 的第 2 项
            c, _w, tables = self._tables(codec)
            self._jt[codec] = frozen_bucket_table(c, tables[1])
        return self._jt[codec]

    def frozen_table_bytes(self, codec):
        return int(self._jtable(codec).nbytes)

    def step_ids(self, st, tok, codec):
        c, w, (X, Zt, T, Xext, Text) = self._tables(codec)
        J = self._jtable(codec)
        tid = np.asarray(tok, dtype=np.int64)
        nb = tid.shape[0]
        idx = np.arange(nb)
        xf = X[tid]
        z, tag = Zt[tid], T[tid]
        j = J[tid].astype(np.int64)          # 冻结桶号表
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
