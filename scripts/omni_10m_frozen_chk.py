#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V11：冻结校验门与递推常量档的批量版（10M 同口径台）。

与 `omni_10m_frozen_lsh.BatchFrozenLsh` 同口径：(B,D) 一次推进、
状态按 B 扩展且每路形状与 L 无关。差别：
  - 读/写路径的向量化 bchk 改为 `C[LUT[key_a], key_b]` 查冻结矩阵；
  - 每步重构造的 a / b / rho / ww / wl 改为构造期缓存常量。

批路口径的 C 用 `(Text*Text[j]).sum(-1)/sqrt(TD)` 构造，与 bchk
的 `(a*b).sum(-1)/sqrt(TD)` 逐位相同；单路口径另用 `float(a@b)` 构造，
见 `omni_frozen_chk.frozen_chk_matrix`，两者不混用。

见 docs/OMNI_FROZEN_CHK_PREREG.md（产物前预注册 K1~K6）。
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
from omni_10m_frozen_lsh import BatchFrozenLsh
from omni_frozen_chk import sentinel_lut

B = O.B
D, CD, TD, M, S = B.D, B.CD, B.TD, B.M, B.S


def frozen_chk_matrix_batch(codec, Text, gain):
    """批路口径：与 bchk 的 `(a*b).sum(-1)` 表达式逐位相同。"""
    n = Text.shape[0]
    C = np.zeros((n, n), np.float32)
    g = float(gain)
    for j in range(n):
        sim = (Text * Text[j]).sum(-1) / math.sqrt(TD)
        C[:, j] = 1.0 / (1.0 + np.exp(-g * (sim - codec.check_bias)))
    return C


class BatchFrozenChk(BatchFrozenLsh):
    """token id 即 tid、LSH 桶号与校验门均由冻结表查得的批量档。"""

    def __init__(self, zero_pole=True, u_gain=0.1, fold_probe=0.02):
        super().__init__(zero_pole=zero_pole, u_gain=u_gain,
                         fold_probe=fold_probe)
        self.name = ('omni-frozen-chk-zp' if zero_pole
                     else 'omni-frozen-chk-lever3')
        self._cm = {}
        self._kc = {}

    def _chk(self, codec):
        if codec not in self._cm:
            c, _w, tables = self._tables(codec)
            self._cm[codec] = frozen_chk_matrix_batch(c, tables[4],
                                                      self.main.gain)
        return self._cm[codec]

    def _const(self, codec):
        if codec not in self._kc:
            c, _w, _t = self._tables(codec)
            m = self.main
            a = (2 * c.rho * np.cos(c.theta * m.theta_scale))[None, :, None]
            b = (-(c.rho ** 2))[None, :, None]
            rho = np.array(L.POLE_BANK, np.float32)[None, :, None]
            ww = (np.arange(len(L.POLE_BANK), dtype=np.float32) + 1.0) ** -0.5
            ww /= ww.sum()
            wl = (np.array([m.local_decay ** k for k in range(self.local_k)],
                           np.float32) if self.local_k else None)
            if wl is not None:
                wl /= wl.sum()
            self._kc[codec] = {'a': a, 'b': b, 'rho': rho,
                               'ww': ww, 'wl': wl}
        return self._kc[codec]

    def frozen_table_bytes(self, codec):
        return (int(self._jtable(codec).nbytes) + int(self._chk(codec).nbytes)
                + int(sentinel_lut(self._tables(codec)[2][4].shape[0]).nbytes)
                + sum(int(v.nbytes) for v in self._const(codec).values()
                      if v is not None))

    def frozen_table_detail(self, codec):
        return {'J': int(self._jtable(codec).nbytes),
                'C': int(self._chk(codec).nbytes),
                'LUT': int(sentinel_lut(self._tables(codec)[2][4].shape[0]).nbytes),
                'const': sum(int(v.nbytes)
                             for v in self._const(codec).values()
                             if v is not None)}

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
        # 读：冻结校验门 C[LUT[key_t], tid] 替代向量化 bchk
        outs = np.zeros((nb, CD), np.float32)
        hits = []
        for p in range(self.P):
            jj = j[:, p]
            key = LUT[tt[idx, jj]]
            chk = C[key, tid] * occ[idx, jj]
            hits.append(chk)
            outs += chk[:, None] * Zt[v[idx, jj].astype(np.int64)]
        den = np.maximum(1.0, np.stack([(h > 0.5) for h in hits], 1)
                              .sum(1))[:, None]
        r = (outs / den) @ c.val_proj
        # sgc_blend 主干：常量冻结
        y1, y2 = st['sgc'][:, 0], st['sgc'][:, 1]
        yn = K['a'] * y1 + K['b'] * y2 + xf[:, None, :]
        st['sgc'] = np.stack([yn, y1], 1)
        r_sgc = (c.coef[None] * yn).sum(1) / math.sqrt(M)
        r = r + self.main.sgc_blend * r_sgc
        # 写：冻结校验门 C[LUT[key_t], LUT[pt]] 替代向量化 bchk
        nv, nt = v.copy(), tt.copy()
        nocc, nfreq = occ.copy(), freq.copy()
        prev = LUT[pt]
        for p in range(self.P):
            jj = st['pj'][:, p].astype(np.int64)
            o = nocc[idx, jj]
            same = (o > 0) & (C[LUT[nt[idx, jj]], prev] > 0.5)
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
