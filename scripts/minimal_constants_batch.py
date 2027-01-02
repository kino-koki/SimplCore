#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""常数项杠杆的收口：展开方阵 + 单槽原位写 + 位图单点操作。

在 `fused_readout_batch.FusedReadoutBatch` 之上消除最后三类与 N 无关
的每步 numpy 调用开销：

1. **展开方阵**：`CompactSymmetricTable.__getitem__` 每步做
   maximum/minimum/where/row-gather/flat-gather 五次调用；
   构造期 `C.expand()` 成 (97,97) float32 方阵后，读/写各只需
   `C_full[row, col]` 一次二维 gather，值**逐位相同**（不是近似）。
   HBM 代价 18,806 B 如实登记。
2. **单槽原位写**：P=1 ⇒ 写路径只碰一个槽，不存在多探针写冲突，
   `v.copy()/tt.copy()/occ.copy()/freq.copy()` 四份副本全为冗余。
3. **位图单点操作**：`_unpack/_pack` 每步展开/打包 128 位 ×2×2；
   改为对 (B,16) 位图直接按 `jj>>3 / jj&7` 做单点 bget/bset，
   状态形状与字节不变。

递推、写规则真值表、冻结 LSH / 校验门、求和口径不变。
见 docs/FUSED_READOUT_PREREG.md（R1~R7）与 docs/FUSED_READOUT.md。
遵守 NAMING_POLICY.md §6。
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
from omni_frozen_chk import sentinel_lut
from fused_readout_batch import FusedReadoutBatch

B = O.B
D, CD, TD, M, S = B.D, B.CD, B.TD, B.M, B.S


def _bget(bm, idx, jj):
    """(B,16) uint8 位图按 (B,) 槽号取 1 bit，返回 uint8 (B,)。"""
    return (bm[idx, jj >> 3] >> (jj & 7).astype(np.uint8)) & 1


def _bset(bm, idx, jj, val):
    """按槽号把 val(0/1) 写入原位图（返回新数组，不改形状）。"""
    byte = jj >> 3
    bit = (jj & 7).astype(np.uint8)
    cur = bm[idx, byte]
    out = bm.copy()
    mask = np.uint8(1) << bit
    # val>0 置 1；val==0 表示该位本次不改动（清零由 bset0 语义另行处理）
    out[idx, byte] = np.where(val > 0, cur | mask, cur).astype(np.uint8)
    return out


class MinimalConstantsBatch(FusedReadoutBatch):
    """常数项收口档：与 fused-readout 同状态、同写规则真值表。"""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.name = 'minimal-constants'
        self._cf = {}

    def _cfull(self, codec):
        if codec not in self._cf:
            self._cf[codec] = np.ascontiguousarray(
                self._chk(codec).expand(), dtype=np.float32)
        return self._cf[codec]

    def frozen_table_detail(self, codec):
        d = super().frozen_table_detail(codec)
        d['C_full'] = int(self._cfull(codec).nbytes)
        return d

    def step_ids(self, st, tok, codec):
        c, w, (X, Zt, T, Xext, Text) = self._tables(codec)
        J, K = self._jtable(codec), self._const(codec)
        CF, G = self._cfull(codec), self._gtable(codec)
        LUT = sentinel_lut(Text.shape[0])
        tid = np.asarray(tok, dtype=np.int64)
        nb = tid.shape[0]
        idx = np.arange(nb)
        xf = X[tid]
        j = J[tid].astype(np.int64)
        v, tt, pt, occ, freq = (st['v'], st['t'], st['pt'],
                                st['occ'], st['freq'])
        jj = j[:, 0]
        byte, bit = jj >> 3, (jj & 7).astype(np.uint8)

        # 读：den≡1，r = chk * G[v[jj]]
        key = LUT[tt[idx, jj]]
        chk = CF[key, tid] * ((occ[idx, byte] >> bit) & 1)
        r = chk[:, None] * G[v[idx, jj].astype(np.int64)]

        y1, y2 = st['sgc'][:, 0], st['sgc'][:, 1]
        yn = K['a'] * y1 + K['b'] * y2 + xf[:, None, :]
        st['sgc'] = np.stack([yn, y1], 1)
        r = r + self.main.sgc_blend * ((c.coef[None] * yn).sum(1)
                                       / math.sqrt(M))

        # 写：P=1 单槽原位，真值表与 V12 档逐式相同
        prev = LUT[pt]
        jjw = st['pj'][:, 0].astype(np.int64)
        bw, bt = jjw >> 3, (jjw & 7).astype(np.uint8)
        o = (occ[idx, bw] >> bt) & 1
        f = (freq[idx, bw] >> bt) & 1
        same = (o > 0) & (CF[LUT[tt[idx, jjw]], prev] > 0.5)
        empty = o == 0
        hi = (o > 0) & (~same) & (f > 0)
        wr = empty | hi
        v[idx, jjw] = np.where(wr, tid.astype(np.uint8), v[idx, jjw])
        tt[idx, jjw] = np.where(wr, pt, tt[idx, jjw])
        # occ: empty⇒1；其余不变。freq: empty⇒0, same⇒1, hi⇒0, else +1
        occ = _bset(occ, idx, jjw, empty.astype(np.uint8))
        # 原 (B,128) uint8 的 +1 经 packbits 后是 1-bit 位图 ⇒ 等价截断
        fnew = np.where(empty | hi, 0, np.where(same, 1, f | 1))
        freq = _bset(freq, idx, jjw, fnew.astype(np.uint8))
        fclr = (empty | hi).astype(np.uint8)
        if fclr.any():
            fc = freq[idx, bw]
            freq[idx, bw] = np.where(fclr > 0,
                                     fc & ~(np.uint8(1) << bt),
                                     fc).astype(np.uint8)
        st['occ'], st['freq'] = occ, freq
        st['pj'] = j[:, :self.P].astype(np.uint8)
        st['pt'] = tid.astype(np.uint8)

        if self.main.pole_bank_gain > 0:
            rho = K['rho']
            if self.zero_pole:
                st['pb'] = rho[:, 1:] * st['pb'] \
                    + (1 - rho[:, 1:]) * xf[:, None, :]
                r_pb = K['ww'][0] * xf \
                    + (K['ww'][None, 1:, None] * st['pb']).sum(1)
            else:
                st['pb'] = rho * st['pb'] + (1 - rho) * xf[:, None, :]
                r_pb = (K['ww'][None, :, None] * st['pb']).sum(1)
            r = r + self.main.pole_bank_gain * r_pb
        if self.local_k:
            sel = LUT[st['lbuf']]
            r_local = (K['wl'][None, :, None] * Xext[sel]).sum(1)
            st['lbuf'] = np.roll(st['lbuf'], 1, axis=1)
            st['lbuf'][:, 0] = tid.astype(np.uint8)
            r = r + self.main.local_gain * r_local
        return r, st
