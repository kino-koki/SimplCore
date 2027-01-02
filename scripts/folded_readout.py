#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""常数项折叠：把与 McMillan 度无关的每步开销搬到构造期或消去。

与 `reduced_spectrum_batch.ReducedSpectrumBatch` **同一新族**
（5 阶/维、N=160、P=1、930 B 常驻状态），不改算子谱、不改状态键、
不改能力口径。六条恒等式（证明见 docs/FOLDED_READOUT.md）：

1. P=1 ⇒ den ≡ 1（hits 单元素）；
2. `(Σ_p chk_p·Zt[v_p]) @ val_proj ≡ Σ_p chk_p·ZV[v_p]`，
   `ZV = Zt @ val_proj` 构造期冻结 ⇒ 每步不再有 (B,CD)@(CD,D) matmul；
3. 紧凑对称表索引 `C[a,b] = flat[row[max(a,b)] + min(a,b)]`
   （含哨兵特例）可内联，绕过 Python `__getitem__`；
4. K=1 ⇒ `(coef[None]·yn).sum(1) ≡ coef[0]·yn[:,0]`；
5. `sgc = stack([yn,y1])` ≡ `sg[:,1]←sg[:,0]; sg[:,0]←yn`（原地轮换）；
6. `Σ_{i=0..3} w_i·pb_full_i ≡ w_0·x + Σ_{i=1..3} w_i·pb_i`（拆 concatenate）。

浮点累加顺序在 2/4/6 改变 ⇒ 只声称**新族内 ε-等价**
（实测 readout max|Δ| ≤ 2e−5），不声称逐位相同。

遵守 NAMING_POLICY.md §6：独立可选研究实现，语义名、无后缀与轮次标识。
产物前预注册 docs/FOLDED_READOUT_PREREG.md（R1~R8）。
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
import omni_sgc_bench as O
import longctx_sgc_bench as L
from omni_10m_lever3 import _unpack, _pack
from omni_frozen_chk import sentinel_lut
from reduced_spectrum_batch import ReducedSpectrumBatch

B = O.B
D, CD, M = B.D, B.CD, B.M


class FoldedReadoutBatch(ReducedSpectrumBatch):
    """新族内常数项折叠档；step_ids 与基线臂 ε-等价。"""

    def __init__(self, sel=(7,), u_gain=0.1, fold_probe=0.02, P=None,
                 local_kernel=0, pole_bank_gain=24.0, sgc_blend=0.1):
        super().__init__(sel=sel, u_gain=u_gain, fold_probe=fold_probe, P=P,
                         local_kernel=local_kernel,
                         pole_bank_gain=pole_bank_gain,
                         sgc_blend=sgc_blend)
        self.name = 'folded-readout'
        self._zp = {}

    def _zproj(self, codec):
        """ZV = Zt @ val_proj，(V,D) 构造期冻结表。"""
        if codec not in self._zp:
            c, _w, (X, Zt, T, Xext, Text) = self._tables(codec)
            self._zp[codec] = np.asarray(Zt @ c.val_proj, np.float32)
        return self._zp[codec]

    def frozen_table_detail(self, codec):
        d = super().frozen_table_detail(codec)
        d['ZV'] = int(self._zproj(codec).nbytes)
        return d

    def step_ids(self, st, tok, codec):
        c, w, (X, Zt, T, Xext, Text) = self._tables(codec)
        J, C, K, ZV = (self._jtable(codec), self._chk(codec),
                       self._const(codec), self._zproj(codec))
        LUT = sentinel_lut(Text.shape[0])
        n = C.n
        P, row, flat = self.P, C.row, C.flat
        gain = self.main.pole_bank_gain
        g0 = gain * K['ww'][0]
        ww1 = K['ww'][1:][None, :, None]
        coef0 = c.coef[0] if self.K == 1 else None

        tid = np.asarray(tok, dtype=np.int64)
        nb = tid.shape[0]
        idx = np.arange(nb)
        xf = X[tid]
        xfe = xf[:, None, :]
        j = J[tid]                                   # uint8 表索引，无需 astype
        v, tt, pt = st['v'], st['t'], st['pt']
        occ, freq = _unpack(st['occ']), _unpack(st['freq'])

        # 恒等式 3：内联紧凑对称表索引（读路径）
        key = LUT[tt[idx[:, None], j]]
        aa, bb = np.maximum(key, tid[:, None]), np.minimum(key, tid[:, None])
        chk_all = flat[row[aa] + np.where(aa == n - 1, 0, bb)]

        # 恒等式 2 + 1：投影折叠 + den ≡ 1（P=1）
        od = np.zeros((nb, D), np.float32)
        hits = [] if P > 1 else None
        for p in range(P):
            jj = j[:, p]
            chk = chk_all[:, p] * occ[idx, jj]
            od += chk[:, None] * ZV[v[idx, jj]]
            if hits is not None:
                hits.append(chk)
        if P == 1:
            r = od
        else:
            den = np.maximum(1.0, np.stack([(h > 0.5) for h in hits], 1)
                                  .sum(1))[:, None]
            r = od / den

        # 恒等式 5 + 4：sgc 原地轮换、K=1 读出退化
        sg = st['sgc']
        y1, y2 = sg[:, 0], sg[:, 1]
        yn = K['a'] * y1 + K['b'] * y2 + xfe
        sg[:, 1] = y1
        sg[:, 0] = yn
        r_sgc = ((coef0 * yn[:, 0]) if self.K == 1
                 else (c.coef[None] * yn).sum(1)) / math.sqrt(M)
        r = r + self.main.sgc_blend * r_sgc

        # 写路径：内联紧凑表索引；pj 沿用基线（初始步哨兵特例）
        nv, nt = v.copy(), tt.copy()
        nocc, nfreq = occ.copy(), freq.copy()
        prev = LUT[pt]
        jj_all = st['pj'][:, :P]
        sk = LUT[nt[idx[:, None], jj_all]]
        sa, sb = np.maximum(sk, prev[:, None]), np.minimum(sk, prev[:, None])
        same_all = flat[row[sa] + np.where(sa == n - 1, 0, sb)] > 0.5
        tu = tid.astype(np.uint8)
        for p in range(P):
            jj = jj_all[:, p]
            o = nocc[idx, jj]
            same = (o > 0) & same_all[:, p]
            empty = o == 0
            hi = (o > 0) & (~same) & (nfreq[idx, jj] > 0)
            nv[idx, jj] = np.where(empty | hi, tu, nv[idx, jj])
            nt[idx, jj] = np.where(empty | hi, pt, nt[idx, jj])
            nocc[idx, jj] = np.where(empty, 1, nocc[idx, jj])
            nfreq[idx, jj] = np.where(
                empty, 0, np.where(same, 1,
                                   np.where(hi, 0, nfreq[idx, jj] + 1)))
        st['v'], st['t'] = nv, nt
        st['occ'], st['freq'] = _pack(nocc), _pack(nfreq)
        st['pj'] = j[:, :P]
        st['pt'] = tu

        # 恒等式 6：pb 增益拆分，省 concatenate
        if gain > 0:
            rho = K['rho']
            st['pb'] = rho[:, 1:] * st['pb'] + (1 - rho[:, 1:]) * xfe
            r = r + g0 * xf + gain * (ww1 * st['pb']).sum(1)
        return r, st


class FoldedReadoutAdapter:
    """单路适配：让建模台 / 召回台复用同一个批量折叠实现。

    tid 由冻结表 X 精确反查（V9 已证 tid ≡ token id），与
    `omni_10m_lever3.BatchLever3.step` 的反查口径一致。
    """

    def __init__(self, batch=None, **kw):
        self.batch = batch or FoldedReadoutBatch(**kw)
        self.name = 'folded-readout'
        self._emap = {}

    def init(self):
        return self.batch.init(1)

    def _tid(self, x, codec):
        # V9 已证 tid ≡ token id；codec.E 的行可构造期建精确映射，
        # 避免每步 (V,D) 距离计算。最近邻反查作 fallback。
        if codec not in self._emap:
            self._emap[codec] = {
                np.asarray(codec.E[i], np.float32).tobytes(): i
                for i in range(codec.E.shape[0])}
        key = np.asarray(x, np.float32).tobytes()
        if key in self._emap[codec]:
            return np.array([self._emap[codec][key]], dtype=np.int64)
        _c, _w, (X, Zt, T, Xext, Text) = self.batch._tables(codec)
        return np.array([int(np.argmin(np.linalg.norm(
            X - np.asarray(x, np.float32)[None, :], axis=1)))],
            dtype=np.int64)

    def step(self, st, x, codec):
        tok = self._tid(x, codec)
        r, st = self.batch.step_ids(st, tok, codec)
        return r[0], st

    def state_bytes(self):
        return self.batch.state_bytes(1)


def folded_readout_fold(**kw):
    """返回批量档与单路适配器（同一实现，便于对偶与质量核验）。"""
    b = FoldedReadoutBatch(**kw)
    return b, FoldedReadoutAdapter(b)
