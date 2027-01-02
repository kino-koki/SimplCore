#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""常数项杠杆：P=1 时 den≡1 且读出可整支折叠进构造期表。

在 `reduced_spectrum_batch.ReducedSpectrumBatch` 之上，把与 McMillan 度
无关的**读分支常数项**搬空（V10/V11 同类恒等杠杆，但作用于新族读路径）：

1. P=1 ⇒ hits 只有 1 项 ⇒ `den = max(1, 0 or 1) ≡ 1`，
   `outs` / `hits` / `np.stack` / `(h>0.5)` / `/den` 全为死代码。
2. `outs = chk * Zt[v[jj]]`，`r = outs @ val_proj`，由线性性
   `r = chk * (Zt[v] @ val_proj)`；而 `G[v] = Zt[v] @ val_proj`
   **只依赖表索引 v**（v 恒在 0..95），可构造期预计算 (96,D) 冻结表。
3. pb 分支的 `concatenate([xf, pb])` 换成权重拆分，避免每步拼接 (B,4,D)。

递推、写规则、哈希定容表、冻结 LSH / 校验门、求和口径不变。
浮点线性性重排不保证逐位等价，故以 ε-等价 + 任务级质量口径核验。

遵守 NAMING_POLICY.md §6：独立可选研究实现，语义名、无后缀与轮次标识。
见 docs/FUSED_READOUT_PREREG.md（预注册 R1~R7）与
docs/FUSED_READOUT.md（严格推导）。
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
from reduced_spectrum_batch import ReducedSpectrumBatch

B = O.B
D, CD, TD, M, S = B.D, B.CD, B.TD, B.M, B.S


class FusedReadoutBatch(ReducedSpectrumBatch):
    """读分支整支折叠；与降阶谱档同状态、同 O(1)、同写规则。"""

    def __init__(self, sel=(7,), u_gain=0.1, fold_probe=0.02, P=1,
                 local_kernel=0, pole_bank_gain=24.0, sgc_blend=0.1):
        super().__init__(sel=sel, u_gain=u_gain, fold_probe=fold_probe,
                         P=P, local_kernel=local_kernel,
                         pole_bank_gain=pole_bank_gain,
                         sgc_blend=sgc_blend)
        assert self.P == 1, 'den≡1 恒等式仅在 P=1 成立'
        self.name = 'fused-readout'
        self._g = {}

    def _gtable(self, codec):
        if codec not in self._g:
            c, _w, (X, Zt, T, Xext, Text) = self._tables(codec)
            self._g[codec] = np.ascontiguousarray(
                (Zt @ c.val_proj), dtype=np.float32)
        return self._g[codec]

    def frozen_table_detail(self, codec):
        d = super().frozen_table_detail(codec)
        d['G'] = int(self._gtable(codec).nbytes)
        return d

    def step_ids(self, st, tok, codec):
        c, w, (X, Zt, T, Xext, Text) = self._tables(codec)
        J, C, K = self._jtable(codec), self._chk(codec), self._const(codec)
        G = self._gtable(codec)
        LUT = sentinel_lut(Text.shape[0])
        tid = np.asarray(tok, dtype=np.int64)
        nb = tid.shape[0]
        idx = np.arange(nb)
        xf = X[tid]
        j = J[tid].astype(np.int64)
        v, tt, pt = st['v'], st['t'], st['pt']
        occ, freq = _unpack(st['occ']), _unpack(st['freq'])
        # 读：P=1 ⇒ den≡1；r = chk * G[v[jj]]
        jj = j[:, 0]
        key = LUT[tt[idx, jj]]
        chk = C[key, tid] * occ[idx, jj]
        r = chk[:, None] * G[v[idx, jj].astype(np.int64)]

        y1, y2 = st['sgc'][:, 0], st['sgc'][:, 1]
        yn = K['a'] * y1 + K['b'] * y2 + xf[:, None, :]
        st['sgc'] = np.stack([yn, y1], 1)
        r_sgc = (c.coef[None] * yn).sum(1) / math.sqrt(M)
        r = r + self.main.sgc_blend * r_sgc

        # 写：与 V12 向量化档逐式相同
        nv, nt = v.copy(), tt.copy()
        nocc, nfreq = occ.copy(), freq.copy()
        prev = LUT[pt]
        jjw = st['pj'][:, 0].astype(np.int64)
        same_all = C[LUT[nt[idx, jjw]], prev] > 0.5
        o = nocc[idx, jjw]
        same = (o > 0) & same_all
        empty = o == 0
        hi = (o > 0) & (~same) & (nfreq[idx, jjw] > 0)
        nv[idx, jjw] = np.where(empty | hi, tid.astype(np.uint8),
                                nv[idx, jjw])
        nt[idx, jjw] = np.where(empty | hi, pt, nt[idx, jjw])
        nocc[idx, jjw] = np.where(empty, 1, nocc[idx, jjw])
        nfreq[idx, jjw] = np.where(empty, 0,
                                   np.where(same, 1,
                                            np.where(hi, 0,
                                                     nfreq[idx, jjw] + 1)))
        st['v'], st['t'] = nv, nt
        st['occ'], st['freq'] = _pack(nocc), _pack(nfreq)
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
