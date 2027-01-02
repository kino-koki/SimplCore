#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V12 统一 SGC：对称校验门表（上三角压缩，逐位等价、足迹砍半）。

引理：`C[i,j] = sigmoid(g·(⟨Text[i],Text[j]⟩/√TD − bias))`，
内积对称 ⇒ **C 是对称矩阵**。故只存上三角 n(n+1)/2 项，
step 内 `k = max·(max+1)/2 + min` 一次整数索引替代方阵 gather。
值与 V11 的方阵**逐位相同**，故 readout / 状态 / 质量全部逐位等价。

不新增常驻状态键，不删任何既有文件，不改任何算子与缺省行为；
独立可选研究实现。见 docs/OMNI_UNIFIED_SGC_PREREG.md（预注册 M1~M7）。
"""
from __future__ import annotations

import os
import sys

import numpy as np

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
import omni_frozen_chk as FC
import omni_frozen_lsh as FL


class SymmetricTable:
    """对称矩阵的只读上三角视图，接口与二维 ndarray gather 一致。"""

    def __init__(self, flat, n):
        self.flat = flat
        self.n = int(n)

    @property
    def nbytes(self):
        return int(self.flat.nbytes)

    @property
    def shape(self):
        return (self.n, self.n)

    @staticmethod
    def index(a, b):
        ai = np.asarray(a, dtype=np.int64)
        bi = np.asarray(b, dtype=np.int64)
        aa, bb = np.maximum(ai, bi), np.minimum(ai, bi)
        return (aa * (aa + 1)) // 2 + bb

    def __getitem__(self, ij):
        a, b = ij
        return self.flat[self.index(a, b)]

    def expand(self):
        """展开回方阵，仅供 K1/M1 引理核验，不参与 step。"""
        out = np.empty((self.n, self.n), self.flat.dtype)
        ii, jj = np.indices((self.n, self.n))
        out[:] = self.flat[self.index(ii, jj)]
        return out

    @classmethod
    def from_matrix(cls, M):
        n = M.shape[0]
        # tril_indices 按其 i 主序、j 次序排列，恰好对应 k = i(i+1)/2 + j
        rows, cols = np.tril_indices(n)
        return cls(M[rows, cols].copy(), n)

    @classmethod
    def from_tri(cls, flat, n):
        assert flat.shape == (n * (n + 1) // 2,)
        return cls(flat, n)


class SymmetricChkMainArm(FC.FrozenChkMainArm):
    """与 V11 逐位等价，但 C 用上三角压缩表。"""

    def _chk(self, codec):
        if codec not in self._cm:
            full = FC.frozen_chk_matrix(
                codec, self._tables(codec)[4], self.gain)
            self._cm[codec] = SymmetricTable.from_matrix(full)
        return self._cm[codec]


def symmetric_fold(zero_pole=True, u_gain=0.1, fold_probe=0.02,
                   recall=False):
    base = FL.frozen_fold(zero_pole=zero_pole, u_gain=u_gain,
                          fold_probe=fold_probe, recall=recall)
    kw = dict(gain=12.0, theta=2.0, read_probes=(2 if recall else 4),
              sgc_blend=0.0 if recall else 0.1, local_kernel=0 if recall else 4,
              local_decay=0.5, local_gain=0.0 if recall else 4.0,
              pole_bank_gain=0.0 if recall else 24.0, u_gain=u_gain,
              zero_pole=zero_pole)
    base.main = SymmetricChkMainArm(**kw)
    base._cache = {}

    def step_id(st, t, codec):
        c, _ = base._folded(codec)
        return base.main.step_id(st, int(t), c)
    base.step_id = step_id
    return base
