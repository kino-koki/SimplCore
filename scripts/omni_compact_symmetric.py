#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V12 紧凑对称校验门表：零向量哨兵常数化 + ROW 索引表。

在 `omni_symmetric_chk.SymmetricTable` 上再加两条恒等冗余的消除：

1. `Text[V]` 是**零向量**（构造期冻结表末行），故
   `sim(Text[V], Text[j]) ≡ 0` ⇒ `C[V, j] = C[j, V]` 全为同一常数
   `sigmoid(-g·bias)`。整行/整列 97+97 项压成 **1 个 float64**。
2. 上三角索引 `max·(max+1)/2 + min` 里的 `i·(i+1)/2` 可查 97 项
   `ROW` 表（uint16，194 B），避免每次乘加。

故只需 96·97/2 = 4656 项（float64 ⇒ 37,248 B）+ 1 个哨兵常数（8 B）
+ ROW（194 B）= 37,450 B；值仍与 V11 方阵**逐位相同**。

见 docs/OMNI_UNIFIED_SGC_PREREG.md（预注册 M1~M7）。
独立可选研究实现，不删任何既有文件，不改算子与缺省行为。
"""
from __future__ import annotations

import os
import sys

import numpy as np

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
import omni_frozen_chk as FC
import omni_frozen_lsh as FL
import omni_symmetric_chk as SY


class CompactSymmetricTable:
    """只读紧凑对称表；接口与二维 ndarray gather 一致。"""

    def __init__(self, flat, n, sentinel_value):
        self.flat = flat                 # (n-1)*n/2 + 1 项，末项为哨兵常数
        self.n = int(n)
        self.sentinel_value = sentinel_value
        self.row = np.arange(n, dtype=np.uint16)
        self.row = (self.row.astype(np.int64)
                    * (self.row.astype(np.int64) + 1) // 2).astype(np.uint16)
        self.row[n - 1] = len(flat) - 1  # 哨兵专用槽

    @property
    def nbytes(self):
        return int(self.flat.nbytes + self.row.nbytes + 8)

    @property
    def shape(self):
        return (self.n, self.n)

    def __getitem__(self, ij):
        a, b = ij
        ai = np.asarray(a, dtype=np.int64)
        bi = np.asarray(b, dtype=np.int64)
        aa, bb = np.maximum(ai, bi), np.minimum(ai, bi)
        hit = aa == self.n - 1
        # 哨兵命中时把 min 夹到 0，idx 落到唯一的哨兵槽
        idx = self.row[aa] + np.where(hit, 0, bb)
        return self.flat[idx]

    def expand(self):
        """展开回方阵，仅供 M1 引理核验，不参与 step。"""
        ii, jj = np.indices((self.n, self.n))
        return np.asarray(self[ii, jj]).reshape(self.n, self.n)

    @classmethod
    def from_matrix(cls, M):
        n = M.shape[0]
        rows, cols = np.tril_indices(n - 1)
        flat = np.empty((n - 1) * n // 2 + 1, M.dtype)
        flat[:-1] = M[rows, cols]
        flat[-1] = M[n - 1, 0]
        assert np.unique(M[n - 1, :]).size == 1
        assert np.unique(M[:, n - 1]).size == 1
        return cls(flat, n, float(M[n - 1, 0]))


class CompactSymmetricChkMainArm(FC.FrozenChkMainArm):
    """与 V11 逐位等价，但 C 用紧凑对称表。"""

    def _chk(self, codec):
        if codec not in self._cm:
            full = FC.frozen_chk_matrix(
                codec, self._tables(codec)[4], self.gain)
            self._cm[codec] = CompactSymmetricTable.from_matrix(full)
        return self._cm[codec]


def compact_symmetric_fold(zero_pole=True, u_gain=0.1, fold_probe=0.02,
                           recall=False):
    base = FL.frozen_fold(zero_pole=zero_pole, u_gain=u_gain,
                          fold_probe=fold_probe, recall=recall)
    kw = dict(gain=12.0, theta=2.0, read_probes=(2 if recall else 4),
              sgc_blend=0.0 if recall else 0.1, local_kernel=0 if recall else 4,
              local_decay=0.5, local_gain=0.0 if recall else 4.0,
              pole_bank_gain=0.0 if recall else 24.0, u_gain=u_gain,
              zero_pole=zero_pole)
    base.main = CompactSymmetricChkMainArm(**kw)
    base._cache = {}

    def step_id(st, t, codec):
        c, _ = base._folded(codec)
        return base.main.step_id(st, int(t), c)
    base.step_id = step_id
    return base
