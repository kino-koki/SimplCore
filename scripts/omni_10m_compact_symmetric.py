#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V12：紧凑对称校验门表档的批量版（10M 同口径台）。

与 `omni_10m_frozen_chk.BatchFrozenChk` 完全同一份 step 公式，
唯一差别是 `_chk()` 返回紧凑对称表（零向量哨兵常数化 + ROW 索引），
`C[key, tid]` 的值与 V11 方阵逐位相同。

见 docs/OMNI_UNIFIED_SGC_PREREG.md（预注册 M1~M7）。
独立可选研究实现，不改写任何既有算子、证据、判据与缺省行为。
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
from omni_10m_frozen_chk import BatchFrozenChk, frozen_chk_matrix_batch
from omni_compact_symmetric import CompactSymmetricTable


class BatchCompactSymmetricChk(BatchFrozenChk):
    def __init__(self, zero_pole=True, u_gain=0.1, fold_probe=0.02):
        super().__init__(zero_pole=zero_pole, u_gain=u_gain,
                         fold_probe=fold_probe)
        self.name = ('omni-unified-zp' if zero_pole
                     else 'omni-unified-lever3')
        self._cm = {}

    def _chk(self, codec):
        if codec not in self._cm:
            c, _w, tables = self._tables(codec)
            full = frozen_chk_matrix_batch(c, tables[4], self.main.gain)
            self._cm[codec] = CompactSymmetricTable.from_matrix(full)
        return self._cm[codec]
