#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""换族杠杆：极点谱降维档的 10M 同口径批量臂。

与 `omni_10m_vectorized_chk.BatchVectorizedSymmetricChk` 的 step_ids
逐式相同，只把**冻结 codec 的谱**（rho / theta / coef）换成 K 个振荡块，
并使 `sgc` 状态形状随之变为 (B,2,K,D)。POLE_BANK 三个实极点、哈希定容表、
冻结校验门 / LSH 表、向量化 gather、求和顺序全部不变。

McMillan 度由 19 阶/维降为 (2K+3) 阶/维；这是唯一能**线性降低**
覆盖数下界、递推族紧下界、误差放大项与 step 计算量的杠杆。

遵守 NAMING_POLICY.md §6：独立可选研究实现，语义名、无后缀与轮次标识。
见 docs/REDUCED_SPECTRUM_PREREG.md（预注册 Q1~Q7）与
docs/REDUCED_SPECTRUM.md（定理与证明）。
"""
from __future__ import annotations

import copy
import os
import sys

import numpy as np

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
import longctx_sgc_bench as L
from omni_10m_vectorized_chk import BatchVectorizedSymmetricChk
import omni_state_accounting as SA

B = __import__('omni_sgc_bench', fromlist=['B']).B


class ReducedSpectrumBatch(BatchVectorizedSymmetricChk):
    """极点谱降维档；与 V12 向量化紧凑档同口径、同实现路径。"""

    def __init__(self, sel=(7,), u_gain=0.1, fold_probe=0.02, P=None,
                 local_kernel=0, pole_bank_gain=24.0, sgc_blend=0.1):
        super().__init__(zero_pole=True, u_gain=u_gain,
                         fold_probe=fold_probe)
        self.sel = list(sel)
        self.K = len(self.sel)
        self.P0 = int(P) if P is not None else self.P
        self.name = 'reduced-spectrum'
        # 旋钮收口（实测筛选后固化，见 docs/REDUCED_SPECTRUM_REPORT.md）：
        # 局部短程卷积关、固定实极点基组开、振荡主干保留但仅 1 块。
        self.main.local_kernel = int(local_kernel)
        self.local_k = int(local_kernel)
        self.main.pole_bank_gain = float(pole_bank_gain)
        self.main.sgc_blend = float(sgc_blend)
        orig = self.single._folded
        fcache = {}

        def folded(codec):
            # 必须按原 codec 缓存低阶副本：否则每步 copy 出新对象，
            # 令 _tables / _chk / _const / _jtable 的按 codec 键控缓存全部失效。
            if codec in fcache:
                return fcache[codec]
            c, w = orig(codec)
            c2 = copy.copy(c)
            c2.rho = np.asarray(c.rho, np.float32)[self.sel]
            c2.theta = np.asarray(c.theta, np.float32)[self.sel]
            c2.coef = np.asarray(c.coef, np.float32)[self.sel]
            c2.probe = np.asarray(c.probe, np.float32)[:self.P0]
            c2._reduced = True
            fcache[codec] = (c2, w)
            return c2, w
        self.single._folded = folded
        self.single._cache = {}
        self.P = self.P0
        self.main.P = self.P0
        # main.init() 的 sgc 形状按 K 收窄；其余状态键逐式不变
        _super_init = self.main.init

        def init():
            st = _super_init()
            st['sgc'] = np.zeros((2, self.K, L.D), np.float32)
            return st
        self.main.init = init
        # 缓存按 codec 对象键控；低阶副本是新对象，显式清空确保重算
        self._cm, self._kc, self._jt = {}, {}, {}
        for attr in ('_cm', '_kc', '_jt', '_tt', '_cache'):
            if hasattr(self.main, attr):
                v = getattr(self.main, attr)
                if isinstance(v, dict):
                    v.clear()

    def state_bytes(self, nb):
        """真实账目：单路 init() 的 ndarray.nbytes 之和 × nb。"""
        st = self.main.init()
        n = sum(int(v.nbytes) for v in st.values()
                if isinstance(v, (np.ndarray, np.generic)))
        return n * nb

    def frozen_table_detail(self, codec):
        return super().frozen_table_detail(codec)
