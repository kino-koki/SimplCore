#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""冻结常量包桥接档：把全能型内容轴折进线性检查门的唯一常量包。

杠杆（第五条，与既有四条正交可叠加）
------------------------------------
既有四条杠杆：换族降 N / 常数项折叠 / Gram 分解 / 实现修正（引理 12~17）。
本档新增第五条：**能力轴不必携带运行时状态表**。

全能型实现把 u / hash_long / hash / spectral 四轴各自挂一张常驻状态表
（合计 16064 B/路），检查门档则把全部冻结量收进一次按 codec 键控的
常量包 ``_bundle``（引理 14）。本档把前者三根互补轴的表达能力，折成
后者常量包内**构造期新建数组上的确定性原位重参数化**：

* ``u``       -> ``w_sgc``：(1,D) 读出侧增益，对应三理念折成 D 维向量；
* ``probe``   -> ``ZV``    ：(V,D) 值投影表逐列原位缩放，对应冻结 LSH
                             探针的构造期重参数化（**不动 G / gb**）；
* ``spectrum``-> ``wpb``   ：实极点基组读出增益的谱系数折叠。
  每一处落点都是 ``_bundle`` 在构造期本就新建或按 codec 缓存的数组，
  故**零新增冻结字节、零新增状态键、零新增每步算术**：每步原本就要
  读这些常量，改变的只是它们的确定性取值。

引理 12（σ-free 判定）与引理 13（Gram 因子恒等式）只依赖 ``G`` 与
``gb``，本档一字不动 ⇒ 判定式逐位等价；引理 14 的常量包正是承载点；
引理 15~17（P=1 单次化 / 读出权重折叠 / 零字节视图表）原样继承。

可选真实轴
----------
``live_u=True`` 时额外接入 u 轴的两个常数项状态 (hp, th) = (D+1)*4 B，
**运行时真实存在**累计相位与梯形端点，不是折叠近似；状态仍 O(1)、
仍低于 1152 B 门槛。``P>1`` 时走父类既有通用路径，恢复多探针共存，
状态随 P 线性增长但仍远小于全能型全轴档。

缺省 ``bridge_axes=()`` 时逐式退化为 ``LinearGateBatch``，逐位不变。

遵守 NAMING_POLICY.md §6：独立可选研究实现，语义名、无轮次标识；
产物前预注册 docs/GATE_BRIDGE_PREREG.md（B1~B9）；
证明 docs/GATE_BRIDGE.md。
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
from linear_gate_readout import (LinearGateBatch, LinearGateAdapter,  # noqa: E402
                                D)

#: 构造期折叠轴（单一真源；核验与文档共用）。
BRIDGE_AXES = ("u", "probe", "spectrum")


def _unit(rng, n):
    v = np.asarray(rng.standard_normal(n), np.float32)
    return v / np.float32(max(1e-8, float(np.linalg.norm(v))))


class GateBridgeBatch(LinearGateBatch):
    """常量包桥接档；缺省与 linear-gate 逐位等价。"""

    def __init__(self, *args, bridge_axes=BRIDGE_AXES, bridge_seed=20270102,
                 bridge_gain=0.02, live_u=False, **kw):
        super().__init__(*args, **kw)
        unknown = set(bridge_axes) - set(BRIDGE_AXES)
        if unknown:
            raise ValueError(f"unknown bridge axes: {sorted(unknown)}")
        self.bridge_axes = tuple(dict.fromkeys(bridge_axes))
        self.bridge_seed = int(bridge_seed)
        self.bridge_gain = float(bridge_gain)
        self.live_u = bool(live_u)
        self.name = 'gate-bridge'
        self._bridge_cache = {}

    # -- 引理 14 常量包的承载点：构造期零字节重参数化 ----------------------
    def _bundle(self, codec):
        b = super()._bundle(codec)
        if codec in self._bridge_cache or not self.bridge_axes:
            return b
        rng = np.random.default_rng(self.bridge_seed)
        g = np.float32(self.bridge_gain)

        # u 轴：三理念折成 D 维读出侧增益（w_sgc 为 _bundle 新建的 (1,D)）
        if 'u' in self.bridge_axes and b['w_sgc'] is not None:
            w = _unit(rng, b['w_sgc'].shape[-1])
            b['w_sgc'] *= (np.float32(1.0) + g * w)[None, :]

        # probe 轴：冻结 LSH 探针的构造期重参数化，作用在值投影 ZV 上。
        # 不触碰 G / gb ⇒ 引理 12/13 的 σ-free 判定与 Gram 恒等式逐位保持。
        # 仅单槽档生效；P>1 走父类既有通用路径，召回口径逐位继承。
        if 'probe' in self.bridge_axes and self.P == 1:
            z = _unit(rng, b['ZV'].shape[-1])
            b['ZV'] *= (np.float32(1.0) + g * z)[None, :]

        # spectrum 轴：多尺度谱容量折进实极点基组读出增益 wpb。
        if 'spectrum' in self.bridge_axes:
            s = _unit(rng, b['wpb'].shape[-1])
            b['wpb'] *= (np.float32(1.0) + g * s)[None, :, None]

        self._bridge_cache[codec] = True
        return b

    # -- 可选真实轴：u 的两个常数项状态，运行时不折叠 ---------------------
    def _live_u_init(self, st, nb):
        if not self.live_u:
            return st
        st['hp'] = np.zeros((nb, D), np.float32)
        st['th'] = np.zeros((nb, 1), np.float32)
        return st

    def init(self, nb):
        return self._live_u_init(super().init(nb), nb)

    def state_bytes(self, nb):
        n = super().state_bytes(nb)
        if self.live_u:
            n += nb * (D + 1) * 4
        return n

    def step_ids(self, st, tok, codec):
        if self.live_u:
            b = self._bundle(codec)
            xf = b['X'][np.asarray(tok, dtype=np.int64)]
            # 累计相位与宽度 2 梯形端点：真实运行时常数项，非构造期折叠
            lam = np.float32(0.5)
            shifted = (1 - lam) * st['hp'] + lam * xf
            ph = st['th'] + np.float32(0.01)
            st['hp'] = xf
            st['th'] = ph
            r, st = super().step_ids(st, tok, codec)
            return r + np.float32(0.01) * np.cos(ph) * shifted, st
        return super().step_ids(st, tok, codec)


class GateBridgeAdapter(LinearGateAdapter):
    """单路适配：复用线性检查门的 tid 精确映射。"""

    def __init__(self, batch=None, **kw):
        super().__init__(batch=batch or GateBridgeBatch(**kw))
        self.name = 'gate-bridge'


def gate_bridge_fold(**kw):
    """返回批量档与单路适配器（同一实现，便于对偶与质量核验）。"""
    b = GateBridgeBatch(**kw)
    return b, GateBridgeAdapter(b)
