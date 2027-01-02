#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""显式递推状态族的极点自适应位分配与定点构造。

V13 定理 1 给出覆盖数存在性下界 1514.8 B；但对**显式递推**实现，
逐极点的每步量化误差经 $1/(1-\rho)$ 放大，所需位宽为

    b_lambda = log2(2R/eps) + log2(1/(1-|lambda|)) + margin.

本模块按该闭式给 19 个极点分配位宽，把 `sgc`(2,8,32) 与 `pb`(3,32)
两个 float32 状态数组换成按位打包的定点 uint8 数组；其余递推、写规则、
哈希定容表、LSH/校验门冻结表、求和顺序**逐式不变**。

定点数组按极点组分别打包（每组最多浪费 7 bit），故总字节是紧下界的
一个可构造上界。见 docs/STATE_RATE_ALLOCATION.md（定理与证明）与
docs/STATE_RATE_ALLOCATION_PREREG.md（预注册 P1~P7）。

遵守 NAMING_POLICY.md §6：独立可选研究实现，语义名、无后缀与轮次标识。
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
import omni_frozen_chk as FC
import omni_frozen_lsh as FL
import omni_compact_symmetric as CS

B = O.B
R = 10.0
EPS = 2e-5
BASE_BITS = math.log2(2 * R / EPS)
MARGIN = 2.0   # 显式登记的安全余量，见预注册 P2


def pole_bit_plan(margin=MARGIN):
    """返回 (osc_bits[8], real_bits[3], 闭式总 bit, 闭式总字节)。"""
    c = B.Codec(3000)
    c.E = B.unitvec(np.random.default_rng(9000), 96, L.D)
    base = FC.frozen_chk_fold(zero_pole=True)
    cc, _ = base._folded(c)
    rho = cc.rho.astype(np.float64)
    osc = [int(math.ceil(BASE_BITS + math.log2(1.0 / (1.0 - r)) + margin))
           for r in rho]
    real = [int(math.ceil(BASE_BITS
                          + math.log2(1.0 / (1.0 - p)) + margin))
            for p in (0.5, 0.9, 0.99)]
    # 每个振荡块 2 个实状态量 × D 维；每个实极点 1 × D 维
    total_bits = L.D * (2 * sum(osc) + sum(real))
    return osc, real, total_bits, total_bits / 8.0


def _pack(q, bits):
    """把 (n,) 个 bits-bit 无符号整数按大端位序打包成 uint8 数组。"""
    q = np.asarray(q, dtype=np.uint64).ravel()
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint64)
    m = ((q[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
    return np.packbits(m.ravel(), bitorder='big')


def _unpack(buf, n, bits):
    buf = np.asarray(buf, dtype=np.uint8)
    m = np.unpackbits(buf, count=n * bits,
                      bitorder='big').reshape(n, bits)
    weights = (np.uint64(1) << np.arange(bits - 1, -1, -1,
                                        dtype=np.uint64))
    return (m.astype(np.uint64) * weights[None, :]).sum(1)


def encode_group(v, bits):
    """[-R,R] 上的 float 数组 → 量化 uint8 打包。"""
    v = np.asarray(v, dtype=np.float64)
    levels = (1 << bits) - 1
    q = np.rint((v + R) / (2 * R) * levels)
    q = np.clip(q, 0, levels).astype(np.uint64)
    return _pack(q, bits)


def decode_group(buf, shape, bits):
    n = int(np.prod(shape))
    q = _unpack(buf, n, bits)
    levels = (1 << bits) - 1
    v = q.astype(np.float64) / levels * (2 * R) - R
    return v.reshape(shape).astype(np.float32)


class RateAllocatedMainArm(CS.CompactSymmetricChkMainArm):
    """与 V11 递推公式逐式相同，仅 sgc / pb 用极点自适应定点表示。"""

    def __init__(self, *args, margin=MARGIN, **kwargs):
        super().__init__(*args, **kwargs)
        self.margin = float(margin)
        self.osc_bits, self.real_bits, self.closed_bits, \
            self.closed_bytes = pole_bit_plan(self.margin)
        self.groups = []
        # sgc: (2,8,32) 的第 1 轴是 8 个振荡块；两个状态量共用同一 b
        for k in range(2):
            for j, b in enumerate(self.osc_bits):
                self.groups.append(('sgc', k, j, b, (L.D,)))
        for j, b in enumerate(self.real_bits):
            self.groups.append(('pb', j, b, (L.D,)))

    def init(self):
        st = super().init()
        self._quantize(st)
        return st

    def _quantize(self, st):
        sgc = st.pop('sgc')
        pb = st.pop('pb', None)
        for k in range(2):
            for j, b in enumerate(self.osc_bits):
                st[f'sgc_q_{k}_{j}'] = encode_group(sgc[k, j], b)
        if pb is not None:
            for j, b in enumerate(self.real_bits):
                st[f'pb_q_{j}'] = encode_group(pb[j], b)

    def _decode(self, st):
        sgc = np.empty((2, L.M, L.D), np.float32)
        for k in range(2):
            for j, b in enumerate(self.osc_bits):
                sgc[k, j] = decode_group(st[f'sgc_q_{k}_{j}'], (L.D,), b)
        pb = None
        if f'pb_q_0' in st:
            pb = np.empty((3, L.D), np.float32)
            for j, b in enumerate(self.real_bits):
                pb[j] = decode_group(st[f'pb_q_{j}'], (L.D,), b)
        return sgc, pb

    def state_bytes(self):
        st = self.init()
        n = sum(v.nbytes for v in st.values() if isinstance(v, np.ndarray))
        n += 0 if isinstance(st['pt'], np.ndarray) else 1
        return int(n)

    def frozen_table_detail(self, codec):
        return super().frozen_table_detail(codec)

    def step_id(self, st, tid, codec):
        sgc, pb = self._decode(st)
        work = dict(st)
        work['sgc'], work['pb'] = sgc, pb
        r, work = super().step_id(work, tid, codec)
        # 只把量化数组写回原 st，其余键沿用 super 的结果
        new = dict(work)
        self._quantize(new)
        st.clear()
        for k, v in new.items():
            st[k] = v
        return r, st


def rate_allocated_fold(zero_pole=True, u_gain=0.1, fold_probe=0.02,
                        recall=False, margin=MARGIN):
    base = FL.frozen_fold(zero_pole=zero_pole, u_gain=u_gain,
                          fold_probe=fold_probe, recall=recall)
    kw = dict(gain=12.0, theta=2.0, read_probes=(2 if recall else 4),
              sgc_blend=0.0 if recall else 0.1, local_kernel=0 if recall else 4,
              local_decay=0.5, local_gain=0.0 if recall else 4.0,
              pole_bank_gain=0.0 if recall else 24.0, u_gain=u_gain,
              zero_pole=zero_pole, margin=margin)
    base.main = RateAllocatedMainArm(**kw)
    base._cache = {}

    def step_id(st, t, codec):
        c, _ = base._folded(codec)
        return base.main.step_id(st, int(t), c)
    base.step_id = step_id
    return base
