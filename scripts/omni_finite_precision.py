#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V7 有限精度状态族：把谱状态换成可配置位宽的量化常驻表示。

换族口径（见 docs/OMNI_FINITE_PRECISION_PREREG.md）：
  - 常驻状态 = 量化数组（int8 / int16 / float16 / float32）；
  - step 内去量化为 float32 临时缓冲以复用完全相同的递推与求和顺序
    （与零极点消去轮的「临时重组缓冲」同口径，不计常驻状态）；
  - 误差反馈 / 随机舍入为可选变体，额外常驻数组如实计入字节。

不改写任何既有算子、判据、证据与缺省行为；独立可选研究实现。
"""
from __future__ import annotations

import os
import sys

import numpy as np

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
import longctx_sgc_bench as L
import omni_sgc_bench as O
import omni_zero_pole_elim as Z

B = O.B
R = 10.0                     # 实测状态 |max|=9.802 的保守上界（预注册固定）


def _dtype(bits):
    return {8: np.int8, 16: np.int16, 16.0: np.float16,
            32: np.float32}[bits]


def quantize(arr, bits, feedback=None, rng=None, stochastic=False):
    """返回 (量化常驻数组, 去量化 float32, 新反馈误差)。"""
    a = np.asarray(arr, np.float32)
    if bits == 32:
        return a.astype(np.float32), a.astype(np.float32), (
            np.zeros_like(a) if feedback is not None else None)
    dt = _dtype(bits)
    if dt == np.float16:
        q = a.astype(np.float16)
        return q, q.astype(np.float32), (
            (a - q.astype(np.float32)) if feedback is not None else None)
    scale = R / (np.iinfo(dt).max if dt == np.int8 else np.iinfo(dt).max)
    x = (a + (feedback if feedback is not None else 0.0)) / scale
    if stochastic:
        lo = np.floor(x)
        frac = x - lo
        x = lo + (rng.random(x.shape) < frac).astype(np.float32)
    # int8 档在 pole_gain=24 放大后可出现非有限值：按饱和语义登记，
    # 不静默吞掉；nan_to_num 保证跨环境可复现的整数转换。
    x = np.nan_to_num(x, nan=0.0,
                      posinf=float(np.iinfo(dt).max),
                      neginf=float(np.iinfo(dt).min))
    q = np.clip(np.rint(x), np.iinfo(dt).min, np.iinfo(dt).max).astype(dt)
    dq = q.astype(np.float32) * scale
    e = (a + (feedback if feedback is not None else 0.0)) - dq
    return q, dq, e


class FinitePrecisionMainArm(Z.ZeroPoleMainArm):
    """与 ZeroPoleMainArm 同构，谱状态用 bits 位量化常驻。"""

    def __init__(self, *args, bits=32, feedback=False, stochastic=False,
                 seed=20270101, **kwargs):
        super().__init__(*args, **kwargs)
        self.bits = bits
        self.feedback = bool(feedback)
        self.stochastic = bool(stochastic)
        self.rng = np.random.default_rng(seed)
        self.scale = (R / 127 if bits == 8 else
                      R / 32767 if bits == 16 else 1.0)

    def _deq(self, q):
        if self.bits == 32 or self.bits == 16.0:
            return np.asarray(q, np.float32)
        return np.asarray(q, np.float32) * self.scale

    def init(self):
        st = super().init()
        self._fb = {}
        for k in ('sgc', 'pb'):
            q, dq, e = quantize(st[k], self.bits, rng=self.rng,
                                stochastic=self.stochastic)
            st[k] = q
            if self.feedback:
                self._fb[k] = np.zeros_like(np.asarray(dq, np.float32))
        return st

    def step(self, st, xf, codec):
        # 去量化为 step 内临时缓冲（非逐 token 常驻状态）
        tmp = dict(st)
        for k in ('sgc', 'pb'):
            tmp[k] = self._deq(st[k])
        r, tmp = super().step(tmp, xf, codec)
        # 父类对 pt / pj / v / t / occ / freq / lbuf 的替换赋值落在 tmp，
        # 须逐键同步回常驻 st（谱状态单独量化回写）
        for k, v in tmp.items():
            if k not in ('sgc', 'pb'):
                st[k] = v
        # 量化回写常驻状态，误差反馈折入下步量化器输入
        for k in ('sgc', 'pb'):
            fb = self._fb.get(k) if self.feedback else None
            q, dq, e = quantize(tmp[k], self.bits, feedback=fb,
                                rng=self.rng, stochastic=self.stochastic)
            st[k] = q
            if self.feedback:
                self._fb[k] = e
        return r, st

    def state_bytes(self):
        """常驻谱状态按真实 dtype 计字节，其余沿用零极点消去档公式。"""
        dt = _dtype(self.bits) if self.bits != 16.0 else np.float16
        itemsize = np.dtype(np.float32 if self.bits == 32 else dt).itemsize
        spectral = (2 * L.M * L.D + (len(L.POLE_BANK) - 1) * L.D) * itemsize
        fb_bytes = (2 * L.M * L.D + (len(L.POLE_BANK) - 1) * L.D) * 4 \
            if self.feedback else 0
        return (spectral + fb_bytes + 2 * B2_NBYTES + self.P + 1 + 2 * L.S
                + (self.local_kernel if self.local_kernel else 0))


from omni_bitpack2_state import NBYTES as B2_NBYTES  # noqa: E402


def finite_fold(bits=32, feedback=False, stochastic=False,
                u_gain=0.1, fold_probe=0.02, recall=False):
    a = Z.zero_pole_fold(u_gain=u_gain, fold_probe=fold_probe, recall=recall)
    kw = dict(gain=12.0, theta=2.0, read_probes=(2 if recall else 4),
              sgc_blend=0.0 if recall else 0.1, local_kernel=0 if recall else 4,
              local_decay=0.5, local_gain=0.0 if recall else 4.0,
              pole_bank_gain=0.0 if recall else 24.0, u_gain=u_gain,
              bits=bits, feedback=feedback, stochastic=stochastic)
    a.main = FinitePrecisionMainArm(**kw)
    a._cache = {}
    return a
