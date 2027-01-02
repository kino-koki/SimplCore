#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V11 冻结校验门与递推常量：第三处恒等冗余的消除。

V9/V10 已证 tid ≡ token id、z=Z[tid]、tag=Text[tid]、j=J[tid]，且状态键
st['t'] / st['pt'] 是 uint8 表索引（255 哨兵映射到 Text[V]）。故校验门
chk(a,b,gain) 的两个参数都只来自冻结表 Text，整张门只依赖两个表索引，
可构造期预计算 C ∈ float32^((V+1),(V+1))，配 LUT[256] 处理哨兵。

同时把每步重构造的 2ρcosθ / -ρ² / POLE_BANK / ww / wl 缓存为冻结常量。

不新增常驻状态键，只新增构造期冻结表；其余递推、写规则、极点基组、
局部卷积、求和顺序逐式不变。

见 docs/OMNI_FROZEN_CHK_PREREG.md（产物前预注册 K1~K6）。
独立可选研究实现，不改写任何既有算子、证据、判据与缺省行为。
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
import omni_bitpack2_state as B2
import omni_unknown_lever_v3 as V3
import omni_tid_identity as TI
import omni_frozen_lsh as FL

B = O.B

# 255 哨兵 → Text[V]；其余 0..V 原样，V+1..255 一律夹到 V。
# V 随 codec 族变化（建模台 V=96，召回台词表不同），故按 Text 行数缓存。
_LUT_CACHE = {}


def sentinel_lut(n):
    """n = Text.shape[0] = V+1；返回把 255 / 越界键夹到 V 的 256 项 LUT。"""
    if n not in _LUT_CACHE:
        lut = np.arange(256, dtype=np.int64)
        lut[n:] = n - 1
        _LUT_CACHE[n] = lut
    return _LUT_CACHE[n]


SENTINEL_LUT = sentinel_lut(97)


def frozen_chk_matrix(codec, Text, gain):
    """单路口径：与 codec.chk 完全相同的 `float(a @ b)` 表达式。

    codec.chk 返回 Python float；在 `chk * Zt[...]` 处弱标量提升为 float32，
    故此处存 float32 与基线逐位一致。
    """
    n = Text.shape[0]
    # codec.chk 返回 Python float（float64 精度）；C 存 float64 才能与
    # `chk * Zt` 的弱标量提升结果及 `h > 0.5` 判定逐位一致。
    C = np.zeros((n, n), np.float64)
    g = float(gain)
    for i in range(n):
        for j in range(n):
            sim = float(Text[i] @ Text[j]) / math.sqrt(L.TD)
            C[i, j] = 1.0 / (1.0 + np.exp(-g * (sim - codec.check_bias)))
    return C


def frozen_constants(codec, arm):
    """把每步重构造的冻结常量搬到构造期。"""
    th = codec.theta * arm.theta_scale
    a = (2 * codec.rho * np.cos(th))[:, None]
    b = (-(codec.rho ** 2))[:, None]
    rho = np.array(L.POLE_BANK, np.float32)[:, None]
    w = (np.arange(len(L.POLE_BANK), dtype=np.float32) + 1.0) ** -0.5
    w /= (w.sum() + 1e-9)
    wl = (np.array([arm.local_decay ** k for k in range(arm.local_kernel)],
                   np.float32)
          if arm.local_kernel else None)
    if wl is not None:
        wl /= (wl.sum() + 1e-9)
    return {'a': a, 'b': b, 'rho': rho, 'w': w, 'wl': wl}


class FrozenChkMainArm(FL.FrozenLshMainArm):
    """与 FrozenLshMainArm 逐位等价，但校验门由冻结矩阵查得、常量冻结。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._cm = {}
        self._kc = {}

    def _chk(self, codec):
        if codec not in self._cm:
            self._cm[codec] = frozen_chk_matrix(
                codec, self._tables(codec)[4], self.gain)
        return self._cm[codec]

    def _const(self, codec):
        if codec not in self._kc:
            self._kc[codec] = frozen_constants(codec, self)
        return self._kc[codec]

    def frozen_table_bytes(self, codec):
        return (int(self._jtable(codec).nbytes)
                + int(self._chk(codec).nbytes)
                + int(sentinel_lut(self._tables(codec)[4].shape[0]).nbytes)
                + sum(int(v.nbytes) for v in self._const(codec).values()
                      if v is not None))

    def frozen_table_detail(self, codec):
        return {'J': int(self._jtable(codec).nbytes),
                'C': int(self._chk(codec).nbytes),
                'LUT': int(sentinel_lut(self._tables(codec)[4].shape[0]).nbytes),
                'const': sum(int(v.nbytes)
                             for v in self._const(codec).values()
                             if v is not None)}

    def step_id(self, st, tid, codec):
        X, Zt, T, Xext, Text = self._tables(codec)
        J, C, K = self._jtable(codec), self._chk(codec), self._const(codec)
        LUT = sentinel_lut(Text.shape[0])
        xf = X[tid]
        z, tag = Zt[tid], T[tid]
        j = J[tid].astype(np.int64)
        outs = np.zeros(L.CD, np.float32); hits = []
        for p in range(self.P):
            jj = j[p]
            occ = B2.bget(st['occ'], jj)
            chk = C[LUT[int(st['t'][jj])], tid] * occ
            hits.append(chk); outs += chk * Zt[int(st['v'][jj])]
        den = max(1.0, sum(1 for h in hits if h > 0.5))
        r = codec.val_proj.T @ (outs / den)
        if self.sgc_blend > 0:
            y1, y2 = st["sgc"][0], st["sgc"][1]
            yn = K['a'] * y1 + K['b'] * y2 + xf[None, :]
            st["sgc"] = np.stack([yn, y1])
            r_sgc = (codec.coef * yn).sum(0) / math.sqrt(L.M)
            if self.dual_proj:
                r = np.concatenate([codec.mix_a @ r, codec.mix_b @ r_sgc])
            else:
                r = r + self.sgc_blend * r_sgc
        prev = LUT[int(st['pt'])]
        for p in range(self.P):
            jj = int(st["pj"][p])
            occ, freq = B2.bget(st['occ'], jj), B2.bget(st['freq'], jj)
            key = LUT[int(st['t'][jj])]
            same = (occ and C[key, prev] > 0.5)
            if not occ:
                st["v"][jj] = tid
                st["t"][jj] = st['pt']
                B2.bset1(st['occ'], jj); B2.bset0(st['freq'], jj)
            elif same:
                B2.bset1(st['freq'], jj)
            elif freq:
                st["v"][jj] = tid
                st["t"][jj] = st['pt']
                B2.bset0(st['freq'], jj)
            else:
                B2.bset1(st['freq'], jj)
        st["pj"] = j[:self.P].astype(np.uint8)
        st['pt'] = np.uint8(tid)
        if self.pole_bank_gain > 0:
            rho = K['rho']
            if self.zero_pole:
                st["pb"] = rho[1:] * st["pb"] + (1.0 - rho[1:]) * xf[None, :]
                pb_full = np.vstack([xf[None, :], st["pb"]])
            else:
                st["pb"] = rho * st["pb"] + (1.0 - rho) * xf[None, :]
                pb_full = st["pb"]
            r = r + self.pole_bank_gain * (K['w'][:, None] * pb_full).sum(0)
        if self.local_kernel:
            r_local = (K['wl'][:, None] * np.stack(
                [Xext[LUT[int(st['lbuf'][k])]]
                 for k in range(self.local_kernel)])
            ).sum(0)
            st['lbuf'] = np.roll(st['lbuf'], 1)
            st['lbuf'][0] = tid
            r = r + self.local_gain * r_local
        return r, st


def frozen_chk_fold(zero_pole=True, u_gain=0.1, fold_probe=0.02,
                    recall=False):
    base = FL.frozen_fold(zero_pole=zero_pole, u_gain=u_gain,
                          fold_probe=fold_probe, recall=recall)
    kw = dict(gain=12.0, theta=2.0, read_probes=(2 if recall else 4),
              sgc_blend=0.0 if recall else 0.1, local_kernel=0 if recall else 4,
              local_decay=0.5, local_gain=0.0 if recall else 4.0,
              pole_bank_gain=0.0 if recall else 24.0, u_gain=u_gain,
              zero_pole=zero_pole)
    base.main = FrozenChkMainArm(**kw)
    base._cache = {}

    def step_id(st, t, codec):
        c, _ = base._folded(codec)
        return base.main.step_id(st, int(t), c)
    base.step_id = step_id
    return base
