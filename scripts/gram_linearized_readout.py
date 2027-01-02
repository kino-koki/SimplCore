#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""检查门 Gram 线性化：把 O(V²) 冻结表降为 O(V·TD) 因子表。

与 `folded_readout.FoldedReadoutBatch` **同一新族**
（5 阶/维、N=160、P=1、930 B 常驻状态），不改算子谱、不改状态键、
不改能力口径、不动引理 5~10 的任何一条常数项折叠。

**引理 11（Gram 分解）**：检查门

    C[a,b] = σ(g·(⟨Text[a],Text[b]⟩/√TD − bias))

是 Gram 矩阵 G = Text·Textᵀ 的逐元素固定非线性；Text 与
(g, bias, √TD) 均为构造期冻结量 ⇒ 整张 (V+1)² 预计算表是**冗余**，
只需存 Text（(V+1,TD) float32）与 4 个标量常量即可无损重建。

**定理 10（足迹线性化）**：冻结表从 O(V²) 降为 O(V·TD)；
V=96 时 31,510 → 15,784 B（−49.9%），V=32768 时从约 2.15 GB
降为约 1.05 MB（解析账目，非实测）。

每步用 (B,P,TD) 逐元素乘加 + 一次 σ 求值代替二维 gather；
浮点累加顺序改变 ⇒ 只声称**新族内 ε-等价**（实测
readout max|Δ| ≤ 2e−5），不声称逐位相同。

遵守 NAMING_POLICY.md §6：独立可选研究实现，语义名、无后缀与轮次标识。
产物前预注册 docs/GRAM_LINEARIZATION_PREREG.md（S1~S8）。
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
from folded_readout import FoldedReadoutBatch, FoldedReadoutAdapter

B = O.B
D = B.D
TD = L.TD


class GramLinearizedBatch(FoldedReadoutBatch):
    """新族内检查门 Gram 线性化档；与 folded-readout ε-等价。"""

    def __init__(self, sel=(7,), u_gain=0.1, fold_probe=0.02, P=None,
                 local_kernel=0, pole_bank_gain=24.0, sgc_blend=0.1):
        super().__init__(sel=sel, u_gain=u_gain, fold_probe=fold_probe, P=P,
                         local_kernel=local_kernel,
                         pole_bank_gain=pole_bank_gain,
                         sgc_blend=sgc_blend)
        self.name = 'gram-linearized'

    def _gram(self, codec):
        """构造期冻结因子：(Text, g, bias, 1/√TD)。"""
        c, _w, (X, Zt, T, Xext, Text) = self._tables(codec)
        return (np.asarray(Text, np.float32), float(self.main.gain),
                float(c.check_bias), 1.0 / math.sqrt(TD))

    def frozen_table_detail(self, codec):
        # 覆写：移除 C 表，改列 Text 因子；其余项沿用折叠档
        text, _g, _bias, _inv = self._gram(codec)
        d = {'J': int(self._jtable(codec).nbytes),
             'Text': int(text.nbytes),
             'LUT': int(sentinel_lut(text.shape[0]).nbytes),
             'const': 0,
             'ZV': int(self._zproj(codec).nbytes)}
        c, _w, (X, Zt, T, Xext, Text) = self._tables(codec)
        K = self._const(codec)
        d['const'] = sum(int(v.nbytes) for v in K.values()
                         if v is not None)
        # g / bias / inv√TD：3 个 Python float，按 24 B 如实计入
        d['scalars'] = 24
        return d

    def step_ids(self, st, tok, codec):
        c, w, (X, Zt, T, Xext, Text) = self._tables(codec)
        J, K, ZV = self._jtable(codec), self._const(codec), self._zproj(codec)
        LUT = sentinel_lut(Text.shape[0])
        Text, g, bias, inv = self._gram(codec)
        P = self.P
        gain = self.main.pole_bank_gain
        g0 = gain * K['ww'][0]
        ww1 = K['ww'][1:][None, :, None]
        coef0 = c.coef[0] if self.K == 1 else None

        tid = np.asarray(tok, dtype=np.int64)
        nb = tid.shape[0]
        idx = np.arange(nb)
        xf = X[tid]
        xfe = xf[:, None, :]
        j = J[tid]
        v, tt, pt = st['v'], st['t'], st['pt']
        occ, freq = _unpack(st['occ']), _unpack(st['freq'])

        # 引理 11：Gram 分解重建检查门（读路径）
        key = LUT[tt[idx[:, None], j]]
        sim = (Text[key] * Text[tid[:, None]]).sum(-1) * inv
        chk_all = 1.0 / (1.0 + np.exp(-g * (sim - bias)))

        # 引理 6 + 5：投影折叠 + den ≡ 1（P=1）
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

        # 引理 9 + 8：sgc 原地轮换、K=1 读出退化
        sg = st['sgc']
        y1, y2 = sg[:, 0], sg[:, 1]
        yn = K['a'] * y1 + K['b'] * y2 + xfe
        sg[:, 1] = y1
        sg[:, 0] = yn
        r_sgc = ((coef0 * yn[:, 0]) if self.K == 1
                 else (c.coef[None] * yn).sum(1)) / math.sqrt(B.M)
        r = r + self.main.sgc_blend * r_sgc

        # 写路径：同一 Gram 重建
        nv, nt = v.copy(), tt.copy()
        nocc, nfreq = occ.copy(), freq.copy()
        prev = LUT[pt]
        jj_all = st['pj'][:, :P]
        sk = LUT[nt[idx[:, None], jj_all]]
        ssim = (Text[sk] * Text[prev[:, None]]).sum(-1) * inv
        same_all = (1.0 / (1.0 + np.exp(-g * (ssim - bias)))) > 0.5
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

        # 引理 10：pb 增益拆分
        if gain > 0:
            rho = K['rho']
            st['pb'] = rho[:, 1:] * st['pb'] + (1 - rho[:, 1:]) * xfe
            r = r + g0 * xf + gain * (ww1 * st['pb']).sum(1)
        return r, st


class GramLinearizedAdapter(FoldedReadoutAdapter):
    """单路适配：复用折叠档的 tid 精确映射与批=1 步进。"""

    def __init__(self, batch=None, **kw):
        super().__init__(batch=batch or GramLinearizedBatch(**kw))
        self.name = 'gram-linearized'


def gram_linearized_fold(**kw):
    """返回批量档与单路适配器（同一实现，便于对偶与质量核验）。"""
    b = GramLinearizedBatch(**kw)
    return b, GramLinearizedAdapter(b)
