#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V8：把 V3 未知杠杆档 / 零极点消去档批量化到 10M 同口径台。

与 `scripts/omni_10m_bench.py` 的 BatchOmni 同口径：(B,D) 一次推进、
状态按 B 扩展且每路形状与 L 无关；本类的单路公式逐式忠实于
`omni_unknown_lever_v3.Lever3MainArm.step` /
`omni_zero_pole_elim.ZeroPoleMainArm.step`，只是把标量位图展开为
(B,S) uint8 便于按 jj gather/scatter，step 末再 packbits 回 (B,16)。

见 docs/OMNI_10M_SAME_CALIBER_PREREG.md（产物前预注册 T1~T6）。
不改写任何既有算子、证据、判据与缺省行为；独立可选研究实现。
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
import omni_unknown_lever_v3 as V3
import omni_zero_pole_elim as Z
from omni_10m_bench import BatchArm

B = O.B
D, CD, TD, M, S = B.D, B.CD, B.TD, B.M, B.S


def _unpack(bm):
    return np.unpackbits(bm, axis=1, bitorder='little')[:, :S].astype(np.uint8)


def _pack(bits):
    return np.packbits(bits[:, :S], axis=1, bitorder='little')


class BatchLever3(BatchArm):
    """V3 未知杠杆档的批量版；zero_pole=True 时为零极点消去档。"""

    def __init__(self, zero_pole=False, u_gain=0.1, fold_probe=0.02):
        self.zero_pole = bool(zero_pole)
        self.single = (Z.zero_pole_fold(u_gain=u_gain, fold_probe=fold_probe)
                       if self.zero_pole else
                       V3.lever3_fold(u_gain=u_gain, fold_probe=fold_probe))
        self.main = self.single.main
        self.P = self.main.P
        self.local_k = self.main.local_kernel
        self.name = 'omni-zero-pole' if self.zero_pole else 'omni-lever3'

    def _tables(self, codec):
        c, w = self.single._folded(codec)
        return c, w, self.main._tables(c)   # (X, Z, T, Xext, Text)

    def init(self, nb):
        st = self.main.init()
        return {k: (np.repeat(np.asarray(v)[None], nb, 0)
                    if isinstance(v, (np.ndarray, np.generic)) else v)
                for k, v in st.items()}

    def step(self, st, x, codec):
        c, w, (X, Zt, T, Xext, Text) = self._tables(codec)
        nb = x.shape[0]
        idx = np.arange(nb)
        xf = x * (1.0 + self.single.u_gain * w)[None, :]
        # tid 由折叠后实际输入精确反查（距离 0 唯一）
        tid = np.argmin(np.linalg.norm(X[None, :, :] - xf[:, None, :], axis=2),
                        axis=1).astype(np.int64)
        z, tag = Zt[tid], T[tid]
        bits = np.einsum('pnc,bc->bpn', c.probe, z) > 0
        pw = 1 << np.arange(c.n_bits, dtype=np.int64)
        j = ((bits * pw).sum(-1) % S).astype(np.int64)          # (B,P)
        ntables = T.shape[0]

        def btg(ids):
            return Text[np.where(ids == 255, ntables, ids)]

        def bchk(a, b, gain):
            sim = (a * b).sum(-1) / math.sqrt(TD)
            return 1.0 / (1.0 + np.exp(-gain * (sim - c.check_bias)))

        v, tt, pt = st['v'], st['t'], st['pt']
        occ, freq = _unpack(st['occ']), _unpack(st['freq'])
        # 读：多探针 gather + 逐槽校验门
        outs = np.zeros((nb, CD), np.float32)
        hits = []
        for p in range(self.P):
            jj = j[:, p]
            chk = bchk(btg(tt[idx, jj]), tag, self.main.gain) * occ[idx, jj]
            hits.append(chk)
            outs += chk[:, None] * Zt[v[idx, jj].astype(np.int64)]
        den = np.maximum(1.0, np.stack([(h > 0.5) for h in hits], 1)
                              .sum(1))[:, None]
        r = (outs / den) @ c.val_proj
        # sgc_blend 主干（inject_gate=none / dual_proj=False / theta_scale=1）
        y1, y2 = st['sgc'][:, 0], st['sgc'][:, 1]
        a = (2 * c.rho * np.cos(c.theta * self.main.theta_scale))[None, :, None]
        b = (-(c.rho ** 2))[None, :, None]
        yn = a * y1 + b * y2 + xf[:, None, :]
        st['sgc'] = np.stack([yn, y1], 1)
        r_sgc = (c.coef[None] * yn).sum(1) / math.sqrt(M)
        r = r + self.main.sgc_blend * r_sgc
        # 写：键取前驱桶号；严格校验门 + 高频碰撞槽选择性淘汰
        nv, nt = v.copy(), tt.copy()
        nocc, nfreq = occ.copy(), freq.copy()
        prev_tag = btg(pt)
        for p in range(self.P):
            jj = st['pj'][:, p].astype(np.int64)
            o = nocc[idx, jj]
            same = (o > 0) & (bchk(btg(nt[idx, jj]), prev_tag,
                                   self.main.gain) > 0.5)
            empty = o == 0
            hi = (o > 0) & (~same) & (nfreq[idx, jj] > 0)
            nv[idx, jj] = np.where(empty | hi, tid.astype(np.uint8),
                                   nv[idx, jj])
            nt[idx, jj] = np.where(empty | hi, pt, nt[idx, jj])
            nocc[idx, jj] = np.where(empty, 1, nocc[idx, jj])
            nfreq[idx, jj] = np.where(empty, 0,
                                      np.where(same, 1,
                                               np.where(hi, 0,
                                                        nfreq[idx, jj] + 1)))
        st['v'], st['t'] = nv, nt
        st['occ'], st['freq'] = _pack(nocc), _pack(nfreq)
        st['pj'] = j[:, :self.P].astype(np.uint8)
        st['pt'] = tid.astype(np.uint8)
        # 极点基组（zero_pole 档不常驻 rho=0 行，step 内重组同形缓冲）
        if self.main.pole_bank_gain > 0:
            rho = np.array(L.POLE_BANK, np.float32)[None, :, None]
            if self.zero_pole:
                st['pb'] = rho[:, 1:] * st['pb'] + (1 - rho[:, 1:]) * xf[:, None, :]
                pb_full = np.concatenate([X[tid][:, None, :], st['pb']], 1)
            else:
                st['pb'] = rho * st['pb'] + (1 - rho) * xf[:, None, :]
                pb_full = st['pb']
            ww = (np.arange(len(L.POLE_BANK), dtype=np.float32) + 1.0) ** -0.5
            ww /= ww.sum()
            r = r + self.main.pole_bank_gain * (ww[None, :, None] * pb_full).sum(1)
        # 局部卷积读出（lbuf 存 uint8 id，冻结表反查）
        if self.local_k:
            wl = np.array([self.main.local_decay ** k
                           for k in range(self.local_k)], np.float32)
            wl /= wl.sum()
            sel = np.where(st['lbuf'] == 255, X.shape[0],
                           st['lbuf']).astype(np.int64)
            r_local = (wl[None, :, None] * Xext[sel]).sum(1)
            st['lbuf'] = np.roll(st['lbuf'], 1, axis=1)
            st['lbuf'][:, 0] = tid.astype(np.uint8)
            r = r + self.main.local_gain * r_local
        return r, st

    def state_bytes(self, nb):
        return self.main.state_bytes() * nb
