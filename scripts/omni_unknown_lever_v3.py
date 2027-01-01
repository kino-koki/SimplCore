#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""未知杠杆 V3：码本对齐折叠后的实际输入 xf = E[i]*(1+u_gain*w)。

V1/V2 两次证伪见 OMNI_UNKNOWN_LEVER_PREREG_V3.md。判据 U1~U5 不变。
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

B = O.B


def effective_table(codec, u_gain, w):
    """X = E*(1+u_gain*w)；Z=X@val_proj.T；T=normalize(tanh(Z@tag_proj.T))。"""
    g = (1.0 + u_gain * w).astype(np.float32)
    X = (codec.E * g[None, :]).astype(np.float32)
    # 与 Codec.codes 完全相同的 matmul 形状/顺序（逐位等价要求）：
    # z = val_proj @ x、tag = normalize(tanh(tag_proj @ z))，逐行调用
    Z = np.stack([codec.val_proj @ X[i]
                  for i in range(X.shape[0])]).astype(np.float32)
    q = np.stack([np.tanh(codec.tag_proj @ Z[i])
                  for i in range(Z.shape[0])]).astype(np.float32)
    T = np.stack([q[i] / (np.linalg.norm(q[i]) + 1e-9)
                  for i in range(q.shape[0])]).astype(np.float32)
    Xext = np.vstack([X, np.zeros((1, X.shape[1]), np.float32)])
    Text = np.vstack([T, np.zeros((1, T.shape[1]), np.float32)])
    return X, Z, T, Xext, Text


def tid_exact(X, xf):
    return int(np.argmin(np.linalg.norm(X - xf[None, :], axis=1)))


class Lever3MainArm(B2.Bitpack2MainArm):
    def __init__(self, *args, u_gain=0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.u_gain = float(u_gain)
        self._cb = {}

    def _tables(self, codec):
        if codec not in self._cb:
            self._cb[codec] = effective_table(codec, self.u_gain,
                                              codec._lever_w)
        return self._cb[codec]

    def init(self):
        st = super().init()
        st['v'] = np.zeros(L.S, np.uint8)
        st['t'] = np.zeros(L.S, np.uint8)
        st['pt'] = np.uint8(255)          # 哨兵：前驱 tag 为零向量
        st['pj'] = np.zeros(self.P, np.uint8)
        # 空槽用哨兵 id = len(X)（对应零向量），不能当 id=0 的真实嵌入
        st['lbuf'] = (np.full(self.local_kernel, 255, np.uint8)
                      if self.local_kernel else None)
        return st

    def step(self, st, xf, codec):
        X, Z, T, Xext, Text = self._tables(codec)
        tg = lambda i: Text[T.shape[0] if int(i) == 255 else int(i)]
        tid = tid_exact(X, xf)
        z, tag = Z[tid], T[tid]
        bits = (np.stack([p @ z for p in codec.probe]) > 0).astype(np.int64)
        pw = 1 << np.arange(codec.n_bits, dtype=np.int64)
        j = (bits * pw).sum(-1) % L.S
        outs = np.zeros(L.CD, np.float32); hits = []
        for p in range(self.P):
            jj = j[p]
            occ = B2.bget(st['occ'], jj)
            chk = codec.chk(tg(st['t'][jj]), tag, self.gain) * occ
            hits.append(chk); outs += chk * Z[int(st['v'][jj])]
        den = max(1.0, sum(1 for h in hits if h > 0.5))
        r = codec.val_proj.T @ (outs / den)
        if self.sgc_blend > 0:
            y1, y2 = st["sgc"][0], st["sgc"][1]
            th = codec.theta * self.theta_scale
            a = (2 * codec.rho * np.cos(th))[:, None]
            b = (-(codec.rho ** 2))[:, None]
            rb = codec.rho
            if self.per_base_inject:
                u = (1.0 - rb)[:, None] * xf[None, :]
            elif self.inject_gate == "one_minus_rho":
                u = xf * (1.0 - np.mean(rb))
            elif self.inject_gate == "content":
                u = xf * (1.0 / (1.0 + np.exp(-(codec.Wgate @ xf).mean())))
            else:
                u = xf
            yn = a * y1 + b * y2 + (u if u.ndim == 2 else u[None, :])
            st["sgc"] = np.stack([yn, y1])
            r_sgc = (codec.coef * yn).sum(0) / math.sqrt(L.M)
            if self.dual_proj:
                r = np.concatenate([codec.mix_a @ r, codec.mix_b @ r_sgc])
            else:
                r = r + self.sgc_blend * r_sgc
        prev_tag = tg(st['pt'])
        for p in range(self.P):
            jj = int(st["pj"][p])
            occ, freq = B2.bget(st['occ'], jj), B2.bget(st['freq'], jj)
            same = (occ and codec.chk(tg(st['t'][jj]), prev_tag,
                                      self.gain) > 0.5)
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
            rho = np.array(L.POLE_BANK, np.float32)[:, None]
            st["pb"] = rho * st["pb"] + (1.0 - rho) * xf[None, :]
            w = (np.arange(len(L.POLE_BANK), dtype=np.float32) + 1.0) ** -0.5
            w /= (w.sum() + 1e-9)
            r = r + self.pole_bank_gain * (w[:, None] * st["pb"]).sum(0)
        if self.local_kernel:
            w = np.array([self.local_decay ** k
                          for k in range(self.local_kernel)], np.float32)
            w /= (w.sum() + 1e-9)
            r_local = (w[:, None] * np.stack(
                [Xext[X.shape[0] if int(st['lbuf'][k]) == 255
                      else int(st['lbuf'][k])]
                 for k in range(self.local_kernel)])
            ).sum(0)
            st['lbuf'] = np.roll(st['lbuf'], 1)
            st['lbuf'][0] = tid
            r = r + self.local_gain * r_local
        return r, st

    def state_bytes(self):
        return (2 * L.M * L.D * 4 + len(L.POLE_BANK) * L.D * 4
                + 2 * B2.NBYTES + self.P + 1 + 2 * L.S
                + (self.local_kernel if self.local_kernel else 0))


def lever3_fold(u_gain=0.1, fold_probe=0.02, recall=False):
    a = O.FoldedOmniArm(u_gain=u_gain, fold_probe=fold_probe,
                        fold_spec=0.0)
    if recall:
        a.main = Lever3MainArm(gain=12.0, theta=2.0, read_probes=2,
                               sgc_blend=0.0, local_kernel=0,
                               local_decay=0.5, local_gain=0.0,
                               pole_bank_gain=0.0, u_gain=u_gain)
    else:
        a.main = Lever3MainArm(
            gain=12.0, theta=2.0, read_probes=4, sgc_blend=0.1,
            local_kernel=4, local_decay=0.5, local_gain=4.0,
            pole_bank_gain=24.0, u_gain=u_gain)
    orig = a._folded
    def folded(codec):
        c, w = orig(codec)
        c._lever_w = w
        return c, w
    a._folded = folded
    a._cache = {}
    return a
