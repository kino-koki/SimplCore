#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V5 缓存预算扫描：质量-价格平衡的实测臂。

构造规则见 docs/OMNI_BALANCE_PREREG_V5.md（产物前固定，不按结果挑档）。
缓存前 k 行 Z/T（id 升序），命中查表、其余现算 ⇒ 逐位等价。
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
import omni_cheaper_v4 as C4

B = O.B
SENT = 255
ROW_BYTES = (L.CD + L.TD) * 4      # 96 B / 行


def cache_rows(codec, g, k):
    """CZ=(k,CD), CT=(k,TD)；由既有冻结量确定性派生。"""
    Z = np.stack([codec.val_proj @ (codec.E[i] * g)
                  for i in range(k)]).astype(np.float32) if k else None
    if k:
        q = np.stack([np.tanh(codec.tag_proj @ Z[i])
                      for i in range(k)]).astype(np.float32)
        T = np.stack([q[i] / (np.linalg.norm(q[i]) + 1e-9)
                      for i in range(k)]).astype(np.float32)
    else:
        T = None
    return Z, T


class BalanceArm(C4.CheaperMainArm):
    def __init__(self, *args, cache_k=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.cache_k = int(cache_k)
        self._c = {}

    def _cache(self, codec, g):
        key = (id(codec), self.cache_k)
        if key not in self._c:
            self._c[key] = cache_rows(codec, g, self.cache_k)
        return self._c[key]

    def step(self, st, xf, codec):
        g = (1.0 + self.u_gain * codec._lever_w).astype(np.float32)
        CZ, CT = self._cache(codec, g)
        k = self.cache_k
        def dz(idx):
            i = int(idx)
            if i == SENT:
                return np.zeros(L.CD, np.float32)
            if i < k:
                return CZ[i]
            return (codec.val_proj @ (codec.E[i] * g)).astype(np.float32)
        def dt(idx):
            i = int(idx)
            if i == SENT:
                return np.zeros(L.TD, np.float32)
            if i < k:
                return CT[i]
            z = dz(i)
            q = np.tanh(codec.tag_proj @ z)
            return (q / (np.linalg.norm(q) + 1e-9)).astype(np.float32)

        tid = int(np.argmax(codec.E @ (xf / g)))
        z = codec.val_proj @ xf
        q = np.tanh(codec.tag_proj @ z)
        tag = (q / (np.linalg.norm(q) + 1e-9)).astype(np.float32)
        bits = (np.stack([p @ z for p in codec.probe]) > 0).astype(np.int64)
        pw = 1 << np.arange(codec.n_bits, dtype=np.int64)
        j = (bits * pw).sum(-1) % L.S
        outs = np.zeros(L.CD, np.float32); hits = []
        for p in range(self.P):
            jj = j[p]
            occ = B2.bget(st['occ'], jj)
            chk = codec.chk(dt(st['t'][jj]), tag, self.gain) * occ
            hits.append(chk); outs += chk * dz(st['v'][jj])
        den = max(1.0, sum(1 for h in hits if h > 0.5))
        r = codec.val_proj.T @ (outs / den)
        if self.sgc_blend > 0:
            y1 = st['sgc'][0].astype(np.float32)
            y2 = st['sgc'][1].astype(np.float32)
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
            st['sgc'] = np.stack([yn, y1]).astype(np.dtype(self._dt))
            r_sgc = (codec.coef * yn).sum(0) / math.sqrt(L.M)
            if self.dual_proj:
                r = np.concatenate([codec.mix_a @ r, codec.mix_b @ r_sgc])
            else:
                r = r + self.sgc_blend * r_sgc
        prev_tag = dt(st['pt'])
        for p in range(self.P):
            jj = int(st['pj'][p])
            occ, freq = B2.bget(st['occ'], jj), B2.bget(st['freq'], jj)
            same = (occ and codec.chk(dt(st['t'][jj]), prev_tag,
                                      self.gain) > 0.5)
            if not occ:
                st['v'][jj] = tid
                st['t'][jj] = st['pt']
                B2.bset1(st['occ'], jj); B2.bset0(st['freq'], jj)
            elif same:
                B2.bset1(st['freq'], jj)
            elif freq:
                st['v'][jj] = tid
                st['t'][jj] = st['pt']
                B2.bset0(st['freq'], jj)
            else:
                B2.bset1(st['freq'], jj)
        st['pj'] = j[:self.P].astype(np.uint8)
        st['pt'] = np.uint8(tid)
        if self.pole_bank_gain > 0:
            rho = np.array(L.POLE_BANK, np.float32)[:, None]
            pb32 = st['pb'].astype(np.float32)
            pb32 = rho * pb32 + (1.0 - rho) * xf[None, :]
            st['pb'] = pb32.astype(np.dtype(self._dt))
            w = (np.arange(len(L.POLE_BANK), dtype=np.float32) + 1.0) ** -0.5
            w /= (w.sum() + 1e-9)
            r = r + self.pole_bank_gain * (w[:, None] * pb32).sum(0)
        if self.local_kernel:
            w = np.array([self.local_decay ** kk
                          for kk in range(self.local_kernel)], np.float32)
            w /= (w.sum() + 1e-9)
            rows = []
            for kk in range(self.local_kernel):
                idx = int(st['lbuf'][kk])
                rows.append(np.zeros(L.D, np.float32) if idx == SENT
                            else (codec.E[idx] * g).astype(np.float32))
            r_local = (w[:, None] * np.stack(rows)).sum(0)
            st['lbuf'] = np.roll(st['lbuf'], 1)
            st['lbuf'][0] = tid
            r = r + self.local_gain * r_local
        return r, st


def balance_fold(cache_k=0, u_gain=0.1, fold_probe=0.02, recall=False):
    a = O.FoldedOmniArm(u_gain=u_gain, fold_probe=fold_probe,
                        fold_spec=0.0)
    if recall:
        a.main = BalanceArm(gain=12.0, theta=2.0, read_probes=2,
                            sgc_blend=0.0, local_kernel=0,
                            local_decay=0.5, local_gain=0.0,
                            pole_bank_gain=0.0, u_gain=u_gain,
                            cache_k=cache_k)
    else:
        a.main = BalanceArm(
            gain=12.0, theta=2.0, read_probes=4, sgc_blend=0.1,
            local_kernel=4, local_decay=0.5, local_gain=4.0,
            pole_bank_gain=24.0, u_gain=u_gain, cache_k=cache_k)
    orig = a._folded
    def folded(codec):
        c, w = orig(codec)
        c._lever_w = w
        return c, w
    a._folded = folded
    a._cache = {}
    return a
