#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""未知杠杆 V2：L-A′ tag 码本化 + L-B token-id 码本化。

V1 的 `t=f(v)` 假设已被证伪（见 OMNI_UNKNOWN_LEVER_PREREG_V2.md）。
V2 不删除 t，而是把 v/t/pt/lbuf 全部码本化为 uint8 token id。
构造规则与判据产物前固定。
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


def frozen_codebooks(codec):
    """Z=(V,CD), T=(V,TD)，均为冻结参数，不计入常驻状态。"""
    Z = (codec.E @ codec.val_proj.T).astype(np.float32)
    q = np.tanh(Z @ codec.tag_proj.T).astype(np.float32)
    T = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)
    return Z.astype(np.float32), T.astype(np.float32)


def tid_of(codec, x):
    return int(np.argmax(codec.E @ x))


class Lever2MainArm(B2.Bitpack2MainArm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._cb = {}

    def _codes(self, codec):
        if codec not in self._cb:
            self._cb[codec] = frozen_codebooks(codec)
        return self._cb[codec]

    def init(self):
        st = super().init()          # occ/freq 位图、pj、pt、sgc、lbuf、pb、v、t
        st['v'] = np.zeros(L.S, np.uint8)
        st['t'] = np.zeros(L.S, np.uint8)
        st['pt'] = np.uint8(0)       # 上一步 token id
        st['pj'] = np.zeros(self.P, np.uint8)
        st['lbuf'] = (np.zeros(self.local_kernel, np.uint8)
                      if self.local_kernel else None)
        return st

    def step(self, st, x, codec):
        Z, T = self._codes(codec)
        tid = tid_of(codec, x)
        z = Z[tid]
        tag = T[tid]
        j = None
        # 复刻 codec.codes 的 LSH 桶号（bitcode % S）
        bits = (np.stack([p @ z for p in codec.probe]) > 0).astype(np.int64)
        pw = 1 << np.arange(codec.n_bits, dtype=np.int64)
        j = (bits * pw).sum(-1) % L.S
        outs = np.zeros(L.CD, np.float32); hits = []
        for p in range(self.P):
            jj = j[p]
            occ = B2.bget(st['occ'], jj)
            chk = (codec.chk(T[int(st['t'][jj])], tag, self.gain) * occ)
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
                u = (1.0 - rb)[:, None] * x[None, :]
            elif self.inject_gate == "one_minus_rho":
                u = x * (1.0 - np.mean(rb))
            elif self.inject_gate == "content":
                u = x * (1.0 / (1.0 + np.exp(-(codec.Wgate @ x).mean())))
            else:
                u = x
            yn = a * y1 + b * y2 + (u if u.ndim == 2 else u[None, :])
            st["sgc"] = np.stack([yn, y1])
            r_sgc = (codec.coef * yn).sum(0) / math.sqrt(L.M)
            if self.dual_proj:
                r = np.concatenate([codec.mix_a @ r, codec.mix_b @ r_sgc])
            else:
                r = r + self.sgc_blend * r_sgc
        prev_tag = T[int(st['pt'])]
        for p in range(self.P):
            jj = int(st["pj"][p])
            occ, freq = B2.bget(st['occ'], jj), B2.bget(st['freq'], jj)
            same = (occ and codec.chk(T[int(st['t'][jj])], prev_tag,
                                      self.gain) > 0.5)
            if not occ:
                st["v"][jj] = tid
                st["t"][jj] = st['pt']       # 写入时刻的前驱 tag id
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
            st["pb"] = rho * st["pb"] + (1.0 - rho) * x[None, :]
            w = (np.arange(len(L.POLE_BANK), dtype=np.float32) + 1.0) ** -0.5
            w /= (w.sum() + 1e-9)
            r = r + self.pole_bank_gain * (w[:, None] * st["pb"]).sum(0)
        if self.local_kernel:
            w = np.array([self.local_decay ** k
                          for k in range(self.local_kernel)], np.float32)
            w /= (w.sum() + 1e-9)
            r_local = (w[:, None] * np.stack(
                [codec.E[int(st['lbuf'][k])] for k in range(self.local_kernel)])
            ).sum(0)
            st['lbuf'] = np.roll(st['lbuf'], 1)
            st['lbuf'][0] = tid
            r = r + self.local_gain * r_local
        return r, st

    def state_bytes(self):
        return (2 * L.M * L.D * 4 + len(L.POLE_BANK) * L.D * 4
                + 2 * B2.NBYTES + self.P + 1 + 2 * L.S
                + (self.local_kernel if self.local_kernel else 0))


def lever2_fold(u_gain=0.1, fold_probe=0.02, recall=False):
    a = O.FoldedOmniArm(u_gain=u_gain, fold_probe=fold_probe,
                        fold_spec=0.0)
    if recall:
        a.main = Lever2MainArm(gain=12.0, theta=2.0, read_probes=2,
                               sgc_blend=0.0, local_kernel=0,
                               local_decay=0.5, local_gain=0.0,
                               pole_bank_gain=0.0)
    else:
        a.main = Lever2MainArm(
            gain=12.0, theta=2.0, read_probes=4, sgc_blend=0.1,
            local_kernel=4, local_decay=0.5, local_gain=4.0,
            pole_bank_gain=24.0)
    a._cache = {}
    return a
