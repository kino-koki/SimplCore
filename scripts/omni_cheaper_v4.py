#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""继续便宜 V4：L-C 冻结表派生化（零增量）+ L-D 连续状态半精度（可选）。

构造规则与判据见 docs/OMNI_UNKNOWN_LEVER_PREREG_V4.md（产物前固定）。
关键：Z/T/X/零哨兵全部现算不缓存 ⇒ 新增常驻冻结表 0 B。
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
SENT = 255
F16 = False


def derived(codec, g, idx):
    """现算 Z[idx]/T[idx]；idx=SENT 返回零向量（哨兵）。"""
    if int(idx) == SENT:
        return (np.zeros(L.CD, np.float32), np.zeros(L.TD, np.float32))
    x = (codec.E[int(idx)] * g).astype(np.float32)
    z = codec.val_proj @ x
    q = np.tanh(codec.tag_proj @ z)
    t = q / (np.linalg.norm(q) + 1e-9)
    return z.astype(np.float32), t.astype(np.float32)


class CheaperMainArm(B2.Bitpack2MainArm):
    def __init__(self, *args, u_gain=0.1, half=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.u_gain = float(u_gain)
        self.half = bool(half)
        self._dt = 'float16' if half else 'float32'

    def init(self):
        st = super().init()
        st['v'] = np.zeros(L.S, np.uint8)
        st['t'] = np.zeros(L.S, np.uint8)
        st['pt'] = np.uint8(SENT)
        st['pj'] = np.zeros(self.P, np.uint8)
        st['lbuf'] = (np.full(self.local_kernel, SENT, np.uint8)
                      if self.local_kernel else None)
        st['sgc'] = np.zeros((2, L.M, L.D), np.dtype(self._dt))
        if self.pole_bank_gain > 0:
            st['pb'] = np.zeros((len(L.POLE_BANK), L.D),
                                np.dtype(self._dt))
        return st

    def step(self, st, xf, codec):
        g = (1.0 + self.u_gain * codec._lever_w).astype(np.float32)
        # L-C: tid 反查不缓存 X
        tid = int(np.argmax(codec.E @ (xf / g)))
        z = codec.val_proj @ xf                  # 与 codec.codes(xf) 同式
        q = np.tanh(codec.tag_proj @ z)
        tag = (q / (np.linalg.norm(q) + 1e-9)).astype(np.float32)
        bits = (np.stack([p @ z for p in codec.probe]) > 0).astype(np.int64)
        pw = 1 << np.arange(codec.n_bits, dtype=np.int64)
        j = (bits * pw).sum(-1) % L.S
        outs = np.zeros(L.CD, np.float32); hits = []
        for p in range(self.P):
            jj = j[p]
            occ = B2.bget(st['occ'], jj)
            _, t_jj = derived(codec, g, st['t'][jj])
            chk = codec.chk(t_jj, tag, self.gain) * occ
            hits.append(chk)
            zv, _ = derived(codec, g, st['v'][jj])
            outs += chk * zv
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
        _, prev_tag = derived(codec, g, st['pt'])
        for p in range(self.P):
            jj = int(st['pj'][p])
            occ, freq = B2.bget(st['occ'], jj), B2.bget(st['freq'], jj)
            _, t_jj = derived(codec, g, st['t'][jj])
            same = (occ and codec.chk(t_jj, prev_tag, self.gain) > 0.5)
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
            w = np.array([self.local_decay ** k
                          for k in range(self.local_kernel)], np.float32)
            w /= (w.sum() + 1e-9)
            rows = []
            for k in range(self.local_kernel):
                idx = int(st['lbuf'][k])
                rows.append(np.zeros(L.D, np.float32) if idx == SENT
                            else (codec.E[idx] * g).astype(np.float32))
            r_local = (w[:, None] * np.stack(rows)).sum(0)
            st['lbuf'] = np.roll(st['lbuf'], 1)
            st['lbuf'][0] = tid
            r = r + self.local_gain * r_local
        return r, st

    def state_bytes(self):
        dt = 2 if self.half else 4
        return (2 * L.M * L.D * dt
                + (len(L.POLE_BANK) * L.D * dt if self.pole_bank_gain > 0 else 0)
                + 2 * B2.NBYTES + self.P + 1 + 2 * L.S
                + (self.local_kernel if self.local_kernel else 0))


def cheaper_fold(u_gain=0.1, fold_probe=0.02, recall=False, half=False):
    a = O.FoldedOmniArm(u_gain=u_gain, fold_probe=fold_probe,
                        fold_spec=0.0)
    if recall:
        a.main = CheaperMainArm(gain=12.0, theta=2.0, read_probes=2,
                                sgc_blend=0.0, local_kernel=0,
                                local_decay=0.5, local_gain=0.0,
                                pole_bank_gain=0.0, u_gain=u_gain, half=half)
    else:
        a.main = CheaperMainArm(
            gain=12.0, theta=2.0, read_probes=4, sgc_blend=0.1,
            local_kernel=4, local_decay=0.5, local_gain=4.0,
            pole_bank_gain=24.0, u_gain=u_gain, half=half)
    orig = a._folded
    def folded(codec):
        c, w = orig(codec)
        c._lever_w = w
        return c, w
    a._folded = folded
    a._cache = {}
    return a
