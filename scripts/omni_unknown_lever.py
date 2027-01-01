#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""未知杠杆实现：L-A 派生状态消除 + L-B token-id 码本化。

不按结果挑档；构造规则见 `docs/OMNI_UNKNOWN_LEVER_PREREG.md`。
质量台架只把臂实现作为唯一变量，冻结 codec 与既有产物完全相同。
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


def frozen_codebook(codec):
    """Z[i] = val_proj @ E[i]，冻结参数（与 val_proj/probe/coef 同族）。"""
    return (codec.E @ codec.val_proj.T).astype(np.float32)  # (V, CD)


def tag_from_z(codec, z):
    q = np.tanh(codec.tag_proj @ z)
    return q / (np.linalg.norm(q) + 1e-9)


class LeverMainArm(B2.Bitpack2MainArm):
    """t 现算、v/lbuf 存 uint8 token id；算子语义逐位不变。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._cb = {}

    def _Z(self, codec):
        if codec not in self._cb:
            self._cb[codec] = frozen_codebook(codec)
        return self._cb[codec]

    def _tid(self, codec, x):
        """从 x 反查 token id（x 必为 E[i] 的单位向量）。"""
        return int(np.argmax(codec.E @ x))

    def init(self):
        st = super().init()
        st["v"] = np.zeros(L.S, np.uint8)          # token id
        st["lbuf"] = (np.zeros(self.local_kernel, np.uint8)
                      if self.local_kernel else None)
        del st["t"]                                # L-A：派生状态消除
        return st

    def step(self, st, x, codec):
        Z = self._Z(codec)
        tid = self._tid(codec, x)
        z = Z[tid]
        j, tag, _ = codec.codes(x, gain=self.gain)
        outs = np.zeros(L.CD, np.float32); hits = []
        for p in range(self.P):
            jj = j[p]
            t_jj = tag_from_z(codec, Z[int(st['v'][jj])]) if B2.bget(
                st['occ'], jj) else np.zeros(L.TD, np.float32)
            chk = codec.chk(t_jj, tag, self.gain) * float(B2.bget(st['occ'], jj))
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
        for p in range(self.P):
            jj = int(st["pj"][p])
            occ = B2.bget(st['occ'], jj)
            freq = B2.bget(st['freq'], jj)
            t_jj = tag_from_z(codec, Z[int(st['v'][jj])]) if occ else None
            same = (occ and codec.chk(t_jj, st["pt"], self.gain) > 0.5)
            if not occ:
                st["v"][jj] = tid
                B2.bset1(st['occ'], jj); B2.bset0(st['freq'], jj)
            elif same:
                B2.bset1(st['freq'], jj)
            elif freq:
                st["v"][jj] = tid
                B2.bset0(st['freq'], jj)
            else:
                B2.bset1(st['freq'], jj)
        st["pj"], st["pt"] = j[:self.P].astype(np.uint8), tag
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
        # occ/freq 双位图、pj、pt、sgc、pb 与双位图档同口径；
        # v=S uint8、lbuf=K uint8（存 id）、t 不再存
        base = (2 * L.M * L.D * 4 + len(L.POLE_BANK) * L.D * 4
                + L.TD * 4 + 2 * B2.NBYTES + 4)
        return base + L.S + (self.local_kernel if self.local_kernel else 0)


def lever_fold(u_gain=0.1, fold_probe=0.02, recall=False):
    a = O.FoldedOmniArm(u_gain=u_gain, fold_probe=fold_probe,
                        fold_spec=0.0)
    if recall:
        a.main = LeverMainArm(gain=12.0, theta=2.0, read_probes=2,
                              sgc_blend=0.0, local_kernel=0,
                              local_decay=0.5, local_gain=0.0,
                              pole_bank_gain=0.0)
    else:
        a.main = LeverMainArm(
            gain=12.0, theta=2.0, read_probes=4, sgc_blend=0.1,
            local_kernel=4, local_decay=0.5, local_gain=4.0,
            pole_bank_gain=24.0)
    a._cache = {}
    return a
