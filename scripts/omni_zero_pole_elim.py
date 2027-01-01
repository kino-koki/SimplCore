#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""零极点恒等消去：pole bank 中 rho=0 的一行是冗余常驻状态。

构造期事实：POLE_BANK=(0, 0.5, 0.9, 0.99)，递推
    pb[p] = rho[p]*pb[p] + (1-rho[p])*xf
在 rho[0]=0 时逐位退化为 pb[0] == xf，而本档输入 xf 已由 `tid`
（uint8，存于 st['pt']）精确反查冻结表 X[tid]。故该 32 个 float32
可完全消去，readout 中 w[0]*pb[0] 以 w[0]*X[tid] 原地替代：
0*pb + 1*xf 与 w[0]*xf 均为 IEEE-754 逐位恒等，不改判据、不改算子。

缺省行为不变：本档是独立可选研究实现，不修改 OmniSGC / Lever3MainArm。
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

B = O.B


class ZeroPoleMainArm(V3.Lever3MainArm):
    """与 Lever3MainArm 逐位等价，但状态不含 rho=0 的 pole bank 行。"""

    def init(self):
        st = super().init()
        if self.pole_bank_gain > 0 and st.get('pb') is not None:
            # 删去 rho=0 行：pb 由 (len(POLE_BANK), D) 变为 (len-1, D)
            st['pb'] = st['pb'][1:].copy()
        return st

    def step(self, st, xf, codec):
        X, Z, T, Xext, Text = self._tables(codec)
        tg = lambda i: Text[T.shape[0] if int(i) == 255 else int(i)]
        tid = V3.tid_exact(X, xf)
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
            rho = np.array(L.POLE_BANK, np.float32)[1:, None]   # 仅 rho>0 的行
            st["pb"] = rho * st["pb"] + (1.0 - rho) * xf[None, :]
            w = (np.arange(len(L.POLE_BANK), dtype=np.float32) + 1.0) ** -0.5
            w /= (w.sum() + 1e-9)
            # rho=0 行恒等于 xf = X[tid]：用冻结表反查在 step 内重组为
            # 同形 (4,D) 临时缓冲（非逐 token 常驻状态），保持与原实现
            # 完全相同的加权求和顺序 ⇒ readout 严格逐位相同。
            pb_full = np.vstack([X[tid][None, :], st["pb"]])
            r = r + self.pole_bank_gain * (w[:, None] * pb_full).sum(0)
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
        return (2 * L.M * L.D * 4 + (len(L.POLE_BANK) - 1) * L.D * 4
                + 2 * B2.NBYTES + self.P + 1 + 2 * L.S
                + (self.local_kernel if self.local_kernel else 0))


def zero_pole_fold(u_gain=0.1, fold_probe=0.02, recall=False):
    a = V3.lever3_fold(u_gain=u_gain, fold_probe=fold_probe, recall=recall)
    old = a.main
    kw = dict(gain=12.0, theta=2.0, read_probes=(2 if recall else 4),
              sgc_blend=0.0 if recall else 0.1, local_kernel=0 if recall else 4,
              local_decay=0.5, local_gain=0.0 if recall else 4.0,
              pole_bank_gain=0.0 if recall else 24.0, u_gain=u_gain)
    a.main = ZeroPoleMainArm(**kw)
    a._cache = {}
    return a
