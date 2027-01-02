#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V9 恒等反查消除：token id 即 tid，xf 由冻结表 X[t] 直接查得。

恒等式引理（docs/OMNI_TID_IDENTITY_PREREG.md §1）：
    xf = E[t]*(1+u_gain*w) = X[t]，tid_exact(X, xf) ≡ t
故每步对 (V,D) 码本的距离计算 + argmin 是结构性冗余。本档以 token id
为输入，xf = X[t]、tid = t；其余递推、写规则、极点基组、局部卷积、
求和顺序与 `omni_unknown_lever_v3.Lever3MainArm` /
`omni_zero_pole_elim.ZeroPoleMainArm` 逐式不变。

不新增状态键、不新增冻结表、不改任何算子；独立可选研究实现。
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
import omni_zero_pole_elim as Z

B = O.B


class TidIdentityMainArm(Z.ZeroPoleMainArm):
    """与 ZeroPole / Lever3 逐位等价，但输入是 token id 而非 xf 向量。

    zero_pole=False 时保留 rho=0 极点行（对应 lever3 2857 B 档）；
    zero_pole=True 时消去该行（对应 zero-pole 2729 B 档）。
    """

    def __init__(self, *args, zero_pole=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.zero_pole = bool(zero_pole)

    def _tables(self, codec):
        return super()._tables(codec)

    def init(self):
        st = super().init()
        if not self.zero_pole and self.pole_bank_gain > 0:
            # 恢复 rho=0 行（与 Lever3MainArm 同形），逐位等价要求同形递推；
            # recall 档 pole_bank_gain=0 时 pb 为 None，不做形状调整
            st['pb'] = np.vstack([np.zeros((1, L.D), np.float32), st['pb']])
        return st

    def step(self, st, xf, codec):
        """兼容既有 `FoldedOmniArm.step(st, x, codec)` 接口（质量台架用）。

        此处仍走一次 `tid_exact` 反查，故**不是加速路径**；加速路径是
        `step_id`。因 `tid_exact ≡ t` 已由 I1 证明，两条路径逐位等价，
        仅用于让 `O.run_cell` / `O.features` 等既有台架无需改动即可核验 I3。
        """
        X, _, _, _, _ = self._tables(codec)
        return self.step_id(st, V3.tid_exact(X, xf), codec)

    def step_id(self, st, tid, codec):
        """以 token id 为输入；返回 (readout, 新状态)。"""
        X, Zt, T, Xext, Text = self._tables(codec)
        xf = X[tid]                              # 恒等式：与 x*(1+u*w) 逐位相同
        tg = lambda i: Text[T.shape[0] if int(i) == 255 else int(i)]
        z, tag = Zt[tid], T[tid]
        bits = (np.stack([p @ z for p in codec.probe]) > 0).astype(np.int64)
        pw = 1 << np.arange(codec.n_bits, dtype=np.int64)
        j = (bits * pw).sum(-1) % L.S
        outs = np.zeros(L.CD, np.float32); hits = []
        for p in range(self.P):
            jj = j[p]
            occ = B2.bget(st['occ'], jj)
            chk = codec.chk(tg(st['t'][jj]), tag, self.gain) * occ
            hits.append(chk); outs += chk * Zt[int(st['v'][jj])]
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
            if self.zero_pole:
                rho = np.array(L.POLE_BANK, np.float32)[1:, None]
                st["pb"] = rho * st["pb"] + (1.0 - rho) * xf[None, :]
                pb_full = np.vstack([xf[None, :], st["pb"]])
            else:
                rho = np.array(L.POLE_BANK, np.float32)[:, None]
                st["pb"] = rho * st["pb"] + (1.0 - rho) * xf[None, :]
                pb_full = st["pb"]
            w = (np.arange(len(L.POLE_BANK), dtype=np.float32) + 1.0) ** -0.5
            w /= (w.sum() + 1e-9)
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
        npoles = len(L.POLE_BANK) - (1 if self.zero_pole else 0)
        return (2 * L.M * L.D * 4 + npoles * L.D * 4
                + 2 * B2.NBYTES + self.P + 1 + 2 * L.S
                + (self.local_kernel if self.local_kernel else 0))


def tid_fold(zero_pole=True, u_gain=0.1, fold_probe=0.02, recall=False):
    """构造带 step_id 的 fold arm，复用 V3/Z 的 _folded 与 codec 增益。"""
    base = (Z.zero_pole_fold(u_gain=u_gain, fold_probe=fold_probe, recall=recall)
            if zero_pole else
            V3.lever3_fold(u_gain=u_gain, fold_probe=fold_probe, recall=recall))
    kw = dict(gain=12.0, theta=2.0, read_probes=(2 if recall else 4),
              sgc_blend=0.0 if recall else 0.1, local_kernel=0 if recall else 4,
              local_decay=0.5, local_gain=0.0 if recall else 4.0,
              pole_bank_gain=0.0 if recall else 24.0, u_gain=u_gain,
              zero_pole=zero_pole)
    base.main = TidIdentityMainArm(**kw)
    base._cache = {}
    # fold arm 需要一个以 token id 为入口的 step；保留原 step 供对偶/质量台架用
    def step_id(st, t, codec):
        # 与 FoldedOmniArm.step 同口径：先取折叠后的 codec（含 _lever_w
        # 与构造期折入的 coef / probe），再交给 main
        c, _ = base._folded(codec)
        return base.main.step_id(st, int(t), c)
    base.step_id = step_id
    return base
