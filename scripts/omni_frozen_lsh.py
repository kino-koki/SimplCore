#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V10 冻结 LSH 桶号表：第二处恒等冗余的消除。

V9 恒等式：tid ≡ token id，z = Z[tid]，codec.probe 冻结。
故 LSH 桶号 j 只依赖 tid，可构造期预计算 J ∈ uint8^(V,P)，
step 内 j = J[tid] 一次查表替代 4 次 matmul + bit 打包 + 取模。

不新增常驻状态键，只新增构造期冻结表 J（V=96, P=4 ⇒ 384 B，不计
state_bytes）；其余递推、写规则、极点基组、局部卷积、求和顺序逐式不变。

见 docs/OMNI_FROZEN_LSH_PREREG.md（产物前预注册 G1~G6）。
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
import omni_zero_pole_elim as Z
import omni_tid_identity as TI

B = O.B


def frozen_bucket_table(codec, Zt, S=L.S):
    """构造期预计算 J[t] = 旧路径逐步算出的 LSH 桶号。

    与 `omni_unknown_lever_v3.Lever3MainArm.step` 完全相同的写法
    `stack([p @ z for p in codec.probe])`，保证逐位一致。
    """
    pw = 1 << np.arange(codec.n_bits, dtype=np.int64)
    J = np.stack([
        ((np.stack([p @ z for p in codec.probe]) > 0).astype(np.int64)
         * pw).sum(-1) % S
        for z in Zt]).astype(np.uint8)
    return J


class FrozenLshMainArm(TI.TidIdentityMainArm):
    """与 TidIdentityMainArm 逐位等价，但 LSH 桶号由冻结表查得。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._jt = {}

    def _jtable(self, codec):
        if codec not in self._jt:
            self._jt[codec] = frozen_bucket_table(codec, self._tables(codec)[1])
        return self._jt[codec]

    def frozen_table_bytes(self, codec):
        return int(self._jtable(codec).nbytes)

    def init(self):
        return super().init()

    def step_id(self, st, tid, codec):
        X, Zt, T, Xext, Text = self._tables(codec)
        J = self._jtable(codec)
        xf = X[tid]
        tg = lambda i: Text[T.shape[0] if int(i) == 255 else int(i)]
        z, tag = Zt[tid], T[tid]
        j = J[tid].astype(np.int64)          # 冻结桶号表，替代 4 次 matmul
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


def frozen_fold(zero_pole=True, u_gain=0.1, fold_probe=0.02, recall=False):
    """构造带 step_id 快路径的 fold arm（与 tid_fold 同接口）。"""
    base = TI.tid_fold(zero_pole=zero_pole, u_gain=u_gain,
                       fold_probe=fold_probe, recall=recall)
    kw = dict(gain=12.0, theta=2.0, read_probes=(2 if recall else 4),
              sgc_blend=0.0 if recall else 0.1, local_kernel=0 if recall else 4,
              local_decay=0.5, local_gain=0.0 if recall else 4.0,
              pole_bank_gain=0.0 if recall else 24.0, u_gain=u_gain,
              zero_pole=zero_pole)
    base.main = FrozenLshMainArm(**kw)
    base._cache = {}

    def step_id(st, t, codec):
        c, _ = base._folded(codec)
        return base.main.step_id(st, int(t), c)
    base.step_id = step_id
    return base
