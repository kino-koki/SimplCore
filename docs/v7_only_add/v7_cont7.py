# -*- coding: utf-8 -*-
"""V7 继续·7：对继续·6「常数增益把 h_g 挤成负值」的直接对症修复 —— 增益解耦。

V7Decoupled   档 L：H + §1.1 第三项 local_read，独立可训标量 h_c
V7TripleGain  档 M：H + 完整 §1.1 建模台旋钮表，独立可训标量 h_c / h_p

    x3 = x3 + h_g·read_hash + h_c·loc [+ h_p·pole]

每个分量仍是「可训标量 × 固定维向量直接注入」，零新算子、零矩阵、
零新增状态；新增标量零初始化 ⇒ 全归零时与 FixedV7 逐位相同。
"""
from __future__ import annotations
import math
import numpy as np

import sys
sys.path[:0] = ['/data/workspace', '/data/workspace/SimplCore-main']
from numpy_lm import (_rms_forward, _rms_backward, _silu, _silu_grad)
from v7_cont5 import V7LSH, N_BITS, P_PROBE, TAG_DIM, SGC_BLEND
from v7_cont6 import (_local_read, _pole_read, LOCAL_K, LOCAL_GAIN,
                      POLE_RHO, POLE_GAIN)
from v7_cont4 import FREQ_THETA

# 旋钮表常数（跑前写死，不训练不网格搜）
EXTRA_L = ('h_c',)
EXTRA_M = ('h_c', 'h_p')


class V7Decoupled(V7LSH):
    """档 L：H 的哈希读出 + local_read，两个独立可训标量增益。"""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        for l in range(self.n_layers):
            for nm in self._extra_names():
                self.P[f"L{l}.{nm}"] = np.array(0.0)   # 零初始化 ⇒ 缺省逐位不变
        self.G = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.cache = None

    def _extra_names(self):
        return EXTRA_L

    def _gain_keys(self):
        """[(参数名后缀, cache 中该分量的键)]"""
        return [("h_c", "c_local")]

    def added_params(self):
        return int(self.n_layers * (1 + len(self._extra_names())))

    # ------------------------------------------------------------- 三分量读出
    def _parts(self, tok, table):
        """(read_hash, loc, pole, (jqp,vq,cntq))；loc/pole 已含常数增益与 den。"""
        read, jqp, vq, cntq = V7LSH._hash_read(self, tok, table)
        den = np.sqrt(cntq[:, :, 0] + 1.0)[:, :, None]
        loc = LOCAL_GAIN * _local_read(self.P["E"], tok) / den
        pole = np.zeros_like(loc)
        return read, loc, pole, (jqp, vq, cntq)

    def _hash_read(self, tok, table):
        """总读出（供 check_hash_duality 的因果性扰动检验覆盖全部分量）。"""
        r, lo, po, extra = self._parts(tok, table)
        return r + lo + po, *extra

    def _inject(self, x3, parts, p):
        r, lo, po, _ = parts
        return (x3 + float(self.P[p + "h_g"]) * r
                + float(self.P[p + "h_c"]) * lo)

    # --------------------------------------------------------------- forward
    def _block_forward(self, x, tok, l, C):
        B, L, d = x.shape
        R, ds, K = self.R, self.ds, self.K
        p = f"L{l}."
        h, c1 = _rms_forward(x, self.P[p + "g1"])
        u = np.zeros_like(h)
        for j in range(K):
            if j == 0:
                u += self.P[p + "Wc"][j][None, None, :] * h
            else:
                u[:, j:, :] += self.P[p + "Wc"][j][None, None, :] * h[:, :-j, :]
        pre_g = h @ self.P[p + "Wg"]
        g = 1.0 / (1.0 + np.exp(-np.clip(pre_g, -30, 30)))
        local = u * g
        k = (h @ self.P[p + "Wk"]).reshape(B, L, R, ds)
        v = (h @ self.P[p + "Wv"]).reshape(B, L, R, ds)
        q = (h @ self.P[p + "Wq"]).reshape(B, L, R, ds)
        S = np.einsum("tu,buri,burj->btrij", C, k, v, optimize=True)
        ys = np.einsum("btrij,btrj->btri", S, q, optimize=True) / math.sqrt(ds)
        ys_flat = ys.reshape(B, L, d)
        wpre = h @ self.P[p + "wgate"]
        wg = 1.0 / (1.0 + np.exp(-np.clip(wpre, -30, 30)))[:, :, None]
        ys_gated = ys_flat * wg
        a = 1.0 / (1.0 + np.exp(-float(self.P[p + "alpha"])))
        y = a * ys_gated + (1.0 - a) * local
        x2 = x + y
        h2, c2 = _rms_forward(x2, self.P[p + "g2"])
        z1 = h2 @ self.P[p + "W1"]
        z2 = h2 @ self.P[p + "W2"]
        s1 = _silu(z1)
        ff = (s1 * z2) @ self.P[p + "W3"]
        x3 = x2 + ff
        parts = self._parts(tok, self._ht)
        # === 解耦：每个分量独立可训标量增益，固定维向量直接注入 ===
        x3 = self._inject(x3, parts, p)
        r, lo, po = parts[0], parts[1], parts[2]
        return x3, dict(c1=c1, c2=c2, h=h, h2=h2, u=u, pre_g=pre_g, g=g,
                        local=local, k=k, v=v, q=q, S=S, ys=ys, ys_flat=ys_flat,
                        wpre=wpre, wg=wg, ys_gated=ys_gated, a=a, y=y, x=x,
                        x2=x2, z1=z1, z2=z2, s1=s1, read=r, c_local=lo,
                        c_pole=po, B=B, L=L)

    # -------------------------------------------------------------- backward
    def _block_backward(self, dy, c, l):
        dx = super()._block_backward(dy, c, l)   # 内含 G[h_g] += (dy·c["read"]).sum()
        p = f"L{l}."
        for nm, ck in self._gain_keys():
            self.G[p + nm] += np.array(float((dy * c[ck]).sum()))
        return dx

    def check_hash_duality(self, tok):
        d = super().check_hash_duality(tok)
        d.update(gain_decoupled=True, extra_gains=list(self._extra_names()),
                 local_read_native=True, local_k=LOCAL_K, local_gain=LOCAL_GAIN,
                 local_state_bytes=int(LOCAL_K * self.d * 8),
                 knob_table_match=dict(sgc_blend=SGC_BLEND,
                                       local_read_k=LOCAL_K,
                                       local_read_gain=LOCAL_GAIN))
        d['operator'] = ('scatter_ + cummin/maximum.accumulate + gather'
                         f' + local_read (decoupled {"+".join(("h_g",) + self._extra_names())})')
        return d


class V7TripleGain(V7Decoupled):
    """档 M：完整 §1.1 建模台旋钮表，三个独立可训标量增益。"""

    def _extra_names(self):
        return EXTRA_M

    def _gain_keys(self):
        return [("h_c", "c_local"), ("h_p", "c_pole")]

    def _parts(self, tok, table):
        read, jqp, vq, cntq = V7LSH._hash_read(self, tok, table)
        den = np.sqrt(cntq[:, :, 0] + 1.0)[:, :, None]
        loc = LOCAL_GAIN * _local_read(self.P["E"], tok) / den
        pole = POLE_GAIN * _pole_read(self.P["E"], tok) / den
        return read, loc, pole, (jqp, vq, cntq)

    def _inject(self, x3, parts, p):
        r, lo, po, _ = parts
        return (x3 + float(self.P[p + "h_g"]) * r
                + float(self.P[p + "h_c"]) * lo
                + float(self.P[p + "h_p"]) * po)

    def check_hash_duality(self, tok):
        d = super().check_hash_duality(tok)
        d.update(pole_bank_native=True, pole_rho=POLE_RHO.tolist(),
                 pole_gain=POLE_GAIN,
                 pole_state_bytes=int(len(POLE_RHO) * self.d * 8),
                 knob_table_match=dict(sgc_blend=SGC_BLEND,
                                       local_read_k=LOCAL_K,
                                       local_read_gain=LOCAL_GAIN,
                                       pole_bank_gain=POLE_GAIN))
        d['operator'] = ('scatter_ + cummin/maximum.accumulate + gather'
                         ' + local_read + pole_bank(Toeplitz/IIR)'
                         ' (decoupled h_g/h_c/h_p)')
        return d
