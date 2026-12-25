# -*- coding: utf-8 -*-
"""V7 继续·6：README §1.1 建模台旋钮表的原生语义复刻（零新增可训参数）。

V7LocalRead  档 J：H + §1.1 第三项 local_read（K=4 / gain=4 常数，接进哈希读出）
V7KnobTable  档 K：H + 原生 local_read + §1.1 第五项 pole_bank
                   （ρ=(0,0.5,0.9,0.99) 常数 IIR / gain=24），完整建模台旋钮表

两者都只有 H 已有的 2 个可训标量 h_g；新增的 w / gain / ρ 全为确定性常数。
训练侧无 Python 逐步循环（切片相加 + 等价向量化 Toeplitz），流式侧 O(1)。
"""
from __future__ import annotations
import math
import numpy as np

import sys
sys.path[:0] = ['/data/workspace', '/data/workspace/SimplCore-main']
from v7_cont5 import V7LSH, N_BITS, P_PROBE, TAG_DIM, SGC_BLEND
from v7_cont4 import FREQ_THETA

# README §1.1 建模台旋钮表（跑前写死，常数，不训练不网格搜）
LOCAL_K = 4
LOCAL_GAIN = 4.0
LOCAL_W = np.array([4.0, 3.0, 2.0, 1.0]) / 10.0   # 确定性三角加权
POLE_RHO = np.array([0.0, 0.5, 0.9, 0.99])        # 全常数 ⇒ LTI
POLE_GAIN = 24.0


def _local_read(E, tok):
    """固定小窗口、确定性加权；状态 K·D 与 L 无关，对 E stop-gradient。"""
    B, L = tok.shape
    out = np.zeros((B, L, E.shape[1]), dtype=np.float64)
    for j in range(LOCAL_K):
        if j == 0:
            out += LOCAL_W[j] * E[tok]
        else:
            out[:, j:, :] += LOCAL_W[j] * E[tok[:, :-j]]
    return out


def _pole_read(E, tok):
    """pb_i[t] = ρ_i·pb_i[t−1] + (1−ρ_i)·x[t] 的等价向量化 Toeplitz。

    x = E[tok] 固定维码；ρ 全常数 ⇒ LTI；训练侧无 Python 逐步循环，
    流式侧 O(1) 递推，状态 4·D 与 L 无关。
    """
    B, L, d = E[tok].shape
    x = E[tok]
    idx = np.arange(L)
    # 下三角 (t,u) = (1−ρ)·ρ^{t−u}, u ≤ t
    pole = np.zeros((B, L, d), dtype=np.float64)
    for rho in POLE_RHO:
        M = np.where(idx[:, None] >= idx[None, :],
                     (1.0 - rho) * np.power(rho, np.clip(
                         idx[:, None] - idx[None, :], 0, None)), 0.0)
        pole += np.einsum("tu,bud->btd", M, x, optimize=True) / len(POLE_RHO)
    return pole


class V7LocalRead(V7LSH):
    """档 J：H 的哈希读出 + §1.1 第三项原生 local_read。"""

    def _hash_read(self, tok, table):
        read, jqp, vq, cntq = super()._hash_read(tok, table)
        B, L = tok.shape
        # 复用 §6 固定计数 den（取主探针 p=0 的计数，避免额外状态）
        den = np.sqrt(cntq[:, :, 0] + 1.0)[:, :, None]
        loc = _local_read(self.P["E"], tok)
        return read + LOCAL_GAIN * loc / den, jqp, vq, cntq

    def check_hash_duality(self, tok):
        d = super().check_hash_duality(tok)
        d.update(local_read_native=True, local_k=LOCAL_K,
                 local_gain=LOCAL_GAIN, local_w=LOCAL_W.tolist(),
                 local_state_bytes=int(LOCAL_K * self.d * 8))
        d['operator'] = 'scatter_ + cummin/maximum.accumulate + gather + local_read'
        return d


class V7KnobTable(V7LocalRead):
    """档 K：完整 README §1.1 建模台旋钮表（+ §1.1 第五项原生 pole_bank）。"""

    def _hash_read(self, tok, table):
        read, jqp, vq, cntq = super()._hash_read(tok, table)
        den = np.sqrt(cntq[:, :, 0] + 1.0)[:, :, None]
        pole = _pole_read(self.P["E"], tok)
        return read + POLE_GAIN * pole / den, jqp, vq, cntq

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
                         ' + local_read + pole_bank(Toeplitz/IIR)')
        return d
