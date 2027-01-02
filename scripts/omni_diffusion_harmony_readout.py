#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""和谐互补型全新 Omni 的 SGC：Gram 门精度 + 统一复极点谱态 + 自条件双向画布。

判据见 docs/OMNI_DIFFUSION_HARMONY_PREREG.md（产物前固定，不按结果调旋钮）。
三档证据的族级互补诊断见预注册 §0；本文件是实现，不是宣称。

模块
----
* ``GramFactorGate``    : 沿用 linear-gate 的 Gram 因子门 G（引理 11/13），
  读路径与写路径 σ-free 判定逐式不换族；常量包缓存（引理 14）、
  P=1 单次化（引理 15）同款；
* ``SharedContentRead`` : 内容读出改用共享嵌入表 X[v] 精确反查，
  **消去唯一 O(V·D) 的 ZV 冻结表**（不构造、不登记）；
* ``UnifiedPoleState``  : 5 阶 LTI 复极点 z（40 B）替代 sgc+pb 双状态族（640 B）；
* ``FoldedCanvas``      : uint8 tid 环 + 𝓖(A) 一次闭式作用 + 谱能量中位熵门；
  **提交摘要 sc 每步以读出侧加性项回灌**（自条件，短窗亦有双向信息面）；
* ``IdentityBinding``   : xf 逐位进特征，防低通平滑糊掉离散绑定。

纯度：无 Q/K/V、无 softmax 路由/成对打分、无跨槽归一化、无 RoPE/KV cache；
``α`` / ``Pin`` / ``Pout`` / ``𝓖(A)`` / ``G`` / ``J`` 全部构造期常数，
不含 λ、不含输入；λ 只以乘性增益出现。

限定：冻结混合器 + 闭式 ridge readout 的**机制对照**，不是端到端梯度真训；
与 10M 台 / 建模台 / 召回台 / equal_budget 真训表不互相冲抵。
torch 侧构造与运行时对偶、规模化、GPU 内核全部 NOT_EXECUTED。
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
import omni_sgc_bench as O
import longctx_sgc_bench as L
from omni_10m_lever3 import _unpack, _pack
from omni_frozen_chk import sentinel_lut
from linear_gate_readout import LinearGateBatch, LinearGateAdapter

B = O.B
D = B.D
TD = L.TD

# ---- 产物前固定的构造参数（不按结果调） ----------------------------------
M = 5
C = 16
BETA = 0.1
LAM = 0.5
INST_GAIN = 1.0
GAMMA = 0.1
REFINE_GAIN = 0.5
GATE_QUANTILE = 0.5
SEED = 20270103

# 每路常驻状态实占：v 128 + t 128 + occ 16 + freq 16 + pj 1 + pt 1
#   + z 40 + canvas 16 + cpos 1 + sc 40 = 427 B
STATE_BYTES_PER_LANE = 128 + 128 + 16 + 16 + 1 + 1 + (M * 8) + C + 1 + (M * 8)


class OmniDiffusionHarmonyBatch(LinearGateBatch):
    """Gram 门精度不换族、消 ZV、统一谱态、自条件画布的族级互补臂。"""

    def __init__(self, sel=(7,), P=1, M=M, C=C, beta=BETA, lam=LAM,
                 inst_gain=INST_GAIN, gamma=GAMMA, refine_gain=REFINE_GAIN,
                 gate_quantile=GATE_QUANTILE, seed=SEED, **kw):
        super().__init__(sel=sel, P=P, **kw)
        self.name = 'omni-diffusion-harmony'
        self.M, self.C = int(M), int(C)
        self.beta, self.lam = float(beta), float(lam)
        self.inst_gain, self.gamma = float(inst_gain), float(gamma)
        self.refine_gain = float(refine_gain)
        self.gate_quantile = float(gate_quantile)
        self.seed = int(seed)
        self._bundle_cache = {}
        self._idx_cache = {}
        self.uad = OmniDiffusionHarmonyAdapter(self)

    # -- 构造期常量包（引理 14 同款；**不构造 ZV**） -----------------------
    def _bundle(self, codec):
        if codec in self._bundle_cache:
            return self._bundle_cache[codec]
        c, w, (X, Zt, T, Xext, Text) = self._tables(codec)
        # Zt 与 c.val_proj 为各臂共享的 codec 原生表；不派生 ZV=(V,D) 冻结表
        Zt, val_proj = np.asarray(Zt, np.float32), np.asarray(c.val_proj, np.float32)
        J, K = self._jtable(codec), self._const(codec)
        LUT = sentinel_lut(Text.shape[0])
        g = float(self.main.gain)
        bias = float(c.check_bias)
        # 引理 13：G = Text·sqrt(g/√TD)；⟨G[a],G[b]⟩ = g·sim
        G = np.asarray(Text, np.float32) * np.float32(
            math.sqrt(g / math.sqrt(TD)))
        gb = g * bias
        rng = np.random.default_rng(self.seed)
        Pin = (rng.standard_normal((self.M, D)).astype(np.float32)
               / math.sqrt(D))
        Pout = (rng.standard_normal((D, self.M)).astype(np.float32)
                / math.sqrt(self.M))
        alpha = np.array([0.97 * np.exp(0.35j), 0.0, 0.5, 0.9, 0.99],
                         dtype=np.complex64)
        a = np.full(self.M, 1.0 / math.sqrt(self.M), np.float32)
        rho = np.abs(alpha).astype(np.float32)
        theta = np.angle(alpha).astype(np.float32)
        d = np.abs(np.subtract.outer(np.arange(self.C),
                                     np.arange(self.C))).astype(np.float32)
        Kk = np.zeros((self.C, self.C), np.float32)
        for m in range(self.M):
            Kk += a[m] * (rho[m] ** d) * np.cos(theta[m] * d)
        A = Kk / float(np.max(np.abs(np.linalg.eigvalsh(Kk))))
        Gfold = np.linalg.solve(
            np.eye(self.C, dtype=np.float64) - self.beta * A.astype(np.float64),
            (1.0 - self.beta) * np.eye(self.C, dtype=np.float64)
        ).astype(np.float32)
        b = {'X': np.asarray(X, np.float32), 'Zt': Zt, 'val_proj': val_proj,
             'G': G, 'J': J, 'LUT': LUT,
             'K': K, 'gb': gb, 'Pin': Pin, 'Pout': Pout, 'alpha': alpha,
             'a': a, 'Gfold': Gfold, 'A': A, 'lam_g': 2.0 * self.lam}
        self._bundle_cache[codec] = b
        return b

    def frozen_table_detail(self, codec):
        b = self._bundle(codec)
        return {'J': int(b['J'].nbytes), 'G': int(b['G'].nbytes),
                'LUT': int(b['LUT'].nbytes),
                'const': sum(int(v.nbytes) for v in b['K'].values()
                             if v is not None),
                'Pin': int(b['Pin'].nbytes), 'Pout': int(b['Pout'].nbytes),
                'alpha': int(b['alpha'].nbytes),
                'Gfold': int(b['Gfold'].nbytes), 'scalars': 24}

    # -- 状态：Gram 门骨架（去 sgc/pb）+ 新族状态 ---------------------------
    def init(self, nb):
        st = super().init(nb)
        for k in ('sgc', 'pb', 'lbuf'):
            st.pop(k, None)
        st['z'] = np.zeros((nb, self.M), np.complex64)
        st['sc'] = np.zeros((nb, self.M), np.complex64)
        st['canvas'] = np.zeros((nb, self.C), np.uint8)
        st['cpos'] = np.zeros((nb, 1), np.uint8)
        return st

    def state_bytes(self, nb):
        return STATE_BYTES_PER_LANE * nb

    # -- 每步前向（训练 / 评估共用唯一入口） --------------------------------
    def step_ids(self, st, tok, codec):
        b = self._bundle(codec)
        X, G, J, LUT, gb = b['X'], b['G'], b['J'], b['LUT'], b['gb']
        Pin, Pout, alpha, a = b['Pin'], b['Pout'], b['alpha'], b['a']
        tid = np.asarray(tok, dtype=np.int64)
        nb = tid.shape[0]
        if nb not in self._idx_cache:
            self._idx_cache[nb] = np.arange(nb)
        idx = self._idx_cache[nb]
        xf = X[tid]                                    # (B,D)
        j = J[tid]                                     # (B,1) uint8
        v, tt, pt = st['v'], st['t'], st['pt']
        occ, freq = _unpack(st['occ']), _unpack(st['freq'])

        # GramFactorGate 读路径：与 linear-gate 逐式（引理 11/13）
        key = LUT[tt[idx[:, None], j]]
        u = (G[key] * G[tid[:, None]]).sum(-1) - gb    # (B,1)
        chk_all = 1.0 / (1.0 + np.exp(-u))
        jj = j[:, 0]
        chk = chk_all[:, 0] * occ[idx, jj]
        # 即时折算：Zt[v] @ val_proj，与 linear-gate 预计算 ZV 表逐位等价；
        # 消去唯一 O(V·D) 派生冻结表，共享 codec 原生表不计入本臂账目
        r0 = chk[:, None] * (b['Zt'][v[idx, jj].astype(np.int64)]
                             @ b['val_proj'])

        # UnifiedPoleState：5 阶 LTI 复极点递推（构造期常数，不含 λ/输入）
        z = st['z'] * alpha[None, :] + (xf @ Pin.T).astype(np.complex64)
        st['z'] = z
        spec = (z.real * a[None, :]) @ Pout.T          # (B,D) LTI 谱读出

        # 写路径：与 linear-gate P=1 逐式（引理 12 σ-free、引理 15 原地化）
        prev = LUT[pt]
        wj = st['pj'][:, 0]
        sk = LUT[tt[idx[:, None], st['pj'][:, :1]]]
        wg = (G[sk] * G[prev[:, None]]).sum(-1) - gb
        same = (occ[idx, wj] > 0) & (wg[:, 0] > 0)
        empty = occ[idx, wj] == 0
        hi = (occ[idx, wj] > 0) & (~same) & (freq[idx, wj] > 0)
        upd = empty | hi
        tu = tid.astype(np.uint8)
        v[idx, wj] = np.where(upd, tu, v[idx, wj])
        tt[idx, wj] = np.where(upd, pt, tt[idx, wj])
        occ[idx, wj] = np.where(empty, 1, occ[idx, wj])
        f = freq[idx, wj] + 1
        f = np.where(same, 1, f)
        freq[idx, wj] = np.where(upd, 0, f)
        st['occ'], st['freq'] = _pack(occ), _pack(freq)
        st['pj'] = j
        st['pt'] = tu

        # Identity + λ 增益 + 自条件摘要（每步回灌，短窗亦有双向信息面）
        r = (xf + self.inst_gain * b['lam_g'] * spec
             + self.gamma * (st['sc'].real @ Pout.T) + r0)

        # FoldedCanvas：uint8 tid 环，块满时一次闭式双向折叠
        p = int(st['cpos'][0, 0])
        st['canvas'][:, p] = tu
        p2 = (p + 1) % self.C
        st['cpos'][:, 0] = p2
        if p2 == 0:
            H = X[st['canvas'].astype(np.int64)]       # (B,C,D)
            F = np.einsum('cd,bde->bce', b['Gfold'], H)
            tau = (F.astype(np.float32) ** 2).sum(-1)
            thr = float(np.quantile(tau, self.gate_quantile))
            gate = (tau > thr).astype(np.float32)[:, :, None]
            ref = (F * gate).sum(1)                    # (B,D) 熵门提交摘要
            r = r + self.refine_gain * ref
            st['sc'] = ((F * gate).mean(1) @ Pin.T).astype(np.complex64)
        return r, st


class OmniDiffusionHarmonyAdapter(LinearGateAdapter):
    """单路适配：建模台 / 召回台复用同一份批量实现（nb=1）。"""

    def __init__(self, batch=None, **kw):
        super().__init__(batch=batch or OmniDiffusionHarmonyBatch(**kw))
        self.name = 'omni-diffusion-harmony'


def omni_diffusion_harmony_fold(**kw):
    b = OmniDiffusionHarmonyBatch(**kw)
    return b, OmniDiffusionHarmonyAdapter(b)
