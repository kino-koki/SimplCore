#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""互补型全新 Omni 的 SGC：精确内容定容表 + 统一复极点谱态 + 闭式双向画布。

判据见 docs/OMNI_DIFFUSION_COMPLEMENT_PREREG.md（产物前固定）。
三份证据的族级互补，见预注册 §0；本文件是实现，不是宣称。

模块
----
* ``ContentTable``      : uint8 tid 定容表 + σ-free 严格校验门 + 高频碰撞槽淘汰；
  校验相似度取共享嵌入表即时内积（Gram 因子表与 ZV 表全消，无 O(V) 冻结项）；
* ``UnifiedPoleState``  : 5 阶 LTI 复极点递推 z=α⊙z+u，一族覆盖 Omni 的
  sgc(2,K,D)+pb(3,D) 双状态族，常驻仅 40 B；
* ``FoldedCanvas``      : uint8 tid 环 + 𝓖(A) 一次闭式作用 + 谱能量中位熵门
  硬提交，作为非线性残差特征；T 步迭代折叠为一次算子；
* ``IdentityBinding``   : x 逐位进特征，防低通平滑糊掉离散绑定（C3 职责分离）。

纯度：无 Q/K/V、无 softmax 路由/成对打分、无跨槽归一化、无 RoPE/KV cache；
``α`` / ``Pin`` / ``Pout`` / ``𝓖(A)`` / ``pw`` 全部构造期常数，不含 λ、不含输入；
λ 只以乘性增益出现。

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
from omni_10m_lever3 import _unpack, _pack

B = O.B
D = B.D

# ---- 产物前固定的构造参数（不按结果调） ----------------------------------
M = 5
C = 16
S = 128
BETA = 0.1
SIGMA_GAIN = 12.0
CHECK_BIAS = 0.1767766953
LAM = 0.5
INST_GAIN = 1.0
REFINE_GAIN = 0.5
GATE_QUANTILE = 0.5
SEED = 20270103

# 每路常驻状态实占：v 128 + occ 16 + freq 16 + pj 1 + pt 1
#                    + z 40 + canvas 16 + cpos 1 = 219 B
STATE_BYTES_PER_LANE = 128 + 16 + 16 + 1 + 1 + (M * 8) + C + 1


class OmniDiffusionComplementBatch:
    """族级互补臂：与 10M 同口径台接口逐式对齐。"""

    name = 'omni-diffusion-complement'

    def __init__(self, M=M, C=C, beta=BETA, sigma_gain=SIGMA_GAIN,
                 check_bias=CHECK_BIAS, lam=LAM, inst_gain=INST_GAIN,
                 refine_gain=REFINE_GAIN, gate_quantile=GATE_QUANTILE,
                 seed=SEED):
        self.M, self.C, self.S = int(M), int(C), S
        self.beta, self.sigma_gain = float(beta), float(sigma_gain)
        self.check_bias, self.lam = float(check_bias), float(lam)
        self.inst_gain, self.refine_gain = float(inst_gain), float(refine_gain)
        self.gate_quantile = float(gate_quantile)
        self.seed = int(seed)
        self._bundle_cache = {}
        self.uad = OmniDiffusionComplementAdapter(self)

    # -- 构造期常量（冻结表；无 λ、无输入、与 V 无关） ---------------------
    def _bundle(self, codec):
        key = id(codec)
        if key in self._bundle_cache:
            return self._bundle_cache[key]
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
        K = np.zeros((self.C, self.C), np.float32)
        for m in range(self.M):
            K += a[m] * (rho[m] ** d) * np.cos(theta[m] * d)
        A = K / float(np.max(np.abs(np.linalg.eigvalsh(K))))
        Gfold = np.linalg.solve(
            np.eye(self.C, dtype=np.float64) - self.beta * A.astype(np.float64),
            (1.0 - self.beta) * np.eye(self.C, dtype=np.float64)
        ).astype(np.float32)
        pw = (1 << np.arange(self.M, dtype=np.int64))
        X = np.asarray(codec.E, np.float32)
        b = {'X': X, 'Pin': Pin, 'Pout': Pout, 'alpha': alpha, 'a': a,
             'Gfold': Gfold, 'A': A, 'pw': pw,
             'lam_g': 2.0 * self.lam, 'gb': self.sigma_gain * self.check_bias}
        self._bundle_cache[key] = b
        return b

    def frozen_table_detail(self, codec):
        b = self._bundle(codec)
        return {'Pin': int(b['Pin'].nbytes), 'Pout': int(b['Pout'].nbytes),
                'alpha': int(b['alpha'].nbytes), 'Gfold': int(b['Gfold'].nbytes),
                'pw': int(b['pw'].nbytes), 'scalars': 24}

    # -- 状态容器（实占 = 声明，逐键可审计） --------------------------------
    def init(self, nb):
        return {'v': np.zeros((nb, self.S), np.uint8),
                'occ': np.zeros((nb, self.S // 8), np.uint8),
                'freq': np.zeros((nb, self.S // 8), np.uint8),
                'pj': np.zeros((nb, 1), np.uint8),
                'pt': np.zeros((nb, 1), np.uint8),
                'z': np.zeros((nb, self.M), np.complex64),
                'canvas': np.zeros((nb, self.C), np.uint8),
                'cpos': np.zeros((nb, 1), np.uint8)}

    def state_bytes(self, nb):
        return STATE_BYTES_PER_LANE * nb

    # -- 每步前向（训练 / 评估共用唯一入口） --------------------------------
    def step_ids(self, st, tok, codec):
        b = self._bundle(codec)
        X, Pin, Pout, alpha = b['X'], b['Pin'], b['Pout'], b['alpha']
        tid = np.asarray(tok, dtype=np.int64)
        nb = tid.shape[0]
        idx = np.arange(nb)
        x = X[tid]                                      # (B,D)

        # UnifiedPoleState：5 阶 LTI 复极点递推（构造期常数，不含 λ/输入）
        u = x @ Pin.T
        z = st['z'] * alpha[None, :] + u.astype(np.complex64)
        st['z'] = z
        spec = (z.real * b['a'][None, :]) @ Pout.T     # (B,D) LTI 谱读出

        # ContentTable：复用 Pin 作冻结 LSH 探针，桶号由符号位权给出
        j = ((x @ Pin.T) > 0).astype(np.int64) @ b['pw']
        jj = j % self.S
        occ, freq = _unpack(st['occ']), _unpack(st['freq'])
        vj = st['v'][idx, jj].astype(np.int64)
        # 共享嵌入表即时内积（单位向量 ⇒ 内积即相似度），无 Gram/ZV 冻结表
        sim = (X[vj] * x).sum(-1)
        chk = (1.0 / (1.0 + np.exp(-(self.sigma_gain * sim - b['gb'])))
               * occ[idx, jj])
        r0 = chk[:, None] * X[vj]

        # 写：前驱桶 + σ-free same 判定 + 高频碰撞槽选择性淘汰
        wj = st['pj'][:, 0].astype(np.int64)
        pt = st['pt'][:, 0].astype(np.int64)
        s_prev = (X[st['v'][idx, wj].astype(np.int64)] * X[pt]).sum(-1)
        same = (occ[idx, wj] > 0) & (s_prev > self.check_bias)
        empty = occ[idx, wj] == 0
        hi = (occ[idx, wj] > 0) & (~same) & (freq[idx, wj] > 0)
        upd = empty | hi
        st['v'][idx, wj] = np.where(upd, pt.astype(np.uint8),
                                    st['v'][idx, wj])
        occ[idx, wj] = np.where(empty, 1, occ[idx, wj])
        f = freq[idx, wj] + 1
        f = np.where(same, 1, f)
        freq[idx, wj] = np.where(upd, 0, f)
        st['occ'], st['freq'] = _pack(occ), _pack(freq)
        st['pj'][:, 0] = jj.astype(np.uint8)
        st['pt'][:, 0] = tid.astype(np.uint8)

        # IdentityBinding + λ 增益 + 精确内容读出
        r = x + self.inst_gain * b['lam_g'] * spec + r0

        # FoldedCanvas：uint8 tid 环，块满时一次闭式双向折叠
        p = int(st['cpos'][0, 0])
        st['canvas'][:, p] = tid.astype(np.uint8)
        p2 = (p + 1) % self.C
        st['cpos'][:, 0] = p2
        if p2 == 0:
            H = X[st['canvas'].astype(np.int64)]       # (B,C,D)
            F = np.einsum('cd,bde->bce', b['Gfold'], H)
            tau = (F.astype(np.float32) ** 2).sum(-1)
            thr = float(np.quantile(tau, self.gate_quantile))
            gate = (tau > thr).astype(np.float32)[:, :, None]
            ref = (F * gate).sum(1)                     # (B,D) 熵门提交摘要
            r = r + self.refine_gain * ref
        return r, st


class OmniDiffusionComplementAdapter:
    """单路适配：建模台 / 召回台复用同一份批量实现（nb=1）。"""

    def __init__(self, batch=None, **kw):
        self.batch = batch or OmniDiffusionComplementBatch(**kw)
        self.name = 'omni-diffusion-complement'
        self._emap = {}

    def init(self):
        return self.batch.init(1)

    def _tid(self, x, codec):
        if codec not in self._emap:
            self._emap[codec] = {
                np.asarray(codec.E[i], np.float32).tobytes(): i
                for i in range(codec.E.shape[0])}
        key = np.asarray(x, np.float32).tobytes()
        if key in self._emap[codec]:
            return np.array([self._emap[codec][key]], dtype=np.int64)
        return np.array([int(np.argmin(np.linalg.norm(
            np.asarray(codec.E, np.float32)
            - np.asarray(x, np.float32)[None, :], axis=1)))], dtype=np.int64)

    def step(self, st, x, codec):
        tok = self._tid(x, codec)
        r, st = self.batch.step_ids(st, tok, codec)
        return r[0], st

    def state_bytes(self):
        return self.batch.state_bytes(1)


def omni_diffusion_complement_fold(**kw):
    b = OmniDiffusionComplementBatch(**kw)
    return b, OmniDiffusionComplementAdapter(b)
