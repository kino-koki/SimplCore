#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""统一读出折叠画布扩散-SGC：在 Omni 最优读出上叠加一次闭式双向画布精修。

判据见 docs/DIFFUSION_SGC_CANVAS_UNIFIED_PREREG.md（产物前固定）。
架构增量见 docs/DIFFUSION_SGC_CANVAS_ARCH.md 与上一轮预注册。

构造
----
* 骨架 ``LinearGateBatch.step_ids``：与云端最新 Omni（main @ 2568681）
  **逐位同一**的冻结内容读出（ZV + σ-free 严格校验门 + 固定实极点基组）；
* 新增 ``canvas`` (C,) uint8 已消费历史 ring（+17 B 常驻）；
* 新增 ``𝓖(A)=(I−βA)^{-1}(1−β)`` (C,C) 构造期常数（+1,024 B 冻结表），
  由固定极点基组给出的对称 Toeplitz 双向谱核导出；
* 块满时一次 ``𝓖(A) @ X[canvas]`` + 谱能量中位熵门硬提交（σ-free），
  提交摘要作为**非线性残差特征**加到 r0 上；无 T 步迭代循环。

纯度：无 Q/K/V、无 softmax 路由/成对打分、无跨槽归一化、无 RoPE/KV cache；
``𝓖(A)`` 与极点常数不含 λ、不含输入；λ 只以乘性增益出现。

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
from linear_gate_readout import LinearGateBatch, LinearGateAdapter

B = O.B
D = B.D

# ---- 产物前固定的构造参数（不按结果调） ----------------------------------
M = 5          # 与 docs/DIFFUSION_SGC_CANVAS_ARCH.md 同一固定极点基组
C = 16         # 画布长
BETA = 0.1     # 折叠算子阻尼
REFINE_GAIN = 0.5
GATE_QUANTILE = 0.5
SEED = 20270103

# 新臂状态 = linear-gate 930 B + canvas(C,) uint8 + cpos(1,) uint8
STATE_BYTES_PER_LANE = 930 + C + 1


class DiffusionCanvasUnifiedBatch(LinearGateBatch):
    """Omni 逐位骨架 + 一次闭式双向画布精修（非线性残差特征）。"""

    def __init__(self, sel=(7,), P=1, canvas_length=C, beta=BETA,
                 refine_gain=REFINE_GAIN, gate_quantile=GATE_QUANTILE,
                 seed=SEED, **kw):
        super().__init__(sel=sel, P=P, **kw)
        self.name = 'diffusion-canvas-unified'
        self.C = int(canvas_length)
        self.beta = float(beta)
        self.refine_gain = float(refine_gain)
        self.gate_quantile = float(gate_quantile)
        self.seed = int(seed)
        self._fold_cache = {}
        # 不覆盖 self.single：基类 _tables/_folded 依赖底层单路臂
        self.uad = DiffusionCanvasUnifiedAdapter(self)

    # -- 构造期常数：𝓖(A)，不含 λ / 输入 -----------------------------------
    def _fold_matrix(self, codec):
        key = id(codec)
        if key in self._fold_cache:
            return self._fold_cache[key]
        rho = np.array([0.97, 0.0, 0.5, 0.9, 0.99], np.float32)[:M]
        theta = np.array([0.35, 0.0, 0.0, 0.0, 0.0], np.float32)[:M]
        a = np.full(M, 1.0 / math.sqrt(M), np.float32)
        d = np.abs(np.subtract.outer(np.arange(self.C),
                                     np.arange(self.C))).astype(np.float32)
        K = np.zeros((self.C, self.C), np.float32)
        for m in range(M):
            K += a[m] * (rho[m] ** d) * np.cos(theta[m] * d)
        A = K / float(np.max(np.abs(np.linalg.eigvalsh(K))))
        Gfold = np.linalg.solve(
            np.eye(self.C, dtype=np.float64) - self.beta * A.astype(np.float64),
            (1.0 - self.beta) * np.eye(self.C, dtype=np.float64)
        ).astype(np.float32)
        self._fold_cache[key] = (Gfold, A)
        return Gfold, A

    def frozen_table_detail(self, codec):
        d = super().frozen_table_detail(codec)
        Gfold, _ = self._fold_matrix(codec)
        d['Gfold'] = int(Gfold.nbytes)
        return d

    # -- 状态：基线骨架 + 17 B 画布 -----------------------------------------
    def init(self, nb):
        st = super().init(nb)
        st['canvas'] = np.zeros((nb, self.C), np.uint8)
        st['cpos'] = np.zeros((nb, 1), np.uint8)
        return st

    def state_bytes(self, nb):
        return STATE_BYTES_PER_LANE * nb

    # -- 每步前向（训练 / 评估共用唯一入口） --------------------------------
    def step_ids(self, st, tok, codec):
        r0, st = super().step_ids(st, tok, codec)     # Omni 逐位骨架
        tid = np.asarray(tok, dtype=np.int64)
        p = int(st['cpos'][0, 0])
        st['canvas'][:, p] = tid.astype(np.uint8)
        p2 = (p + 1) % self.C
        st['cpos'][:, 0] = p2
        if p2 != 0:
            return r0, st
        b = self._bundle(codec)                        # 引理 14 常量包缓存
        Gfold, _ = self._fold_matrix(codec)
        H = b['X'][st['canvas'].astype(np.int64)]      # (B,C,D) 复用共享嵌入表
        F = np.einsum('cd,bde->bce', Gfold, H)         # 一次闭式双向折叠
        tau = (F.astype(np.float32) ** 2).sum(-1)      # (B,C) 谱能量
        thr = float(np.quantile(tau, self.gate_quantile))
        gate = (tau > thr).astype(np.float32)[:, :, None]
        ref = (F * gate).sum(1)                        # (B,D) 熵门提交摘要
        return r0 + self.refine_gain * ref, st


class DiffusionCanvasUnifiedAdapter(LinearGateAdapter):
    """单路适配：建模台 / 召回台复用同一份批量实现（nb=1）。"""

    def __init__(self, batch=None, **kw):
        super().__init__(batch=batch or DiffusionCanvasUnifiedBatch(**kw))
        self.name = 'diffusion-canvas-unified'


def diffusion_canvas_unified_fold(**kw):
    b = DiffusionCanvasUnifiedBatch(**kw)
    return b, DiffusionCanvasUnifiedAdapter(b)
