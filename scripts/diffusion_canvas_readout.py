#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""折叠画布扩散-SGC：numpy 公式级参考实现（批量 + 单路适配）。

架构见 docs/DIFFUSION_SGC_CANVAS_ARCH.md，判据见
docs/DIFFUSION_SGC_CANVAS_PREREG.md（产物前固定，不按结果调旋钮）。

模块
----
* ``SpectralEncoder``    : LTI 复极点一阶递推 ``z = α⊙z + u``，常驻状态 (M,)；
* ``CanvasBuffer``       : 已消费历史 ring，形状 (C,M)，与 L 无关；
* ``FoldedDenoiser``     : ``𝓖(A)=(I−βA)^{-1}(1−β)`` 一次闭式作用（T 步折叠）；
* ``EntropyBoundCommit`` : 谱能量中位熵门、硬提交、σ-free 判定、自条件摘要回灌；
* ``IdentityBinding``    : ``x`` 逐位进特征，防低通平滑糊掉离散绑定；
* ``PrevTokenBinding``   : 1 字节前驱 tid + 冻结嵌入表精确反查（C3 职责分离：
  离散绑定由稀疏精确路径承担，双向低通精修只作残差，互不冲抵；
  不用有损 LSH 桶，调试冒烟已证随机桶表损害质量）。

纯度：无 Q/K/V、无 softmax 路由/成对打分、无跨槽归一化、无 RoPE/KV cache；
``α`` 与 ``𝓖(A)`` 为构造期常数，不含输入、不含 λ；λ 只以常数乘性增益出现。

限定
----
冻结混合器 + 闭式 ridge readout 的**机制对照**，不是端到端梯度真训；
与 10M 流式台 / 建模台 / 召回台 / equal_budget 真训表不互相冲抵。
torch 侧构造与运行时对偶、规模化、GPU 内核全部 ``NOT_EXECUTED``。
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
import omni_sgc_bench as O

B = O.B
D = B.D

# ---- 产物前固定的构造参数（不按结果调） ----------------------------------
M = 5          # 新族 5 阶/维（1 振荡块 + 3 实极点 + 1 零极点）
C = 16         # 画布长（CPU 预算档；DiffusionGemma 为 256，见架构 §0 差异表）
BETA = 0.1     # 折叠算子阻尼
GAMMA = 0.1    # 自条件回灌增益
GATE_QUANTILE = 0.5   # 谱能量中位数熵门
REFINE_GAIN = 0.1
INST_GAIN = 1.0
BIND_GAIN = 0.2      # 前驱 token 精确内容绑定读出增益
LAM = 0.5      # 冻结台 λ 恒定；g(λ)=2λ 只作乘性增益，不进极点
SEED = 20270103

# 每路常驻状态实占：z 40 + buf 640 + sc 40 + pos 8 + tau 8 + ptid 1 = 737 B
STATE_BYTES_PER_LANE = (M * 8) + (C * M * 8) + (M * 8) + 8 + 8 + 1


class DiffusionCanvasBatch:
    """折叠画布扩散-SGC 批量臂：与 10M 同口径台接口逐式对齐。"""

    name = 'diffusion-canvas'

    def __init__(self, M=M, C=C, beta=BETA, gamma=GAMMA,
                 gate_quantile=GATE_QUANTILE, refine_gain=REFINE_GAIN,
                 inst_gain=INST_GAIN, bind_gain=BIND_GAIN,
                 lam=LAM, seed=SEED):
        self.M, self.C = int(M), int(C)
        self.beta, self.gamma = float(beta), float(gamma)
        self.gate_quantile = float(gate_quantile)
        self.refine_gain, self.inst_gain = float(refine_gain), float(inst_gain)
        self.bind_gain = float(bind_gain)
        self.lam, self.seed = float(lam), int(seed)
        self._bundle_cache = {}
        self.single = DiffusionCanvasAdapter(self)

    # -- 构造期常量（冻结表，不计常驻状态） --------------------------------
    def _bundle(self, codec):
        key = id(codec)
        if key in self._bundle_cache:
            return self._bundle_cache[key]
        rng = np.random.default_rng(self.seed)
        Pin = (rng.standard_normal((self.M, D)).astype(np.float32)
               / math.sqrt(D))
        Pout = (rng.standard_normal((D, self.M)).astype(np.float32)
                / math.sqrt(self.M))
        # 与架构 §2 逐位一致：1 振荡块 + 3 实极点 + 1 零极点
        alpha = np.array([0.97 * np.exp(0.35j), 0.0, 0.5, 0.9, 0.99],
                         dtype=np.complex64)
        a = np.full(self.M, 1.0 / math.sqrt(self.M), np.float32)
        rho = np.abs(alpha).astype(np.float32)
        theta = np.angle(alpha).astype(np.float32)
        # 对称 Toeplitz 谱核 A（双向），由固定极点基组给出
        d = np.abs(np.subtract.outer(np.arange(self.C),
                                     np.arange(self.C))).astype(np.float32)
        K = np.zeros((self.C, self.C), np.float32)
        for m in range(self.M):
            K += a[m] * (rho[m] ** d) * np.cos(theta[m] * d)
        rad = float(np.max(np.abs(np.linalg.eigvalsh(K))))
        A = K / rad
        # C1 闭式折叠：T 步线性迭代的不动点解，一次 (C,C) 常数作用
        Gfold = np.linalg.solve(
            np.eye(self.C, dtype=np.float64) - self.beta * A.astype(np.float64),
            (1.0 - self.beta) * np.eye(self.C, dtype=np.float64)
        ).astype(np.float32)
        X = np.asarray(codec.E, np.float32)
        b = {'X': X, 'Pin': Pin, 'Pout': Pout, 'alpha': alpha,
             'a': a, 'Gfold': Gfold, 'A': A, 'rad': rad,
             'g': 2.0 * self.lam}
        self._bundle_cache[key] = b
        return b

    def frozen_table_detail(self, codec):
        b = self._bundle(codec)
        return {'Pin': int(b['Pin'].nbytes), 'Pout': int(b['Pout'].nbytes),
                'alpha': int(b['alpha'].nbytes), 'Gfold': int(b['Gfold'].nbytes),
                'scalars': 24}

    # -- 状态容器（实占 = 声明，逐键可审计） --------------------------------
    def init(self, nb):
        return {'z': np.zeros((nb, self.M), np.complex64),
                'buf': np.zeros((nb, self.C, self.M), np.complex64),
                'sc': np.zeros((nb, self.M), np.complex64),
                'pos': np.zeros((nb, 1), np.int64),
                'tau': np.zeros((nb, 2), np.float32),
                'ptid': np.zeros((nb, 1), np.uint8)}

    def state_bytes(self, nb):
        return STATE_BYTES_PER_LANE * nb

    # -- 每步前向（训练 / 评估共用唯一入口） --------------------------------
    def step_ids(self, st, tok, codec):
        b = self._bundle(codec)
        tid = np.asarray(tok, dtype=np.int64)
        x = b['X'][tid]                                   # (B,D)
        u = x @ b['Pin'].T                                # (B,M) 投影到谱通道
        # 自条件摘要走**读出侧加性项**，不注入 LTI 递推输入：
        # 注入 u 会形成 γ/(1−ρ_max) > 1 的正反馈使谱态发散（实现修正，旋钮不变）。
        z = st['z'] * b['alpha'][None, :] + u.astype(np.complex64)
        st['z'] = z
        spec = (z.real * b['a'][None, :]) @ b['Pout'].T   # (B,D) LTI 谱读出

        p = int(st['pos'][0, 0])
        st['buf'][:, p, :] = z                            # CanvasBuffer ring
        p2 = (p + 1) % self.C
        st['pos'][:, 0] = p2

        # PrevTokenBinding：1 字节前驱 tid + 冻结嵌入表精确反查（C3 离散绑定路径）
        prev = st['ptid'][:, 0].astype(np.int64)
        r = (x + self.inst_gain * b['g'] * spec          # Identity + λ 增益
             + self.gamma * (st['sc'].real @ b['Pout'].T)  # 自条件读出（P4 真接线）
             + self.bind_gain * b['X'][prev])
        st['ptid'][:, 0] = tid.astype(np.uint8)
        if p2 == 0:                                       # 画布满 ⇒ 一次闭式精修
            F = np.einsum('cd,bcm->bdm', b['Gfold'], st['buf'])  # (B,C,M)
            tau = (F.real ** 2 + F.imag ** 2).astype(np.float32)
            thr = float(np.quantile(tau, self.gate_quantile))
            gate = (tau > thr)                            # EntropyBound 硬门（σ-free）
            req = (F * gate).sum(1)                       # (B,M) 提交摘要
            refine = req.real @ b['Pout'].T               # (B,D)
            r = r + self.refine_gain * refine
            st['sc'] = (F * gate).mean(1)                 # 自条件摘要（P4）
            st['tau'][:, 0] = thr
            st['tau'][:, 1] = float(gate.mean())
        return r, st


class DiffusionCanvasAdapter:
    """单路适配：建模台 / 召回台复用同一份批量实现（nb=1）。"""

    def __init__(self, batch=None, **kw):
        self.batch = batch or DiffusionCanvasBatch(**kw)
        self.name = 'diffusion-canvas'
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


def diffusion_canvas_fold(**kw):
    """返回批量档与单路适配器（同一实现，便于对偶与质量核验）。"""
    b = DiffusionCanvasBatch(**kw)
    return b, DiffusionCanvasAdapter(b)
