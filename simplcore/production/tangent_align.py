# -*- coding: utf-8 -*-
"""中心化切空间对齐（微缩 SGC 原生重实现，纯 numpy/stdlib，opt-in）。

机制来源（**只吸收公开描述，不含第三方代码/权重/数据**）：
``vanwayplus/open_solved_jepa`` 的 Zero-Template Centered Tangent Alignment：
语言不对齐静态画面 ``z_t``，而是对齐潜在状态位移 ``Δz = z_{t+τ} − z_t``；
语料中心化 ``e_c = e(u) − ē`` 剥离静态名词的共享能量；状态条件化双线性
切空间头 ``m̂ = W_lin·e_c + J_ψ(sg(z_t))·P_sem·e_c``；混合对齐损失
Linear CKA + Cosine + Norm + Pairwise Delta；零搜索 4-slot 动作头
``G([z, m̂, z⊙m̂, A(a_prev)])``。Angle = Task / Length = Speed / ± = Flip。

与 SGC 的关系（本文件新增的部分）：
* 固定 ``z_t`` 时 ``m̂`` 对 ``e_c`` **严格线性**，可写成 ``M(z_t)·e_c``；
  ``M`` 由常数 ρ/θ 的时不变注入 + 确定性状态条件化给出，无 QKV、无 softmax
  成对打分、无跨槽归一化、无输入依赖状态转移（LTI 与 Mamba 的分界不变）。
* 该项目自报的硬局限「Memoryless Markov Bottleneck」由 :func:`memory_context`
  补：把 ``InferenceEngine.init_state`` 的 O(1) 常驻状态拍平成**固定维**历史
  向量，作为逐通道确定性缩放接入，不缓存历史 token、不随 L 增长。
  这是 SGC 独有的固定状态记忆，不是对该项目 LIBERO 读数的修复声明。

缺省行为：本模块不被服务路径导入，纯 opt-in；不改任何既有实现的逐位行为。
"""
from __future__ import annotations
import math
from typing import Any, Dict, Sequence

import numpy as np

from .engine import POLE_BANK


def corpus_center(text_emb: np.ndarray, corpus_mean: np.ndarray) -> np.ndarray:
    """零模板语料中心化：``e_c = e(u) − ē``（剥离静态名词共享能量）。"""
    e = np.asarray(text_emb, dtype=np.float64)
    m = np.asarray(corpus_mean, dtype=np.float64)
    if e.shape != m.shape:
        raise ValueError("text_emb / corpus_mean shape mismatch")
    return e - m


def static_energy_share(text_emb: np.ndarray, corpus_mean: np.ndarray) -> float:
    """静态名词（语料均值）能量占原始文本向量的比例，用于可判定对照。"""
    e = np.asarray(text_emb, dtype=np.float64)
    m = np.asarray(corpus_mean, dtype=np.float64)
    return float(np.dot(m, m) / max(np.dot(e, e), 1e-12))


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA（中心化 Gram 的 HSIC 线性近似，微缩确定性实现）。"""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    y = np.atleast_2d(np.asarray(y, dtype=np.float64))
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    hsic = float(np.sum((xc.T @ xc) * (yc.T @ yc)))
    nx = float(np.linalg.norm(xc.T @ xc)); ny = float(np.linalg.norm(yc.T @ yc))
    return hsic / max(nx * ny, 1e-12)


class CenteredTangentHead:
    """状态条件化双线性切空间头；固定状态下对 ``e_c`` 严格线性。

    ``J_ψ(sg(z_t))`` 的微缩代理是确定性线性 + tanh（常数权重，不训练、不打分）；
    ``sg`` 语义由 `linear_map` 显式固化：给定状态先算好 ``M(z_t)``，整个头部
    对文本向量只有一次矩阵乘，不存在隐式可微路由或注意力聚合。
    """

    def __init__(self, text_dim: int, state_dim: int,
                 sem_dim: int = 8, seed: int = 20261218):
        rng = np.random.default_rng(seed)
        s = 1.0 / math.sqrt(max(text_dim, 1))
        self.W_lin = rng.uniform(-s, s, (state_dim, text_dim))
        self.P_sem = rng.uniform(-s, s, (sem_dim, text_dim))
        self.J_w = rng.uniform(-s, s, (state_dim, sem_dim)) / math.sqrt(max(sem_dim, 1))
        self.text_dim, self.state_dim, self.sem_dim = text_dim, state_dim, sem_dim

    def linear_map(self, z_t: np.ndarray) -> np.ndarray:
        """返回 ``M(z_t)``，使 ``m̂ = M(z_t)·e_c``（可证严格线性）。"""
        z = np.asarray(z_t, dtype=np.float64).reshape(-1)
        if z.size != self.state_dim:
            raise ValueError("state dim mismatch")
        p = np.tanh(_state_probe(z, self.sem_dim))[None, :]
        j = self.J_w * p                       # J_ψ(sg(z_t)): (state_dim, sem_dim)
        return self.W_lin + j @ self.P_sem     # (state_dim, text_dim)

    def tangent(self, z_t: np.ndarray, e_c: np.ndarray) -> np.ndarray:
        """``m̂_t(z_t, u) ∈ T_{z_t}M_z``，Angle=Task / Length=Speed / ±=Flip。"""
        return self.linear_map(z_t) @ np.asarray(e_c, dtype=np.float64).reshape(-1)


def _state_probe(z: np.ndarray, sem_dim: int) -> np.ndarray:
    """确定性的状态摘要（无参数、无打分）：实极点组加权 + 前 sem_dim 维。"""
    w = (np.arange(len(POLE_BANK), dtype=np.float64) + 1.0) ** -0.5
    w /= w.sum()
    k = min(sem_dim, z.size)
    out = np.zeros(sem_dim, dtype=np.float64)
    out[:k] = z[:k] * (w[:k] if k <= len(w) else 1.0)
    return out


def align_loss(m_hat: np.ndarray, dz: np.ndarray,
               pair_m: np.ndarray | None = None,
               pair_d: np.ndarray | None = None) -> Dict[str, float]:
    """混合对齐损失：Linear CKA + Cosine + Norm + Pairwise Delta（分项可审计）。"""
    m = np.asarray(m_hat, dtype=np.float64).reshape(1, -1)
    d = np.asarray(dz, dtype=np.float64).reshape(1, -1)
    cos = float((m @ d.T)[0, 0] / max(np.linalg.norm(m) * np.linalg.norm(d), 1e-12))
    cka = linear_cka(m, d)
    norm = float(abs(np.linalg.norm(m) - np.linalg.norm(d))
                 / max(np.linalg.norm(d), 1e-12))
    if pair_m is not None and pair_d is not None:
        pm = np.atleast_2d(np.asarray(pair_m, dtype=np.float64))
        pd = np.atleast_2d(np.asarray(pair_d, dtype=np.float64))
        delta = float(np.mean(np.linalg.norm((pm[:, None] - pm[None, :])
                                            - (pd[:, None] - pd[None, :]), axis=-1)))
    else:
        delta = 0.0
    return dict(linear_cka=cka, cosine=cos, norm=norm, pairwise_delta=delta,
                total=(1.0 - cka) + (1.0 - cos) + norm + delta)


def four_slot_actor(z: np.ndarray, m_hat: np.ndarray, a_prev: np.ndarray,
                    W: np.ndarray, A: np.ndarray | None = None) -> np.ndarray:
    """零搜索 4-slot 动作头 ``G([z, m̂, z⊙m̂, A(a_prev)])``，单次确定性前向。"""
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    m = np.asarray(m_hat, dtype=np.float64).reshape(-1)
    a = np.asarray(a_prev, dtype=np.float64).reshape(-1)
    if not (z.size == m.size):
        raise ValueError("z / m_hat dim mismatch")
    aa = (A @ a) if A is not None else np.pad(a, (0, max(0, z.size - a.size)))[:z.size]
    slots = np.concatenate([z, m, z * m, aa])
    W = np.asarray(W, dtype=np.float64)
    if W.shape[1] != slots.size:
        raise ValueError("W shape mismatch")
    return np.tanh(W @ slots)


def memory_context(state: Dict[str, Any], out_dim: int) -> np.ndarray:
    """把 O(1) 常驻状态拍平成固定维历史向量（补 memoryless 瓶颈）。

    输出维度只由 ``out_dim`` 决定，与对话轮数、累计 token 数、序列长度无关；
    可经 ``migrate.export_state`` 跨实例搬运。逐通道缩放，不是打分/归一化。
    """
    chunks = []
    for s in state["layers"]:
        for k in ("y1", "y2", "pb"):
            chunks.append(np.asarray(s[k], dtype=np.float64).mean(axis=(0, 1)))
        for b in s["buf"]:
            chunks.append(np.asarray(b, dtype=np.float64).mean(axis=0))
        chunks.append(np.asarray(float(s["t"]), dtype=np.float64).reshape(1))
    v = np.concatenate(chunks) if chunks else np.zeros(out_dim)
    if v.size < out_dim:
        v = np.pad(v, (0, out_dim - v.size))
    return v[:out_dim].copy()


def state_conditioned_tangent(head: CenteredTangentHead, z_t: np.ndarray,
                             e_c: np.ndarray, state: Dict[str, Any]) -> np.ndarray:
    """切空间向量 × O(1) 历史上下文的逐通道确定性缩放（无 softmax/打分）。"""
    m = head.tangent(z_t, e_c)
    h = memory_context(state, m.size)
    return m * (1.0 + np.tanh(h))
