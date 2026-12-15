# -*- coding: utf-8 -*-
"""
R23 训练期 teacher 监督信号生成器 —— **TRAIN_ONLY，不进任何学生推理前向**。
=========================================================================
用途：给「谱域蒸馏」链路提供 soft target，验证
    「teacher 用 attention 不破纯度，因为纯度是学生前向属性」。

★ 严格界线（R23 V4 会逐条断言）：
  1. 本模块只在**训练期**被调用，产出固定数组后即退出；
  2. 学生模块 `r23_runtime.py` 的 import 闭包**不含**本模块；
  3. 删除本模块后，学生推理链仍完整跑通；
  4. purity 守卫扫描的是**学生前向闭包**，不是整个磁盘；
  5. 本地是最小单层 causal attention 作为监督代理，
     **不是 MiniCPM5-1B、不是 TS2SC 真蒸馏、能力保留率 NOT_VERIFIED**。

这是用户路线 Step 2「从搬运升级成蒸馏」的**可执行协议骨架**，
不是 milestone 宣称。
"""
from __future__ import annotations
import numpy as np


def _softmax_rows(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def teacher_causal_attention(ids, V, D=8, seed=0):
    """最小单层 causal attention → 返回 soft target 分布 (L,V)。

    只在训练期构造监督信号。含 QKᵀ / softmax 是刻意的：
    它证明「监督信号可以来自 attention，而学生前向仍然零注意力」。
    """
    rng = np.random.default_rng(seed)
    E = rng.normal(0, 1 / np.sqrt(D), (V, D))
    Wq = rng.normal(0, 1 / np.sqrt(D), (D, D))
    Wk = rng.normal(0, 1 / np.sqrt(D), (D, D))
    Wv = rng.normal(0, 1 / np.sqrt(D), (D, D))
    Wo = rng.normal(0, 1 / np.sqrt(D), (D, V))
    X = E[ids]
    Q, K, Vv = X @ Wq, X @ Wk, X @ Wv
    L = len(ids)
    scores = Q @ K.T / np.sqrt(D)
    mask = np.triu(np.ones((L, L)), 1) * (-1e9)
    A = _softmax_rows(scores + mask)
    out = A @ Vv
    logits = out @ Wo
    return _softmax_rows(logits).astype(np.float64)


def make_targets(corpus_path, n_tokens=256, seed=0):
    raw = open(corpus_path, "rb").read()[:n_tokens + 1]
    chars = sorted(set(raw)); c2i = {c: i for i, c in enumerate(chars)}
    ids = np.array([c2i[c] for c in raw], dtype=np.int64)
    return dict(ids=ids, V=len(chars), targets=teacher_causal_attention(
        ids, len(chars), D=8, seed=seed))


TEACHER_ONLY_TAG = "TRAIN_ONLY_MODULE__NOT_IN_STUDENT_FORWARD"
