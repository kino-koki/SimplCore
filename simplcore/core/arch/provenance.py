# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""谱溯源守卫 · 证书 A/B（provenance certificates）。

《谱溯源守卫 · 工程定稿》落地：把「证据」从学习目标变成**可计算证书**。

    K[τ, d] = Σ_m coef[m,d] · h_m[τ],   h_m[τ] = ρ_m^τ · sin((τ+1)θ_m)/sinθ_m
    u_s     = 门控输入（内容门之后）
    w_m(τ,d) = |coef[m,d]| · ρ_m^τ        ← 两张证书共用同一组系数，一次遍历

* **证书 A · 可达界**::
      R(τ) = max_d Σ_m w_m(τ,d) / max_d Σ_m w_m(0,d)
      R(τ*) < ε ⟹ 距离 τ* 的内容不可能经 mixer 到达输出
* **证书 B · 归因（恒等式，非近似）**::
      cov(t,S) = ‖ Σ_{s∈S} K[t−s] ⊙ u_s ‖₁ / (‖ long_t ‖₁ + ε)
      long_t   = Σ_{s≤t} K[t−s] ⊙ u_s
* **副产品 · 门同意度** ``ḡ_s = mean_d σ(W_g h_s)_d``，把「够不着」
  （核衰减）与「够得着但门关了」（模型主动不用）分开。

为什么是纯 NumPy
----------------
本模块是**纯函数**、零 torch 依赖、零新增参数、零额外前向：所有输入都是
既有 SGC 的 ``coef`` / ``rho`` / ``theta`` / 门控输入 ``u`` / 内容门 logits。
「能用恒等式算的，不许训头」——证书 A/B 不引入任何可学习头。
可用 NumPy 独立复算，与 ``sgc.py`` 的 ``K[τ,d] = Σ_m coef[m,d]·psi_m[τ]``
及逐步二阶 IIR 状态逐位同形（守护测试锁死）。

价值通道只读
------------
``read_only_value_channel`` 返回 writeable=False 的只读数组：宪法作为只读
前缀注入，detach、无梯度路径、**无写路径**。模型不能改价值源——不是
「被训练得不想改」，是写路径不存在。

诚实边界（R4）
--------------
* mixer 级，非模型级：证书证明「谱记忆没取到」，不证明「模型不可能知道」；
  残差流可跨层搬运。
* 可达界必要非充分：``R(τ*)<ε`` → 确定没经 mixer 取到；``R(τ*)≥ε`` → 什么也没说。
* 只覆盖上下文内幻觉：闭卷世界知识型在射程外，证书 B 无事可做。
* **无评测不宣称抗幻觉**：证书是设计，实测由 ``scripts/provenance_guard.py``
  与 ``docs/PROVENANCE_GUARD_REPORT.md`` 给出，跑完带引文评测集之前一个字
  都不能写成结论。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence

import numpy as np

EPS = 1e-12
DEFAULT_EPS_REACH = 1e-3


# --------------------------------------------------------------------------
# 共用系数：一次遍历同时产出两张证书
# --------------------------------------------------------------------------
def kernel_envelope(coef: np.ndarray, rho: np.ndarray,
                    tau: float | np.ndarray) -> np.ndarray:
    """``w_m(τ,d) = |coef[m,d]| · ρ_m^τ``。

    coef: (M,D)；rho: (M,)；tau: scalar 或 (T,)。
    返回 (M,D) 或 (T,M,D)。这是两张证书**共用**的同一组系数。
    """
    c = np.abs(np.asarray(coef, dtype=np.float64))
    r = np.clip(np.asarray(rho, dtype=np.float64).reshape(-1), 1e-9,
                1.0 - 1e-9)
    t = np.asarray(tau, dtype=np.float64)
    decay = r[None, :] ** t.reshape(-1, 1)          # (T,M)
    w = c[None, :, :] * decay[:, :, None]            # (T,M,D)
    return w[0] if t.ndim == 0 else w


def iir_impulse(rho: np.ndarray, theta: np.ndarray, L: int) -> np.ndarray:
    """``h_m[n] = ρ_m^n · sin((n+1)θ_m)/sinθ_m``，标准二阶 IIR 冲激响应。

    与 ``scripts/production_train_bench.py::_iir_kernel_analytic`` 同源闭式；
    ``step()`` 的递推 ``z[t]=a·z[t−1]+b·z[t−2]+u[t]``（a=2ρcosθ, b=−ρ²）
    的冲激响应逐位等于本函数。
    """
    r = np.clip(np.asarray(rho, dtype=np.float64).reshape(-1, 1), 1e-9,
                1.0 - 1e-9)
    th = np.asarray(theta, dtype=np.float64).reshape(-1, 1)
    n = np.arange(int(L), dtype=np.float64)[None, :]
    sn = np.sin(th)
    sn = np.where(np.abs(sn) < 1e-8, 1e-8, sn)
    return r ** n * np.sin((n + 1.0) * th) / sn        # (M,L)


def psi_kernel(coef: np.ndarray, rho: np.ndarray, theta: np.ndarray,
               L: int) -> np.ndarray:
    """``K[τ,d] = Σ_m coef[m,d]·h_m[τ]``，返回 (L,D)。

    系数口径说明：``sgc.py`` 的 ``psi_m[τ]=ρ^τ·sin((τ+1)θ)`` 与这里
    ``h_m[τ]=psi_m[τ]/sinθ_m`` 只差一个常数 ``sinθ_m``，可由 ``coef``
    逐基吸收（与 ``_coef_eff`` 同源）；因此本证书与既有 mixer 是同一算子。
    """
    h = iir_impulse(rho, theta, L)                     # (M,L)
    c = np.asarray(coef, dtype=np.float64)             # (M,D)
    return h.T @ c                                     # (L,D)


def iir_state_readout(u: np.ndarray, coef: np.ndarray, rho: np.ndarray,
                      theta: np.ndarray) -> np.ndarray:
    """逐步二阶 IIR 递推的读出（守护测试用；O(1) 状态、与 L 无关）。

    ``z_m[t,d] = a_m·z_m[t−1,d] + b_m·z_m[t−2,d] + u[t,d]``，
    ``a=2ρcosθ, b=−ρ²``；读出 ``long[t,d] = Σ_m coef[m,d]·z_m[t,d]``。
    与 ``psi_kernel`` 的因果卷积逐位同形。
    """
    x = np.asarray(u, dtype=np.float64)                # (L,D)
    L, D = x.shape
    r = np.clip(np.asarray(rho, dtype=np.float64).reshape(-1), 1e-9,
                1.0 - 1e-9)
    th = np.asarray(theta, dtype=np.float64).reshape(-1)
    M = r.size
    a = 2.0 * r * np.cos(th)                           # (M,)
    b = -(r ** 2)                                      # (M,)
    z1 = np.zeros((M, D)); z2 = np.zeros((M, D))
    c = np.asarray(coef, dtype=np.float64)
    out = np.empty((L, D))
    for t in range(L):
        z0 = a[:, None] * z1 + b[:, None] * z2 + x[t][None, :]
        out[t] = (c * z0).sum(axis=0)
        z2, z1 = z1, z0
    return out


# --------------------------------------------------------------------------
# 证书 A · 可达界
# --------------------------------------------------------------------------
def decay_reach(coef: np.ndarray, rho: np.ndarray, tau: float,
                eps: float = DEFAULT_EPS_REACH) -> Dict[str, object]:
    """``R(τ) = max_d Σ_m w_m(τ,d) / max_d Σ_m w_m(0,d)``。

    ``R(τ*) < ε`` ⇒ 距离 τ* 的内容**不可能经 mixer 到达输出**（结构性不可达）。
    返回 dict 便于证书链与决策层直接消费。
    """
    w0 = kernel_envelope(coef, rho, 0.0)               # (M,D)
    wt = kernel_envelope(coef, rho, float(tau))         # (M,D)
    den = float(np.max(w0.sum(axis=0)))
    num = float(np.max(wt.sum(axis=0)))
    R = num / (den + EPS)
    return dict(reach=float(R), tau=float(tau), eps=float(eps),
                unreachable=bool(R < eps),
                numerator=num, denominator=den)


def reach_margin_loss(coef: np.ndarray, rho: np.ndarray, tau_star: float,
                      eps: float = DEFAULT_EPS_REACH,
                      sparse_penalty: float = 0.0) -> Dict[str, float]:
    """训练期损失 1：``L = max(0, log ε − log R(τ*))``。

    把可达裕度推到 ``R(τ*) ≥ ε``；配稀疏惩罚防 ``ρ→1`` 撞数值误差累积。
    纯 NumPy 可复算；torch 侧开关 ``--reach-margin`` 默认关。
    """
    R = float(decay_reach(coef, rho, tau_star, eps)["reach"])
    margin = max(0.0, float(np.log(eps)) - float(np.log(R + EPS)))
    # 稀疏惩罚：ρ 越靠近 1 代价越大（数值误差累积的解析护栏）
    r = np.clip(np.asarray(rho, dtype=np.float64), 1e-9, 1.0 - 1e-9)
    sparse = float(sparse_penalty * np.sum(-np.log1p(-r)))
    return dict(loss=float(margin + sparse), margin=margin,
                sparse=sparse, reach=R)


# --------------------------------------------------------------------------
# 证书 B · 归因（恒等式，非近似）
# --------------------------------------------------------------------------
def span_coverage(K: np.ndarray, u: np.ndarray, t: int,
                  S: Iterable[int], eps: float = EPS) -> Dict[str, object]:
    """``cov(t,S) = ‖Σ_{s∈S} K[t−s]⊙u_s‖₁ / (‖long_t‖₁ + ε)``。

    ``long_t = Σ_{s≤t} K[t−s]⊙u_s`` 是**真实前向**的谱状态，不是文本相似度。
    S 之外的 prefix 不进分子；这正是「从哪来」的可计算证书。
    """
    k = np.asarray(K, dtype=np.float64)                # (L,D)
    x = np.asarray(u, dtype=np.float64)                # (L,D)
    t = int(t)
    assert 0 <= t < x.shape[0]
    lag = np.arange(t + 1)
    contrib = k[t - lag] * x[:t + 1]                   # (t+1,D) 逐位置贡献
    long_t = contrib.sum(axis=0)
    S = np.asarray(sorted({int(s) for s in S if 0 <= int(s) <= t}),
                   dtype=int)
    num = float(np.abs(contrib[S].sum(axis=0)).sum())
    den = float(np.abs(long_t).sum())
    return dict(coverage=float(num / (den + eps)), numerator=num,
                denominator=den, span=S.tolist(), t=t)


def gate_consent(gate_logits: np.ndarray) -> np.ndarray:
    """``ḡ_s = mean_d σ(W_g h_s)_d``；把核衰减与模型主动不用分开。"""
    g = np.asarray(gate_logits, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-g)).mean(axis=-1)


def hard_negative_cov_loss(K: np.ndarray, u_pos: np.ndarray,
                           u_neg: np.ndarray, t: int, S: Sequence[int],
                           tau_pos: float = 0.6,
                           tau_neg: float = 0.2) -> Dict[str, float]:
    """训练期损失 2：硬负例归因（数字替换 / 否定翻转 / 实体交换）。

    要求 ``cov(S⁺)≥τ⁺`` 且 ``cov(S⁻)≤τ⁻``。cov 从真实前向算出，不是文本
    相似度：把 3 换成 5，若模型真把「3 倍」编进谱状态，cov 会实质下降；
    只记住句式则不会。
    """
    cp = span_coverage(K, u_pos, t, S)["coverage"]
    cn = span_coverage(K, u_neg, t, S)["coverage"]
    lp = max(0.0, float(tau_pos) - cp)
    ln = max(0.0, cn - float(tau_neg))
    return dict(loss=float(lp + ln), cov_pos=float(cp), cov_neg=float(cn),
                margin=float(cp - cn), lp=lp, ln=ln)


# --------------------------------------------------------------------------
# 一次计算：两张证书 + 门同意度
# --------------------------------------------------------------------------
@dataclass
class Certificates:
    reach: float
    coverage: float
    gate_consent: float
    tau_star: float
    eps: float
    span: Sequence[int]
    t: int
    kernel_lti: bool = True
    zero_new_params: bool = True
    identity_not_approximation: bool = True

    def as_dict(self) -> Dict[str, object]:
        return dict(reach=self.reach, coverage=self.coverage,
                    gate_consent=self.gate_consent, tau_star=self.tau_star,
                    eps=self.eps, span=list(self.span), t=self.t,
                    kernel_lti=self.kernel_lti,
                    zero_new_params=self.zero_new_params,
                    identity_not_approximation=self.identity_not_approximation)


def certificates(coef: np.ndarray, rho: np.ndarray, theta: np.ndarray,
                 u: np.ndarray, gate_logits: np.ndarray,
                 t: int, S: Sequence[int], tau_star: float,
                 eps: float = DEFAULT_EPS_REACH) -> Certificates:
    """共用同一组 ``w_m(τ,d)``，一次遍历同时产出两张证书 + 门同意度。

    默认配置零成本：mixer 加 0 参数、0 额外前向、每 token +O(M)；
    关闭后与基线逐位相同（本函数不改变任何参数或前向）。
    """
    L = int(np.asarray(u).shape[0])
    A = decay_reach(coef, rho, tau_star, eps)
    K = psi_kernel(coef, rho, theta, L)
    B = span_coverage(K, u, t, S)
    g = float(np.mean(gate_consent(gate_logits)))
    return Certificates(reach=float(A["reach"]), coverage=float(B["coverage"]),
                        gate_consent=g, tau_star=float(tau_star), eps=float(eps),
                        span=list(S), t=int(t))


# --------------------------------------------------------------------------
# 价值通道只读
# --------------------------------------------------------------------------
def read_only_value_channel(prefix: np.ndarray) -> np.ndarray:
    """宪法作为只读前缀注入：detach、**无写路径**、无梯度路径。

    返回 ``writeable=False`` 的只读视图；任何写入尝试抛 ``ValueError``。
    这不是「被训练得不想改」，是写路径不存在。
    """
    v = np.array(prefix, dtype=np.float64, copy=True)
    v.flags.writeable = False
    return v


__all__ = [
    "EPS", "DEFAULT_EPS_REACH", "kernel_envelope", "iir_impulse",
    "psi_kernel", "iir_state_readout", "decay_reach", "reach_margin_loss",
    "span_coverage", "gate_consent", "hard_negative_cov_loss",
    "Certificates", "certificates", "read_only_value_channel",
]
