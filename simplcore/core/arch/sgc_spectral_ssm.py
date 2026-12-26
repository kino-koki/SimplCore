# -*- coding: utf-8 -*-
# purity: sgc-native
"""SGC 谱态扩容：阻尼振荡基字典的 LTI 状态空间扩维。

为什么是「SGC 自身数学本质」的扩容
----------------------------------
``SpectralGlobalConv`` 的每层混合是 M 个阻尼振荡基的因果卷积，等价于一个
对角化（复共轭极点）状态空间模型::

    psi_k[tau] = rho_k^tau * sin((tau + 1) * theta_k)
    y[t,d]     = sum_k coef[k,d] * (psi_k * u)[t,d]

递推侧是二阶 IIR（每基每通道两个状态），训练侧是 FFT 卷积。两者成立的前提
只有一个：**极点 (rho_k, theta_k) 不随输入、不随时间变化**（LTI）。Mamba 的
做法恰恰是打破这个前提（Delta_t / B_t / C_t 由输入生成），换来内容选择性，
同时失去卷积形式、必须改走硬件感知并行 scan，且需要定制融合 kernel。

本模块往**另一个方向**扩容：保持 LTI 前提不动，把基字典从 M 扩到
K = M * expansion_rank，极点由同一组 (rho_m, theta_m) 做确定性的多分辨率分片
派生，因此

* 训练仍是**一次** ``fft_causal_conv``（核长度仍是 L，只是字典列更多）；
* 流式仍是 O(1) 二阶 IIR，状态 2*K*D 与 L 无关；
* 极点常数 ⇒ 整段 / 分块 / 流式三形式严格对偶，可由闭式齐次解无损续接；
* 没有 Delta_t、没有输入依赖状态转移、没有 softmax 兼容性打分、没有 Q/K/V
  三投影、没有跨槽归一化权重、没有 RoPE / 位置表、没有随 L 增长的缓存。

它是**加性旁路**：SGC 主干的核、门控、局部卷积、瞬时项、out_proj 一个不动；
本模块只在扩容开关开启时才被构造；开关关闭时主干一个字节不变（不替换 SGC 本身）。

与 SSM 谱系的关系
------------------
这是 S4/S4D 式「对角状态扩维」，但用的是 SGC 自带的**复振荡极点族**（可表达
周期性记忆，decay-only 的 S4D/Mamba 对角 A 不能），并且不引入任何 LTV 成分。
相对 Mamba 的取舍是明确的：不买内容选择性，只买**谱分辨率与状态容量**；
内容选择性由哈希定容表通路（``spectral_product_memory.py``）以离散数据
结构的确定性状态转移提供，不经过 softmax 打分矩阵。

派生网格
--------
    rho_{m,r}   = rho_m ** alpha_r,      alpha_r = 1 / (1 + r * decay_spread)
    theta_{m,r} = clamp(theta_m * beta_r, floor, pi - 1e-3)
    beta_r      = 1 + phi * (r - (R-1)/2) / R,   phi = 0.382 (黄金比扰动)

r=0 时 alpha=1、beta≈1 ⇒ 新字典包含原 SGC 基组（加性扩容不会降性能）。
扰动保证分片之间不共线；构造时用 ``_assert_no_common_zero`` 做公共零点守护。
alpha/beta 是**构造期冻结的常数**，不是输入的函数；可学的是 raw_rho/raw_theta
与 coef，它们对整段序列共享。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn

from .sgc import (THETA_CLAMP_HI, _assert_no_common_zero, _init_oscillator_grid,
                  _logit, fft_causal_conv, recurrent_dtype, theta_clamp_floor)

__all__ = ["SpectralStateBank", "BankState"]

_PHI = 0.382  # 黄金比扰动系数：非模式化分片，避免均匀网格的代数公共零点


@dataclass
class BankState:
    """谱态扩容旁路的常驻递推状态，与序列长度无关。

    y1 / y2: (B, K, D) 二阶 IIR 的最近 / 上一次状态（每基每通道）。
    length: 已消费 token 数（诊断用，不参与算子）。
    """

    y1: torch.Tensor
    y2: torch.Tensor
    length: int = 0

    def num_bytes(self) -> int:
        return (self.y1.numel() * self.y1.element_size()
                + self.y2.numel() * self.y2.element_size())


class SpectralStateBank(nn.Module):
    """LTI 谱态扩容旁路：K = M*R 个阻尼振荡基的 FFT / IIR 双形式算子。

    Args:
        dim: 通道宽 D。
        num_bases: SGC 主干基组数 M（派生源）。
        expansion_rank: 每基的分片数 R，K = M*R。
        decay_spread: alpha_r 的分片间距（0 ⇒ 所有分片重合，仅用于退化对照）。
        decay_max: 与 SGC 主干一致的最长衰减时间常数。
        init_mode: 派生源网格的初始化模式（推荐 ``linear``）。
        kernel_norm: ``analytic_l2`` 时把每个基的无限时域 L2 能量倒数吸收进
            coef，消除注入幅度随 L 漂移；与 SGC 主干同口径。
        fft_dtype: FFT 工作精度。
    """

    def __init__(self, dim: int, num_bases: int = 32,
                 expansion_rank: int = 4, decay_spread: float = 1.0,
                 decay_max: float = 8192.0, init_mode: str = "linear",
                 kernel_norm: str = "analytic_l2",
                 coef_init_std: float = 0.02,
                 gain_init: float = 0.3,
                 fft_dtype: Optional[torch.dtype] = torch.float32) -> None:
        super().__init__()
        if dim <= 0 or num_bases <= 0 or expansion_rank <= 0:
            raise ValueError("dim / num_bases / expansion_rank must be positive")
        if kernel_norm not in ("none", "analytic_l2"):
            raise ValueError("kernel_norm must be 'none' | 'analytic_l2'")
        if init_mode not in ("logfreq", "hybrid", "linear"):
            raise ValueError("init_mode must be 'logfreq' | 'hybrid' | 'linear'")
        self.dim = int(dim)
        self.M = int(num_bases)
        self.R = int(expansion_rank)
        self.K = self.M * self.R
        self.decay_spread = float(decay_spread)
        self.kernel_norm = kernel_norm
        self.fft_dtype = fft_dtype
        self._theta_floor = theta_clamp_floor(decay_max)

        rho0, theta0 = _init_oscillator_grid(self.M, decay_max, mode=init_mode)
        # 分片因子：构造期冻结的常数（不进入 state_dict，不随输入变化）。
        r = torch.arange(self.R, dtype=torch.float64)
        alpha = 1.0 / (1.0 + r * self.decay_spread)
        beta = 1.0 + _PHI * (r - (self.R - 1) / 2.0) / max(self.R, 1)
        rho_k = (rho0.double().unsqueeze(1) ** alpha.view(1, -1)).reshape(-1)
        theta_k = (theta0.double().unsqueeze(1) * beta.view(1, -1)).reshape(-1)
        theta_k = theta_k.clamp(self._theta_floor, THETA_CLAMP_HI)
        # 守护：非模式化网格也不得有 (近) 公共零点，否则该 tau 上核恒为零。
        _assert_no_common_zero(theta_k.float(), self.K)

        self.raw_rho = nn.Parameter(_logit(rho_k.float()))
        self.raw_theta = nn.Parameter(_logit(theta_k.float() / math.pi))
        # 小非零初值（与主干 coef 的 0.02 同口径）：coef=0 时核完全不依赖
        # rho/theta，极点参数的梯度从 step0 起恒为 0，且旁路前若干步输出恒 0
        # ⇒ 短训练里扩容轴事实上没接通。开启旋钮就是要用它，故不再以恒 0
        # 起步；逐位不变的保证由**开关关闭时**不构造本模块承担。
        self.coef = nn.Parameter(torch.randn(self.K, dim) * coef_init_std)
        self.bank_gain = nn.Parameter(torch.tensor(float(gain_init)))

    # -- 极点 / 核 ---------------------------------------------------------
    def oscillator_params(self) -> Tuple[torch.Tensor, torch.Tensor]:
        rho = torch.sigmoid(self.raw_rho).clamp(max=1.0 - 1e-6)
        theta = (torch.sigmoid(self.raw_theta) * math.pi).clamp(
            self._theta_floor, THETA_CLAMP_HI)
        return rho, theta

    def _psi_l2_inv(self, dtype) -> Optional[torch.Tensor]:
        """无限时域能量倒数平方根（K,），闭式与 SGC 主干逐条同源。"""
        if self.kernel_norm == "none":
            return None
        rho, theta = self.oscillator_params()
        rho, theta = rho.to(dtype), theta.to(dtype)
        z = (rho * rho).clamp(max=1.0 - 1e-7)
        c = torch.cos(2.0 * theta)
        denom = (1.0 - 2.0 * z * c + z * z).clamp_min(1e-12)
        e2 = 0.5 / (1.0 - z) - 0.5 * (c - z) / denom
        return torch.rsqrt(e2.clamp_min(1e-8))

    def _coef_eff(self, dtype) -> torch.Tensor:
        c = self.coef.to(dtype)
        inv = self._psi_l2_inv(dtype)
        return c if inv is None else c * inv.unsqueeze(1)

    def build_kernel(self, length: int, device=None, dtype=None) -> torch.Tensor:
        """(L, D) 因果核；任意 L 可物化，无 max_len 截断。"""
        rho, theta = self.oscillator_params()
        device = device if device is not None else self.coef.device
        dtype = dtype if dtype is not None else self.coef.dtype
        tau = torch.arange(length, device=device, dtype=dtype).unsqueeze(0)
        log_rho = torch.log(rho.to(dtype)).unsqueeze(1)
        psi = torch.exp(log_rho * tau) * torch.sin(
            (tau + 1.0) * theta.to(dtype).unsqueeze(1))          # (K, L)
        c = self._coef_eff(dtype)
        return (c.t() @ psi).t().contiguous()                      # (L, D)

    # -- 整段（训练主路径，O(L log L)，无逐步循环）------------------------
    def forward(self, u: torch.Tensor) -> torch.Tensor:
        kernel = self.build_kernel(u.shape[1], device=u.device, dtype=u.dtype)
        y = fft_causal_conv(u, kernel, self.fft_dtype)
        return self.bank_gain.to(y.dtype) * y

    # -- 齐次解（chunk 续接，闭式、无逐步循环）----------------------------
    def _homogeneous(self, st: BankState, rd):
        rho, theta = self.oscillator_params()
        rho, theta = rho.to(rd), theta.to(rd)
        a = st.y1.to(rd)
        y2 = st.y2.to(rd)
        rb = rho.view(1, -1, 1)
        cos_t = torch.cos(theta).view(1, -1, 1)
        sin_t = torch.sin(theta).clamp(min=1e-3).view(1, -1, 1)
        b_osc = (a * cos_t - rb * y2) / sin_t
        rho2 = rb * rb
        small = (theta < 1e-3).view(1, -1, 1)
        a_eff = torch.where(small, 2.0 * rb * a - rho2 * y2, a)
        b_eff = torch.where(small, rb * a - rho2 * y2, b_osc)
        return rho, theta, a_eff, b_eff, small

    def _free_response(self, u: torch.Tensor, st: BankState) -> torch.Tensor:
        """上一块末状态在本块上的齐次响应 (B,T,D)，与 IIR 递推同一算子。"""
        B, T, D = u.shape
        rd = st.y1.dtype
        rho, theta, a_eff, b_eff, _ = self._homogeneous(st, rd)
        tau = torch.arange(T, device=u.device, dtype=rd).view(1, -1)
        log_rho = torch.log(rho.clamp(min=1e-12)).view(-1, 1)
        phase = (tau + 1.0) * theta.view(-1, 1)
        decay = torch.exp(log_rho * (tau + 1.0))
        p, q = decay * torch.cos(phase), decay * torch.sin(phase)
        r = torch.exp(log_rho * tau)
        small_m = (theta < 1e-3).view(-1, 1)          # (K,1)，保持 p/q 二维
        p = torch.where(small_m, r, p)
        q = torch.where(small_m, r * tau, q)
        coef = self._coef_eff(rd)
        out = torch.einsum("kt,bkd->btd", p, a_eff * coef.unsqueeze(0))
        out = out + torch.einsum("kt,bkd->btd", q, b_eff * coef.unsqueeze(0))
        # 与零初值卷积同口径（均不含 bank_gain），由 forward_chunk 统一乘一次。
        # 曾在此乘 gain 再在 forward_chunk 乘一次 ⇒ gain≠1 时分块对偶破裂；
        # coef=0 初值让自由响应恒 0，把该缺陷掩盖了。
        return out.to(u.dtype)

    def _tail_state(self, u: torch.Tensor, st: BankState):
        """块末 (y1, y2)：零初值卷积末两点 + 齐次解末两点（截断 BPTT 语义）。"""
        B, T, D = u.shape
        rd = st.y1.dtype
        K = self.K
        rho, theta, a_eff, b_eff, small = self._homogeneous(st, rd)
        tau = torch.arange(T, device=u.device, dtype=rd)
        log_rho = torch.log(rho.clamp(min=1e-12)).view(-1, 1)
        psi = torch.exp(log_rho * tau.view(1, -1)) * torch.sin(
            (tau + 1.0).view(1, -1) * theta.view(-1, 1))
        flip1 = psi.flip(-1)
        flip2 = (torch.cat([flip1[:, 1:], torch.zeros(K, 1, device=u.device, dtype=rd)],
                           dim=1) if T >= 2 else torch.zeros_like(flip1))
        u_rd = u.to(rd)
        z1 = torch.einsum("ks,bsd->bkd", flip1, u_rd)
        z2 = torch.einsum("ks,bsd->bkd", flip2, u_rd)

        def _h_at(t: int):
            ph = float(t + 1) * theta.view(-1, 1)
            decay = torch.exp(log_rho * float(t + 1)).view(1, -1, 1)
            osc = decay * (a_eff * torch.cos(ph).view(1, -1, 1)
                           + b_eff * torch.sin(ph).view(1, -1, 1))
            lin = (a_eff + b_eff * float(t)) * torch.exp(
                log_rho * float(t)).view(1, -1, 1)
            return torch.where(small, lin, osc)

        return z1 + _h_at(T - 1), z2 + _h_at(T - 2)

    def forward_chunk(self, u: torch.Tensor,
                      state: Optional[BankState] = None,
                      *, update_state: bool = True):
        """带跨块状态的并行前向；与 ``forward(u_full)`` 在 fp32 误差内逐位一致。"""
        B, T, D = u.shape
        kernel = self.build_kernel(T, device=u.device, dtype=u.dtype)
        y = fft_causal_conv(u, kernel, self.fft_dtype)
        if state is not None and state.length > 0:
            y = y + self._free_response(u, state)
        y = self.bank_gain.to(y.dtype) * y
        if state is None or not update_state:
            return y, state
        with torch.no_grad():
            y1, y2 = self._tail_state(u.detach(), state)
        return y, BankState(y1=y1, y2=y2, length=state.length + T)

    # -- 流式（O(1) 状态与计算）-------------------------------------------
    def init_state(self, batch: int, device, dtype) -> BankState:
        rd = recurrent_dtype(dtype)
        return BankState(
            y1=torch.zeros(batch, self.K, self.dim, device=device, dtype=rd),
            y2=torch.zeros(batch, self.K, self.dim, device=device, dtype=rd))

    @torch.no_grad()
    def step(self, u_t: torch.Tensor, st: BankState):
        """单 token 二阶 IIR；``u_t`` 为 (B,1,D) 或 (B,D)，返回 (B,1,D) 与状态。"""
        squeeze = u_t.dim() == 2
        if squeeze:
            u_t = u_t.unsqueeze(1)
        B, one, D = u_t.shape
        assert one == 1, "step() consumes exactly one position"
        rd = st.y1.dtype
        rho, theta = self.oscillator_params()
        a = (2.0 * rho * torch.cos(theta)).to(rd)
        b = (-(rho ** 2)).to(rd)
        c = torch.sin(theta).to(rd)
        um = u_t.squeeze(1).unsqueeze(1).to(rd)
        y_new = (a.view(1, self.K, 1) * st.y1
                 + b.view(1, self.K, 1) * st.y2
                 + c.view(1, self.K, 1) * um)
        st.y2, st.y1 = st.y1, y_new
        out = torch.einsum("bkd,kd->bd", y_new, self._coef_eff(rd)).unsqueeze(1)
        out = self.bank_gain.to(out.dtype) * out.to(u_t.dtype)
        st.length += 1
        return (out.squeeze(1) if squeeze else out), st

    # -- 账目 ---------------------------------------------------------------
    def state_bytes(self, batch: int = 1, dtype=torch.float32) -> int:
        it = torch.empty(0, dtype=recurrent_dtype(dtype)).element_size()
        return 2 * self.K * self.dim * batch * it

    def extra_repr(self) -> str:
        return (f"dim={self.dim}, bases={self.M}, expansion_rank={self.R}, "
                f"K={self.K}, kernel_norm={self.kernel_norm!r}")
