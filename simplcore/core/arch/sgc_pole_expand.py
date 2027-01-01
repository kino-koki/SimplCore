# -*- coding: utf-8 -*-
# purity: sgc-native
"""SGC 数学本质的**原生扩容**：把阻尼振荡极点字典从 M 扩到 K=M·R。

与 ``sgc_expanded.py`` 的加性旁路不同，这里不新增任何模块、不新增 FFT、
不新增 scatter/gather：主干 ``SpectralGlobalConv`` 的全部算子
（``build_kernel`` / ``fft_causal_conv`` / ``_free_response`` / ``step`` /
``init_state`` / ``streaming_state_bytes``）都从 ``oscillator_params()`` 与
``coef`` 推导形状，因此只要把极点集合与读出系数**原地换成 K 维**，整条
FFT / 自由响应 / IIR 三形式对偶自动适配，主干一行不改。

这就是「扩容 SGC 自身数学本质」的字面实现：SGC 的每层混合是

    psi_k[tau] = rho_k^tau * sin((tau+1) theta_k)
    K[tau,d]   = sum_k coef[k,d] * psi_k[tau]
    y          = K * u  (因果卷积，一次 FFT)

LTI 核在系数空间**线性可加**，所以扩维等价于「多加 K−M 个极点」，
而不是「再跑一次卷积」。极点仍不随输入/时间变化 ⇒ 严格 LTI，与 Mamba 的
输入依赖状态转移（LTV）分界不变；纯度守卫、O(1) 流式状态、无定制 kernel
全部由主干自身保证。

极点派生（确定性、构造期冻结、不含可学习内容生成网络）：

    alpha_r     = 1/(1 + r*s)
    rho_{m,r}   = rho_m ^ alpha_r                 更长的记忆跨度
    beta_r      = 1 + phi*(r-(R-1)/2)/R          phi=0.382 破共线
    theta_{m,r} = clip(theta_m * beta_r)

r=0 时 alpha=1、beta≈1 ⇒ 新字典包含原 SGC 基组，扩容不降原表达能力。
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from .sgc import THETA_CLAMP_HI, SpectralGlobalConv, _logit

__all__ = ["PoleExpandedSGC", "PoleRecallSGC"]

_GOLDEN = 0.382  # 1/phi^2，避免分片共线与代数公共零点


class PoleExpandedSGC(SpectralGlobalConv):
    """唯一主名 ``sgc`` 的原生极点字典扩维（K = num_bases · R）。"""

    def __init__(self, dim: int, *,
                 expansion_rank: int = 4,
                 expansion_decay_spread: float = 1.0,
                 readout_init_gain: float = 1.0,
                 grid_mode: str = "r_shard",
                 grid_theta_power: float = 1.0,
                 grid_logrho_lo: float = 0.02,
                 grid_logrho_hi: float = 5.0,
                 **kwargs: Any) -> None:
        super().__init__(dim=dim, **kwargs)
        M = int(self.num_bases)
        R = int(expansion_rank)
        if R < 1:
            raise ValueError("expansion_rank must be >= 1")
        s = float(expansion_decay_spread)
        if s < 0:
            raise ValueError("expansion_decay_spread must be >= 0")

        with torch.no_grad():
            rho0, theta0 = self.oscillator_params()          # (M,)，构造期冻结派生
            rho0 = rho0.detach().to(torch.float64)
            theta0 = theta0.detach().to(torch.float64)
            r = torch.arange(R, dtype=torch.float64)
            alpha = 1.0 / (1.0 + r * s)                      # (R,)
            beta = 1.0 + _GOLDEN * (r - (R - 1) / 2.0) / max(R, 1)
            # (R,M) → 展平成 K=M*R（m 主序，r 次序）
            rho_k = torch.pow(rho0.unsqueeze(0), alpha.unsqueeze(1))
            theta_k = theta0.unsqueeze(0) * beta.unsqueeze(1)
            rho_k = rho_k.clamp(min=1e-6, max=1.0 - 1e-6).reshape(-1)
            theta_k = theta_k.clamp(self._theta_floor, THETA_CLAMP_HI).reshape(-1)
            K = int(rho_k.numel())
            if grid_mode == "log_rho":
                # 对数间隔极点网格（构造期覆盖初值，零新参数/算子/状态）。
                # r_shard 网格把 rho 由 rho0^alpha 派生，慢衰减侧分布稀疏；
                # 幂律 / 高斯 / 平滑谱这类连续谱需要「按 log 衰减率均匀铺开」
                # 的多尺度极点（经典指数和逼近）。这里只按**对**生成
                # (rho, theta) 后 repeat_interleave(2)，与 quad 的
                # 「相邻两极点共享 (rho,theta)、相位 0/pi/2」契约天然一致：
                # 每对张成该复极点的完整 sin/cos 两分量，coef 比例吸收任意
                # 相位。极点仍是常数 ⇒ 严格 LTI；不引入打分/QKV/位置表。
                # 默认 r_shard 分支逐位不变，既有全部 verdict 不受影响。
                if K % 2:
                    raise ValueError("log_rho grid requires even K = M*R")
                if not (grid_theta_power >= 1.0
                        and 0.0 < grid_logrho_lo < grid_logrho_hi):
                    raise ValueError("invalid log_rho grid shape params")
                npairs = K // 2
                # 网格数学形状轴（§25）：两个连续参数，默认值逐位复现
                # §23 的 log_rho 网格，故既有全部 verdict 不受影响。
                #  - 衰减率 λ=-log ρ 在 [lo,hi] 上对数均匀铺开；
                #    hi 越小 ⇒ 极点越靠近单位圆 ⇒ 慢衰减/长记忆覆盖。
                #  - θ = 0.05 + (π-0.10)·t^power，t=linspace(0,1)；
                #    power=1 均匀，power>1 把极点压向低频（非振荡衰减）。
                # 两者都只是**极点集合的构造规则**，不改极点常数性（严格
                # LTI）、不改 quad 契约、不进前向、零新参数/算子/状态。
                lam = torch.exp(torch.linspace(math.log(grid_logrho_lo),
                                               math.log(grid_logrho_hi),
                                               npairs, dtype=torch.float64))
                rho_pairs = torch.exp(-lam)
                t = torch.linspace(0.0, 1.0, npairs, dtype=torch.float64)
                theta_pairs = 0.05 + (math.pi - 0.10) * t.pow(grid_theta_power)
                rho_k = rho_pairs.repeat_interleave(2).clamp(
                    min=1e-6, max=1.0 - 1e-6)
                theta_k = theta_pairs.repeat_interleave(2).clamp(
                    self._theta_floor, THETA_CLAMP_HI)
            elif grid_mode != "r_shard":
                raise ValueError("grid_mode must be 'r_shard' | 'log_rho'")

        # 原地替换极点参数与读出系数（形状即新的字典规模）。
        # rho_param='logspace' 时主干读 raw_rho_log；sigmoid 时读 raw_rho。
        if self.rho_param == "logspace":
            inv_lam = -torch.log(rho_k.to(self.coef.dtype))
            self.raw_rho_log = nn.Parameter(
                torch.log(torch.expm1(inv_lam.clamp(min=1e-12))))
            # 主干该分支不读 raw_rho，删掉避免 state_dict 里留野参数
            del self.raw_rho
        else:
            self.raw_rho = nn.Parameter(_logit(rho_k.to(self.coef.dtype)))
        self.raw_theta = nn.Parameter(_logit(theta_k.to(self.coef.dtype) / math.pi))
        self.coef = nn.Parameter(torch.randn(K, dim) * 0.02)
        with torch.no_grad():
            # r=0 的 M 行是原 SGC 基组，保持主干 0.02 口径；新增 (K−M) 个
            # 分片经 out_proj（0.02 初始化）会被压到 1/50，用初值增益补偿
            # 该投影压缩。这不改算子/模块数/参数量，只是读出幅度的设计自由度。
            self.coef[M:] *= float(readout_init_gain)
        if self.spectral_phase:
            # 字典从 M 扩到 K 后，逐极点相位按 r 分片复制（r=0 分片保留
            # 原值）。buffer / Parameter 类型不变，参数账不变，不改任何算子。
            with torch.no_grad():
                p = self.phase.detach().unsqueeze(0).expand(R, M).reshape(-1).clone()
            if isinstance(self.phase, nn.Parameter):
                self.phase = nn.Parameter(p)
            else:
                self.register_buffer("phase", p, persistent=True)
        self.num_bases = K
        if self.spectral_phase and self.spectral_phase_init == "quad":
            # 扩维**之后**再把 K 个极点按相邻两两配对（rho,theta 同值），
            # phase 已按 r 分片复制成交替 (0,pi/2)。构造期后处理，零参数。
            self._apply_quad_phase()
        self._pole_expand_R = R
        self._pole_expand_M = M

    def extra_repr(self) -> str:
        return (super().extra_repr()
                + f", pole_expand=(M={self._pole_expand_M}, R={self._pole_expand_R}, "
                f"K={self.num_bases})")


class PoleRecallSGC(PoleExpandedSGC):
    """原生极点扩维 **+** 谱同源定容表：同一主名 ``sgc`` 下召回轴共存。

    两条轴数学上不冲突：

    * 极点字典扩维改的是 ``coef/rho/theta`` 的形状（连续 LTI 谱态）；
    * 定容表改的是"按内容精确取址"（离散确定性状态转移）。

    表用**主干三路混合 y 作为谱态**做 1-bit 位码（``spec_proj``），
    与极点字典同源：都是同一组阻尼振荡基在两种量化级别上的投影。
    主干算子仍一行不改、仍一次 FFT；表走展平 scatter/cummin/gather，
    无 over-L 逐步循环、无输入依赖状态转移、无 softmax 打分矩阵。

    纯度边界：命中时硬路由替换谱态读出（未命中平滑退回），不是加权融合；
    与 §9 消融里被证伪的 ``sgc_blend`` 路径不同。
    """

    def __init__(self, dim: int, *,
                 recall_sub_slots: int = 4,
                 recall_code_dim: int = 8,
                 recall_tag_dim: int = 8,
                 recall_probes: int = 2,
                 recall_bits: int = 8,
                 recall_read_scale: float = 0.05,
                 recall_cheap_fallback: bool = True,
                 recall_write_gate: bool = False,
                 recall_code_source: str = "spectral",
                 recall_gated_only: bool = False,
                 recall_sparse_readout: bool = False,
                 recall_seed: int = 0,
                 **kwargs: Any) -> None:
        super().__init__(dim=dim, **kwargs)
        from .spectral_product_memory import SpectralProductKeyMemory
        self.mem = SpectralProductKeyMemory(
            dim=dim, n_sub_slots=recall_sub_slots,
            code_dim=recall_code_dim, tag_dim=recall_tag_dim,
            n_probes=recall_probes, n_bits=recall_bits, seed=recall_seed,
            ste_hash=True, write_gate=recall_write_gate,
            learn_tag=True, learn_code=True,
            read_scale_init=recall_read_scale,
            cheap_fallback=recall_cheap_fallback,
            code_source=recall_code_source,
            gated_only=recall_gated_only,
            sparse_readout=recall_sparse_readout)
        self._cached_y: torch.Tensor | None = None

    # -- 位码谱态缓存 ------------------------------------------------------
    # 位码取**谱字典的输入级** u（逐 token 的内容门控输入），而非三路混合 y：
    # y 是阻尼振荡基的低通输出，在短序列上近乎常量，1-bit 量化会让 j1 退化成
    # 常数 ⇒ 有效槽只剩 R 个而非 R² 个，MQAR 探路实测 acc 卡在 0.5 以下。
    # u 与谱态是同一组极点字典的两级量化（输入级 / 递推级），仍是谱同源，
    # 且保留逐 token 区分度。纯度与算子数都不变。
    def _project_content(self, h):
        u = super()._project_content(h)
        self._cached_u = u
        return u

    def _spectral(self, h):
        u = getattr(self, "_cached_u", None)
        return u if u is not None else super()._project_content(h)

    # -- 内容残差直接注入，绕开 out_proj 的 0.02 压缩 --------------------
    def _content_residual(self, res, content):
        return res if content is None else res + content.to(res.dtype)

    def _split_state(self, state):
        if state is None or state.content_state is None:
            return None
        return state.content_state.get("mem")

    # -- 整段（训练主路径）------------------------------------------------
    def _content_branch(self, h):
        y = self._spectral(h)
        # 训练整段路径只消费 content；new_st（4× clone + 4× scatter_ 回全表）
        # 是分块/流式继承所需，整段前向丢弃它不改变任何输出与梯度。
        content, _, _ = self.mem.forward(h, y, y, need_state=False)
        return content.to(h.dtype)

    # -- 分块（长序列训练）------------------------------------------------
    def _content_chunk(self, h, state):
        y = self._spectral(h)
        ms = self._split_state(state)
        content, _, new_ms = self.mem.chunk_forward(h, y, y, ms)
        return content.to(h.dtype), {"mem": new_ms}

    # -- 流式（O(1)）------------------------------------------------------
    def _content_step(self, h, state):
        y = self._spectral(h)
        ms = self._split_state(state)
        if ms is None:
            ms = self.mem.init_state(h.shape[0], h.device, torch.float32)
        content, _, new_ms = self.mem.step(h, y, y, ms)
        return content.to(h.dtype), {"mem": new_ms}

    # -- 状态账目 ---------------------------------------------------------
    def init_state(self, batch, device, dtype):
        st = super().init_state(batch, device, dtype)
        st.content_state = {"mem": self.mem.init_state(batch, device, torch.float32)}
        return st

    def streaming_state_bytes(self, batch, dtype=torch.float32):
        return (super().streaming_state_bytes(batch, dtype)
                + self.mem.state_bytes(batch, torch.float32))

    def extra_repr(self) -> str:
        return super().extra_repr() + f", recall_slots={self.mem.S}"
