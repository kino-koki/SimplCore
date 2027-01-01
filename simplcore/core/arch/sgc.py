# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""SGC mixer: content-gated causal spectral global convolution.

See package docstring in ``simplcore/core/__init__.py`` and ``docs/SGC_CORE.md``.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gates import (evidence_weight_step, evidence_weights,
                    evidence_weights_chunk, uncertainty_weights)

# θ（振荡频率）参数级钳制（P1，全 mixer 家族单一事实源）：命题 5 修正后的
# 误差界含 1/|sinθ_m|，θ→0/π 时界发散。
# **下界必须跟随 decay_max**（见 theta_clamp_floor）：logfreq 初始化把最慢基
# 设计在 θ_min = π/decay_max（振荡周期与衰减窗口尺度配对）——decay_max=4M 时
# θ_min≈7.9e-7，是合法设计值，固定 1e-3 下界会把它钳掉（低频基获得虚假幅度，
# 双形式误差超限，tuan-2b 档位直接受影响）。上界 π−1e-3 是绝对界。
THETA_CLAMP_LO = 1e-3
THETA_CLAMP_HI = math.pi - 1e-3


_UNSET = object()


def theta_clamp_floor(decay_max: float) -> float:
    """θ 钳制下界：取 min(1e-3, π/decay_max)。

    恰好不低于 logfreq 设计的最慢基 θ_min = π/decay_max（合法初始化不被钳），
    同时防止训练后 raw_theta 无界漂移把 θ 推向 0（1/|sinθ| 发散、递推退化）。
    """
    if not decay_max or decay_max <= 0:
        return THETA_CLAMP_LO
    return min(THETA_CLAMP_LO, math.pi / float(decay_max))


def recurrent_dtype(compute_dtype) -> "torch.dtype":
    """递推状态的高精度 dtype：低精度计算时退化为 fp32。

    线上训练主用 bf16；IIR 振荡与 SSM 复数递推在 bf16/fp16 下会逐 token 累积
    舍入误差，使 O(1) 流式状态「数值可信」的前提失效。业界通行做法（Mamba /
    Mamba2）是把**递推状态**留在 fp32，只在 I/O 边界 cast。这里沿用同一策略：
    计算 dtype 为 ``bfloat16`` / ``float16`` 时递推状态恒为 ``float32``；
    ``float32`` 计算则保持 ``float32``（零行为变化）。所有 mixer 家族共用此单一
    事实源，避免各写一份导致策略漂移。

    非浮点 dtype（如调用方误传 token id 的 int64）一律落到 fp32——递推状态
    是浮点语义，整数域递推是数值垃圾（v1.1.2 勘误，longctx 一致性闸门实测）。
    """
    if compute_dtype in (torch.bfloat16, torch.float16):
        return torch.float32
    if not torch.tensor([], dtype=compute_dtype).is_floating_point():
        return torch.float32
    return compute_dtype


# ----------------------------------------------------------------------------
# Normalisation
# ----------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """Root-mean-square layer norm (no mean subtraction, no bias).

    Cheaper than LayerNorm and the de-facto standard in modern LMs.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.to(dtype)) * self.weight


def make_norm(kind: str, dim: int, eps: float = 1e-6) -> nn.Module:
    if kind == "rmsnorm":
        return RMSNorm(dim, eps=eps)
    if kind == "layernorm":
        return nn.LayerNorm(dim, eps=eps)
    raise ValueError(f"unknown norm kind: {kind!r}")


# ----------------------------------------------------------------------------
# Streaming state
# ----------------------------------------------------------------------------
def _iter_content_tensors(obj):
    """Yield tensors held by a content-path state (Tensor / tuple / list / dict)."""
    if torch.is_tensor(obj):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            yield from _iter_content_tensors(x)
    elif isinstance(obj, dict):
        for x in obj.values():
            yield from _iter_content_tensors(x)


def _detach_content_state(obj):
    """Detach every tensor in the content-path state, preserving its container shape."""
    if torch.is_tensor(obj):
        return obj.detach()
    if isinstance(obj, tuple):
        return tuple(_detach_content_state(x) for x in obj)
    if isinstance(obj, list):
        return [_detach_content_state(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _detach_content_state(v) for k, v in obj.items()}
    return obj


def _content_state_bytes(obj) -> int:
    return sum(t.numel() * t.element_size() for t in _iter_content_tensors(obj))


@dataclass
class LayerStreamState:
    """Constant-size recurrent state of one SGC mixer (independent of sequence length).

    Attributes:
        y1: (B, M, D) most recent oscillator state.
        y2: (B, M, D) previous oscillator state.
        conv_buf: (B, local_kernel - 1, D) depthwise-conv history, may be None.
        length: number of tokens consumed so far.
        energy_sum: (B, 1) running sum of the per-position input energy,
            used by the L2 evidence gate. Constant size.
        ssm_state: 仅 ``ops/srf_stream`` 兼容件使用——持久保存的
            :class:`SelectiveSpectralSSM` 状态；主干 mixer 恒为 ``None``。
            其 ``h_re``/``h_im`` 与 ``y1``/``y2`` 是同一批张量（别名），
            所以递推态字节仍由 ``y1``/``y2`` 计，不重复计费。
        content_state: 内容通路钩子的通用状态槽，形态由子类决定：
            ``sgc-h`` 为定容哈希表张量，``sgc`` 的 ``sgc_u_*`` 统一档为
            ``(h_prev, theta)`` 二元组，纯 SGC 恒为 ``None``。
            一律与 L 无关；``detach`` / ``num_bytes`` 按 Tensor 或 Tensor
            容器统一处理，不再为每条历史通路预留专属字段。
    """

    y1: torch.Tensor
    y2: torch.Tensor
    conv_buf: Optional[torch.Tensor]
    length: int = 0
    energy_sum: Optional[torch.Tensor] = None
    ssm_state: Optional[Any] = None
    content_state: Optional[Any] = None


@dataclass
class SGCStreamState:
    """Per-layer streaming state bundle for a whole :class:`SimplCoreModel`.

    Attributes:
        layers: 每层的 mixer 状态（``LayerStreamState``；旧 checkpoint 反序列化
            时也可能出现 legacy dict 状态，``detach`` / ``num_bytes`` 会安全跳过）。
        length: 已消费的 token 数。
        memory: 投影后的 CMT 压缩记忆 (B, D)；``init_stream(memory=...)`` 注入，
            ``checkpoint_stream`` / ``restore_stream`` 随断点持久化。
        concept_state: 可选 NCM 概念递归状态 (B, concept_dim)，随会话状态独立保存。
    """

    layers: list
    length: int = 0
    memory: Optional[torch.Tensor] = None    # 投影后的 CMT 压缩记忆 (B, D)
    concept_state: Optional[torch.Tensor] = None

    def detach(self) -> "SGCStreamState":
        for st in self.layers:
            if st is None:
                continue
            # legacy dict 状态（注意力时代 checkpoint）没有 y1/y2，安全跳过。
            if isinstance(st, dict):
                continue
            st.y1 = st.y1.detach()
            st.y2 = st.y2.detach()
            if st.conv_buf is not None:
                st.conv_buf = st.conv_buf.detach()
            st.content_state = _detach_content_state(st.content_state)
            # 兼容件持久保存了 ssm_state，其 h_re/h_im 与 y1/y2 是别名；
            # detach 后必须重新锚定，否则持久状态会指向旧（未 detach）张量。
            if st.ssm_state is not None:
                st.ssm_state.h_re = st.y1
                st.ssm_state.h_im = st.y2
        if self.memory is not None:
            self.memory = self.memory.detach()
        if self.concept_state is not None:
            self.concept_state = self.concept_state.detach()
        return self

    def num_bytes(self) -> int:
        total = 0
        for st in self.layers:
            if st is None:
                continue
            if isinstance(st, dict):
                total += sum(v.numel() * v.element_size()
                             for v in st.values() if torch.is_tensor(v))
                continue
            total += st.y1.numel() * st.y1.element_size()
            total += st.y2.numel() * st.y2.element_size()
            if st.conv_buf is not None:
                total += st.conv_buf.numel() * st.conv_buf.element_size()
            if st.energy_sum is not None:
                total += st.energy_sum.numel() * st.energy_sum.element_size()
            total += _content_state_bytes(st.content_state)
        if self.concept_state is not None:
            total += self.concept_state.numel() * self.concept_state.element_size()
        return total


# ----------------------------------------------------------------------------
# FFT helpers
# ----------------------------------------------------------------------------
def fft_causal_conv(u: torch.Tensor, kernel: torch.Tensor, fft_dtype: Optional[torch.dtype]) -> torch.Tensor:
    """Causal (depthwise) convolution of ``u`` with a length-L kernel bank.

    Computes ``y[b, t, d] = sum_{s <= t} kernel[t - s, d] * u[b, s, d]`` exactly,
    in ``O(L log L)``, by zero-padding to ``N = 2L`` and multiplying in the
    frequency domain (circular convolution of length 2L has no aliasing for a
    causal kernel of length <= L).

    Args:
        u: (B, L, D) input.
        kernel: (L, D) kernel bank (shared across the batch).
        fft_dtype: dtype used for the transform; ``float32`` is recommended.
    """
    B, L, D = u.shape
    N = 2 * L
    work_dtype = fft_dtype if fft_dtype is not None else u.dtype
    xw = u.to(work_dtype)
    kw = kernel.to(work_dtype)
    cX = torch.fft.rfft(xw, n=N, dim=1)
    cK = torch.fft.rfft(kw, n=N, dim=0).unsqueeze(0)
    cY = cX * cK
    y = torch.fft.irfft(cY, n=N, dim=1)[:, :L, :]
    return y.to(u.dtype)


def depthwise_causal_conv(u: torch.Tensor, weight: torch.Tensor, buf: Optional[torch.Tensor]):
    """Depthwise causal 1-D convolution with ``weight`` of shape (D, 1, K).

    Returns ``(y, new_buf)`` where ``new_buf`` holds the last ``K-1`` inputs, so a
    single implementation serves both the parallel path (``buf=None``) and the
    streaming path (one position at a time, with ``buf`` carried in the state).

    In the streaming case the convolution is evaluated over ``cat(buf, u)`` and
    only the outputs belonging to the **new** positions are returned; otherwise the
    buffered positions would be emitted again.
    """
    K = weight.shape[-1]
    if K == 1:
        return u * weight.view(1, 1, -1), u[:, -0:, :]
    if buf is not None and buf.shape[1] > 0:
        uu = torch.cat([buf, u], dim=1)
    else:
        uu = u
    n_new = u.shape[1]
    pad = K - 1
    up = F.pad(uu.transpose(1, 2), (pad, 0))          # (B, D, T+pad), left pad => causal
    y = F.conv1d(up, weight, groups=weight.shape[0])  # (B, D, T)
    y = y.transpose(1, 2)[:, -n_new:, :]              # keep only the new positions
    if uu.shape[1] >= pad:
        new_buf = uu[:, uu.shape[1] - pad:, :]
    else:
        new_buf = uu
    return y, new_buf


# ----------------------------------------------------------------------------
# The mixer
# ----------------------------------------------------------------------------
class SpectralGlobalConv(nn.Module):
    """SGC mixer: content-gated causal spectral global convolution.

    Forward (parallel / training form)::

        h  = norm(x)
        u  = in_proj(h) * sigmoid(gate_proj(h))        # content gating (selective)
        y  = fft_causal_conv(u, K)                     # long range, O(L log L)
           + depthwise_causal_conv(u, W_loc)           # short range, O(L*K)
           + feed * u                                  # per-channel instantaneous term
        out = out_proj(y)
        return x + out_scale * out

    where the global kernel bank is::

        K[tau, d] = sum_m coef[m, d] * psi_m[tau]
        psi_m[tau] = rho_m^tau * sin((tau + 1) * theta_m)

    ``step()`` evaluates the same operator one token at a time through the
    equivalent 2nd-order IIR recurrence, with O(1) state in the sequence length.

    Args:
        dim: channel width D.
        num_bases: number of damped-oscillator bases M (default 64).
        decay_max: longest decay time constant used to initialise rho (default 8192).
        local_kernel: depthwise causal conv width K (default 4).
        rank: rank r of the short-range depthwise conv parameterisation. The conv
            is depthwise so this is unused unless ``low_rank_local`` is set.
        content_gate: enable input-dependent gating (default True).
        out_gate: enable an output gate (default False).
        norm: "rmsnorm" or "layernorm".
        fft_dtype: dtype for the FFT path; ``torch.float32`` by default.
        eps: norm epsilon.
        kernel_norm: "none" (default, bitwise-compatible with all existing
            checkpoints) or "analytic_l2" — divide each oscillator's readout
            coefficient by its infinite-horizon L2 energy. Removes the
            length-dependent injection drift; no L-dependent term is
            introduced, so FFT/IIR duality and O(1) state are preserved.
    """

    def __init__(
        self,
        dim: int,
        num_bases: int = 64,
        decay_max: float = 8192.0,
        local_kernel: int = 4,
        content_gate: bool = True,
        out_gate: bool = False,
        evidence_gate: bool = False,      # P0-4: 与 SimplCoreConfig / 技术报告 §3.1 对齐
        uncertainty_gate: bool = False,
        norm: str = "rmsnorm",
        fft_dtype: Optional[torch.dtype] = torch.float32,
        eps: float = 1e-6,
        num_kernels: int = 1,
        use_mixer_stream: bool = False,
        path_gate: bool = False,
        inst_nonlin: bool = False,
        init_mode: str = "logfreq",
        rho_param: str = "sigmoid",
        linear_floor: float = 0.3,
        kernel_norm: str = "none",
        multi_scale: bool = False,
        scale_groups: int = 2,
        fast_proj: bool = False,
        compile_forward: bool = False,
        gate_init_spread: Optional[float] = None,
        spectral_phase: bool = False,
        spectral_phase_init: str = "golden",
    ) -> None:
        # 已退役的 opt-in 归一化路由轴（MoK / path_gate / multi_scale）：
        # 实测自由度退回均匀解，A 类零增益，且引入 softmax 归一化权重。
        # 保留参数名仅为兼容老 checkpoint / 脚本的默认值透传；
        # 任何非默认开启都明确拒绝，不做静默忽略。
        if int(num_kernels) != 1 or bool(path_gate) or bool(multi_scale):
            raise ValueError(
                "num_kernels / path_gate / multi_scale retired: "
                "softmax-normalized routing axles were falsified "
                "(uniform-solution collapse, zero A-class gain); "
                "see atlas/legacy_mixers/README.md")
        super().__init__()
        if dim <= 0:
            raise ValueError("dim must be positive")
        if num_bases <= 0:
            raise ValueError("num_bases must be positive")
        if local_kernel < 1:
            raise ValueError("local_kernel must be >= 1")
        if kernel_norm not in ("none", "analytic_l2"):
            raise ValueError(
                f"unknown kernel_norm={kernel_norm!r} (none | analytic_l2)")
        if kernel_norm != "none" and use_mixer_stream:
            # 融合算子在 C++ 侧直接读 coef，未实现解析归一；必须回退 PyTorch
            # step 路径，否则 FFT/IIR 对偶静默破裂。显式报错而非静默降级。
            raise ValueError(
                "kernel_norm='analytic_l2' is incompatible with "
                "use_mixer_stream=True (fused op reads raw coef); "
                "set use_mixer_stream=False")

        self.kernel_norm = kernel_norm
        self.dim = dim
        self.num_bases = num_bases
        self.local_kernel = local_kernel
        self.content_gate = content_gate
        self.out_gate = out_gate
        self.fft_dtype = fft_dtype
        # 融合 C++/CUDA 热路径开关（默认关闭，保持原纯 PyTorch 行为不变）。
        # 仅在 fp32 + 扩展已构建时生效，否则 step() 自动回退。
        self.use_mixer_stream = bool(use_mixer_stream)

        # inst_nonlin：瞬时项非线性 feed·SiLU(u)（默认关，保持 feed·u）。
        #   逐点函数不经过卷积/递推，两种形式天然一致；给"当下"路径一个
        #   非线性响应，与长程线性卷积形成曲率对比。
        self.path_gate = False          # 退役轴，只读兼容属性
        self.multi_scale = False
        self.num_kernels = 1
        self.scale_groups = 1
        self._band_slices: Tuple[slice, ...] = ()
        self.inst_nonlin = inst_nonlin
        # init_mode：振荡基网格初始化，见 _init_oscillator_grid。
        #   * "logfreq"（历史默认）：theta 对数分布 [pi/decay_max, 0.9*pi/2]。
        #     ★ 实测缺陷：低频端绝对间隔趋零，字典近似共线 ——
        #       仓库守护口径 (Psi=sin((t+1)theta), L=512, SVD) 下
        #       M=32 时数值秩 24/32、cond 1.92e16；含 rho 的真实字典
        #       条件数更差。表征容量塌缩，与命题5 的 1/|sin(theta)| 发散同源。
        #   * "hybrid"：线性均匀 + 黄金比扰动，修了秩缺失但仍保留
        #       theta_min=pi/decay_max（数值病态未根除）。
        #   * "linear"（推荐用于新训练）：theta 线性均匀
        #       [linear_floor, pi-linear_floor]，默认 floor=0.3。
        #       同口径 cond 1.04、秩 32/32；零参数零 FLOPs 零状态开销。
        #   * "legacy"：均匀网格有代数公共零点（tau=2M-1 等），显式拒绝。
        if init_mode not in ("legacy", "logfreq", "hybrid", "linear"):
            raise ValueError(
                f"unknown init_mode: {init_mode!r} "
                f"(legacy | logfreq | hybrid | linear)")
        if not (0.0 < float(linear_floor) < math.pi / 2):
            raise ValueError(
                f"linear_floor must be in (0, pi/2), got {linear_floor}")
        self.init_mode = init_mode
        self.linear_floor = float(linear_floor)
        # rho_param：衰减极点参数化。
        #   * "sigmoid"（默认）：rho = sigmoid(raw).clamp(max=1-1e-6)。
        #     torch fp32 sigmoid 在 raw ≳ 16.636（=24·ln2，exp(x)/(1+exp(x))
        #     实现路径实测；解析舍入充分界为 25·ln2≈17.33）时精确返回 1.0，
        #     夹子防单位圆极点；代价是最长记忆约 1e6 token，4M 所需的
        #     0.99999975 不可达。
        #   * "logspace"（opt-in）：rho = exp(-softplus(raw_rho_log))，
        #     可表达任意接近 1 的极点（受 fp32 分辨率与 1-2^-23 卫兵限制），
        #     无 sigmoid 饱和；state_dict 与旧参数化自动迁移。
        if rho_param not in ("sigmoid", "logspace"):
            raise ValueError(
                f"unknown rho_param: {rho_param!r} (sigmoid | logspace)")
        self.rho_param = rho_param

        self.norm = make_norm(norm, dim, eps=eps)

        # --- content / projections -------------------------------------------
        self.in_proj = nn.Linear(dim, dim, bias=False)
        if content_gate:
            self.gate_proj = nn.Linear(dim, dim, bias=False)
        if out_gate:
            self.out_gate_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

        # --- 训练速度能力层（opt-in，默认关，关闭时逐位等价）---------------
        # fast_proj：把 in_proj+gate_proj 融合成一次 GEMM（数学等价，少一次
        #   kernel launch、单次 GEMM 更大）；仅在 content_gate 时可用。
        # compile_forward：torch.compile 包装 forward，融合逐元素链。
        #   两者都不改参数/state_dict，都不引入任何 attention/KV/softmax。
        self.fast_proj = bool(fast_proj) and bool(content_gate)
        self.compile_forward = bool(compile_forward)
        self._fused_ig = None
        if self.fast_proj:
            try:
                from simplcore.core.arch.fastpath import FusedInGateProjection
                self._fused_ig = FusedInGateProjection(self.in_proj, self.gate_proj)
            except Exception:
                self._fused_ig = None
                self.fast_proj = False
        self._compiled_forward = None

        # --- 容量利用（训练侧，默认关，逐位等价）--------------------------
        # gate_cache：训练配方挂上后收集各层门值供 CapacityUtilizationLoss 用；
        #   默认 enabled=False → _project_content 不 push，零开销。
        from simplcore.core.arch.capacity import GateCache
        self.gate_cache = GateCache(enabled=False)
        # gate_init_spread：打破门控对称初始化。None=保持原 nn.Linear 默认；
        #   给定 std 时用该标准差重采 gate_proj 权重，让各基从 step0 就分化，
        #   缓解"门控坍塌到均匀解"。仅影响初始化，不改结构/纯度。
        if gate_init_spread is not None and content_gate and float(gate_init_spread) > 0:
            with torch.no_grad():
                self.gate_proj.weight.normal_(mean=0.0, std=float(gate_init_spread))

        # θ 钳制下界在构造时冻结（跟随 decay_max，见 theta_clamp_floor）
        rho0, theta0 = _init_oscillator_grid(
            num_bases, decay_max, mode=self.init_mode,
            theta_floor=self.linear_floor)
        self._theta_floor = theta_clamp_floor(decay_max)
        if rho_param == "logspace":
            # softplus(x) = 1/lam  =>  x = log(expm1(1/lam))
            inv_lam = -torch.log(rho0)
            self.raw_rho_log = nn.Parameter(torch.log(torch.expm1(inv_lam)))
        else:
            self.raw_rho = nn.Parameter(_logit(rho0))
        self.raw_theta = nn.Parameter(_logit(theta0 / math.pi))
        # Small non-zero init so that d/d(rho), d/d(theta) are live from step 0
        # (with coef == 0 the kernel does not depend on rho/theta at all).
        # multi_scale 下乘以 G：α 均匀(=1/G)时 Σ_g α_g·conv(u,K_g) 等于
        # 全基卷积，初始化幅度不因分组而衰减（仍可学到 one-hot 选择）。
        self.coef = nn.Parameter(torch.randn(num_bases, dim) * 0.02)

        # --- 复相位读出：SGC 数学内部的相位自由度 --------------------------
        # 原核只用 psi_m[tau] = rho^tau sin((tau+1)theta_m) 的**实系数**叠加，
        # 每个极点只能调幅度、不能调相位。而同一复极点 rho*e^{i*theta} 的
        # 实/虚两分量正是 psi 与 psi^c[tau] = rho^tau cos((tau+1)theta)，
        # 二者张成该频率的任意相位。给每个极点一个相位 phi_m 后：
        #
        #   psi_phi[tau] = rho^tau sin((tau+1)theta + phi)
        #                = cos(phi) psi[tau] + sin(phi) psi^c[tau]
        #   K[tau,d]     = sum_m coef[m,d] psi_phi[tau]
        #
        # 这是把读出系数从实数升级为复数（共享幅度、逐极点相位，低秩版），
        # 对应 KDA 逐通道衰减带来的频率多样性，但留在 SGC 的 LTI 内部：
        # 极点集合不变 ⇒ 严格 LTI；基函数数量不变 ⇒ 一次构造 + 一次 GEMM，
        # 零额外 FFT；状态递推 (y1,y2) 不变 ⇒ 零额外状态、流式仍 O(1)，
        # 因为 cos 支可由 c[t] = (y[t] cos(theta) - rho y[t-1]) / sin(theta)
        # 从同一对状态解析得到（二阶递推的二维状态已编码复状态的实虚部）。
        # 分块自由响应只需把齐次解系数 (A,B) 旋转为
        # (A cos(phi) + B sin(phi), B cos(phi) - A sin(phi))，无新增 einsum。
        # 关闭时 phi=0，全路径逐位不变。
        self.spectral_phase = bool(spectral_phase)
        self.spectral_phase_init = str(spectral_phase_init)
        if self.spectral_phase:
            if self.spectral_phase_init == "learned":
                self.phase = nn.Parameter(torch.zeros(num_bases))
            else:
                if self.spectral_phase_init == "golden":
                    # 构造期确定的黄金比相位：零可学参数、破共线、覆盖相位环。
                    idx = torch.arange(num_bases, dtype=torch.float32)
                    phi = 2.0 * math.pi * ((idx * 0.6180339887498949) % 1.0)
                elif self.spectral_phase_init == "quarter":
                    phi = torch.full((num_bases,), math.pi / 2.0)
                elif self.spectral_phase_init == "zero":
                    phi = torch.zeros(num_bases)
                elif self.spectral_phase_init == "quad":
                    # 共轭正交配对：相邻两极点共享 (rho,theta)，相位差 pi/2。
                    # 于是每对张成 {sin, cos} 正交二维子空间 ⇒ 字典具备
                    # **全秩复系数**表达力，可表示任意逐极点相位的谱核；
                    # 仍是同一组极点、同一份 coef、一次 GEMM、零额外状态/FFT。
                    phi = torch.zeros(num_bases)
                    phi[1::2] = math.pi / 2.0
                else:
                    raise ValueError("spectral_phase_init must be "
                                     "'golden'|'quarter'|'zero'|'quad'|'learned'")
                self.register_buffer("phase", phi, persistent=True)
                if self.spectral_phase_init == "quad":
                    self._apply_quad_phase()

        # Per-channel instantaneous (diagonal) term; init 1 keeps the block close
        # to identity at the start of training.
        self.feed = nn.Parameter(torch.ones(dim))

        # --- short-range depthwise conv --------------------------------------
        self.local_conv = nn.Conv1d(dim, dim, kernel_size=local_kernel,
                                    groups=dim, bias=False)
        with torch.no_grad():
            self.local_conv.weight.zero_()
            self.local_conv.weight[:, 0, -1] = 1.0   # identity at init

        self.out_scale = nn.Parameter(torch.ones(1))

        # --- four-layer gate: L2 evidence / L3 uncertainty -------------------
        # L2 证据门: per-position evidence derived from the *causal prefix* energy
        # of the gated input; damps the long-range path when the context carries
        # no usable signal. Because the statistic is a causal-prefix quantity,
        # the parallel (cumsum) form and the streaming (running sum) form agree,
        # which is what preserves the FFT / IIR dual form.
        self.evidence_gate = evidence_gate
        if evidence_gate:
            # 用标量参数而非 Linear：闸门响应形状是**结构性**的（证据能量越高越开），
            # 只有强度/偏置可学。这样做有两个好处：
            #   1) 避免全零权重导致闸门退化成常数（对输入不敏感，形同虚设）；
            #   2) 不受上层模型 `apply(self._init_weights)` 对所有 nn.Linear 重施
            #      normal(0, init_std) 的影响。
            # v1.2 闸门 opt-in：门关闭时**不创建**参数（analytic_params 同口径计数），
            # 避免"监督缺失即空转"的幽灵参数。
            self.evidence_gain = nn.Parameter(torch.tensor(1.0))       # 证据项强度
            self.evidence_pos_gain = nn.Parameter(torch.tensor(0.0))   # 位置计数项强度
            self.evidence_bias = nn.Parameter(torch.tensor(0.0))        # 偏置
        # L3 不确定门: the long-range and local paths are two independent
        # estimates of the same context; their disagreement is an
        # uncertainty proxy. High disagreement damps the long path so the
        # model falls back on local evidence.
        self.uncertainty_gate = uncertainty_gate
        if uncertainty_gate:
            self.uncertainty_logit = nn.Parameter(torch.zeros(1))
        self.gate_eps = 1e-6

    # -- kernel ---------------------------------------------------------------
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs) -> None:
        """在 sigmoid / logspace 两种 rho 参数化之间迁移 checkpoint。

        归档 mixer 的 MoK / multi_scale 热启动分支已随路由轴退役移除；
        见 atlas/legacy_mixers/README.md。
        """
        old = prefix + "raw_rho"
        new = prefix + "raw_rho_log"
        if self.rho_param == "logspace" and old in state_dict and new not in state_dict:
            rho_old = torch.sigmoid(state_dict[old]).clamp(min=1e-6, max=1 - 1e-6)
            state_dict[new] = torch.log(torch.expm1(-torch.log(rho_old)))
            del state_dict[old]
        elif self.rho_param == "sigmoid" and new in state_dict and old not in state_dict:
            rho_new = torch.exp(-F.softplus(state_dict[new])) \
                .clamp(min=1e-6, max=1 - 1e-6)
            state_dict[old] = torch.log(rho_new) - torch.log1p(-rho_new)
            del state_dict[new]
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs)

    def _apply_quad_phase(self) -> None:
        """共轭正交配对的构造期后处理：相邻两极点共享 (rho, theta)。

        只覆写既有极点参数的**初值**，不改任何形状/算子/参数量：
        ``rho[2j]=rho[2j+1]``、``theta[2j]=theta[2j+1]``，而 ``phase``
        已由 ``quad`` 分支设为交替 (0, pi/2)。于是第 2j 个基是
        ``rho^t sin((t+1)theta)``、第 2j+1 个是 ``rho^t cos((t+1)theta)``，
        二者正交且同频 ⇒ 每对给出该复极点的完整实/虚两分量。

        与 §15 的区别：golden 是"每极点一个固定相位"（低秩复系数），
        表达力受限于该相位；quad 是"每对极点张成完整相位平面"（全秩
        复系数），且条件数为 1。极点集合仍是常数 ⇒ 严格 LTI 不变，
        ``_tail_state`` / ``step`` / ``_free_response`` 的解析式全部照旧。
        """
        with torch.no_grad():
            rho, theta = self.oscillator_params()
            K = int(rho.numel())
            if K % 2:
                raise ValueError("quad phase requires even num_bases / K")
            rho_p = rho.reshape(-1, 2)[:, 0].repeat_interleave(2)
            theta_p = theta.reshape(-1, 2)[:, 0].repeat_interleave(2)
            if self.rho_param == "logspace":
                inv_lam = -torch.log(rho_p.clamp(min=1e-12))
                self.raw_rho_log.copy_(
                    torch.log(torch.expm1(inv_lam.clamp(min=1e-12))))
            else:
                self.raw_rho.copy_(_logit(rho_p))
            self.raw_theta.copy_(_logit(theta_p / math.pi))

    def _psi_l2_inv(self, dtype) -> Optional[torch.Tensor]:
        """每个振荡基在**无限长**序列上能量的倒数平方根，形状 (M,)。

        闭式（严格与 L 无关，因此可安全用于 FFT 与 IIR 两条路径）::

            ||psi_m||^2_oo = SUM_{t>=0} rho^{2t} sin^2((t+1)theta)
                           = 1/2/(1-z) - 1/2 (c-z)/(1-2zc+z^2),
            z = rho^2, c = cos(2 theta).

        推导：sin^2(a)=(1-cos 2a)/2，几何级数 SUM z^t e^{2i(t+1)theta} 取实部。
        数值核对（m=31: 闭式 354.4743 =
        L=8192 数值 354.4710）。

        为什么需要它（实测架构缺陷）
        --------------------------------
        未归一化时 ``long[t] = SUM_tau K[tau] u[t-tau]`` 的累加项数随 t 增长，
        rho->1 的慢基几乎不衰减，注入幅度随序列长度单调膨胀；而注意力的
        softmax 是凸组合、幅度与 L 无关。实测 Qwen3-0.6B 迁移 ck 上
        L=8->256 时 SGC long 的 rms 增长 2.82x，teacher attn@v 反而降到 0.27x
        ——方向相反。生成时序列逐 token 变长，mixer 注入持续增大，正是
        「前言不搭后语」的结构来源。

        把 1/||psi_m||_oo 吸收进 readout 系数 coef 后，每个基对核的贡献
        变为单位能量，long 的统计幅度由 coef 决定、与 L 无关。
        递推 (y1,y2) 完全不变 —— 只是 readout 缩放，故 O(1) 状态、
        FFT/IIR 对偶、因果性全部保持。梯度仍可经 rho/theta 回流。
        """
        if self.kernel_norm == "none":
            return None
        rho, theta = self.oscillator_params()
        rho = rho.to(dtype); theta = theta.to(dtype)
        z = (rho * rho).clamp(max=1.0 - 1e-7)
        c = torch.cos(2.0 * theta)
        s = torch.sin(2.0 * theta)
        denom = (1.0 - 2.0 * z * c + z * z).clamp_min(1e-12)
        cp, sp = self._phase_sin_cos(dtype)
        if cp is None:
            c2p, s2p = torch.ones_like(c), torch.zeros_like(s)
        else:
            c2p = cp * cp - sp * sp                  # cos(2 phi)
            s2p = 2.0 * cp * sp                     # sin(2 phi)
        # ||rho^t sin((t+1)theta+phi)||^2 = 1/2/(1-z)
        #   - 1/2 [cos(2(theta+phi)) - z cos(2 phi)] / denom
        # phi=0 时退化为原式 (c - z)/denom，逐位不变。
        cshift = c * c2p - s * s2p
        e2 = 0.5 / (1.0 - z) - 0.5 * (cshift - z * c2p) / denom
        return torch.rsqrt(e2.clamp_min(1e-8))                       # (M,)

    def _coef_eff(self, dtype, inv=_UNSET) -> torch.Tensor:
        """readout 系数（单核）：归一化因子已吸收，形状 (M,D)。"""
        c = self.coef.to(dtype)
        if inv is _UNSET:
            inv = self._psi_l2_inv(dtype)
        return c if inv is None else c * inv.unsqueeze(1)

    def _phase_sin_cos(self, dtype):
        """(cos(phi), sin(phi))，形状各 (M,)；未开启轴时 (None, None)。"""
        if not self.spectral_phase:
            return None, None
        p = self.phase.to(dtype)
        return torch.cos(p), torch.sin(p)

    def oscillator_params(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (rho, theta), both of shape (M,), with rho in (0,1), theta in (0,pi).

        两套极点参数化：

        * ``sigmoid``（默认）：``rho = sigmoid(raw).clamp(max=1-1e-6)``。
          torch fp32 sigmoid 在 raw ≳ 16.636（=24·ln2，exp(x)/(1+exp(x))
          实现路径实测；解析舍入充分界 25·ln2≈17.33）时精确返回 1.0，
          夹子防单位圆极点；代价是最长记忆约 1e6 token，4M 所需的
          ``0.99999975`` 不可达。
        * ``logspace``（opt-in）：``rho = exp(-softplus(raw_rho_log))``。
          无 sigmoid 饱和，可表达 4M 级极点；上限 ``1-2^-23`` 是 fp32 在 1.0
          附近的最小可表示间隔（≈8.4M token 时间常数），仍高于 4M 所需。
        """
        if self.rho_param == "logspace":
            rho = torch.exp(-F.softplus(self.raw_rho_log)) \
                .clamp(max=1.0 - 2.0 ** -23)
        else:
            rho = torch.sigmoid(self.raw_rho).clamp(max=1.0 - 1e-6)
        # θ 参数级钳制（P1）：命题 5 修正后的误差界含 1/|sinθ_m| 因子，θ→0/π
        # 时界发散。下界在构造时冻结（跟随 decay_max，保证 logfreq 最慢基的
        # 合法设计值不被钳）；上界 π−1e-3 是绝对界。raw_theta 可学、训练后
        # 无上界，钳制防其漂到数值退化区（θ 贴边时 a=2ρcosθ 退化为 ±2ρ，
        # 振荡语义消失）。
        theta = (torch.sigmoid(self.raw_theta) * math.pi
                 ).clamp(self._theta_floor, THETA_CLAMP_HI)
        return rho, theta

    def build_kernel(self, length: int, device=None, dtype=None) -> torch.Tensor:
        """Materialise the causal kernel bank K of shape (length, D).

        Defined for **any** ``length``: there is no ``max_len`` truncation. This
        removes the SGC v2 defect where sequences longer than ``max_len``
        silently degraded into a fixed-window convolution.
        """
        rho, theta = self.oscillator_params()
        device = device if device is not None else self.coef.device
        dtype = dtype if dtype is not None else self.coef.dtype
        tau = torch.arange(length, device=device, dtype=dtype).unsqueeze(0)      # (1,L)
        log_rho = torch.log(rho.to(dtype)).unsqueeze(1)                          # (M,1)
        arg = (tau + 1.0) * theta.to(dtype).unsqueeze(1)
        cp, sp = self._phase_sin_cos(dtype)
        if cp is not None:
            # 只把自变量平移 phi，不增加基函数数量：一次构造 + 一次 GEMM。
            phi = self.phase.to(dtype).unsqueeze(1)
            arg = arg + phi
        psi = torch.exp(log_rho * tau) * torch.sin(arg)
        inv = self._psi_l2_inv(dtype)          # 一次算好，读出侧复用
        c = self._coef_eff(dtype, inv)
        kernel = c.t() @ psi                                                     # (D, M) @ (M, L)
        return kernel.t().contiguous()                                           # (L, D)

    # -- forward --------------------------------------------------------------
    def _instant_term(self, u: torch.Tensor) -> torch.Tensor:
        """瞬时项：``feed * u``（默认）或 ``feed * SiLU(u)``（inst_nonlin）。"""
        if self.inst_nonlin:
            return self.feed * F.silu(u)
        return self.feed * u

    # -- 三路混合的幅度缩放（子类钩子；基类恒为恒等） ---------------------
    def _scale_base(self, y: torch.Tensor) -> torch.Tensor:
        """对"长程+局部+瞬时"三路混合做的幅度缩放。

        基类返回原值（前向逐位不变）。``sgc-d`` 覆盖它，用一个**从 0.1 起步**
        的可学标量把三路压低：长程通路是"bag-of-tokens"平均，它在 MQAR 这类
        按内容取址的任务上会先学到"哪几个 value 出现在上下文里"的捷径
        （loss 停在 ln G），而梯度下降会停在那儿。把这条路一开始压小，
        绑定通路（delta 记忆）先学出来，长程再自己长回去。
        """
        return y

    def _content_residual(self, res: torch.Tensor,
                          content: Optional[torch.Tensor]) -> torch.Tensor:
        """内容通路**自带的残差读出**（子类钩子；基类恒等）。

        为什么不能只靠 ``out_proj``：``out_proj`` 以 0.02 初始化，三路混合的
        输出因此比残差小 ~50×；把 delta 读出也塞进同一个 ``out_proj``，它同样
        被压到 1/50，梯度上要先把整个矩阵放大 50 倍才能让"取到的 value"在
        logits 里有分量。实测就是训练停在 ln G（只学到"上下文里出现过哪些
        value"，学不到"哪个 key 对应哪个 value"）。内容通路于是有自己的
        读出尺度（默认 1.0），进残差时不与三路混合抢同一个投影。
        """
        return res

    def _content_branch(self, h: torch.Tensor) -> Optional[torch.Tensor]:
        """内容寻址通路的**整段**读出（B,L,D）；无此通路时返回 None。

        基类不实现内容寻址（谱核时不变、无成对打分），因此返回 None，
        前向与历史路径逐位不变。``sgc-d`` 的
        :class:`HashAddressedSGC`（arch/hsgc.py）覆盖本方法；旧 content_addressed 实现已归档。
        """
        return None

    def _content_chunk(self, h: torch.Tensor, state: Optional[LayerStreamState]
                       ) -> Tuple[Optional[torch.Tensor], Optional[Any]]:
        """内容寻址通路的**分块**读出 + 新状态（跨块续接）。"""
        return None, None

    def _content_step(self, h: torch.Tensor, state: LayerStreamState
                      ) -> Tuple[Optional[torch.Tensor], Optional[Any]]:
        """内容寻址通路的**逐 token** 读出 + 新状态（O(1) 流式）。"""
        return None, None

    def _project_content(self, h: torch.Tensor):
        """内容门控投影。fast_proj 开启且可用时走融合单次 GEMM，否则走原两次
        Linear —— 关闭时与本仓库历史路径**逐位等价**。数学上两路完全一致。

        容量利用：当 ``self.gate_cache.enabled``（仅训练配方显式挂上）时，把
        sigmoid 门值 push 进缓存供 ``CapacityUtilizationLoss`` 消费；未挂时
        完全不触碰、零开销、逐位等价。不清空梯度，损失在优化步内计算。"""
        if self._fused_ig is not None:
            u, g = self._fused_ig(h)
            gate = torch.sigmoid(g)
            if self.gate_cache.enabled:
                self.gate_cache.push(gate)
            return u * gate
        u = self.in_proj(h)
        if self.content_gate:
            gate = torch.sigmoid(self.gate_proj(h))
            if self.gate_cache.enabled:
                self.gate_cache.push(gate)
            return u * gate
        return u

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        B, L, D = x.shape
        h = self.norm(x)
        u = self._project_content(h)

        kernel = self.build_kernel(L, device=u.device, dtype=u.dtype)
        long = fft_causal_conv(u, kernel, self.fft_dtype)
        local = self._local_conv_full(u)

        if self.evidence_gate:
            long = long * self._evidence_weights(u)
        if self.uncertainty_gate:
            long = long * self._uncertainty_weights(long, local)

        inst = self._instant_term(u)
        y = long + local + inst
        y = self._scale_base(y)

        # 内容寻址通路（仅 sgc-d）：delta 规则记忆的整段读出，加性进入
        # 三路混合之后的残差流。基类返回 None，前向逐位不变。
        content = self._content_branch(h)
        if content is not None:
            y = y + content

        out = self.out_proj(y)
        if self.out_gate:
            out = out * torch.sigmoid(self.out_gate_proj(h))
        res = residual + self.out_scale * out
        return self._content_residual(res, content)

    def get_forward(self):
        """返回 forward 可调用对象；compile_forward 开启时用 torch.compile 包装
        （惰性编译一次并缓存）。关闭/不可用时返回原始 forward，零影响。"""
        if not self.compile_forward:
            return self.forward
        if self._compiled_forward is None:
            from simplcore.core.arch.fastpath import maybe_compile
            self._compiled_forward = maybe_compile(
                self.forward, True, name="SpectralGlobalConv.forward")
        return self._compiled_forward

    # -- chunked / stateful parallel form --------------------------------------
    def _homogeneous(self, state: LayerStreamState, rd: torch.dtype):
        """二阶 IIR 的齐次解系数（per oscillator × per channel）。

        ``step`` 用递推推进状态，chunk 形式需要在"新块的第一位置"处恢复
        历史贡献。给定上一块末状态 ``y1=y[-1], y2=y[-2]``，齐次解为::

            h[t] = rho^(t+1) * (A cos((t+1)theta) + B sin((t+1)theta))
            A = y1
            B = (A cos(theta) - rho * y2) / sin(theta)

        ``theta -> 0`` 时特征根退化为重根 ``rho``，上式除以 ``sin(theta)``
        会失去数值意义；此时用极限形式 ``h[t] = (C + D t) rho^t``，
        其中 ``C = 2 rho y1 - rho^2 y2``、``D = rho y1 - rho^2 y2``。
        两支都计算、用 ``where`` 选择 —— 对小 theta 的振荡支做 ``sin`` 下限
        保护，避免被丢弃的分支产生 inf/nan 污染梯度。
        """
        rho, theta = self.oscillator_params()
        rho = rho.to(rd)
        theta = theta.to(rd)
        a = state.y1.to(rd)
        y2 = state.y2.to(rd)
        rho_b = rho.view(1, -1, 1)
        cos_t = torch.cos(theta).view(1, -1, 1)
        sin_t = torch.sin(theta).clamp(min=1e-3).view(1, -1, 1)
        b_osc = (a * cos_t - rho_b * y2) / sin_t
        rho2 = rho_b * rho_b
        lin_d = rho_b * a - rho2 * y2
        lin_c = 2.0 * rho_b * a - rho2 * y2
        small = (theta < 1e-3).view(1, -1, 1)
        a_eff = torch.where(small, lin_c, a)
        b_eff = torch.where(small, lin_d, b_osc)
        return rho, theta, a_eff, b_eff, small

    def _free_response(self, u: torch.Tensor,
                        state: LayerStreamState,
                        g: Optional[torch.Tensor] = None,
                        band: Optional[int] = None) -> torch.Tensor:
        """上一块状态在本块上的**齐次响应**，形状 (B, T, D)。

        与 ``fft_causal_conv(u, K)`` 的零初值部分相加，得到与整段并行/逐
        token 流式完全相同的 ``long`` —— 这是 chunk 间状态能"无损前向"的
        数学基础（梯度仍按块截断，见 ``forward_chunk``）。

        ``band`` 非 None 时只取该尺度组的基/系数（multi_scale 的分块形式）。
        """
        B, T, D = u.shape
        rd = state.y1.dtype
        rho, theta, a_eff, b_eff, _ = self._homogeneous(state, rd)
        tau = torch.arange(T, device=u.device, dtype=rd).view(1, -1)
        log_rho = torch.log(rho.clamp(min=1e-12)).view(-1, 1)
        phase = (tau + 1.0) * theta.view(-1, 1)
        decay = torch.exp(log_rho * (tau + 1.0))
        p = decay * torch.cos(phase)
        q = decay * torch.sin(phase)
        # 重根极限支：h[t] = (A + B t) rho^t
        r = torch.exp(log_rho * tau)
        p_lin = r
        q_lin = r * tau
        small_m = (theta < 1e-3).view(-1, 1)
        p = torch.where(small_m, p_lin, p)
        q = torch.where(small_m, q_lin, q)
        # 状态 (y1,y2) 与核无关（共享 psi），但 readout 依赖核：
        # MoK 下自由响应必须按同一组逐位置路由权重 g 加权，
        # 否则 chunk 形式与 full forward 在跨块处不一致。
        if band is not None:
            sl = self._band_slices[band]
            p, q = p[sl], q[sl]
            a_eff, b_eff = a_eff[:, sl], b_eff[:, sl]
        # 复相位读出：cos 支齐次解 h^c = p·B − q·A，总响应
        # cos(phi)h + sin(phi)h^c ⇒ 只需把 (A,B) 做 2×2 旋转，无新增 einsum。
        cp, sp = self._phase_sin_cos(rd)
        if cp is not None:
            if band is not None:
                cp, sp = cp[sl], sp[sl]
            cv, sv = cp.view(1, -1, 1), sp.view(1, -1, 1)
            a_eff, b_eff = a_eff * cv + b_eff * sv, b_eff * cv - a_eff * sv
        coef = self._coef_eff(rd)
        if band is not None:
            coef = coef[self._band_slices[band]]
        h = torch.einsum("mt,bmd->btd", p, a_eff * coef.unsqueeze(0))
        h = h + torch.einsum("mt,bmd->btd", q, b_eff * coef.unsqueeze(0))
        return h.to(u.dtype)

    def _tail_state(self, u: torch.Tensor,
                    state: LayerStreamState) -> Tuple[torch.Tensor, torch.Tensor]:
        """块末的 ``(y1, y2)``，形状各 (B, M, D)。

        零初值卷积的末两点无法从混合后的 ``long`` 反解（``coef`` 把 M 个
        振荡器混进了 D 个通道），因此按 oscillator 维度做两次
        ``(M, T) @ (T, D)``：成本 ``O(M·T·D)``，与自由响应同阶，远小于
        FFT 卷积本身的 ``O(T log T · D)`` 常数倍。

        该计算在 ``forward_chunk`` 的 ``no_grad`` 内执行：块间状态按截断
        BPTT 语义 **detach**，不为它构建跨块计算图。
        """
        B, T, D = u.shape
        rd = state.y1.dtype
        M = self.num_bases
        rho, theta, a_eff, b_eff, small = self._homogeneous(state, rd)
        tau = torch.arange(T, device=u.device, dtype=rd)
        log_rho = torch.log(rho.clamp(min=1e-12)).view(-1, 1)
        psi = torch.exp(log_rho * tau.view(1, -1)) \
            * torch.sin((tau + 1.0).view(1, -1) * theta.view(-1, 1))
        flip1 = psi.flip(-1)                       # psi[T-1-s]
        if T >= 2:
            flip2 = torch.cat([flip1[:, 1:],
                               torch.zeros(M, 1, device=u.device, dtype=rd)], dim=1)
        else:
            flip2 = torch.zeros_like(flip1)
        u_rd = u.to(rd)
        z1 = torch.einsum("ms,bsd->bmd", flip1, u_rd)
        z2 = torch.einsum("ms,bsd->bmd", flip2, u_rd)

        def _h_at(t: int) -> torch.Tensor:
            # 振荡支：h[t] = rho^(t+1) (A cos((t+1)θ) + B sin((t+1)θ))
            ph = float(t + 1) * theta.view(-1, 1)
            decay = torch.exp(log_rho * float(t + 1)).view(1, -1, 1)
            osc = decay * (a_eff * torch.cos(ph).view(1, -1, 1)
                           + b_eff * torch.sin(ph).view(1, -1, 1))
            # 重根支：h[t] = (C + D t) rho^t
            lin = (a_eff + b_eff * float(t)) \
                * torch.exp(log_rho * float(t)).view(1, -1, 1)
            return torch.where(small, lin, osc)

        return z1 + _h_at(T - 1), z2 + _h_at(T - 2)

    def forward_chunk(self, x: torch.Tensor,
                      state: Optional[LayerStreamState] = None,
                      *, update_state: bool = True
                      ) -> Tuple[torch.Tensor, Optional[LayerStreamState]]:
        """带跨块状态的并行前向：``forward`` 的 chunk 形式。

        语义与 ``forward(x_full)`` 逐位一致（fp32 误差内），但显存是
        ``O(chunk · D)`` 而不是 ``O(L · D)``：每块只物化 chunk 长的核与激活，
        块间历史通过 ``state`` 的齐次响应注入。

        梯度语义是**截断 BPTT**：块内参数梯度完整；块间状态 detach
        （``_tail_state`` 在 ``no_grad`` 内计算）。这与
        ``trainer.StreamingTrainer`` 的口径一致，也是长上下文训练的标准取舍。
        """
        residual = x
        B, T, D = x.shape
        h = self.norm(x)
        u = self._project_content(h)

        kernel = self.build_kernel(T, device=u.device, dtype=u.dtype)
        long = fft_causal_conv(u, kernel, self.fft_dtype)
        if state is not None and state.length > 0:
            long = long + self._free_response(u, state)

        buf = state.conv_buf if state is not None else None
        local, new_buf = depthwise_causal_conv(u, self.local_conv.weight, buf)

        new_energy = None
        if self.evidence_gate:
            w, new_energy = evidence_weights_chunk(
                u,
                state.energy_sum if state is not None else None,
                state.length if state is not None else 0,
                self.evidence_gain, self.evidence_pos_gain, self.evidence_bias)
            long = long * w.to(long.dtype)
        if self.uncertainty_gate:
            long = long * self._uncertainty_weights(long, local)

        inst = self._instant_term(u)
        y = long + local + inst
        y = self._scale_base(y)

        # 内容寻址通路（仅 sgc-d）：分块读出 + 跨块状态续接。
        content, new_delta = self._content_chunk(h, state)
        if content is not None:
            y = y + content

        out = self.out_proj(y)
        if self.out_gate:
            out = out * torch.sigmoid(self.out_gate_proj(h))
        y = residual + self.out_scale * out
        y = self._content_residual(y, content)
        if state is None or not update_state:
            return y, state

        with torch.no_grad():
            y1, y2 = self._tail_state(u.detach(), state)
        new_state = LayerStreamState(
            y1=y1, y2=y2,
            conv_buf=(new_buf.detach() if new_buf is not None
                      and new_buf.shape[1] > 0 else None),
            length=state.length + T,
            energy_sum=(new_energy.detach() if new_energy is not None else None),
            content_state=(_detach_content_state(new_delta) if new_delta is not None else None))
        return y, new_state

    def _local_conv_full(self, u: torch.Tensor) -> torch.Tensor:
        K = self.local_kernel
        if K == 1:
            return u * self.local_conv.weight.view(1, 1, -1)
        up = F.pad(u.transpose(1, 2), (K - 1, 0))
        return F.conv1d(up, self.local_conv.weight, groups=self.dim).transpose(1, 2)

    # -- L2 evidence gate -----------------------------------------------------
    def _evidence_weights(self, u: torch.Tensor) -> torch.Tensor:
        """Per-position evidence weight in (0, 1), shape (B, L, 1).

        Evidence is the causal prefix average energy of the gated input::

            c_t = (1/t) * sum_{s<=t} ||u_s||^2

        ``log1p`` features of ``(c_t, t)`` feed a 2->1 linear squashed by a
        sigmoid, so a low-energy prefix (nothing usable in the context)
        shrinks the long-range contribution, while a high-energy prefix
        opens it.

        The statistic is a *causal prefix* quantity, hence the parallel
        (cumsum) form and the streaming (running sum) form agree -- this is
        what keeps the FFT / IIR dual form intact.
        """
        return evidence_weights(u, self.evidence_gain,
                                self.evidence_pos_gain, self.evidence_bias)

    # -- L3 uncertainty gate --------------------------------------------------
    def _uncertainty_weights(self, long: torch.Tensor, local: torch.Tensor) -> torch.Tensor:
        """Per-position damping factor in (0, 1], shape (B, L, 1).

        The long-range and local paths are two independent estimates of the
        same context. Their disagreement is a disagreement-style uncertainty
        proxy: when they diverge, the long-range contribution is damped and
        the model falls back on local evidence.

            d_t = ||long_t - local_t||_1 / (||long_t||_1 + ||local_t||_1 + eps)
            w_t = 1 - sigmoid(gamma) * d_t
        """
        return uncertainty_weights(long, local, self.uncertainty_logit,
                                   self.gate_eps)

    # -- L2 evidence gate, streaming form -------------------------------------
    def _evidence_step(self, u: torch.Tensor, state: LayerStreamState) -> torch.Tensor:
        """Streaming counterpart of :meth:`_evidence_weights` for one position.

        The running prefix energy sum lives in the (constant-size) stream
        state, so the streamed weight matches the parallel one.
        """
        w, state.energy_sum = evidence_weight_step(
            u, state.energy_sum, state.length,
            self.evidence_gain, self.evidence_pos_gain, self.evidence_bias)
        return w

    # -- streaming ------------------------------------------------------------
    def init_state(self, batch: int, device, dtype) -> LayerStreamState:
        M, D = self.num_bases, self.dim
        # 递推状态恒按 recurrent_dtype 分配：低精度计算时退化为 fp32，避免 bf16/fp16
        # 下 IIR 振荡递推逐 token 累积舍入误差。conv_buf 是短 FIR 历史、energy 是
        # fp32 标量，均无需升精度。
        rd = recurrent_dtype(dtype)
        y1 = torch.zeros(batch, M, D, device=device, dtype=rd)
        y2 = torch.zeros(batch, M, D, device=device, dtype=rd)
        buf = None
        if self.local_kernel > 1:
            buf = torch.zeros(batch, self.local_kernel - 1, D, device=device, dtype=dtype)
        # 证据门的 O(1) 运行能量和只在门开启时分配（num_bytes 对 None 自动跳过，
        # 流式字节账目与实际状态严格一致）。
        energy_sum = None
        if self.evidence_gate:
            energy_sum = torch.zeros(batch, 1, device=device, dtype=torch.float32)
        return LayerStreamState(y1=y1, y2=y2, conv_buf=buf, length=0,
                                 energy_sum=energy_sum)

    @torch.no_grad()
    def step(self, x_t: torch.Tensor, state: LayerStreamState) -> Tuple[torch.Tensor, LayerStreamState]:
        """One token, O(1) state, O(1) compute in the sequence length.

        Args:
            x_t: (B, 1, D) or (B, D) input for the next position.
            state: persistent state from :meth:`init_state` or a previous call.
        Returns:
            (y_t, new_state) with ``y_t`` of shape (B, 1, D).
        """
        squeeze = x_t.dim() == 2
        if squeeze:
            x_t = x_t.unsqueeze(1)
        # 融合热路径：在 fp32/bf16/fp16 + 扩展就绪 + 3D 输入（真实流式路径）时下沉到
        # C++/CUDA。非 fp32 精度由 ops.mixer_stream 在 Python 层归一化为 fp32 后再计算
        # （IIR 递推恒在 fp32 执行、输出 cast 回原精度），因此 bf16 的推理/服务
        # 也能用上融合算子；其余情况（扩展未构建、(B,D) 直调）回退纯 PyTorch。
        if (self.use_mixer_stream and not squeeze
                and x_t.dtype in (torch.float32, torch.bfloat16, torch.float16)):
            from ...ops import is_available, mixer_stream_step
            if is_available():
                return mixer_stream_step(self, x_t, state)
        B, one, D = x_t.shape
        M = self.num_bases
        assert one == 1, "step() consumes exactly one position"

        # 递推 dtype：状态已按 recurrent_dtype 分配（低精度计算时为 fp32）。
        # 递推在 rd 中执行，输出 nxt 再 cast 回计算精度与局部路径混合——
        # 既保证 O(1) 状态数值可信，又维持 I/O 与计算精度一致。fp32 计算时 rd=fp32。
        rd = state.y1.dtype

        h = self.norm(x_t)
        u = self._project_content(h)

        rho, theta = self.oscillator_params()
        a = (2.0 * rho * torch.cos(theta)).to(rd)                       # (M,)
        b = (-(rho ** 2)).to(rd)
        c = torch.sin(theta).to(rd)

        um = u.squeeze(1).unsqueeze(1).to(rd)                           # (B,1,D) in rd
        y_prev = state.y1
        y_new = a.view(1, M, 1) * y_prev + b.view(1, M, 1) * state.y2 + c.view(1, M, 1) * um
        state.y2, state.y1 = y_prev, y_new

        cp, sp = self._phase_sin_cos(rd)
        if cp is None:
            nxt = torch.einsum("bmd,md->bd", y_new, self._coef_eff(rd)).unsqueeze(1)
        else:
            # cos 支状态由同一对 (y_new, y_prev) 解析得到，无新增状态：
            #   c[t] = (y[t] cos(theta) - rho y[t-1]) / sin(theta)
            sin_t = torch.sin(theta).to(rd).clamp(min=1e-3)
            c_new = (y_new * torch.cos(theta).to(rd).view(1, M, 1)
                     - rho.to(rd).view(1, M, 1) * y_prev) / sin_t.view(1, M, 1)
            y_phi = (cp.view(1, M, 1) * y_new + sp.view(1, M, 1) * c_new)
            nxt = torch.einsum("bmd,md->bd", y_phi, self._coef_eff(rd)).unsqueeze(1)
        nxt = nxt.to(u.dtype)                                          # 回到计算精度再混合
        loc, state.conv_buf = depthwise_causal_conv(u, self.local_conv.weight, state.conv_buf)

        if self.evidence_gate:
            # 门控权重在 fp32 态里算（energy_sum 是 fp32 递推量），乘回 nxt 前
            # 必须 cast 回计算精度——否则低精度路径被提升回 fp32，out_proj 炸
            # （bf16 流式的结构性约束：递推态 fp32、I/O 与计算 bf16）
            nxt = nxt * self._evidence_step(u, state).to(nxt.dtype)
        if self.uncertainty_gate:
            nxt = nxt * self._uncertainty_weights(nxt, loc).to(nxt.dtype)

        inst = self._instant_term(u)
        y = nxt + loc + inst
        y = self._scale_base(y)

        content, state.content_state = self._content_step(h, state)
        if content is not None:
            y = y + content

        out = self.out_proj(y)
        if self.out_gate:
            out = out * torch.sigmoid(self.out_gate_proj(h))
        state.length += 1
        y_t = x_t + self.out_scale * out
        y_t = self._content_residual(y_t, content)
        return (y_t.squeeze(1) if squeeze else y_t), state

    # -- introspection --------------------------------------------------------
    def extra_repr(self) -> str:
        return (f"dim={self.dim}, num_bases={self.num_bases}, "
                f"local_kernel={self.local_kernel}, content_gate={self.content_gate}, "
                f"out_gate={self.out_gate}, evidence_gate={self.evidence_gate}, "
                f"uncertainty_gate={self.uncertainty_gate}, "
                f"inst_nonlin={self.inst_nonlin}, init_mode={self.init_mode!r}, "
                f"kernel_norm={self.kernel_norm!r}")

    def streaming_state_bytes(self, batch: int, dtype=torch.float32) -> int:
        """Bytes of constant streaming state, independent of sequence length.

        递推状态（y1/y2）按 recurrent_dtype 计字节：低精度计算时退化为 fp32，
        因此按 fp32 计；conv_buf 为短 FIR 历史、按计算精度计。

        L2 证据门开启时，每条序列额外分配一个 fp32 前缀能量标量；
        关闭时该状态不存在，账目也不应虚报这部分常驻内存。
        """
        itemsize = torch.empty(0, dtype=dtype).element_size()
        rd_itemsize = torch.empty(0, dtype=recurrent_dtype(dtype)).element_size()
        n = 2 * self.num_bases * self.dim * batch * rd_itemsize
        n += max(self.local_kernel - 1, 0) * self.dim * batch * itemsize
        if self.evidence_gate:
            n += batch * torch.empty(0, dtype=torch.float32).element_size()
        return n

    def effective_kernel_rank(self, length: int) -> int:
        """Numerical rank of the kernel bank; shows the expressivity of the basis."""
        with torch.no_grad():
            K = self.build_kernel(length)
            return int(torch.linalg.matrix_rank(K.t().float()))


# ----------------------------------------------------------------------------
# SGC-R: routed spectral-basis variant (MiTA-style shared expert + routed
# experts, no token-pair scoring)
# ----------------------------------------------------------------------------
# Initialisation helpers
# ----------------------------------------------------------------------------
def _assert_no_common_zero(theta: torch.Tensor, num_bases: int) -> None:
    """theta 网格公共零点的**全 τ 值级**守护（fp64 提升后检查）。

    判据（对齐命题 5 的比值口径）：对每个 τ 计算
    ``r_τ = ‖sin((τ+1)·θ)‖₂ / √M``。因为 ρ_m^τ > 0 恒成立，核基向量
    Ψ[τ] = 0 ⟺ sin 因子向量为零——``min_τ ‖Ψ[τ]‖/‖ρ^τ‖`` 的零点结构与
    ``min_τ ‖sin((τ+1)θ)‖`` 完全一致（ρ^τ 只是逐基衰减归一化）。

    扫描 **全部** τ ∈ [0, 4M+16)：legacy 均匀网格 θ_m = π(m+0.5)/M 的真实
    公共零点在 **τ = 2Mk−1**（首个 τ=2M−1，周期 2M）——旧实现只扫
    τ+1 = j(M+1)，与真实零点位置不对齐（仅 gcd 巧合时部分命中，首个零点
    τ=2M−1 永远扫不到），非模式化网格在其它 τ 处的近零会静默漏检。

    口径边界：fp32 参数化误差（τ·ulp(θ) ~ 1.5e-3）会把 legacy 网格的
    **代数**零点在值级抬到 ~1.5e-3，值级扫描看不到——它由
    ``_init_oscillator_grid`` 的 legacy 分支公式级判定直接拒绝（双保险）。
    值级守护负责的是公式覆盖不到的情形：非模式化网格（logfreq、训练后
    漂移、将来新增的 init_mode）数值上真正撞出的近零。
    """
    M = num_bases
    T = 4 * M + 16
    theta_d = theta.to(torch.float64).reshape(1, M)
    tau = torch.arange(1, T + 1, dtype=torch.float64).reshape(T, 1)
    sins = torch.sin(tau * theta_d)                       # (T, M)
    r = sins.norm(dim=1) / math.sqrt(M)                   # ‖sin‖₂/√M，逐 τ
    r_min, idx = r.min(dim=0)
    if r_min.item() < 1e-6:
        raise ValueError(
            f"theta grid has a (near-)common zero at tau={int(idx.item())} "
            f"(min_tau ||Psi[tau]||/||rho^tau|| = {r_min.item():.3e} < 1e-6): "
            f"the kernel is (nearly) identically zero there for every coef "
            f"(unfixable time blind spot). Use init_mode='logfreq' or a "
            f"different grid.")


def _band_sizes(num_bases: int, groups: int) -> Tuple[int, ...]:
    """把 ``num_bases`` 个基均分成 ``groups`` 段，返回各段长度（余数给前面）。

    multi_scale 的"尺度组"就是 Ψ/coef 在 **M 维上的连续切片**，因此
    分组不改变任何状态张量的形状 —— 这是 O(1) 状态逐字节不变的原因。
    """
    if groups < 1:
        raise ValueError("groups must be >= 1")
    base, rem = divmod(num_bases, groups)
    return tuple(base + (1 if i < rem else 0) for i in range(groups))


def _init_multiscale_grid(num_bases: int, decay_max: float, groups: int,
                          theta_floor: float = 0.3
                          ) -> Tuple[torch.Tensor, torch.Tensor]:
    """多尺度极点网格：λ 按时间尺度分段，θ 用**全局线性正交栅格**。

    为什么这样分（对着实测缺陷，不是堆模块）
    ----------------------------------------
    1. **λ 分段**（本函数唯一新增的结构）：把 M 个极点按衰减时间常数
       几何分段 —— 第 g 段 λ ∈ [decay_max^(g/G), decay_max^((g+1)/G)]。
       段 0 = 短记忆（短语/词形），段 G-1 = 长记忆（跨句、跨段锚点）。
       这样每个"尺度组"在时间轴上是同质的，逐 token 的读门 α_g 才能
       被解释为"这一步该看近处还是远处"。
    2. **θ 不跟着分段**：这是刻意的。仓库自己的归因修正（见
       ``_init_oscillator_grid`` 文档）已经实测出——起作用的是**基的正交
       性**，不是"周期与衰减窗口配对"的振荡先验；而 logfreq 把最慢基周期
       配到 decay_max，正把 θ_min 压到 π/decay_max，制造 cond≈1e16、秩
       24/32 的塌缩。分段 θ 会重现同类问题（段边界对齐 → 共线，实测
       M=32/G=2 时 rank 16/32、cond 6e242）。
       所以 θ 一律用全局线性栅格 [floor, π−floor]（实测 cond≈1.04、
       秩满），分段只作用于 λ 与 readout。
    3. **零额外状态**：分组只是 M 维上的连续切片，递推状态仍是
       (B, M, D) —— multi_scale 的 O(1) 状态字节与单尺度**逐字节相同**。

    Returns (rho0, theta0)，均为 (M,)，rho0∈(0,1)、theta0∈(0,π)。
    """
    if groups < 2:
        raise ValueError("_init_multiscale_grid needs groups >= 2")
    if num_bases < groups:
        raise ValueError("num_bases must be >= groups")
    sizes = _band_sizes(num_bases, groups)
    lam_edges = torch.exp(torch.linspace(0.0, math.log(max(decay_max, 2.0)),
                                         groups + 1, dtype=torch.float64))
    rhos = []
    for g, n in enumerate(sizes):
        lam_lo = float(lam_edges[g])
        lam_hi = float(lam_edges[g + 1])
        if n == 1:
            lam = torch.tensor([math.sqrt(lam_lo * lam_hi)], dtype=torch.float64)
        else:
            lam = torch.exp(torch.linspace(math.log(lam_lo), math.log(lam_hi),
                                           n, dtype=torch.float64))
        rhos.append(torch.exp(-1.0 / lam))
    # θ：全局线性正交栅格（(m+0.5)/M 避开端点代数结构），条件数≈1。
    f = float(theta_floor)
    u = (torch.arange(num_bases, dtype=torch.float64) + 0.5) / num_bases
    theta0 = (f + (math.pi - 2.0 * f) * u).to(torch.float32)
    rho0 = torch.cat(rhos).to(torch.float32)
    _assert_no_common_zero(theta0, num_bases)
    _assert_numerical_rank(theta0, num_bases)
    return rho0, theta0


def _init_oscillator_grid(num_bases: int, decay_max: float,
                          mode: str = "logfreq",
                          theta_floor: float = 0.3):
    """Initialise the (rho, theta) grid of the oscillator bank.

    ``mode="logfreq"``（默认）：theta 对数分布，覆盖
    ``[pi/decay_max, pi/2]`` —— 让"振荡周期"与"衰减窗口"在尺度上配对：
    最慢的基周期≈decay_max（衰减窗口内完整振荡一次），最快的基贴近
    每两个 token 翻转一次（局部细节）。无公共零点（theta 无均匀网格的
    代数结构），rho 网格不变。

    ``mode="legacy"``：decay 时间常数几何分布，theta **均匀**分布
    ——短周期（高频）基的密度与长周期一样，长上下文任务下高频段欠采样；
    且存在公共零点（**首个 τ = 2M−1，周期 2M**，即 τ = 2Mk−1 全体）
    ——legacy 分支做公式级判定，显式选择时命中即拒绝构造。

    ``mode="linear"``（推荐用于新训练）：theta **线性均匀**分布
    ``[theta_floor, pi - theta_floor]``，默认 ``theta_floor=0.3``。

    依据（独立复现，见 docs/frequency_grid_fix.md）：周期/连续信号轴上，
    logfreq 的低频端 θ_min=pi/decay_max≈3.8e-4 使相邻基近似共线
    （M=32 时数值秩 24/32、cond 1.92e16）；线性均匀网格把 cond 降到
    1.04、秩满 32/32。同一模型同一参数量下收敛速度显著提升，且
    **不增加任何参数、FLOPs 或流式状态字节**。

    ★ 归因修正：消融显示换成**纯随机正交基**同样能赢，而振荡基反而较慢
      —— 起作用的是**基的正交性/可分性**，不是"振荡归纳偏置"。正是
      "把最慢基周期配到 decay_max"这个设计把 θ 推向 0，制造了塌缩。

    ★ 边界：该改动只在周期/连续信号轴兑现；key→value 绑定轴
      （MQAR 类任务）无收益甚至回退 —— 共享叠加状态不可分离是独立的
      结构限制，正交网格救不了。

    Returns (rho0, theta0) both of shape (M,), with rho0 in (0,1) and
    theta0 in (0,pi).
    """
    lo, hi = math.log(1.0), math.log(max(decay_max, 2.0))
    lam = torch.exp(torch.linspace(lo, hi, num_bases))
    rho0 = torch.exp(-1.0 / lam)
    if mode == "legacy":
        theta0 = math.pi * (torch.arange(num_bases, dtype=torch.float32) + 0.5) / num_bases
        # 公式级代数判定：theta_m = pi(m+0.5)/M 型均匀网格在
        # j = 2M/gcd(M+1,2)（M 偶即 j=2M，M 奇即 j=M）处全体基同时为零
        # ——sin(整数·pi)=0 对任何 coef 都成立，是修不了的时间盲点。
        # 不能用 fp32 值级检查：tau·ulp(theta) ~ 1.5e-3（M=64, j=2M）
        # 的参数化误差会把代数零点掩盖成"近零"。
        j0 = 2 * num_bases // math.gcd(num_bases + 1, 2)
        theta_exact = math.pi * (torch.arange(num_bases, dtype=torch.float64)
                                 + 0.5) / num_bases
        if torch.sin(float(j0 * (num_bases + 1)) * theta_exact) \
                .abs().max().item() < 1e-6:
            raise ValueError(
                f"legacy uniform theta grid has an algebraic common zero "
                f"(first at tau=2M-1, period 2M; hit here at "
                f"tau={j0 * (num_bases + 1) - 1}, j={j0}): the kernel is "
                f"identically zero there for every coef (unfixable time "
                f"blind spot). Use init_mode='logfreq'.")
    elif mode == "logfreq":
        theta_lo = math.pi / max(decay_max, 2.0)
        theta_hi = math.pi / 2.0
        # 下端点即 pi/decay_max（最慢基的周期≈decay_max，衰减窗口内恰一次
        # 完整振荡）；上端点内缩到 0.9·pi/2，避免贴着 Nyquist 的对称退化
        theta0 = torch.exp(torch.linspace(
            math.log(theta_lo), math.log(theta_hi * 0.9), num_bases,
            dtype=torch.float32))
    elif mode == "hybrid":
        # **既有实验（0.1-α）：混合网格——均匀分辨力 + 打破等差零点结构**。
        # 动机（2026-10-31 复现报告实测）：logfreq 的低频端绝对间隔趋零
        # （decay=8192 时 θ_lo≈3.8e-4），有限 τ 窗口内相邻低频列近共线——
        # 实测 Ψ 秩缺失：M=16 rank 14/16、M=64 rank 39/64、M=128 rank
        # 63/128，条件数 1e14~1e19（与命题 5 的 |sinθ|→0 病态同源）。
        # hybrid：在 [θ_lo, θ_hi] 上**线性均匀** (m+0.5) 栅格（分辨力 ≈
        # DFT 频点栅格，低频端绝对间隔 = (θ_hi−θ_lo)/M，比 logfreq 大
        # 数量级）+ **黄金比例小扰动**（打破等差的有理比结构——legacy
        # 均匀网格的公共零点正源于此）；最慢基 θ_lo（decay_max 配对）
        # 与最快基均保留。
        theta_lo_ = math.pi / max(decay_max, 2.0)
        theta_hi_ = math.pi / 2.0 * 0.9
        golden = (math.sqrt(5.0) - 1.0) / 2.0
        # **含端点栅格**：m=0 精确落在 θ_lo（最慢基 = π/decay_max 的配对
        # 设计保留），m=M-1 到 θ_hi；(M-1) 等分 + 黄金比扰动打破等差。
        m_idx = torch.arange(num_bases, dtype=torch.float64)
        span = theta_hi_ - theta_lo_
        step = span / max(num_bases - 1, 1)
        base = theta_lo_ + m_idx * step
        # 黄金比扰动幅度乘 sin 窗（首尾基锚定：m=0 精确 θ_lo、m=M-1 精确
        # θ_hi——decay_max 配对的最慢基与 Nyquist 上界都不被扰动推走）
        taper = torch.sin(m_idx / max(num_bases - 1, 1) * math.pi)
        jitter = (torch.tensor(
            [((m_idx[i] + golden) % 1.0) - 0.5 for i in range(num_bases)],
            dtype=torch.float64) * step * 0.5 * taper)
        theta0 = (base + jitter).clamp(theta_lo_, theta_hi_).to(torch.float32)
    elif mode == "linear":
        # 线性均匀 θ ∈ [f, π−f]：把低频端从 π/decay_max 抬到 f，
        # 同时放开上界到 π−f（覆盖整个 (0,π) 而非只到 Nyquist 一半以下）。
        # (m+0.5)/M 栅格避开端点代数结构；_assert_no_common_zero 值级守护。
        f = float(theta_floor)
        u = (torch.arange(num_bases, dtype=torch.float64) + 0.5) / num_bases
        theta0 = (f + (math.pi - 2.0 * f) * u).to(torch.float32)
    else:
        raise ValueError(f"unknown init_mode: {mode!r} "
                         f"(legacy | logfreq | hybrid | linear)")
    _assert_no_common_zero(theta0, num_bases)
    if mode in ("hybrid", "linear"):
        # hybrid / linear 必须过数值质量门（logfreq 的秩缺失是它们存在的理由）
        _assert_numerical_rank(theta0, num_bases)
    elif mode == "logfreq":
        # P0-3（上游待修清单）：logfreq 是历史默认，不能改成硬拒绝（会破坏
        # 既有 checkpoint 的可复现性），但也不能静默放行一个 cond~1e16、
        # 数值秩 24/32 的字典。这里留下可审计的警告，与构造期质量门口径一致。
        rank, cond = _grid_rank_condition(theta0, L=max(512, 4 * num_bases))
        if rank < num_bases or cond > 1e6:
            warnings.warn(
                f"init_mode='logfreq': damped-oscillator grid is "
                f"rank-deficient (rank={rank}/{num_bases}, cond={cond:.2e}); "
                f"consider init_mode='linear' or 'hybrid' for new training.",
                RuntimeWarning, stacklevel=2)
    return rho0, theta0


def _grid_rank_condition(theta: torch.Tensor, L: int = 512) -> Tuple[int, float]:
    """Ψ 矩阵（sin 核基，L 窗口）的数值秩与条件数（fp64，诊断/守护用）.

    Ψ[τ, m] = sin((τ+1)·θ_m)（ρ^τ 衰减对θ-可分辨性的贡献为正，此处置 1
    以隔离 θ 的贡献——最保守口径）。
    """
    theta_d = theta.to(torch.float64).reshape(1, -1)
    tau = torch.arange(1, L + 1, dtype=torch.float64).reshape(-1, 1)
    psi = torch.sin(tau * theta_d).T                            # (M, L)
    s = torch.linalg.svdvals(psi)
    rank = int((s > s.max() * 1e-10).sum())
    cond = float(s.max() / s.min().clamp_min(1e-300))
    return rank, cond


def _assert_numerical_rank(theta: torch.Tensor, num_bases: int,
                           L: Optional[int] = None,
                           max_cond: float = 1e6) -> None:
    """构造期数值秩守护（既有实验）：基矩阵条件数超限即拒绝.

    logfreq 的实测病态（M=16 rank 14/16、M=128 rank 63/128，cond ≈1e19）
    与命题 5 的 |sinθ|→0 病态同源——低频基在有限窗口内互相不可分辨，
    训练后 coef 在近零奇异方向上漂移无约束。hybrid 网格必须过此门。

    L 自适应：``max(512, 4·M)``——M 个频率需要 ≥2M 的采样窗（Nyquist），
    固定 L=512 会对 M≥256 误报（那是窗口不够，不是网格病态）。
    """
    L_eff = max(L or 0, 512, 4 * num_bases)
    rank, cond = _grid_rank_condition(theta, L=L_eff)
    if rank < num_bases or cond > max_cond:
        raise ValueError(
            f"theta grid is numerically rank-deficient: rank={rank}/{num_bases}, "
            f"cond={cond:.3e} > {max_cond:.0e} (L={L_eff}). "
            f"Use init_mode='hybrid' (uniform+golden-jitter), which keeps "
            f"full rank with bounded condition number.")


def reinit_oscillator_grid(mixer: nn.Module, decay_max: float) -> None:
    """按新 ``decay_max`` 重置 mixer 的 (rho, theta) 初始网格（既有实验 分层多尺度）.

    仅支持暴露 ``num_bases`` / ``init_mode`` / ``raw_rho`` / ``raw_theta`` 的
    SGC 家族 mixer（其它 mixer 静默跳过，由调用方 hasattr 守卫）。
    logspace 参数化的 ``raw_rho_log`` 同步换算：rho = exp(-softplus(x))
    ⟺ x = log((1-rho)/rho)。
    """
    if not all(hasattr(mixer, a) for a in
               ("num_bases", "init_mode", "raw_rho", "raw_theta")):
        return
    rho0, theta0 = _init_oscillator_grid(mixer.num_bases, decay_max,
                                         mode=getattr(mixer, "init_mode",
                                                      "logfreq"))
    with torch.no_grad():
        mixer.raw_rho.copy_(_logit(rho0))
        mixer.raw_theta.copy_(_logit(theta0 / math.pi))
        if hasattr(mixer, "raw_rho_log"):
            rho_c = rho0.clamp(1e-8, 1.0 - 2.0 ** -23)
            mixer.raw_rho_log.copy_(torch.log((1.0 - rho_c) / rho_c))
    mixer._theta_floor = theta_clamp_floor(decay_max)


def _logit(p: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    p = p.clamp(eps, 1.0 - eps)
    return torch.log(p) - torch.log1p(-p)
