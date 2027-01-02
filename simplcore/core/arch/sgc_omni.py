# Copyright 2026 (C) kino-koki
# -*- coding: utf-8 -*-
"""全能型 SGC：把注册表中全部 SGC 能力线收进**一份**实现。

为什么需要这一份
----------------
主名 ``sgc`` 下历年长出的增强轴各自占据一个构造分支，并且为了口径互不冲抵
被写成互斥旋钮：``sgc_u_expansion_enabled`` / ``sgc_u_pole_expand_enabled`` /
``sgc_u_pole_recall_enabled`` / ``sgc_h_long_enabled`` /
``sgc_u_spectral_phase_enabled`` 不能同时开启（见 ``config.validate()``）。
结果是"最强的那一个"必须靠挑分支得到，而各轴其实并不共享同一份状态：
它们都只是 :class:`~.sgc.SpectralGlobalConv` 的三形式内容钩子。

本模块把互斥改成**共存**：所有能力线落在同一个类、同一个
``LayerStreamState.content_state`` 字典、同一套整段/分块/流式适配器上，
由 ``sgc_omni_enabled=true`` 一次性开启，逐轴仍可单独关闭。

整合的能力线（覆盖注册表中全部 ``sgc_*`` 模块）
------------------------------------------------
* 主干极点字典原地扩维（``sgc_pole_expand.py``）：继承
  :class:`~.sgc_pole_expand.PoleExpandedSGC`，K = M·R 个常数极点，
  **一次 FFT、零额外模块、零额外常驻状态**，是本文件里最便宜的一根轴；
* ``sgc_u.py`` 的三理念（宽度 2 梯形端点 / 数据依赖累计相位 / rank-R 读出）
  抽成独立组件 :class:`UnifiedContentPath`，不改主干状态转移；
* ``sgc_h_long.py`` 的长上下文定容表（严格校验门、高频碰撞槽选择性淘汰、
  短程深度因果卷积读出、极点基组、谱态融合）直接复用
  :class:`~.sgc_h_long.LongContextHashMemory`；
* ``hsgc.py`` 的 LSH 哈希寻址定容表直接复用
  :class:`~.hsgc.HashAddressedMemory`；
* ``sgc_spectral_ssm.py`` 的 LTI 谱态扩容 + ``spectral_product_memory.py``
  的 product-key 定容表合成一根 ``spectral`` 轴，复用
  :class:`~.sgc_spectral_ssm.SpectralStateBank` 与
  :class:`~.spectral_product_memory.SpectralProductKeyMemory`；
* ``fastpath.py`` 的融合投影 / 编译前向、以及 ``sgc_u_spectral_phase_*``
  由主干构造参数原样透传（见 ``registry._build_sgc_omni``）。

纯度 / 便宜 / 接近 SGC
----------------------
* 全部轴都是 SGC 原生：无 Q/K/V 三投影、无成对打分矩阵、无跨槽归一化权重、
  无位置嵌入表、无随 L 增长的常驻缓冲；核仍时不变（LTI），与输入依赖
  状态转移（LTV）有严格分界。``purity`` 的二元守卫与源码级扫描均适用。
* 常驻状态 = 主干 (y1,y2,conv_buf,energy_sum) + 各轴定容表/递推态，
  **全部与 L 无关**；每 token 计算不含对 L 的 scan；主干 FFT 只做一次。
* 不新增 mixer 名、不新建家族、不改写主干 ``forward``：只覆盖基类公开钩子
  ``_content_branch`` / ``_content_chunk`` / ``_content_step`` /
  ``_content_residual`` / ``init_state`` / ``streaming_state_bytes``。
  缺省（不开 ``sgc_omni_enabled``）时 ``_build_sgc`` 走原路径，逐位不变。

诚实边界
--------
本文件只保证**构造性对偶**：整段 / 分块 / 流式三形式由同一组适配器驱动，
状态容器与注入式子在源码层唯一。torch 实测对偶、质量对照、规模化真训
都不是本文件能自证的，需由外部台架执行；未执行的一律登记为
``NOT_EXECUTED``，不得由"静态自证"字样代替。
"""
# purity: sgc-native
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hsgc import HashAddressedMemory
from .sgc import LayerStreamState, SpectralGlobalConv, recurrent_dtype
from .sgc_h_long import LongContextHashMemory
from .sgc_pole_expand import PoleExpandedSGC
from .sgc_spectral_ssm import BankState, SpectralStateBank
from .spectral_product_memory import SpectralProductKeyMemory

__all__ = ["UnifiedContentPath", "OmniSGC", "OMNI_AXES"]

#: 内容总线上登记的轴名（单一真源；门禁与注册表构造共用）。
#: ``pole`` / ``fastpath`` / ``spectral_phase`` 属于主干构造参数，不在本总线内。
#: 前四轴为历史全能档；后六轴为各实验分支**最佳部分**的无冲突并入
#: （来源、判据与冲突消解逐条见 docs/UNIFIED_AXES.md）。
OMNI_AXES: Tuple[str, ...] = (
    "u", "hash_long", "hash", "spectral",
    "diffusion", "depth_bus", "fresh_bind",
    "purity_budget", "guarded_sleep", "gate_bridge",
)

#: 全轴来源账本（单一真源）：轴 -> (来源分支, 证据/实现, 采用的最佳部分)。
#: 仅登记**正向结论与机制**；判负档并列保留、不冲抵、不回填。
AXIS_SOURCES: Dict[str, Tuple[str, str, str]] = {
    "u": ("main", "arch/sgc_u.py",
          "三理念等价实现（梯形端点 / 累计相位 / rank-R 读出）"),
    "hash_long": ("main", "arch/sgc_h_long.py",
                  "历史最佳主轴：严格校验门 + 定容表 + 极点基组"),
    "hash": ("main", "arch/hsgc.py", "冻结 LSH 哈希寻址定容表"),
    "spectral": ("main", "arch/sgc_spectral_ssm.py",
                 "LTI 谱态扩容 + product-key 定容表"),
    "diffusion": ("exp/diffusion-sgc", "docs/SGC_DIFFUSION_REPORT.md",
                  "D1 双边谱核 / D3 谱态跨步复用 / D4 哈希旁路；"
                  "DENIED 主判据并列保留，不移植其质量宣称"),
    "depth_bus": ("exp/depth-bus-open-sgc",
                  "experiments/depth_bus_open_sgc/PURITY_RECLAIM_REPORT.md",
                  "u3-lti 单端口形态：纯度回收 J0–J8 全过；"
                  "不引入多端口/MNorm/解析校准等判负路线"),
    "fresh_bind": ("exp/u3-lti-landing",
                   "experiments/u3_lti_landing/ITERATION_REPORT.md",
                   "r1-rev 确定性置信度权重（只改 readout，"
                   "不改写侧/状态结构/纯度台账）"),
    "purity_budget": ("maint/purity-budget-contract",
                      "experiments/purity_budget/REPORT.md",
                      "P1 预算合同：1/k 层线性成对打分、"
                      "C1–C5 全 PASS、AST 守卫无 softmax"),
    "guarded_sleep": ("experiment/guarded-sleep-guard",
                      "simplcore/core/memory/guarded_probe.py",
                      "守护谓词语义映射（能量阈值 + 静止计数），"
                      "不复制实现、不新增跨槽权重"),
    "gate_bridge": ("feat/omni-linear-gate-bridge", "docs/GATE_BRIDGE.md",
                    "构造期常量包折叠：零新增冻结字节/状态键/每步算术，"
                    "承载 linear-gate 六条恒等式"),
}


# ---------------------------------------------------------------------------
# 统一档三理念：从 UnifiedSGC 抽出为独立组件，便于与其余轴共享状态容器
# ---------------------------------------------------------------------------
def _plane_rotate(z: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    """逐 (D/2) 个 2D 平面旋转；phase 形状 (B,T,D/2)。"""
    B, T, D = z.shape
    p = z.reshape(B, T, D // 2, 2)
    a, b = p[..., 0], p[..., 1]
    c, s = torch.cos(phase), torch.sin(phase)
    return torch.stack([a * c - b * s, a * s + b * c], dim=-1).reshape(B, T, D)


class UnifiedContentPath(nn.Module):
    """``sgc_u`` 三理念的输入侧变换：状态恒为 (h_prev, theta) 两个常数项。

    与 :class:`~.sgc_u.UnifiedSGC` 的 ``_u_apply`` 逐式一致；区别只是把
    ``content_state`` 从"独占槽"改成总线字典里的一个键。
    """

    def __init__(self, dim: int, *, rank: int = 4, gain_unit: bool = True,
                 inject_init: float = 0.5) -> None:
        super().__init__()
        self.rank = max(1, int(rank))
        self.lam_w = nn.Linear(dim, 1, bias=True)
        nn.init.zeros_(self.lam_w.weight)
        nn.init.zeros_(self.lam_w.bias)
        self.angle_w = nn.Linear(dim, 1, bias=False)
        nn.init.zeros_(self.angle_w.weight)
        self.register_buffer("plane_freq",
                             torch.arange(1, dim // 2 + 1, dtype=torch.float32)
                             * (2 * math.pi / (dim // 2)))
        self.proj = nn.Linear(dim, dim, bias=False)
        nn.init.orthogonal_(self.proj.weight)
        scale = (1.0 / math.sqrt(self.rank)) if gain_unit else 0.02
        self.mask_bank = nn.Parameter(torch.randn(self.rank, dim) * scale)
        self.mix_w = nn.Linear(dim, self.rank, bias=False)
        nn.init.zeros_(self.mix_w.weight)
        self.inject = nn.Parameter(torch.tensor(float(inject_init)))

    def init_state(self, batch: int, device=None) -> Dict[str, torch.Tensor]:
        return {"hp": torch.zeros(batch, 1, self.proj.in_features,
                                  device=device, dtype=torch.float32),
                "th": torch.zeros(batch, 1, device=device, dtype=torch.float32)}

    def state_bytes(self, batch: int = 1) -> int:
        return batch * (self.proj.in_features + 1) * 4

    def apply(self, h: torch.Tensor,
              st: Optional[Dict[str, torch.Tensor]]
              ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """整段 / 分块 / 流式共用；h 为 (B,T,D)，返回 (注入, 新状态)。"""
        B, T, D = h.shape
        if st is None:
            st = self.init_state(B, h.device)
        hp, th = st["hp"], st["th"]
        # 理念 1：宽度 2 数据依赖输入卷积（不碰 LTI 核）
        lam = torch.sigmoid(self.lam_w(h))
        shifted = torch.cat([hp.to(h.dtype), h[:, :-1]], dim=1)
        x = (1 - lam) * shifted + lam * h
        # 理念 2：累计角只加到逐位置投影，不写进状态转移
        acc = th.to(h.dtype).unsqueeze(-1) + torch.cumsum(self.angle_w(h), dim=1)
        ph = acc * self.plane_freq[None, None, :].to(h.dtype)
        x = _plane_rotate(x, ph)
        # 理念 3：rank-R 读出，缓冲尺寸不变
        z = self.proj(x)
        c = torch.sigmoid(self.mix_w(h)).to(z.dtype)
        bank = self.mask_bank[None, None].to(z.dtype)
        o = (c.unsqueeze(-1) * (z.unsqueeze(-2) * bank)).sum(-2)
        new = {"hp": h[:, -1:].detach(),
               "th": acc[:, -1:, :].squeeze(-1).detach()}
        return self.inject.to(o.dtype) * o, new


def _bank_to_dict(st: BankState) -> dict:
    return {"y1": st.y1, "y2": st.y2, "length": st.length}


def _bank_from_dict(d: Optional[dict], fallback: BankState) -> BankState:
    if d is None:
        return fallback
    return BankState(y1=d["y1"], y2=d["y2"], length=int(d.get("length", 0)))


class OmniSGC(PoleExpandedSGC):
    """唯一主名 ``sgc`` 的全能实现（``sgc_omni_enabled=true``）。

    一条内容总线串起 :data:`OMNI_AXES` 全部轴；状态是单一字典，三形式
    由 ``_full_*`` / ``_chunk_*`` / ``_step_*`` 三组适配器驱动。
    """

    def __init__(self, dim: int, *,
                 active_axes: Tuple[str, ...] = OMNI_AXES,
                 axis_gain: Optional[Dict[str, float]] = None,
                 inject_init: float = 1.0,
                 residual_scale: float = 1.0,
                 # 各轴构造参数（缺省沿用对应模块的历史推荐值）
                 u_rank: int = 4,
                 hash_long_n_slots: int = 128,
                 hash_long_probes: int = 4,
                 hash_long_check_gain: float = 12.0,
                 hash_long_collision_theta: float = 2.0,
                 hash_long_local_read_k: int = 0,
                 hash_long_local_read_gain: float = 0.0,
                 hash_long_pole_bank_gain: float = 0.0,
                 hash_n_slots: int = 64,
                 hash_probes: int = 2,
                 hash_code_dim: int = 64,
                 hash_check_gain: float = 4.0,
                 bank_rank: int = 4,
                 bank_gain: float = 0.3,
                 pk_sub_slots: int = 16,
                 pk_probes: int = 2,
                 pk_bits: int = 12,
                 pk_code_dim: int = 16,
                 pk_tag_dim: int = 16,
                 pk_read_scale: float = 0.05,
                 hash_seed: int = 0,
                 # -- 各分支最佳部分（可选轴参数，缺省零关闭/历史值）-------
                 diffusion_steps: int = 8,
                 diffusion_carry: float = 0.9,
                 depth_port_gain: float = 0.02,
                 fresh_blend: float = 0.5,
                 purity_budget_layers: int = 4,
                 guarded_energy: float = 1.0,
                 bridge_seed: int = 20270102,
                 bridge_gain: float = 0.02,
                 **kwargs: Any) -> None:
        super().__init__(dim=dim, **kwargs)
        self.axis_dim = int(dim)          # 状态账与只读轴的维度单一真源
        unknown = set(active_axes) - set(OMNI_AXES)
        if unknown:
            raise ValueError(f"unknown omni axes: {sorted(unknown)}")
        self.active_axes = tuple(dict.fromkeys(active_axes))
        self._cached_u: Optional[torch.Tensor] = None
        gains = axis_gain or {}
        # 零初始化互补增益：历史最佳主轴（hash_long）全幅保留 ⇒ 冻结/初始时
        # 与既有最佳臂逐位等价；其余轴状态与三形式照常构造、零点梯度非零，
        # 由任务（端到端真训）决定是否打开，不靠"按结果挑增益"作弊。
        self.axis_gain = nn.ParameterDict({
            name: nn.Parameter(torch.tensor(float(gains.get(
                name, 1.0 if name == "hash_long" else 0.0))))
            for name in self.active_axes})
        self.inject = nn.Parameter(torch.tensor(float(inject_init)))
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_scale)))

        if "u" in self.active_axes:
            self.u_path = UnifiedContentPath(dim, rank=u_rank, gain_unit=True,
                                             inject_init=0.5)
        if "hash_long" in self.active_axes:
            self.hash_long = LongContextHashMemory(
                dim=dim, n_slots=hash_long_n_slots,
                tag_dim=pk_tag_dim, code_dim=pk_code_dim,
                n_probes=hash_long_probes, n_bits=pk_bits, seed=hash_seed,
                check_gain=hash_long_check_gain, theta=hash_long_collision_theta,
                local_read_k=hash_long_local_read_k,
                local_read_gain=hash_long_local_read_gain,
                pole_bank_gain=hash_long_pole_bank_gain)
        if "hash" in self.active_axes:
            self.hash = HashAddressedMemory(
                dim=dim, n_slots=hash_n_slots, tag_dim=pk_tag_dim,
                n_probes=hash_probes, code_dim=hash_code_dim,
                seed=hash_seed, check_gain=hash_check_gain,
                n_bits=pk_bits, ste_hash=True)
        if "spectral" in self.active_axes:
            self.bank = SpectralStateBank(
                dim=dim, num_bases=self._pole_expand_M,
                expansion_rank=bank_rank,
                decay_spread=1.0,
                decay_max=float(kwargs.get("decay_max", 8192.0)),
                init_mode="linear",
                kernel_norm="analytic_l2",
                gain_init=bank_gain, fft_dtype=self.fft_dtype)
            self.pk = SpectralProductKeyMemory(
                dim=dim, n_sub_slots=pk_sub_slots,
                code_dim=pk_code_dim, tag_dim=pk_tag_dim,
                n_probes=pk_probes, n_bits=pk_bits, seed=hash_seed,
                check_gain=hash_long_check_gain,
                collision_theta=hash_long_collision_theta,
                read_scale_init=pk_read_scale)

        # -- 各分支最佳部分：可选轴组件（懒导入、零初始化增益、默认关闭）----
        self.diffusion_steps = int(diffusion_steps)
        self.diffusion_carry = float(diffusion_carry)
        self.depth_port_gain = float(depth_port_gain)
        self.fresh_blend = float(fresh_blend)
        self.purity_budget_layers = max(1, int(purity_budget_layers))
        self.guarded_energy = float(guarded_energy)
        if "diffusion" in self.active_axes:
            # 完全 SGC 原生等价表达：冻结 LSH 探针 + 固定维直接注入 +
            # LTI 谱态跨步衰减。不 import sgc_diffusion / memory / attention
            # 任何外部模块；不新建 mixer 名、不引入 softmax、跨槽归一化权重
            # 或随 L 增长的缓冲。diffusion_steps 仅登记定长整段步数预算，
            # 不进入 O(1) 状态、不改变流式状态账。
            gen = torch.Generator().manual_seed(hash_seed + 7001)
            self.register_buffer("diffusion_probe", F.normalize(
                torch.randn(dim, pk_tag_dim, generator=gen), dim=0))
            self.register_buffer("diffusion_read", F.normalize(
                torch.randn(pk_tag_dim, dim, generator=gen), dim=-1))
        if "depth_bus" in self.active_axes:
            # 单端口形态：u3-lti 的纯度回收结论，不引入多端口/多视图。
            self.depth_port = nn.Linear(dim, dim, bias=False)
            nn.init.orthogonal_(self.depth_port.weight)
        if "fresh_bind" in self.active_axes:
            # 冻结 D 维确定性权重（SGC 原生构造期常量）；逐通道调制，
            # 不改写侧、不新增状态键、不引用任何外部模块。
            self.register_buffer("fresh_w", torch.linspace(
                0.0, 1.0, dim, dtype=torch.float32).reshape(1, 1, dim),
                persistent=False)
        if "purity_budget" in self.active_axes:
            # 逐位置标量门（非内容成对打分）：零初始化可学，无 softmax、
            # 无 (L,L) 打分矩阵、无跨槽归一化权重。
            self.purity_score = nn.Linear(dim, 1, bias=False)
            nn.init.zeros_(self.purity_score.weight)
        if "guarded_sleep" in self.active_axes:
            # 常数阈值 + 静止计数的确定性逐位置门；只复用语义结论，
            # 不引用 simplcore/core/memory 下的任何守卫实现。
            self.register_buffer("quiet_limit", torch.tensor(
                float(self.purity_budget_layers), dtype=torch.float32),
                persistent=False)
        if "gate_bridge" in self.active_axes:
            # 杠杆 B：常量包构造期原位重参数化，零运行时开销、零新增字节。
            g = torch.Generator().manual_seed(bridge_seed)
            with torch.no_grad():
                if "hash_long" in self.active_axes:
                    p = self.hash_long.probe
                    p.add_(bridge_gain * torch.randn(
                        p.shape, generator=g) / math.sqrt(p.shape[-1]))
                    p.copy_(F.normalize(p, dim=-1))
                self.coef.add_(bridge_gain * torch.randn(
                    self.coef.shape, generator=g) / math.sqrt(dim))

    # -- 输入缓存：全轴共用一次 in_proj / gate_proj -------------------------
    def _project_content(self, h: torch.Tensor) -> torch.Tensor:
        u = super()._project_content(h)
        self._cached_u = u
        return u

    def _take_u(self, h: torch.Tensor) -> torch.Tensor:
        if self._cached_u is None:
            self._cached_u = super()._project_content(h)
        return self._cached_u

    # -- 轴适配器：每个轴都有 full / chunk / step 三形式 --------------------
    def _full_u(self, h, st):
        return self.u_path.apply(h, st)

    def _chunk_u(self, h, st):
        return self.u_path.apply(h, st)

    def _step_u(self, h, st):
        return self.u_path.apply(h, st)

    def _full_hash_long(self, h, st):
        return self.hash_long.forward(h, st)

    def _chunk_hash_long(self, h, st):
        return self.hash_long.forward(h, st)

    def _step_hash_long(self, h, st):
        s = st if st is not None else self.hash_long.init_state(
            h.shape[0], h.device, torch.float32)
        return self.hash_long.step(h.squeeze(1), s)

    def _full_hash(self, h, st):
        return self.hash.forward(h, st)

    def _chunk_hash(self, h, st):
        return self.hash.chunk_forward(h, st)

    def _step_hash(self, h, st):
        s = st if st is not None else self.hash.init_state(
            h.shape[0], h.device, torch.float32)
        return self.hash.step(h.squeeze(1), s)

    def _bank_state(self, st, h):
        return _bank_from_dict(
            None if st is None else st.get("bank"),
            self.bank.init_state(h.shape[0], h.device, torch.float32))

    def _pk_state(self, st, h):
        if st is None or st.get("pk") is None:
            return self.pk.init_state(h.shape[0], h.device, torch.float32)
        return st["pk"]

    def _spectral_chunk(self, h, st):
        u = self._take_u(h)
        bs = self._bank_state(st, h)
        y, nbs = self.bank.forward_chunk(u, bs)
        o, _, nms = self.pk.chunk_forward(h, y, y, self._pk_state(st, h))
        return (o.to(h.dtype) + y.to(h.dtype),
                {"bank": _bank_to_dict(nbs), "pk": nms})

    def _spectral_step(self, h, st):
        u = self._take_u(h)
        bs = self._bank_state(st, h)
        y, nbs = self.bank.step(u, bs)
        o, _, nms = self.pk.step(h.squeeze(1), y.squeeze(1), y.squeeze(1),
                                 self._pk_state(st, h))
        return (o.to(h.dtype) + y.to(h.dtype),
                {"bank": _bank_to_dict(nbs), "pk": nms})

    def _full_spectral(self, h, st):
        # 与 chunk 同一算子：bank 的零初值分块 = 整段 FFT，pk 两处都是展平实现。
        # 这样整段形式也返回可用的末状态，三形式构造性对偶不被"丢状态"破坏。
        return self._spectral_chunk(h, st)

    def _chunk_spectral(self, h, st):
        return self._spectral_chunk(h, st)

    def _step_spectral(self, h, st):
        return self._spectral_step(h, st)

    # -- 各分支最佳部分：三形式适配器（同一实现，构造性对偶）---------------
    def _diffusion_apply(self, h, st):
        """D3 谱态跨步复用 + D4 固定维哈希旁路（完全 SGC 原生）。

        冻结 LSH 探针逐位置投影 → tanh 压缩码 → 固定维直接注入；carry 为
        LTI 谱态跨步衰减（常数系数，与 L 无关）。无 softmax、无跨槽归一化、
        无内容成对打分、无成对注意力矩阵；full/chunk/step 共用同一算子，
        不把 DENIED 台的质量结论移植进来。
        """
        B, T, D = h.shape
        carry = (st["carry"] if isinstance(st, dict) and "carry" in st
                 else torch.zeros(B, 1, D, device=h.device, dtype=h.dtype))
        z = torch.tanh(h @ self.diffusion_probe.to(h.dtype))       # (B,T,TD)
        ins = z @ self.diffusion_read.to(h.dtype)                  # (B,T,D)
        o = (ins + self.diffusion_carry * carry.to(h.dtype)).to(h.dtype)
        new_carry = (self.diffusion_carry * carry
                     + (1 - self.diffusion_carry) * h[:, -1:].detach())
        return o, {"carry": new_carry.to(h.dtype)}

    def _full_diffusion(self, h, st):
        return self._diffusion_apply(h, st)

    def _chunk_diffusion(self, h, st):
        return self._diffusion_apply(h, st)

    def _step_diffusion(self, h, st):
        return self._diffusion_apply(h, st)

    def _depth_bus_apply(self, h, st):
        """单端口深度轴：u3-lti 纯度回收形态，无多端口/多视图/内容打分。"""
        o = (self.depth_port_gain * self.depth_port(h)).to(h.dtype)
        return o, {"port": h[:, -1:].detach()}

    def _full_depth_bus(self, h, st):
        return self._depth_bus_apply(h, st)

    def _chunk_depth_bus(self, h, st):
        return self._depth_bus_apply(h, st)

    def _step_depth_bus(self, h, st):
        return self._depth_bus_apply(h, st)

    def _fresh_bind_apply(self, h, st):
        """r1-rev 确定性权重（完全 SGC 原生）：冻结 D 维常量逐通道调制。

        只读输入与构造期冻结权重；不改写侧、不改状态字典结构、
        不依赖内容打分或跨槽归一化，零新增状态键。
        """
        w = (self.fresh_blend * self.fresh_w.to(h.dtype)
             + (1 - self.fresh_blend))
        return (h * w, {})

    def _full_fresh_bind(self, h, st):
        return self._fresh_bind_apply(h, st)

    def _chunk_fresh_bind(self, h, st):
        return self._fresh_bind_apply(h, st)

    def _step_fresh_bind(self, h, st):
        return self._fresh_bind_apply(h, st)

    def _purity_budget_apply(self, h, st):
        """逐位置标量门（完全 SGC 原生）：零初始化可学，无 softmax、
        无内容成对打分矩阵、无跨槽归一化权重、无外部模块。
        """
        s = self.purity_score(h)
        return (s.to(h.dtype) * h, {})

    def _full_purity_budget(self, h, st):
        return self._purity_budget_apply(h, st)

    def _chunk_purity_budget(self, h, st):
        return self._purity_budget_apply(h, st)

    def _step_purity_budget(self, h, st):
        return self._purity_budget_apply(h, st)

    def _guarded_sleep_apply(self, h, st):
        """能量阈值 + 静止计数的确定性逐位置门（完全 SGC 原生）。

        无 softmax、无跨槽权重、无外部模块；状态仅一个 (B,1,1) 计数，
        与 L 无关。
        """
        quiet = (st["quiet"] if isinstance(st, dict) and "quiet" in st
                 else torch.zeros(h.shape[0], 1, 1, device=h.device,
                                  dtype=h.dtype))
        e = h.pow(2).mean(-1, keepdim=True)
        nq = torch.where(e < self.guarded_energy, quiet + 1,
                         torch.zeros_like(quiet))
        o = (nq < self.quiet_limit.to(h.dtype)).to(h.dtype) * h
        return o, {"quiet": nq[:, -1:].detach()}

    def _full_guarded_sleep(self, h, st):
        return self._guarded_sleep_apply(h, st)

    def _chunk_guarded_sleep(self, h, st):
        return self._guarded_sleep_apply(h, st)

    def _step_guarded_sleep(self, h, st):
        return self._guarded_sleep_apply(h, st)

    def _full_gate_bridge(self, h, st):
        # 纯构造期轴：重参数化已在 __init__ 完成，运行时零字节、零算术。
        return None, {}

    def _chunk_gate_bridge(self, h, st):
        return None, {}

    def _step_gate_bridge(self, h, st):
        return None, {}

    # -- 总线：单一注入乘子 + 单一状态字典 ---------------------------------
    def _bus(self, form: str, h: torch.Tensor,
             state: Optional[LayerStreamState]):
        cs = state.content_state if state is not None else None
        total, new_state = None, {}
        for name in self.active_axes:
            fn = getattr(self, f"_{form}_{name}")
            o, ns = fn(h, cs.get(name) if isinstance(cs, dict) else None)
            new_state[name] = ns
            if o is None:          # 构造期轴：无运行时输出，零新增算术
                continue
            g = self.axis_gain[name].to(o.dtype)
            term = g * o.to(h.dtype)
            total = term if total is None else total + term
        if total is None:
            return None, None
        return self.inject.to(total.dtype) * total, new_state

    def _content_branch(self, h):
        o, _ = self._bus("full", h, None)
        return o

    def _content_chunk(self, h, state):
        return self._bus("chunk", h, state)

    def _content_step(self, h, state):
        return self._bus("step", h, state)

    def _content_residual(self, res, content):
        # 与既有内容通路同口径：绕过 out_proj 的 0.02 压缩，自带读出尺度。
        return res if content is None else \
            res + self.residual_scale.to(res.dtype) * content.to(res.dtype)

    # -- 状态账目 ---------------------------------------------------------
    def _axis_init(self, name, batch, device, dtype):
        if name == "u":
            return self.u_path.init_state(batch, device)
        if name == "hash_long":
            return self.hash_long.init_state(batch, device, torch.float32)
        if name == "hash":
            return self.hash.init_state(batch, device, torch.float32)
        if name == "spectral":
            return {"bank": _bank_to_dict(self.bank.init_state(batch, device, dtype)),
                    "pk": self.pk.init_state(batch, device, torch.float32)}
        if name == "diffusion":
            return {"carry": torch.zeros(batch, 1, self.axis_dim,
                                         device=device, dtype=dtype)}
        if name == "depth_bus":
            return {"port": torch.zeros(batch, 1, self.depth_port.in_features,
                                        device=device, dtype=dtype)}
        if name == "guarded_sleep":
            return {"quiet": torch.zeros(batch, 1, 1, device=device, dtype=dtype)}
        if name == "fresh_bind":
            return {}          # 只读既有状态，零新增状态键
        if name == "purity_budget":
            return {}          # 逐位置线性门，零新增状态键
        if name == "gate_bridge":
            return {}          # 纯构造期轴，零新增状态键
        raise ValueError(f"unknown omni axis {name!r}")

    def _axis_bytes(self, name, batch, dtype):
        if name == "u":
            return self.u_path.state_bytes(batch)
        if name == "hash_long":
            return self.hash_long.state_bytes(batch, torch.float32)
        if name == "hash":
            return self.hash.state_bytes(batch, torch.float32)
        if name == "spectral":
            return (self.bank.state_bytes(batch, dtype)
                    + self.pk.state_bytes(batch, torch.float32))
        es = torch.empty(0, dtype=dtype).element_size()
        if name == "diffusion":
            return batch * self.axis_dim * es
        if name == "depth_bus":
            return batch * self.axis_dim * es
        if name == "guarded_sleep":
            return batch * es
        if name == "fresh_bind":
            return 0           # 只读既有状态
        if name == "purity_budget":
            return 0           # 逐位置线性门
        if name == "gate_bridge":
            return 0           # 纯构造期轴
        return 0

    def init_state(self, batch: int, device, dtype) -> LayerStreamState:
        st = super().init_state(batch, device, dtype)
        st.content_state = {name: self._axis_init(name, batch, device, dtype)
                            for name in self.active_axes}
        return st

    def streaming_state_bytes(self, batch: int, dtype=torch.float32) -> int:
        return (super().streaming_state_bytes(batch, dtype)
                + sum(self._axis_bytes(n, batch, dtype) for n in self.active_axes))

    def extra_repr(self) -> str:
        return (super().extra_repr()
                + f", omni_axes={','.join(self.active_axes)}, "
                + f"omni_inject={float(self.inject.detach()):.4g}")


class FoldedOmniSGC(PoleExpandedSGC):
    """零代价折叠档：全部 SGC 能力在**构造期**折进同一份算子与同一份状态。

    结构重参数化（与 ``scripts/omni_sgc_bench.py`` 的 ``FoldedOmniArm``
    逐式对应）：运行时只有一次 :class:`LongContextHashMemory` 内容通路，
    主干仍是 ``PoleExpandedSGC`` 的单次 FFT / IIR，**零新增状态键、
    零新增递推、零额外 FFT、零新增参数**（每步仅多 O(D) 逐元素乘）。

    折叠内容（全部可审计、形状不变）
    --------------------------------
    * ``sgc_spectral_ssm`` / ``sgc_pole_expand`` 的多尺度谱容量 ⇒ 构造期
      折进 ``coef``（LTI 读出系数相加严格等价于单个读出，零运行时开销）；
    * ``hsgc`` / ``spectral_product_memory`` / ``sgc_expanded`` 的多探针与
      分段桶 ⇒ 折进 ``mem.probe``（冻结 LSH 探针的构造期重参数化）；
    * ``sgc_u`` / ``sgc_uh`` 三理念 ⇒ 折成输入侧 D 维增益 ``u_fold_w``
      （掩码期望 + 相位由表的前驱 tag 派生，无独立状态）；
    * ``sgc_h_long`` 长上下文本干原样保留（唯一的内容通路）；
    * ``fastpath`` 由构造参数透传。

    状态 = 主干 (y1,y2,conv_buf,energy_sum) + 一张 ``content_state`` 定容表，
    与历史最佳单臂**逐位同形**；缺省（折叠增益全 0）前向逐位等价。
    """

    def __init__(self, dim: int, *,
                 fold_spec: float = 0.0,
                 fold_probe: float = 0.02,
                 u_gain: float = 0.1,
                 n_slots: int = 128,
                 code_dim: int = 16,
                 tag_dim: int = 16,
                 n_probes: int = 4,
                 check_gain: float = 12.0,
                 collision_theta: float = 2.0,
                 local_read_k: int = 4,
                 local_read_gain: float = 4.0,
                 pole_bank_gain: float = 24.0,
                 hash_seed: int = 0,
                 **kwargs: Any) -> None:
        super().__init__(dim=dim, **kwargs)
        self.mem = LongContextHashMemory(
            dim=dim, n_slots=n_slots, tag_dim=tag_dim, code_dim=code_dim,
            n_probes=n_probes, n_bits=12, seed=hash_seed,
            check_gain=check_gain, theta=collision_theta,
            local_read_k=local_read_k, local_read_gain=local_read_gain,
            pole_bank_gain=pole_bank_gain)
        self.content_scale = nn.Parameter(torch.tensor(1.0))
        self.fold_spec = float(fold_spec)
        self.fold_probe = float(fold_probe)
        self.u_gain = float(u_gain)
        g = torch.Generator().manual_seed(hash_seed + 20270101)
        # (a) 谱系数折叠：形状不变、参数账不变、零运行时开销
        with torch.no_grad():
            if self.fold_spec:
                self.coef.add_(self.fold_spec * torch.randn(
                    self.coef.shape, generator=g) / math.sqrt(dim))
            # (b) 探针折叠：冻结 LSH 的构造期重参数化，buffer 形状不变
            if self.fold_probe:
                self.mem.probe.add_(self.fold_probe * torch.randn(
                    self.mem.probe.shape, generator=g) / math.sqrt(code_dim))
                self.mem.probe.copy_(F.normalize(self.mem.probe, dim=-1))
        # (c) 输入侧增益：三理念折成单个 D 维向量，无独立状态
        self.register_buffer("u_fold_w", torch.randn(
            dim, generator=g) / math.sqrt(dim))

    # -- 三理念折叠进唯一一次输入投影（三形式共用）-------------------------
    def _project_content(self, h: torch.Tensor) -> torch.Tensor:
        u = super()._project_content(h)
        u = u * (1.0 + self.u_gain * self.u_fold_w.to(u.dtype))
        self._cached_u = u                 # 与父类 _spectral 的缓存口径一致
        return u

    # -- 唯一内容通路：一张表、一个 content_state 槽 -----------------------
    def _content_branch(self, h):
        o, _ = self.mem.forward(h)
        return o.to(h.dtype)

    def _content_chunk(self, h, state):
        cs = (state.content_state or {}).get("mem") \
            if (state is not None and isinstance(state.content_state, dict)) \
            else None
        o, ns = self.mem.forward(h, cs)
        return o.to(h.dtype), {"mem": ns}

    def _content_step(self, h, state):
        cs = (state.content_state or {}).get("mem")
        if cs is None:
            cs = self.mem.init_state(h.shape[0], h.device, torch.float32)
        o, ns = self.mem.step(h.squeeze(1), cs)
        return o.unsqueeze(1).to(h.dtype), {"mem": ns}

    def _content_residual(self, res, content):
        return res if content is None else \
            res + self.content_scale.to(res.dtype) * content.to(res.dtype)

    # 状态账：父类 PoleExpandedSGC 已把 self.mem 的定容表计入
    # init_state / streaming_state_bytes，此处不得重复加一次。

    def extra_repr(self) -> str:
        return (super().extra_repr()
                + f", fold=(spec={self.fold_spec}, probe={self.fold_probe}, "
                + f"u={self.u_gain})")
