# -*- coding: utf-8 -*-
# purity: sgc-native
"""扩容后的唯一主名 ``sgc``：SGC 主干不动，三条轴原地融入。

组合关系（全部为加性 / 钩子式接入，不替换 ``SpectralGlobalConv``）
------------------------------------------------------------------
    x ── norm ── _project_content ── u ──┬── SGC 主干核 + 局部卷积 + 瞬时项
                                        │      （build_kernel / out_proj / 门控原样）
                                        ├── SpectralStateBank(u)      → 谱态扩容 y_spec
                                        └── SpectralProductKeyMemory  → 门控路由 content
                                               hit  ⇒ 精确绑定读出替换谱态
                                               miss ⇒ 平滑退回谱态

三条轴各管一件事，互不冲抵：

* **LM 建模**：主干核与 out_proj 逐位不变；扩容旁路以 coef=0 初始化，
  只在梯度需要时长大，不会把已验证的谱卷积质量冲掉。
* **长序列**：bank 的 LTI 极点常数 ⇒ FFT 整段 / 自由响应分块 / IIR 流式
  三形式对偶；mem 的定容表与谱态都与 L 无关；无 state growth。
* **召回寻址**：product-key 定容表 + 逐槽校验门，门控路由（命中替换而非
  加权叠加），直接避开 ``sgc_blend`` 在召回台糊掉绑定的已证伪路径。

纯度：无 Q/K/V 三投影、无 softmax 兼容性打分、无跨槽归一化权重、
无 RoPE / 位置表、无随 L 增长的缓存、无输入依赖状态转移；
极点常数 ⇒ 不越 Mamba 的 LTV 分界。全部新能力都是 ``sgc_*`` / ``sgc_h_long_*``
旋钮，不新增 mixer 名（见 ``NAMING_POLICY.md``）。
"""
from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn

from .sgc import SpectralGlobalConv
from .sgc_spectral_ssm import BankState, SpectralStateBank
from .spectral_product_memory import SpectralProductKeyMemory

__all__ = ["ExpandedSGC"]


def _bank_to_dict(st: BankState) -> dict:
    return {"y1": st.y1, "y2": st.y2, "length": st.length}


def _bank_from_dict(d: Optional[dict], fallback: BankState) -> BankState:
    if d is None:
        return fallback
    return BankState(y1=d["y1"], y2=d["y2"], length=int(d.get("length", 0)))


class ExpandedSGC(SpectralGlobalConv):
    """唯一主名 ``sgc`` 的扩容实现（全部新轴 opt-in，缺省逐位不变）。

    通过基类公开钩子 ``_content_branch`` / ``_content_chunk`` /
    ``_content_step`` / ``_content_residual`` / ``init_state`` 接入，
    不复制也不改写主干 forward。
    """

    def __init__(self, dim: int, *,
                 expansion_rank: int = 4,
                 expansion_decay_spread: float = 1.0,
                 expansion_kernel_norm: str = "analytic_l2",
                 sub_slots: int = 16,
                 mem_code_dim: int = 16,
                 mem_tag_dim: int = 16,
                 mem_probes: int = 2,
                 mem_bits: int = 12,
                 mem_check_gain: float = 12.0,
                 mem_collision_theta: float = 2.0,
                 mem_seed: int = 0,
                 mem_ste_hash: bool = True,
                 mem_write_gate: bool = True,
                 mem_learn_tag: bool = True,
                 mem_learn_code: bool = True,
                 mem_scale_init: float = 0.05,
                 bank_scale_init: float = 0.3,
                 base_scale_init: float = 1.0,
                 **kwargs: Any) -> None:
        super().__init__(dim=dim, **kwargs)
        self.bank = SpectralStateBank(
            dim=dim, num_bases=self.num_bases,
            expansion_rank=expansion_rank,
            decay_spread=expansion_decay_spread,
            decay_max=float(kwargs.get("decay_max", 8192.0)),
            init_mode=("linear" if self.init_mode == "linear" else "logfreq"),
            kernel_norm=expansion_kernel_norm,
            gain_init=bank_scale_init,
            fft_dtype=self.fft_dtype)
        self.mem = SpectralProductKeyMemory(
            dim=dim, n_sub_slots=sub_slots,
            code_dim=mem_code_dim, tag_dim=mem_tag_dim,
            n_probes=mem_probes, n_bits=mem_bits, seed=mem_seed,
            check_gain=mem_check_gain, collision_theta=mem_collision_theta,
            ste_hash=mem_ste_hash, write_gate=mem_write_gate,
            learn_tag=mem_learn_tag, learn_code=mem_learn_code,
            read_scale_init=mem_scale_init)
        self.base_scale = nn.Parameter(torch.tensor(float(base_scale_init)))
        self._cached_u: Optional[torch.Tensor] = None

    # -- 输入缓存：避免为旁路重复做 in_proj / gate_proj 两次 GEMM ---------
    def _project_content(self, h: torch.Tensor):
        u = super()._project_content(h)
        self._cached_u = u
        return u

    def _take_u(self, h: torch.Tensor) -> torch.Tensor:
        u = self._cached_u
        if u is None:
            u = super()._project_content(h)
            self._cached_u = u
        return u

    # -- 幅度钩子 ---------------------------------------------------------
    def _scale_base(self, y):
        return y * self.base_scale.to(y.dtype)

    def _content_residual(self, res, content):
        # 两路读出各自带独立可学注入增益（bank.bank_gain / mem.read_scale），
        # 这里直接进残差绕开 out_proj 的 0.02 压缩，不再二次缩放。
        return res if content is None else res + content.to(res.dtype)

    # -- 整段（训练主路径）------------------------------------------------
    def _combine(self, content, y_spec, dtype):
        return (content + y_spec).to(dtype)

    def _content_branch(self, h):
        u = self._take_u(h)
        y_spec = self.bank(u)
        content, _, _ = self.mem.forward(h, y_spec, y_spec)
        return self._combine(content, y_spec, h.dtype)

    # -- 分块（长序列训练）------------------------------------------------
    def _split_state(self, state):
        if state is None or state.content_state is None:
            return None, None
        cs = state.content_state
        return cs.get("bank"), cs.get("mem")

    def _content_chunk(self, h, state):
        u = self._take_u(h)
        bs, ms = self._split_state(state)
        bank_st = _bank_from_dict(bs, self.bank.init_state(
            h.shape[0], h.device, torch.float32))
        y_spec, new_bs = self.bank.forward_chunk(u, bank_st)
        content, _, new_ms = self.mem.chunk_forward(h, y_spec, y_spec, ms)
        return (self._combine(content, y_spec, h.dtype),
                {"bank": _bank_to_dict(new_bs), "mem": new_ms})

    # -- 流式（O(1)）------------------------------------------------------
    def _content_step(self, h, state):
        u = self._take_u(h)
        bs, ms = self._split_state(state)
        if bs is None:
            bs = _bank_to_dict(self.bank.init_state(h.shape[0], h.device,
                                                    torch.float32))
        if ms is None:
            ms = self.mem.init_state(h.shape[0], h.device, torch.float32)
        bank_st = _bank_from_dict(bs, None)
        y_spec, new_bs = self.bank.step(u, bank_st)
        content, _, new_ms = self.mem.step(h, y_spec, y_spec, ms)
        return (self._combine(content, y_spec, h.dtype),
                {"bank": _bank_to_dict(new_bs), "mem": new_ms})

    # -- 状态账目 ---------------------------------------------------------
    def init_state(self, batch, device, dtype):
        st = super().init_state(batch, device, dtype)
        st.content_state = {
            "bank": _bank_to_dict(self.bank.init_state(batch, device, dtype)),
            "mem": self.mem.init_state(batch, device, torch.float32)}
        return st

    def streaming_state_bytes(self, batch, dtype=torch.float32):
        return (super().streaming_state_bytes(batch, dtype)
                + self.bank.state_bytes(batch, dtype)
                + self.mem.state_bytes(batch, torch.float32))

    def extra_repr(self) -> str:
        return (super().extra_repr()
                + f", expansion=({self.bank.extra_repr()}), "
                f"sub_slots={self.mem.R}")
