# -*- coding: utf-8 -*-
"""统一档 × 哈希定容表：取长补短的**单个模块**（opt-in，默认关）。

诊断依据
--------
`docs/ALL_GATES_UNIFIED.md` §1.5 / `docs/FIX_GAIN.md` §1–§3：统一档
（`sgc_u_*`）在 ≤64k 预算赢、≥96k 预算被 RoPE Transformer 反超。
根因不是注入通路增益（`gain_unit` 与 `inject_init` 两次修复均无效），
而是 `UnifiedSGC._content_branch(h)` 的 ``h`` 只是 ``norm(x)`` —— 三理念
旋钮全是**逐位置输入侧变换**，不含跨时间内容取址；SGC 的阻尼振荡核
只能给出固定核加权的线性组合。长训练时基线靠全 L 成对打分把渐近线追上。

`sgc-h` 的哈希定容表是仓库里唯一已实测能补「按内容取址」的非 attention
通路（X-mqar 0.9974 / mqar_hard 0.9805），且状态 ``(S+1)(c+t)·4 B``
与 L 无关。两者是**互补的两根轴**（输入侧变换 / 内容寻址读出），
此前从未一起构造过；旧 `combo` 叠的是两条 attention 系通路，无超加性。

本模块用多重继承把两者合成一个类，状态用 dict 容器放进唯一的
`LayerStreamState.content_state` 槽（`_detach_content_state` 与
`_content_state_bytes` 原生支持 dict）：

    {"u": (h_prev, theta), "hash": Table}

不变量
------
* 无 Q/K/V 三投影、无 softmax 打分矩阵、无跨槽归一化权重、无 RoPE/位置表；
* 常驻状态 = SGC 的 (y1,y2) + u_state (B,1,D)+(B,1) + 哈希定容表，
  **全部与 L 无关**，O(1) 严格不破；
* 三形式（整段 / forward_chunk / step）各自调用两条通路并合并，
  共用同一套 dict 状态容器；FFT/IIR 对偶由 SGC 主干原样提供；
* 默认关闭：`registry._build_sgc_h` 只在 `sgc_h_unified=true` 时构造本类，
  历史 `sgc-h` 逐位不变。注册表 mixer 名不增加。
"""
# purity: sgc-native
from __future__ import annotations

from typing import Any, Optional

import torch

from .hsgc import HashAddressedSGC
from .sgc import LayerStreamState
from .sgc_u import UnifiedSGC

__all__ = ["UnifiedHashSGC"]


class UnifiedHashSGC(UnifiedSGC, HashAddressedSGC):
    """``mixer="sgc-h"`` + `sgc_h_unified`：三条 SGC 原生理念 + 哈希定容表。

    MRO: UnifiedHashSGC → UnifiedSGC → HashAddressedSGC → SpectralGlobalConv。
    `UnifiedSGC.__init__` 的 ``super().__init__(dim, **kwargs)`` 会把哈希参数
    交给 `HashAddressedSGC.__init__`，后者再把剩余参数交给主干。
    """

    def __init__(self, dim: int, *, unified_rank: int = 4,
                 unified_inject: float = 0.5, **kwargs: Any) -> None:
        super().__init__(dim=dim, trapezoid=True, phase=True,
                         mimo_rank=unified_rank, **kwargs)
        # hsgc 默认把主干压到 0.1 并让内容通路主导；LM 质量档需要主干有
        # 正常幅度，故只调初值（仍可学），不改变两类的算子语义。
        self.base_scale.data.fill_(1.0)
        self.content_scale.data.fill_(0.1)
        # 关键：UnifiedSGC 的 inject 零初始化会让三理念通路在训练中几乎
        # 打不开（AdamW 尺度不变，实测 gain_unit / inject_init 两次证伪）。
        # 合并模块必须给一个有效起点，否则「合并」只是名义上的。
        self.u_inject_init = float(unified_inject)
        self.inject.data.fill_(self.u_inject_init)

    # -- 状态：唯一的 content_state 槽用 dict --------------------------------
    def init_state(self, batch: int, device, dtype) -> LayerStreamState:
        st = super().init_state(batch, device, dtype)   # 落到 HashAddressedSGC
        return self._replace_content_state(st, None)

    def _replace_content_state(self, st: LayerStreamState, prev):
        if prev is None:
            u_state = UnifiedSGC._u_state(self, st.y1.shape[0], st.y1.device)
            table = self.mem.init_state(st.y1.shape[0], st.y1.device,
                                        torch.float32)
        else:
            u_state, table = prev["u"], prev["hash"]
        st.content_state = {"u": u_state, "hash": table}
        return st

    def streaming_state_bytes(self, batch: int, dtype=torch.float32) -> int:
        # 不调用两个父类（会重复计主干），直接单层累加
        from .sgc import SpectralGlobalConv
        n = SpectralGlobalConv.streaming_state_bytes(self, batch, dtype)
        return n + UnifiedSGC.u_state_bytes(self, batch) + \
            self.mem.state_bytes(batch, dtype)

    # -- 三形式：两条内容通路求和 --------------------------------------------
    def _content_branch(self, h: torch.Tensor):
        ou, _, _ = UnifiedSGC._u_apply(
            self, h, *UnifiedSGC._u_state(self, h.shape[0], h.device))
        oh, _ = self.mem.forward(h)
        return (ou + oh.to(ou.dtype)).to(h.dtype)

    def _content_chunk(self, h, state: Optional[LayerStreamState]):
        s = state.content_state if state is not None else None
        u_prev = s["u"] if s is not None else UnifiedSGC._u_state(
            self, h.shape[0], h.device)
        t_prev = s["hash"] if s is not None else self.mem.init_state(
            h.shape[0], h.device, torch.float32)

        hp, th = u_prev
        ou, nhp, nth = UnifiedSGC._u_apply(self, h, hp, th)
        oh, ntable = self.mem.chunk_forward(h, t_prev)
        return (ou + oh.to(ou.dtype)).to(h.dtype), \
            {"u": (nhp, nth), "hash": ntable}

    def _content_step(self, h, state: LayerStreamState):
        s = state.content_state
        if s is None:
            u_prev = UnifiedSGC._u_state(self, h.shape[0], h.device)
            t_prev = self.mem.init_state(h.shape[0], h.device, torch.float32)
        else:
            u_prev, t_prev = s["u"], s["hash"]
        hp, th = u_prev
        ou, nhp, nth = UnifiedSGC._u_apply(self, h, hp, th)
        oh, ntable = self.mem.step(h, t_prev)
        return (ou + oh.to(ou.dtype)).to(h.dtype), \
            {"u": (nhp, nth), "hash": ntable}
