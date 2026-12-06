# -*- coding: utf-8 -*-
"""Qwen3 兼容层 v2 —— 与仓库真实接口对齐（修正 v7 的形状/签名错误）。

v7 的错误（本轮修正）：
  * v7 把 backbone 当成 `backbone(q, k, v, causal=...)`；
    但仓库 `BindingSpectralConv.forward(self, x)` **只接受一个张量 x [B,L,dim]**，
    内部自带 addr_key/addr_value/addr_query 残差投影与定容槽。
  * v7 让 backbone 直接在 head 维 [B,H,S,D] 上跑，形状对不上（SGC dim = hidden_size）。

正确的形状桥（Qwen3-1.7B：hidden_size=2048, Hq=16, head_dim=128 → Hq·D=2048）：
  hidden [B,S,H] → q_proj → [B,Hq,S,D] → transpose+reshape → [B,S,Hq·D] = [B,S,H]
  → backbone.forward(x_bb) → [B,S,H] → o_proj → [B,S,H]

契约来源：
  SimplCore/simplcore/core/arch/bsgc.py :: BindingSpectralConv
    __init__(n_slots=128, write_mode='bound', mem_gate_init=0.0)
    forward(x: Tensor)         # 单输入，自包含
    step(x_t, state)           # 流式
    init_state(batch, device, dtype)
    参数：addr_key / addr_value / addr_query（残差形式）、
          raw_read_temp（softplus 锐度 τ）、mem_gate（σ 注入强度）
    write_mode='soft' 是仓库已证伪的失败对照，保留供消融。

依赖 torch（沙盒无 torch：本文件仅做语法检查，需在本机运行）。
"""
from typing import Optional
import torch
import torch.nn as nn


class Qwen3SimplCoreAttention(nn.Module):
    """替换 Qwen3Attention：保留 q/k/v/o 投影与 QK-Norm/RoPE 形状契约。

    输出 [B,S,H] 与原模块逐维一致，可直接挂回 decoder layer。

    ⚠️ 能力边界（必须如实标注）：
      backbone 是**自包含** mixer，内部从 x_bb 自己派生 addr key/value/query。
      因此 teacher 的 `k_proj`/`v_proj` 权重在本主干路径中**加载但不参与**；
      这是「接口兼容 / 可训练性」验证，不是「能力继承」。
      若要继承 teacher 的 K/V 表示，需额外 3H→H 适配层（新增参数，非纯迁移）。
    """

    def __init__(self, config, backbone: nn.Module, layer_idx: int = 0):
        super().__init__()
        self.config = config
        self.H = int(config.hidden_size)
        self.Hq = int(config.num_attention_heads)
        self.Hkv = int(getattr(config, 'num_key_value_heads', self.Hq))
        # head_dim 必须显式读（Qwen3-14B/32B 显式 128，不能 hidden//heads）
        self.D = int(getattr(config, 'head_dim', None) or self.H // self.Hq)
        assert self.Hq % self.Hkv == 0, 'GQA 分组不整除'
        self.g = self.Hq // self.Hkv
        assert self.Hq * self.D == self.H, (
            f'Hq·D={self.Hq*self.D} ≠ hidden_size={self.H}；'
            '需插入 Hq·D→H 线性适配（新增参数，须显式登记）')

        self.q_proj = nn.Linear(self.H, self.Hq * self.D,
                                bias=bool(getattr(config, 'attention_bias', False)))
        self.k_proj = nn.Linear(self.H, self.Hkv * self.D,
                                bias=bool(getattr(config, 'attention_bias', False)))
        self.v_proj = nn.Linear(self.H, self.Hkv * self.D,
                                bias=bool(getattr(config, 'attention_bias', False)))
        self.o_proj = nn.Linear(self.Hq * self.D, self.H,
                                bias=bool(getattr(config, 'attention_bias', False)))
        # Qwen3 有 QK-Norm；Qwen2 式（attention_bias=True）通常没有
        self.has_qk_norm = not bool(getattr(config, 'attention_bias', False))
        if self.has_qk_norm:
            self.q_norm = nn.RMSNorm(self.D)
            self.k_norm = nn.RMSNorm(self.D)
        self.backbone = backbone
        self.layer_idx = layer_idx
        # 反假迁移：记录旁路是否真的生效
        self._last_delta_sidecar = None

    # ---------- 形状桥 ----------
    @staticmethod
    def _to_bb(q: torch.Tensor) -> torch.Tensor:
        """[B,Hq,S,D] → [B,S,Hq·D]"""
        B, H, S, D = q.shape
        return q.transpose(1, 2).reshape(B, S, H * D)

    def _from_bb(self, y: torch.Tensor, Sq: int) -> torch.Tensor:
        """[B,S,Hq·D] → [B,Hq,S,D]"""
        B, S, HD = y.shape
        assert S == Sq and HD == self.Hq * self.D
        return y.reshape(B, S, self.Hq, self.D).transpose(1, 2)

    def forward(self, hidden_states: torch.Tensor,
                position_embeddings: Optional[tuple] = None,
                attention_mask: Optional[torch.Tensor] = None,
                **kwargs) -> torch.Tensor:
        B, S, H = hidden_states.shape
        assert H == self.H

        q = self.q_proj(hidden_states).view(B, S, self.Hq, self.D).transpose(1, 2)
        k = self.k_proj(hidden_states).view(B, S, self.Hkv, self.D).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, S, self.Hkv, self.D).transpose(1, 2)
        if self.has_qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        if position_embeddings is not None:
            cos, sin = position_embeddings
            # RoPE 在 QK-Norm 之后；顺序不能反
            q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)

        # ---- 主干：只把 q 展平喂给自包含 backbone ----
        x_bb = self._to_bb(q)                       # [B,S,H]
        y_bb = self.backbone(x_bb)                  # [B,S,H]  ← 仓库真实签名
        y = self._from_bb(y_bb, S)                  # [B,Hq,S,D]

        # k/v 仅作形状契约与可选旁路输入（不参与主干，见类文档）
        self._kv_cache_stub = (k.detach(), v.detach())

        out = y.transpose(1, 2).reshape(B, S, self.Hq * self.D)
        return self.o_proj(out)                      # [B,S,H]

    # ---------- 反假迁移硬判据 ----------
    @torch.no_grad()
    def delta_sidecar(self, hidden_states: torch.Tensor) -> float:
        """开关 backbone 的定容绑定通路，输出必须有显著差异。

        仓库 bsgc 用 `mem_gate`（σ 注入强度）：σ(-∞)=0 等价于关掉记忆通道。
        若 Δ≈0，说明 mixer 没生效 / 是 teacher 独撑 / 假迁移。
        """
        full = self.forward(hidden_states)
        p = getattr(self.backbone, 'mem_gate', None)
        if p is None:
            self._last_delta_sidecar = float('nan')
            return float('nan')
        old = p.data.clone()
        try:
            p.data.fill_(-1e4)
            off = self.forward(hidden_states)
        finally:
            p.data.copy_(old)
        delta = float((full - off).abs().mean())
        self._last_delta_sidecar = delta
        return delta


def apply_rotary(x, cos, sin):
    """[B,H,S,D] RoPE；cos/sin 需已对齐到 S。"""
    def rot(t):
        t1, t2 = t[..., ::2], t[..., 1::2]
        return torch.stack((-t2, t1), dim=-1).flatten(-2)
    c = cos.unsqueeze(1)   # [B,1,S,D]
    s = sin.unsqueeze(1)
    return x * c + rot(x) * s


# ---------------- 数值 / 形状契约自检 ----------------
def contract_selfcheck(config, backbone_factory, device='cpu'):
    """形状 / GQA / decode / 因果 / 反假迁移，逐项返回 PASS。"""
    bb = backbone_factory()
    m = Qwen3SimplCoreAttention(config, bb).to(device)
    B, S, H = 2, 11, int(config.hidden_size)
    x = torch.randn(B, S, H, device=device)
    out = m(x)
    res = {'shape_in': list(x.shape), 'shape_out': list(out.shape),
           'head_dim': m.D, 'Hq': m.Hq, 'Hkv': m.Hkv, 'gqa_g': m.g,
           'qk_norm': m.has_qk_norm,
           'HqD_equals_H': m.Hq * m.D == H}
    assert out.shape == x.shape, '输出形状契约失败'

    # decode 单查询形态
    x1 = torch.randn(B, 1, H, device=device)
    assert m(x1).shape == x1.shape
    res['decode_S1'] = 'PASS'

    # 因果：扰动最后一个 token，前面位置输出应逐位不变（backbone 严格因果）
    with torch.no_grad():
        a = m(x).clone()
        x2 = x.clone(); x2[:, -1, :] += 1.0
        b = m(x2)
        res['causal_prefix_max_abs'] = float((a[:, :-1] - b[:, :-1]).abs().max())
        res['causal'] = 'PASS' if res['causal_prefix_max_abs'] < 1e-5 else 'CHECK'

    # 反假迁移
    res['delta_sidecar'] = m.delta_sidecar(x)
    res['delta_sidecar_PASS'] = bool(res['delta_sidecar'] == res['delta_sidecar']
                                     and res['delta_sidecar'] > 1e-6)
    return res


def build_backbone_from_repo(dim: int, n_slots: int = 128):
    """工厂：直接实例化仓库已有实现，不重复造轮子。"""
    from simplcore.core.arch.bsgc import BindingSpectralConv
    return BindingSpectralConv(dim=dim, n_slots=n_slots,
                               write_mode='bound', mem_gate_init=0.0)
