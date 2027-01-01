# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""扩散-SGC：掩码扩散过程补「任意内容映射」缺口（预注册设计，非宣称）。

融入 `mixer="sgc"` 主名，由 `sgc_diffusion_enabled` 开关接入
`registry._build_sgc`；关闭时既有键、公共 API、数值、纯度守卫、
流式对偶一律不变。本文件为 torch 侧实现，**当前环境无 torch，
构造与三形式对偶均未实跑（NOT_EXECUTED）**；可跑的 numpy 参考实现在
`scripts/diffusion_sgc_numpy.py`，实验读数只来自该参考实现。

纯度约束（AST 可复算，见 scripts/diffusion_purity_probe.py）
-----------------------------------------------------------
* ρ_m / θ_m / a_m / φ_m 全部常数，赋值表达式不含 λ、不含输入张量 x；
* λ 只走逐通道乘性增益 g(λ) 或加性偏置，绝不进极点；
* 反时间 IIR 与前向 IIR 同为固定系数二阶递推，无 softmax、无跨槽归一化；
* 哈希定容表是固定维向量**直接注入**，不是对历史 token 动态生成权重
  再加权求和；禁止 Q/K/V 三投影、跨槽归一化权重、成对打分矩阵；
* 输出采样层 softmax 属 §9 豁免，只在候选 token 提议处使用。

代价（必须写进 CLAIMS）
-----------------------
扩散路径放弃流式逐 token 的 O(1) 延迟：定长整段迭代精修，状态仍与 L
无关、与 T 线性，读出为 O(T·L)。流式 O(1) 优势只在开关关闭时成立。
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gates import evidence_weights

DIFFUSION_DEFAULTS = dict(
    sgc_diffusion_enabled=False,
    sgc_diffusion_steps=8,
    sgc_diffusion_bidir=True,
    sgc_diffusion_carry=0.9,
    sgc_diffusion_remask=False,
)


class HashBoundedTable(nn.Module):
    """哈希定容表：严格逐槽校验门 + 高频碰撞槽选择性淘汰 + 固定维注入。

    复用 `sgc_h_long.LongContextHashSGC` 的五项机制语义；这里只承担
    「对 [M] 位置的候选 token 提议」所需的固定维读出，不产生跨槽权重。
    """

    def __init__(self, dim, slots=128, tag_dim=16, check_gain=12.0,
                 collision_theta=2.0):
        super().__init__()
        self.slots, self.tag_dim = slots, tag_dim
        self.check_gain, self.collision_theta = check_gain, collision_theta
        self.val_proj = nn.Linear(dim, tag_dim, bias=False)
        self.tag_proj = nn.Linear(tag_dim, tag_dim, bias=False)
        self.read_proj = nn.Linear(tag_dim, dim, bias=False)
        self.register_buffer("table", torch.zeros(slots, tag_dim))
        self.register_buffer("tags", torch.zeros(slots, tag_dim))
        self.register_buffer("occ", torch.zeros(slots, dtype=torch.bool))
        self.register_buffer("freq", torch.zeros(slots))

    def step_readout(self, h):
        """单槽确定性整数索引 gather + 逐槽校验门；无跨槽归一化权重。"""
        z = self.val_proj(h)
        code = (z > 0).to(torch.int64)
        slot = int(code[0].item()) % self.slots
        tag = torch.tanh(self.tag_proj(z))
        tag = tag / (tag.norm() + 1e-9)
        if not bool(self.occ[slot]) or self.freq[slot] < self.collision_theta:
            self.table[slot] = z.detach()
            self.tags[slot] = tag.detach()
            self.occ[slot] = True
        self.freq[slot] += 1.0
        sim = float(self.table[slot] @ self.tags[slot]) / math.sqrt(self.tag_dim)
        gate = torch.sigmoid(torch.tensor(self.check_gain * (sim - 0.5 / math.sqrt(self.tag_dim))))
        return self.read_proj(gate * self.table[slot])   # 固定维向量直接注入


class DiffusionSGC(nn.Module):
    """D1 双边谱核 + D2 λ 只走增益 + D3 谱态跨步复用 + D4 哈希旁路。

    训练整段前向（构造性对偶）：掩码 → 双边 Toeplitz/IIR → g(λ)⊙谱读出
    → 固定维注入 → CE only on [M]。
    推理：定长整段 T 步迭代精修，谱态按 carry 衰减跨步复用。
    """

    def __init__(self, dim, num_bases=64, decay_max=8192.0, local_kernel=4,
                 norm="rmsnorm", eps=1e-6, fft_dtype=torch.float32,
                 diffusion_steps=8, diffusion_bidir=True,
                 diffusion_carry=0.9, diffusion_remask=False,
                 hash_slots=128, tag_dim=16):
        super().__init__()
        self.dim, self.num_bases = dim, num_bases
        self.diffusion_steps = int(diffusion_steps)
        self.diffusion_bidir = bool(diffusion_bidir)
        self.diffusion_carry = float(diffusion_carry)
        self.diffusion_remask = bool(diffusion_remask)
        self.fft_dtype = fft_dtype
        # -- 固定极点基组：ρ_m / θ_m / a_m / φ_m 全部构造期常数 -------------
        # 硬约束：以下赋值的表达式里不含 λ、不含输入张量 x。
        idx = torch.arange(num_bases, dtype=torch.float32)
        self.register_buffer("rho_m", 1.0 - 0.1 * (idx + 1.0) / num_bases)
        self.register_buffer("theta_m", 0.05 + 1.15 * idx / num_bases)
        self.register_buffer("phi_m", torch.zeros(num_bases))
        self.register_buffer("a_m", torch.ones(num_bases) / math.sqrt(num_bases))
        self.coef = nn.Parameter(torch.randn(num_bases, dim) * 0.02)
        # -- λ 通路：输出仅用于逐通道乘性增益 / 加性偏置 --------------------
        self.timestep_mlp = nn.Sequential(nn.Linear(1, dim), nn.SiLU(),
                                          nn.Linear(dim, dim))
        self.inst = nn.Parameter(torch.ones(dim))
        self.norm = nn.RMSNorm(dim, eps=eps) if norm == "rmsnorm" else nn.LayerNorm(dim, eps=eps)
        self.local_conv = nn.Conv1d(dim, dim, kernel_size=local_kernel,
                                     groups=dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.mem = HashBoundedTable(dim, slots=hash_slots, tag_dim=tag_dim)
        self.mask_embed = nn.Parameter(torch.zeros(dim))
        self.pole_bank = (0.0, 0.5, 0.9, 0.99)

    # -- 固定系数二阶递推（复数一阶 ≡ 实二阶），两路各 O(1) 常驻状态 --------
    def forward_iir(self, u, state):
        """前向 IIR：固定系数，无 softmax、无跨槽归一化。"""
        a = self.rho_m * torch.exp(1j * self.theta_m)
        z = state
        outs = []
        for t in range(u.shape[1]):
            z = a[:, None] * z + u[:, t].to(torch.complex64)[None, :, :]
            outs.append(torch.real(self.a_m[:, None] * torch.exp(1j * self.phi_m)[:, None] * z).sum(0))
        return torch.stack(outs, dim=1), z

    def reverse_iir(self, u, state):
        """反时间 IIR：与前向同为固定系数二阶递推，无 softmax、无跨槽归一化。

        在流式自回归中非法，在定长整段迭代去噪中合法（未来 token 本就存在）。
        """
        a = self.rho_m * torch.exp(1j * self.theta_m)
        z = state
        outs = []
        for t in range(u.shape[1] - 1, -1, -1):
            z = a[:, None] * z + u[:, t].to(torch.complex64)[None, :, :]
            outs.append(torch.real(self.a_m[:, None] * torch.exp(1j * self.phi_m)[:, None] * z).sum(0))
        return torch.stack(list(reversed(outs)), dim=1), z

    def _content_branch(self, h):
        """固定维注入：经 self.mem 接进整段训练前向（构造性对偶，防死构造）。"""
        out = torch.zeros_like(h)
        for t in range(h.shape[1]):
            out[:, t] = self.mem.step_readout(h[:, t])
        return out

    def spectral_readout(self, u, state_f, state_b):
        fwd, sf = self.forward_iir(u, state_f)
        if self.diffusion_bidir:
            bwd_all, sb = self.reverse_iir(u, state_b)
            k0 = (self.a_m * torch.cos(self.phi_m)).sum()
            bwd = bwd_all - k0 * u
            return fwd + bwd, sf, sb
        return fwd, sf, state_b

    def forward(self, x, lam: Optional[float] = None, mask=None):
        """整段训练前向：吸收态掩码 + 双边谱 + λ 增益 + 固定维注入。"""
        if lam is None:
            lam = float(torch.rand(()).item())
        h = self.norm(x)
        if mask is not None:
            h = torch.where(mask.unsqueeze(-1), self.mask_embed, h)
        g = self.timestep_mlp(torch.tensor([[lam]], dtype=h.dtype))
        state_f = torch.zeros(self.num_bases, self.dim, dtype=torch.complex64)
        state_b = torch.zeros(self.num_bases, self.dim, dtype=torch.complex64)
        spec, _, _ = self.spectral_readout(h, state_f, state_b)
        # λ 只出现在逐通道乘性增益与加性偏置位置，绝不进极点
        z = g * spec + self.inst * h + self._content_branch(h)
        z = z + F.conv1d(h.transpose(1, 2), self.local_conv.weight,
                          groups=self.dim).transpose(1, 2)
        return self.out_proj(z)

    def denoise(self, x0, steps=None):
        """定长整段 T 步迭代精修：谱态按 carry 跨步复用（新假设，未验证）。"""
        T = int(steps or self.diffusion_steps)
        cur = x0
        state_f = torch.zeros(self.num_bases, self.dim, dtype=torch.complex64)
        state_b = torch.zeros(self.num_bases, self.dim, dtype=torch.complex64)
        for k in range(T):
            lam_k = 1.0 - k / T
            spec, state_f, state_b = self.spectral_readout(cur, state_f, state_b)
            state_f = self.diffusion_carry * state_f
            state_b = self.diffusion_carry * state_b
            g = self.timestep_mlp(torch.tensor([[lam_k]], dtype=cur.dtype))
            z = g * spec + self.inst * cur + self._content_branch(cur)
            logits = z @ x0.transpose(1, 2)
            conf = torch.softmax(logits, dim=-1).max(-1).values  # 采样层 softmax §9 豁免
            fill = conf >= torch.quantile(conf, 1.0 - (k + 1) / T)
            cur = torch.where(fill.unsqueeze(-1), z, cur)
        return cur
