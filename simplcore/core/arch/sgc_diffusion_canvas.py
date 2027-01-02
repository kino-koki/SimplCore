# Copyright 2026 (C) kino-koki
# -*- coding: utf-8 -*-
"""折叠画布扩散-SGC：torch 侧完整架构（预注册设计，非宣称）。

融入 ``mixer="sgc"`` 主名，由 ``sgc_diffusion_canvas_enabled`` 开关接入
``registry._build_sgc``；关闭时既有键、公共 API、数值、纯度守卫、流式对偶
一律不变。架构说明见 ``docs/DIFFUSION_SGC_CANVAS_ARCH.md``，
判据见 ``docs/DIFFUSION_SGC_CANVAS_PREREG.md``。

**本环境无 torch / 无 GPU：构造与运行时对偶、validate_imports.py、全量
pytest、verify_pipeline.py、规模化、MMLU/FLORES/XTREME 全部 NOT_EXECUTED。**
可跑读数只来自 numpy 参考实现 ``scripts/diffusion_canvas_readout.py``。

架构（对齐 DiffusionGemma 的 encoder-decoder 共享权重 / canvas / block-AR /
self-conditioning / entropy-bound sampler，但换成 SGC 谱态口径）
--------------------------------------------------------------------
* Causal Spectral Encoder：LTI 复极点一阶递推，O(1) 常驻状态 (M,)；
* Bidirectional Canvas Denoiser：已消费历史画布 (C,M)，一次闭式折叠
  ``𝓖(A)=(I−βA)^{-1}(1−β)``，无 T 步迭代循环；
* EntropyBoundCommit：谱能量中位熵门硬提交、σ-free、自条件摘要回灌；
* IdentityBinding：输入逐位进特征，防低通平滑糊掉离散内容绑定；
* Block-AR：画布提交后编码器谱态继续推进，不重编码历史、无 KV cache。

纯度约束（AST 可复算）
----------------------
* ``α`` / ``Pin`` / ``Pout`` / ``𝓖(A)`` 全部构造期常数，不含 λ、不含输入 x；
* λ 只走逐通道乘性增益或加性偏置，绝不进极点；
* 无 Q/K/V 三投影、无 softmax 成对打分、无跨槽归一化权重、无 RoPE/KV cache；
* 输出采样层 softmax 属 §9 豁免，只在候选 token 提议处使用。
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


CANVAS_DEFAULTS = dict(
    sgc_diffusion_canvas_enabled=False,
    sgc_diffusion_canvas_bases=5,
    sgc_diffusion_canvas_length=16,
    sgc_diffusion_canvas_beta=0.1,
    sgc_diffusion_canvas_gamma=0.1,
)


class FoldedCanvasDiffusionSGC(nn.Module):
    """编码器谱态 + 一次闭式双向画布精修 + 熵门硬提交的文本扩散-SGC。"""

    def __init__(self, dim, num_bases=5, canvas_length=16, beta=0.1,
                 gamma=0.1, gate_quantile=0.5, refine_gain=0.1,
                 inst_gain=1.0, norm="rmsnorm", eps=1e-6):
        super().__init__()
        self.dim, self.M, self.C = dim, int(num_bases), int(canvas_length)
        self.beta, self.gamma = float(beta), float(gamma)
        self.gate_quantile = float(gate_quantile)
        # -- 构造期常数（无 λ、无 x） -------------------------------------
        idx = torch.arange(self.M, dtype=torch.float32)
        rho = torch.tensor([0.97, 0.0, 0.5, 0.9, 0.99], dtype=torch.float32)[:self.M]
        theta = torch.tensor([0.35, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)[:self.M]
        alpha = (rho * torch.exp(1j * theta)).to(torch.complex64)
        self.register_buffer("alpha", alpha)
        self.register_buffer("a", torch.ones(self.M) / math.sqrt(self.M))
        self.register_buffer("Pin", torch.randn(self.M, dim) / math.sqrt(dim))
        self.register_buffer("Pout", torch.randn(dim, self.M) / math.sqrt(self.M))
        # 对称 Toeplitz 谱核与闭式折叠矩阵（T 步迭代的不动点解）
        d = torch.arange(self.C, dtype=torch.float32)
        dist = (d[:, None] - d[None, :]).abs()
        K = torch.zeros(self.C, self.C)
        for m in range(self.M):
            K = K + self.a[m] * (rho[m] ** dist) * torch.cos(theta[m] * dist)
        A = K / float(torch.linalg.eigvalsh(K).abs().max())
        Gfold = torch.linalg.solve(
            torch.eye(self.C) - self.beta * A,
            (1.0 - self.beta) * torch.eye(self.C))
        self.register_buffer("A", A)
        self.register_buffer("Gfold", Gfold)
        self.bind_gain = 0.2   # 前驱 tid + 共享嵌入表精确反查（无独立内容表）
        # -- 可学/运行时量（λ 只走增益） ---------------------------------
        self.inst = nn.Parameter(torch.ones(dim) * inst_gain)
        self.refine_gain = nn.Parameter(torch.tensor(float(refine_gain)))
        self.timestep_mlp = nn.Sequential(nn.Linear(1, dim), nn.SiLU(),
                                          nn.Linear(dim, dim))
        self.mask_embed = nn.Parameter(torch.zeros(dim))
        self.norm = nn.RMSNorm(dim, eps=eps) if norm == "rmsnorm" else nn.LayerNorm(dim, eps=eps)

    # -- Causal Spectral Encoder ------------------------------------------
    def encoder_step(self, u, z, sc):
        """u: (B,D) 投影后谱输入；z: (B,M) complex64；sc: 自条件摘要。"""
        u = u + self.gamma * sc.real
        z = self.alpha[None, :] * z + u.to(torch.complex64)
        spec = (z.real * self.a[None, :]) @ self.Pout.T
        return z, spec

    # -- Bidirectional Canvas Denoiser + EntropyBoundCommit ----------------
    def canvas_refine(self, buf):
        """buf: (B,C,M) complex64 已消费历史画布；一次闭式作用，无迭代循环。"""
        F = torch.einsum('cd,bcm->bdm', self.Gfold, buf)   # (B,C,M)
        tau = F.real.square() + F.imag.square()
        thr = torch.quantile(tau, self.gate_quantile)
        gate = (tau > thr).to(F.dtype)
        req = (F * gate).sum(1)                            # (B,M) 提交摘要
        refine = req.real @ self.Pout.T                    # (B,D)
        sc = (F * gate).mean(1)                            # 自条件摘要
        return refine, sc, float(thr.item())

    def forward(self, x, lam: Optional[float] = None, mask=None):
        """整段训练前向：吸收态掩码 + 谱编码器 + 一次画布精修 + CE 只在 [M]。"""
        if lam is None:
            lam = float(torch.rand(()).item())
        h = self.norm(x)
        if mask is not None:
            h = torch.where(mask.unsqueeze(-1), self.mask_embed, h)
        g = self.timestep_mlp(torch.tensor([[lam]], dtype=h.dtype))
        B, L, _ = h.shape
        z = torch.zeros(B, self.M, dtype=torch.complex64, device=h.device)
        sc = torch.zeros_like(z)
        buf = torch.zeros(B, self.C, self.M, dtype=torch.complex64, device=h.device)
        outs, pos = [], 0
        prev_h = torch.zeros(B, dim, dtype=h.dtype, device=h.device)
        for t in range(L):
            u = h[:, t] @ self.Pin.T
            z, spec = self.encoder_step(u, z, sc)
            buf[:, pos] = z
            pos = (pos + 1) % self.C
            r = (h[:, t] + g * self.inst * spec
                 + self.gamma * (sc.real @ self.Pout.T)
                 + self.bind_gain * prev_h)
            prev_h = h[:, t].detach()
            if pos == 0:
                refine, sc, _ = self.canvas_refine(buf)
                r = r + self.refine_gain * refine
            outs.append(r)
        return torch.stack(outs, dim=1)

    def denoise(self, x0, steps=None):
        """Block-AR 推理：画布提交后编码器继续，折叠解即不动点、无迭代循环。"""
        B, L, _ = x0.shape
        z = torch.zeros(B, self.M, dtype=torch.complex64, device=x0.device)
        sc = torch.zeros_like(z)
        buf = torch.zeros(B, self.C, self.M, dtype=torch.complex64, device=x0.device)
        cur, pos = x0.clone(), 0
        prev_h = torch.zeros(B, self.dim, dtype=x0.dtype, device=x0.device)
        for t in range(L):
            u = cur[:, t] @ self.Pin.T
            z, spec = self.encoder_step(u, z, sc)
            buf[:, pos] = z
            pos = (pos + 1) % self.C
            r = (cur[:, t] + self.inst * spec
                 + self.gamma * (sc.real @ self.Pout.T)
                 + self.bind_gain * prev_h)
            prev_h = cur[:, t].detach()
            if pos == 0:
                refine, sc, _ = self.canvas_refine(buf)
                r = r + self.refine_gain * refine
            cur[:, t] = r
        return cur
