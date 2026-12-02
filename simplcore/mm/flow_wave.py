# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""波场视觉塔的 flow-matching 训练/采样（图/视频生成通路）.

为什么单独一个文件而不是复用 ``train.py``：``train.py`` 绑的是 H3 的
``model(x_t, a_t, t, text_emb)`` 三参签名（音视频双塔），而波场模型的时间
条件是 **adaLN 调制**、条件是 **SGC 文本塔池化**，签名与调度都不同。
硬凑会互相污染，所以并存两条通路，共用同一套 flow-matching 数学。

口径（可核对）：
* 线性路径 ``x_t = (1-t)·x0 + t·eps``，速度 ``v = eps - x0``；
* 时间采样支持 ``uniform`` / ``logit_normal``（后者把训练重心放在中段，
  是 SD3 / H3 一类模型的常见选择，公开实现参数 m=0, s=1）；
* CFG 通过**把文本置空**（``text_ids=None`` → 条件只留时间步）实现，
  与"复制 batch 再拼"等价但省一半显存；
* 采样器 ``euler`` 与 ``heun``（二阶，误差更小、多一倍前向）。
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["sample_timesteps", "wave_flow_loss", "wave_flow_train_step",
           "euler_wave", "heun_wave", "guided_velocity"]


def sample_timesteps(batch: int, device, scheme: str = "uniform",
                     generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """t ∈ [0,1)。``logit_normal`` 用 sigmoid(N(0,1))，天然避开两端。"""
    if scheme == "uniform":
        return torch.rand(batch, device=device, generator=generator)
    if scheme == "logit_normal":
        z = torch.randn(batch, device=device, generator=generator)
        return torch.sigmoid(z).clamp(1e-3, 1 - 1e-3)
    raise ValueError(f"unknown timestep scheme: {scheme!r}")


def wave_flow_loss(model: nn.Module, x0: torch.Tensor, text_ids: Optional[torch.Tensor],
                   modality: str = "image", cfg_drop: float = 0.1,
                   scheme: str = "uniform",
                   generator: Optional[torch.Generator] = None) -> Dict[str, torch.Tensor]:
    """flow-matching MSE；``modality`` 选 image / video 的速度头。"""
    B = x0.shape[0]
    eps = torch.randn_like(x0, generator=generator)
    t = sample_timesteps(B, x0.device, scheme, generator)
    t_b = t.reshape(-1, *([1] * (x0.dim() - 1)))
    x_t = (1.0 - t_b) * x0 + t_b * eps
    v = eps - x0

    if text_ids is not None and cfg_drop > 0.0:
        drop = torch.rand(B, device=x0.device, generator=generator) < cfg_drop
        if bool(drop.any()):
            keep = (~drop).to(text_ids.dtype).reshape(-1, 1)
            text_ids = text_ids * keep          # id=0 当空条件（与 None 同义）

    fwd = (model.forward_flow_image if modality == "image" else model.forward_flow_video)
    v_hat = fwd(x_t, t, text_ids)
    loss = F.mse_loss(v_hat.float(), v.float())
    return {"loss": loss, "loss_value": loss.detach()}


def wave_flow_train_step(model: nn.Module, opt: torch.optim.Optimizer,
                         x0: torch.Tensor, text_ids: Optional[torch.Tensor],
                         modality: str = "image", dtype: torch.dtype = torch.float32,
                         grad_clip: float = 1.0,
                         scaler: Optional[torch.amp.GradScaler] = None,
                         scheme: str = "uniform") -> Dict[str, float]:
    """一步训练（含 autocast + 梯度裁剪）；返回 loss 标量供日志。"""
    model.train()
    opt.zero_grad(set_to_none=True)
    dev_type = x0.device.type
    with torch.autocast(device_type=dev_type, dtype=dtype, enabled=dtype != torch.float32):
        stats = wave_flow_loss(model, x0, text_ids, modality=modality, scheme=scheme)
        loss = stats["loss"]
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(opt)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
    return {"loss": float(stats["loss_value"])}


@torch.no_grad()
def guided_velocity(model: nn.Module, x: torch.Tensor, t: torch.Tensor,
                    text_ids: Optional[torch.Tensor], guidance: float = 1.0,
                    modality: str = "image") -> torch.Tensor:
    """CFG 速度：``v_uncond + g·(v_cond - v_uncond)``。"""
    fwd = (model.forward_flow_image if modality == "image" else model.forward_flow_video)
    v = fwd(x, t, text_ids)
    if guidance != 1.0 and text_ids is not None:
        v_u = fwd(x, t, None)
        v = v_u + guidance * (v - v_u)
    return v


@torch.no_grad()
def euler_wave(model: nn.Module, shape: Tuple[int, ...], text_ids: Optional[torch.Tensor],
               steps: int = 50, guidance: float = 1.0, modality: str = "image",
               device: Optional[torch.device] = None,
               x0: Optional[torch.Tensor] = None) -> torch.Tensor:
    """从纯噪声积分到 ``t=1``（线性路径下 t=1 即数据端）。"""
    device = device or next(model.parameters()).device
    x = torch.randn(shape, device=device) if x0 is None else x0
    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((shape[0],), i * dt, device=device)
        v = guided_velocity(model, x, t, text_ids, guidance, modality)
        x = x + dt * v
    return x


@torch.no_grad()
def heun_wave(model: nn.Module, shape: Tuple[int, ...], text_ids: Optional[torch.Tensor],
              steps: int = 25, guidance: float = 1.0, modality: str = "image",
              device: Optional[torch.device] = None) -> torch.Tensor:
    """二阶（Heun）采样：预测-校正，同样步数下误差更小，代价是 2× 前向。"""
    device = device or next(model.parameters()).device
    x = torch.randn(shape, device=device)
    dt = 1.0 / steps
    for i in range(steps):
        t0 = torch.full((shape[0],), i * dt, device=device)
        v0 = guided_velocity(model, x, t0, text_ids, guidance, modality)
        x_e = x + dt * v0
        t1 = torch.full((shape[0],), min(1.0, (i + 1) * dt), device=device)
        v1 = guided_velocity(model, x_e, t1, text_ids, guidance, modality)
        x = x + 0.5 * dt * (v0 + v1)
    return x
