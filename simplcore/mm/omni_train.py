# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""全模态统一训练编排器 + 推理入口（SGC 原生，无注意力）.

omni.py 给了每个模型的 ``train_step``，omni_data.py 给了 Dataset/collate；本文件
把两者接成**可直接跑的完整训练循环**：build → DataLoader → 循环(step/log/
checkpoint) → 推理。这样六项全模态能力与语言侧 ``core/training/trainer.py``、
扩散侧 ``train.py`` 三套训练范式并列，且不重复造轮子。

设计要点
--------
* 纯 SGC：只调 omni.py 的模型与 train_step，不引入任何注意力算子。
* kind 分派：tts / duplex / world / latent_world / vocoder 五条可训练通路共用一个
  :class:`OmniTrainer`；image / video 走 dit.py + train.py（flow-matching），不在此重复。
* checkpoint：存/取模型+优化器+step，与语言侧可恢复语义一致。
* 无 torch 时本模块可导入（惰性），但 build/train 会给出清晰报错。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Type

__all__ = [
    "OmniConfig", "build_model", "build_optimizer", "OmniTrainer",
    "save_checkpoint", "load_checkpoint", "KIND_REGISTRY",
    "foundation_train_step",
]


# ----------------------------------------------------------------------------
# kind → (模型类, 配置类, train_step, 默认 batch 键)
# ----------------------------------------------------------------------------
def _registry():
    from .omni import (  # 惰性，避免无 torch 时导入失败
        SGCTTS, TTSConfig, tts_train_step,
        SGCDuplex, DuplexConfig, duplex_train_step,
        SGCWorldModel, WorldModelConfig, world_train_step,
        LatentWorldModel, LatentWorldConfig, latent_world_train_step,
        SGCVocoder, VocoderConfig, vocoder_train_step,
    )
    return {
        "tts":          (SGCTTS, TTSConfig, tts_train_step),
        "duplex":       (SGCDuplex, DuplexConfig, duplex_train_step),
        "world":        (SGCWorldModel, WorldModelConfig, world_train_step),
        "latent_world": (LatentWorldModel, LatentWorldConfig,
                         latent_world_train_step),
        "vocoder":      (SGCVocoder, VocoderConfig, vocoder_train_step),
        "foundation":   (OmniFoundation, OmniFoundationConfig,
                         foundation_train_step),
    }


KIND_REGISTRY = None  # 惰性填充，避免导入期依赖 torch


def _get_registry():
    global KIND_REGISTRY
    if KIND_REGISTRY is None:
        KIND_REGISTRY = _registry()
    return KIND_REGISTRY


@dataclass
class OmniConfig:
    kind: str = "tts"                # tts/duplex/world/latent_world/vocoder
    cfg: Dict[str, Any] = field(default_factory=dict)  # 传给具体配置类
    lr: float = 2e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    dtype: str = "bfloat16"          # bfloat16 / float32
    max_steps: int = 1000
    log_every: int = 20
    ckpt_every: int = 200
    out_dir: str = "runs/omni"


def _torch_dtype(name: str):
    import torch
    return torch.bfloat16 if name == "bfloat16" else torch.float32


def foundation_train_step(model, opt, batch, *, dtype="fp32",
                          grad_clip=1.0):
    """foundation kind 的签名适配器：对齐 (model, opt, batch, ...) 约定。

    OmniFoundation 的联合 batch 是嵌套 dict {modality: {...}}，设备搬运由
    OmniTrainer 的递归 _to_device 处理；这里只转发到 omni_foundation_train_step。
    """
    from .omni_foundation import omni_foundation_train_step
    return omni_foundation_train_step(model, batch, opt,
                                      grad_clip=grad_clip, dtype=dtype)


def _to_device(obj, device, torch_mod):
    """递归把 batch 里的张量搬到设备（支持 foundation 的嵌套 dict）。"""
    if isinstance(obj, torch_mod.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _to_device(v, device, torch_mod) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device(v, device, torch_mod) for v in obj)
    return obj


def build_model(kind: str, cfg_overrides: Optional[Dict[str, Any]] = None):
    """按 kind 构造模型（配置用 cfg_overrides 覆盖默认值）。"""
    reg = _get_registry()
    if kind not in reg:
        raise KeyError(f"未知 kind={kind}，可选: {sorted(reg)}")
    model_cls, cfg_cls, _ = reg[kind]
    cfg = cfg_cls(**(cfg_overrides or {}))
    return model_cls(cfg)


def build_optimizer(model, oc: OmniConfig):
    import torch
    return torch.optim.AdamW(model.parameters(), lr=oc.lr,
                             weight_decay=oc.weight_decay)


class OmniTrainer:
    """统一训练循环：把 omni.py 的 train_step 接到 DataLoader 上。

    用法::

        oc = OmniConfig(kind="tts", max_steps=1000)
        trainer = OmniTrainer(oc)
        trainer.train(dataloader)          # dataloader 产出 train_step 要的 batch dict
    """

    def __init__(self, oc: OmniConfig) -> None:
        import torch
        self.torch = torch
        self.oc = oc
        self.model = build_model(oc.kind, oc.cfg)
        self.opt = build_optimizer(self.model, oc)
        self.dtype = _torch_dtype(oc.dtype)
        self.step = 0
        self.history = []
        os.makedirs(oc.out_dir, exist_ok=True)
        reg = _get_registry()
        self._train_step_fn = reg[oc.kind][2]

    def train(self, dataloader, max_steps: Optional[int] = None) -> Dict[str, float]:
        max_steps = max_steps or self.oc.max_steps
        self.model.train()
        it = iter(dataloader)
        running = {}
        while self.step < max_steps:
            try:
                batch = next(it)
            except StopIteration:
                it = iter(dataloader)
                batch = next(it)
            # 张量搬到模型所在设备（递归，支持 foundation 的嵌套多模态 batch）
            dev = next(self.model.parameters()).device
            batch = _to_device(batch, dev, self.torch)
            stats = self._train_step_fn(self.model, self.opt, batch,
                                        dtype=self.dtype,
                                        grad_clip=self.oc.grad_clip)
            self.step += 1
            for k, v in stats.items():
                running[k] = running.get(k, 0.0) + float(v)
            if self.step % self.oc.log_every == 0:
                avg = {k: v / self.oc.log_every for k, v in running.items()}
                avg["step"] = self.step
                self.history.append(avg)
                running = {}
                print(f"[omni:{self.oc.kind}] step {self.step} "
                      + " ".join(f"{k}={v:.4f}" for k, v in avg.items()
                                 if k != "step"))
            if self.oc.ckpt_every > 0 and self.step % self.oc.ckpt_every == 0:
                self.save(os.path.join(self.oc.out_dir,
                                       f"ckpt_{self.oc.kind}_{self.step}.pt"))
        self.save(os.path.join(self.oc.out_dir, f"ckpt_{self.oc.kind}_final.pt"))
        return self.history[-1] if self.history else {}

    def save(self, path: str) -> str:
        save_checkpoint(self.model, self.opt, self.step, self.oc, path)
        return path

    def load(self, path: str) -> "OmniTrainer":
        load_checkpoint(self.model, path, opt=self.opt)
        return self


# ----------------------------------------------------------------------------
# checkpoint：与语言侧可恢复语义一致（模型+优化器+step+配置）
# ----------------------------------------------------------------------------
def save_checkpoint(model, opt, step: int, oc: OmniConfig, path: str) -> str:
    import torch
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optim": opt.state_dict() if opt is not None else None,
        "step": int(step),
        "kind": oc.kind if isinstance(oc, OmniConfig) else None,
        "config": (oc.__dict__ if isinstance(oc, OmniConfig) else None),
    }
    torch.save(payload, path)
    meta = {k: v for k, v in payload.items()
            if k in ("step", "kind", "config")}
    with open(path + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=str)
    return path


def load_checkpoint(model, path: str, opt=None) -> int:
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"])
    if opt is not None and payload.get("optim") is not None:
        try:
            opt.load_state_dict(payload["optim"])
        except (ValueError, KeyError):
            pass  # 优化器结构变化时跳过，不阻断推理
    return int(payload.get("step", 0))


# ----------------------------------------------------------------------------
# 推理入口：给一段输入出一段输出（各 kind 的便捷封装）
# ----------------------------------------------------------------------------
def infer(kind: str, model, **inputs):
    """各 kind 的推理便捷封装（返回主输出张量）。

    * tts:              infer("tts", m, phonemes=...)        -> mel (B,80,T)
    * duplex:           infer("duplex", m, audio=...)        -> {asr_logits,vad}
    * world:            infer("world", m, obs=, actions=)    -> next_obs
    * latent_world:     infer("latent_world", m, latent=,actions=) -> next_latent
    * vocoder:          infer("vocoder", m, mel=)            -> waveform
    """
    import torch  # noqa: F401
    if kind == "tts":
        return model.synthesize(inputs["phonemes"])
    if kind == "vocoder":
        return model.synthesize(inputs["mel"])
    if kind == "duplex":
        return model.step(inputs["audio_frame"]) if "audio_frame" in inputs \
            else model(inputs["audio"])
    if kind == "world":
        return model(inputs["obs"], inputs["actions"])
    if kind == "latent_world":
        return model(inputs["latent"], inputs["actions"])
    raise KeyError(f"未知 kind={kind}")
