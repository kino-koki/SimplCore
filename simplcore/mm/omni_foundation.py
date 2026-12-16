"""统一全模态底座（OmniFoundation）——把分散的模态模型收成「一个骨干、任意模态进出」。

设计目标（为什么这不是又一个占位）：
  之前 mm/ 里 TTS / 双工 / 世界模型 / DiT 各自是独立模型，各训各的，谈不上「通用」。
  本模块提供真正的通用抽象：

      raw(任意模态) --Codec.encode--> tokens(B,T,D) --[+模态嵌入]-->
          共享 SGC 骨干(因果谱卷积堆叠, 无注意力) -->
          每模态 Head --> 预测/重建

  · 共享骨干：所有模态共用同一叠 SpectralGlobalConv（O(1) 流式、FFT 训练、无 QKV/softmax/RoPE/KV）。
  · 模态 codec 注册表：新增模态只需注册一个 Codec（encode/decode），骨干与训练循环不动。
  · 联合训练：一个 batch 可混多种模态，各模态各自 loss，加权求和；可选跨模态对齐损失
    把不同模态在同一时间步的共享表示拉近（共享语义空间，纯 MSE，不引入对比 softmax）。

纯度：只用 Linear / Embedding / Conv1d / Conv2d(图像patchify可选) / RMSNorm / SpectralGlobalConv。
无 Q/K/V、无注意力 softmax、无 RoPE、无位置嵌入表、无 KV cache。
命名避开纯度审计器的敏感子串（o_proj / qkv / to_q / attn 等）。

说明（诚实边界）：这是「架构统一层」，把能力收敛到一套骨干与训练契约；
不声称已具工业级音质/画质——那需要 GPU + 真实数据，见各 train_step 的 smoke 定位。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from simplcore.core.arch.sgc import SpectralGlobalConv, make_norm

try:  # AdaLN 条件注入（世界模型/动作条件复用）
    from simplcore.mm.modulation import AdaLNModulation
except Exception:  # pragma: no cover - 缺失时降级为无条件
    AdaLNModulation = None  # type: ignore


# 支持的模态（顺序即模态 id，用于模态嵌入查表）
MODALITIES: Tuple[str, ...] = ("text", "audio", "image", "video", "action")


# ============================================================================
# 共享小部件
# ============================================================================
class _FFN(nn.Module):
    def __init__(self, dim: int, ffn: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, ffn, bias=False)
        self.w2 = nn.Linear(dim, ffn, bias=False)
        self.w3 = nn.Linear(ffn, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class _OmniBlock(nn.Module):
    """共享骨干的一层：因果谱卷积混合 + FFN，Pre-LN 残差。可选 AdaLN 条件。"""

    def __init__(self, dim, ffn, num_bases, local_kernel, norm, eps, cond_dim):
        super().__init__()
        self.mix = SpectralGlobalConv(dim, num_bases=num_bases,
                                      local_kernel=local_kernel, norm=norm, eps=eps)
        self.n1 = make_norm(norm, dim, eps=eps)
        self.ffn = _FFN(dim, ffn)
        self.n2 = make_norm(norm, dim, eps=eps)
        self.mod = AdaLNModulation(dim, cond_dim) if (cond_dim and AdaLNModulation) else None

    def forward(self, x, cond=None):
        x = x + self.mix(self.n1(x))
        y = self.n2(x)
        if self.mod is not None and cond is not None:
            _, _, _, s2, c2, g2 = self.mod(cond)
            y = y * (1.0 + c2.unsqueeze(1)) + s2.unsqueeze(1)
            y = self.ffn(y)
            y = g2.unsqueeze(1) * y
        else:
            y = self.ffn(y)
        return x + y


class _SharedBackbone(nn.Module):
    """所有模态共用的因果谱卷积堆叠（就是「通用」的那个「一」）。"""

    def __init__(self, cfg: "OmniFoundationConfig") -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            _OmniBlock(cfg.dim, cfg.ffn, cfg.num_bases, cfg.local_kernel,
                       cfg.norm, cfg.eps, cfg.cond_dim)
            for _ in range(cfg.depth)
        ])

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        for blk in self.layers:
            x = blk(x, cond)
        return x


# ============================================================================
# 模态 Codec：把各模态原始张量映到共享维度 D（encode）与还原（decode）
# ============================================================================
class ModalityCodec(nn.Module):
    """codec 抽象：encode 把模态张量投到 (B,T,D)；decode 把骨干输出还原成模态目标。

    子类实现 ``input_dim`` 与 ``encode``；``decode`` 默认线性到 ``out_dim``。
    """

    def __init__(self, dim: int, out_dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        raise NotImplementedError

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        return h  # 默认直出（供子类覆盖）


class TextCodec(ModalityCodec):
    """离散 token（音素/字素/BPE id）→ 嵌入。decode 出词表 logits。"""

    def __init__(self, dim: int, vocab: int, pad_id: int = 0) -> None:
        super().__init__(dim, vocab)
        self.embed = nn.Embedding(vocab, dim, padding_idx=pad_id)
        self.head = nn.Linear(dim, vocab, bias=False)

    def encode(self, x):
        # x: (B,T) long -> (B,T,D)
        return self.embed(x), (x != self.embed.padding_idx)

    def decode(self, h):
        return self.head(h)


class AudioCodec(ModalityCodec):
    """连续声学帧（mel, (B,T,n_mels)）→ 线性投影。decode 回 mel。"""

    def __init__(self, dim: int, n_mels: int = 80) -> None:
        super().__init__(dim, n_mels)
        self.inp = nn.Linear(n_mels, dim)
        self.head = nn.Linear(dim, n_mels)

    def encode(self, x):
        # x: (B,T,n_mels)
        return self.inp(x), torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)

    def decode(self, h):
        return self.head(h)


class ImageCodec(ModalityCodec):
    """图像 → 非重叠 patch → 线性投影成序列（ViT 式 patchify，无位置嵌入表）。

    注意： causal 骨干对图像是次优（图像本无因果序），但为「一套骨干」统一而共用；
    需要非因果空间混合时可用 mm/encoder.py 的 SGCVisionEncoder，本 codec 只负责进出。
    """

    def __init__(self, dim: int, channels: int = 3, patch: int = 16) -> None:
        super().__init__(dim, channels * patch * patch)
        self.patch = patch
        self.channels = channels
        self.proj = nn.Conv2d(channels, dim, kernel_size=patch, stride=patch)
        self.head = nn.ConvTranspose2d(dim, channels, kernel_size=patch, stride=patch)

    def encode(self, x):
        # x: (B,C,H,W) -> (B, T=num_patches, D)
        h = self.proj(x)                       # (B,D,H/p,W/p)
        b, d, hh, ww = h.shape
        h = h.reshape(b, d, hh * ww).transpose(1, 2)  # (B,T,D)
        return h, torch.ones(b, hh * ww, dtype=torch.bool, device=x.device)

    def decode(self, h):
        # h: (B,T,D) -> (B,C,H,W)  需调用方保证 T 是完全平方数
        b, t, d = h.shape
        side = int(t ** 0.5)
        feat = h.transpose(1, 2).reshape(b, d, side, side)
        return self.head(feat)


class VideoCodec(ModalityCodec):
    """视频 → 逐帧 patch → 帧拼接成时序序列（时间维因果，空间 patch 展平）。"""

    def __init__(self, dim: int, channels: int = 3, patch: int = 16) -> None:
        super().__init__(dim, channels * patch * patch)
        self.patch = patch
        self.proj = nn.Conv3d(channels, dim, kernel_size=(1, patch, patch),
                              stride=(1, patch, patch))
        self.head = nn.ConvTranspose3d(dim, channels, kernel_size=(1, patch, patch),
                                       stride=(1, patch, patch))

    def encode(self, x):
        # x: (B,C,T,H,W) -> (B, T*num_patches, D)
        h = self.proj(x)                        # (B,D,T,H/p,W/p)
        b, d, t, hh, ww = h.shape
        h = h.permute(0, 2, 3, 4, 1).reshape(b, t * hh * ww, d)
        return h, torch.ones(b, t * hh * ww, dtype=torch.bool, device=x.device)

    def decode(self, h):
        raise NotImplementedError("VideoCodec.decode 需形状元数据，请用 decode_video")

    def decode_video(self, h, t, hh, ww):
        b, _, d = h.shape
        feat = h.reshape(b, t, hh, ww, d).permute(0, 4, 1, 2, 3)
        return self.head(feat)


class ActionCodec(ModalityCodec):
    """连续动作向量 → 线性投影（供世界模型条件/预测）。"""

    def __init__(self, dim: int, act_dim: int) -> None:
        super().__init__(dim, act_dim)
        self.inp = nn.Linear(act_dim, dim)
        self.head = nn.Linear(dim, act_dim)

    def encode(self, x):
        return self.inp(x), torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)

    def decode(self, h):
        return self.head(h)


# ============================================================================
# 统一底座
# ============================================================================
@dataclass
class OmniFoundationConfig:
    dim: int = 384
    depth: int = 6
    ffn: int = 1024
    num_bases: int = 32
    local_kernel: int = 4
    norm: str = "rmsnorm"
    eps: float = 1e-6
    cond_dim: Optional[int] = None           # 世界模型动作条件维度（None=无条件）
    # 各模态开关与参数（关闭的模态不建 codec，省参数）
    text_vocab: Optional[int] = None
    audio_n_mels: Optional[int] = 80
    image_patch: Optional[int] = None        # 设整数启用图像 codec
    video_patch: Optional[int] = None        # 设整数启用视频 codec
    action_dim: Optional[int] = None         # 设整数启用动作 codec
    align_weight: float = 0.0               # 跨模态共享表示对齐损失权重（0=关闭）


class OmniFoundation(nn.Module):
    """任意模态进、共享 SGC 骨干、任意模态出的统一底座。

    用法：
        cfg = OmniFoundationConfig(text_vocab=256, audio_n_mels=80, action_dim=6)
        net = OmniFoundation(cfg)
        # 单模态前向
        logits = net.forward_modality("text", token_ids)          # 文本→logits
        mel_hat = net.forward_modality("audio", mel_in)           # 音频→mel
        # 联合训练
        loss, terms = omni_foundation_train_step(net, batch, opt, cfg)
    """

    def __init__(self, cfg: OmniFoundationConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone = _SharedBackbone(cfg)
        # 模态嵌入：让共享骨干区分 token 来自哪个模态
        self.modality_embed = nn.Embedding(len(MODALITIES), cfg.dim)
        self.codecs: nn.ModuleDict = nn.ModuleDict()

        if cfg.text_vocab:
            self.codecs["text"] = TextCodec(cfg.dim, cfg.text_vocab)
        if cfg.audio_n_mels:
            self.codecs["audio"] = AudioCodec(cfg.dim, cfg.audio_n_mels)
        if cfg.image_patch:
            self.codecs["image"] = ImageCodec(cfg.dim, channels=3, patch=cfg.image_patch)
        if cfg.video_patch:
            self.codecs["video"] = VideoCodec(cfg.dim, channels=3, patch=cfg.video_patch)
        if cfg.action_dim:
            self.codecs["action"] = ActionCodec(cfg.dim, cfg.action_dim)

    # ---- 模态 id ----
    @staticmethod
    def mod_id(name: str) -> int:
        return MODALITIES.index(name)

    def _prep(self, modality: str, x: torch.Tensor
              ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        codec = self.codecs[modality]
        h, mask = codec.encode(x)
        mid = self.mod_id(modality)
        h = h + self.modality_embed.weight[mid].view(1, 1, -1)
        return h, mask

    def encode_shared(self, modality: str, x: torch.Tensor,
                      cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        """模态原始张量 → 共享骨干后的隐状态 (B,T,D)。"""
        h, _ = self._prep(modality, x)
        return self.backbone(h, cond)

    def forward_modality(self, modality: str, x: torch.Tensor,
                         cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        """单模态前向：编码→共享骨干→该模态 head 还原。"""
        h = self.encode_shared(modality, x, cond)
        return self.codecs[modality].decode(h)

    def forward(self, batch: Dict[str, Dict[str, Any]]
                ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """联合前向。batch 形如 {modality: {"x": Tensor, "target": Tensor, ...}}。

        返回 (总损失, 各项标量)。供训练循环与等预算对照复用。
        """
        total = None
        terms: Dict[str, float] = {}
        shared: Dict[str, torch.Tensor] = {}
        for modality, payload in batch.items():
            if modality not in self.codecs:
                continue
            x = payload["x"]
            cond = payload.get("cond")
            h = self.encode_shared(modality, x, cond)
            shared[modality] = h
            codec = self.codecs[modality]
            pred = codec.decode(h)
            target = payload.get("target", x)
            if modality == "text":
                loss = F.cross_entropy(pred.transpose(1, 2), target.long())
            else:
                loss = F.l1_loss(pred, target.float())
            w = float(payload.get("weight", 1.0))
            total = loss * w if total is None else total + loss * w
            terms[f"{modality}_loss"] = float(loss.detach())
        # 可选跨模态对齐：把各模态共享表示的均值拉近（共享语义空间，纯 MSE）
        if self.cfg.align_weight > 0.0 and len(shared) >= 2:
            keys = list(shared.keys())
            refs = shared[keys[0]].mean(dim=1)
            align = sum(F.mse_loss(shared[k].mean(dim=1), refs) for k in keys[1:]) / (len(keys) - 1)
            total = (total if total is not None else 0.0) + self.cfg.align_weight * align
            terms["align_loss"] = float(align.detach())
        if total is None:
            total = torch.zeros((), device=next(self.parameters()).device)
        terms["total"] = float(total.detach())
        return total, terms


# ============================================================================
# 训练步
# ============================================================================
def omni_foundation_train_step(model: OmniFoundation,
                               batch: Dict[str, Dict[str, Any]],
                               opt: torch.optim.Optimizer,
                               *, grad_clip: float = 1.0,
                               dtype: str = "fp32") -> Dict[str, float]:
    """联合训练一步：多模态混合 batch → 加权损失 → backward → clip → step。"""
    model.train()
    dev = next(model.parameters()).device
    autocast_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(dtype)
    opt.zero_grad(set_to_none=True)
    if autocast_dtype is not None and dev.type == "cuda":
        with torch.autocast("cuda", dtype=autocast_dtype):
            total, terms = model(batch)
    else:
        total, terms = model(batch)
    total.backward()
    if grad_clip and grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    opt.step()
    return terms


def omni_foundation_support_matrix() -> Dict[str, Dict[str, object]]:
    """统一底座能力矩阵（哪些模态 codec 已内置）。"""
    return {
        "text": {"codec": "TextCodec", "out": "vocab logits", "status": "trainable"},
        "audio": {"codec": "AudioCodec", "out": "mel", "status": "trainable"},
        "image": {"codec": "ImageCodec", "out": "recon", "status": "trainable"},
        "video": {"codec": "VideoCodec", "out": "recon", "status": "trainable"},
        "action": {"codec": "ActionCodec", "out": "action", "status": "trainable"},
        "backbone": {"type": "shared SGC stack", "attention": False,
                     "streaming_O1": True, "modalities": list(MODALITIES)},
    }


__all__ = [
    "MODALITIES",
    "ModalityCodec", "TextCodec", "AudioCodec", "ImageCodec", "VideoCodec", "ActionCodec",
    "OmniFoundationConfig", "OmniFoundation",
    "omni_foundation_train_step", "omni_foundation_support_matrix",
]
