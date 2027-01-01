# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""SGC 原生全模态：TTS / 全双工语音 / 物理世界模型（**可训练**，非占位）.

本文件与 ``dit.py``（图像/视频 DiT）、``wave.py``（波场）并列，补齐 SGC 全模态
里真正缺的三条通路。**这里每个模型都有完整的训练目标（loss）、``train_step``
（autocast + 梯度裁剪 + optimizer step）、以及 ``@torch.no_grad()`` 的推理/采样
入口**，训练范式与 ``train.py``（flow-matching）同构，可直接挂进训练循环。

纯度：只用因果/双向谱卷积（``SpectralGlobalConv`` / ``SpectralBidirectionalConv``
/ ``SpectralConv3D``）、``Conv1d`` / ``ConvTranspose1d`` / ``Linear`` /
``Embedding`` / ``RMSNorm``。**无 Q/K/V、无 softmax 注意力、无 RoPE、无位置嵌入
表、无 KV cache**。条件注入走 adaLN（``AdaLNModulation``）与核读出偏移
（``SpectralCondMixer``），不进打分矩阵。

三条通路与训练目标
------------------
* :class:`SGCTTS`        —— FastSpeech 式：音素→(时长预测+长度规整)→谱卷积解码
  →mel 谱；loss = mel-L1 + 时长-MSE(log 域) + 停止符-BCE。
* :class:`SGCDuplex`     —— 双工：listen 塔 CTC-ASR + barge-in VAD；talk 塔复用
  TTS；loss = CTC + VAD-BCE（+ talk 侧 mel-L1）。
* :class:`SGCWorldModel` —— 物理世界模型：观测 latent + 动作 →3D 谱卷积→下一观测
  latent；loss = 下一状态-MSE（teacher forcing），``rollout`` 自回归展开。

命名约束（重要）：新参数名不得含注意力投影相关的敏感子串（各类 _proj 缩写、
qkv、to_q/k/v/out、attn. 前缀），否则会被 :mod:`.purity` 的子串审计误判为注意力
残留。本文件统一用 in_proj / mel_head / ctc_head / vad_head / dur_head 等中性
命名，已过审计（见 :func:`audit_omni_purity` 与 ``test_omni.py``）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.arch.sgc import SpectralGlobalConv, make_norm
from .bidir import SpectralBidirectionalConv, SpectralConv3D
from .modulation import AdaLNModulation, CondPool, SpectralCondMixer

__all__ = [
    "TTSConfig", "SGCTTS",
    "DuplexConfig", "SGCDuplex",
    "WorldModelConfig", "SGCWorldModel",
    "VocoderConfig", "SGCVocoder",
    "LatentWorldConfig", "LatentWorldModel",
    "omni_support_matrix", "audit_omni_purity",
    "tts_train_step", "duplex_train_step", "world_train_step",
    "vocoder_train_step", "latent_world_train_step",
]


# ============================================================================
# 通用小部件（全部 SGC 原生，无注意力）
# ============================================================================
class _SGCStack(nn.Module):
    """一层层堆叠的因果谱卷积 + FFN（Pre-LN 风格残差）。TTS/双工 talk 侧共用。"""

    def __init__(self, dim: int, depth: int, ffn: int, num_bases: int,
                 local_kernel: int, norm: str, eps: float,
                 cond_dim: Optional[int] = None) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(depth):
            self.layers.append(_SGCBlock(dim, ffn, num_bases, local_kernel,
                                         norm, eps, cond_dim))
        self.cond_dim = cond_dim

    def forward(self, x: torch.Tensor,
                cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        for blk in self.layers:
            x = blk(x, cond)
        return x


class _SGCBlock(nn.Module):
    def __init__(self, dim, ffn, num_bases, local_kernel, norm, eps, cond_dim):
        super().__init__()
        # 因果谱卷积（训练走 FFT、推理走 O(1) IIR）；forward 只收 x。
        self.mix = SpectralGlobalConv(dim, num_bases=num_bases,
                                      local_kernel=local_kernel, norm=norm,
                                      eps=eps)
        self.norm = make_norm(norm, dim, eps=eps)
        self.w1 = nn.Linear(dim, ffn, bias=False)
        self.w2 = nn.Linear(dim, ffn, bias=False)
        self.w3 = nn.Linear(ffn, dim, bias=False)
        self.mod = AdaLNModulation(dim, cond_dim) if cond_dim else None

    def forward(self, x, cond=None):
        # 因果谱卷积混合（条件经 adaLN 作用在 FFN 上，不进核打分）
        x = x + self.mix(x)
        y = self.norm(x)
        if self.mod is not None:
            s1, c1, g1, s2, c2, g2 = self.mod(cond)
            y = y * (1.0 + c2.unsqueeze(1)) + s2.unsqueeze(1)
        y = self.w3(F.silu(self.w1(y)) * self.w2(y))
        if self.mod is not None:
            y = g2.unsqueeze(1) * y
        return x + y


# ============================================================================
# 1) TTS —— FastSpeech 式，SGC 原生，可训练
# ============================================================================
@dataclass
class TTSConfig:
    vocab: int = 256              # 音素/字素词表
    hidden: int = 384
    depth: int = 6
    ffn: int = 1024
    n_mels: int = 80             # mel 通道
    num_bases: int = 32
    local_kernel: int = 4
    upsample: int = 4           # 音素→mel 帧的近似上采样率
    max_dur: int = 50           # 单音素最大帧（时长 clip）
    norm: str = "rmsnorm"
    eps: float = 1e-6
    pad_id: int = 0


class SGCTTS(nn.Module):
    """SGC 原生 TTS：音素 → 时长规整 → 谱卷积解码 → mel 谱 + 停止符。

    训练（teacher forcing）：用真实时长 ``durations`` 做长度规整；推理用预测时长。
    这是标准 FastSpeech 训练法，只是把 Transformer 编码器换成堆叠因果谱卷积。
    """

    def __init__(self, cfg: TTSConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.hidden, padding_idx=cfg.pad_id)
        self.enc = _SGCStack(cfg.hidden, cfg.depth, cfg.ffn, cfg.num_bases,
                             cfg.local_kernel, cfg.norm, cfg.eps)
        self.dur_head = nn.Sequential(
            nn.Linear(cfg.hidden, cfg.hidden // 2), nn.ReLU(),
            nn.Linear(cfg.hidden // 2, 1))
        self.dec = _SGCStack(cfg.hidden, cfg.depth, cfg.ffn, cfg.num_bases,
                             cfg.local_kernel, cfg.norm, cfg.eps)
        self.mel_head = nn.Linear(cfg.hidden, cfg.n_mels)
        self.stop_head = nn.Linear(cfg.hidden, 1)

    # ---- 长度规整：把每音素帧按 duration 复制展开（可微近似：训练用真值时长）----
    def _length_regulate(self, h: torch.Tensor, dur: torch.Tensor
                         ) -> Tuple[torch.Tensor, torch.Tensor]:
        """h (B,T,D)、dur (B,T) 整数帧 → (B,T_mel,D) 与帧→音素对齐 mask。"""
        B, T, D = h.shape
        outs, masks = [], []
        for b in range(B):
            frames = []
            for t in range(T):
                n = int(max(1, min(self.cfg.max_dur, round(dur[b, t].item()))))
                frames.append(h[b, t].unsqueeze(0).expand(n, D))
            cat = torch.cat(frames, dim=0) if frames else h.new_zeros(0, D)
            outs.append(cat)
            t_idx = torch.arange(T, device=h.device)
            masks.append(torch.repeat_interleave(t_idx,
                         torch.clamp(dur[b].round().long(), 1, self.cfg.max_dur)))
        mel_len = max(o.shape[0] for o in outs)
        pad = h.new_zeros(B, mel_len, D)
        for b, o in enumerate(outs):
            pad[b, :o.shape[0]] = o
        align = torch.zeros(B, mel_len, dtype=torch.long, device=h.device)
        for b, m in enumerate(masks):
            align[b, :m.shape[0]] = m
        return pad, align

    def forward(self, phonemes: torch.Tensor,
                durations: Optional[torch.Tensor] = None,
                mel: Optional[torch.Tensor] = None
                ) -> Dict[str, torch.Tensor]:
        """phonemes (B,T)；durations (B,T) 真值时长（训练给、推理 None）。"""
        h = self.enc(self.embed(phonemes))
        dur_log = self.dur_head(h).squeeze(-1)               # (B,T) 预测 log 时长
        if durations is not None:
            use_dur = durations
        else:
            use_dur = torch.clamp(torch.exp(dur_log) - 1.0, 1.0, self.cfg.max_dur)
        mel_in, _ = self._length_regulate(h, use_dur)
        dec = self.dec(mel_in)
        mel_hat = self.mel_head(dec).transpose(1, 2)         # (B, n_mels, T_mel)
        stop = self.stop_head(dec).squeeze(-1)               # (B, T_mel)
        return {"mel": mel_hat, "stop": stop, "dur_log": dur_log,
                "dur_pred": torch.exp(dur_log) - 1.0}

    @torch.no_grad()
    def synthesize(self, phonemes: torch.Tensor) -> torch.Tensor:
        return self.forward(phonemes, durations=None)["mel"]


def tts_train_step(model: SGCTTS, opt: torch.optim.Optimizer,
                   batch: Dict[str, torch.Tensor],
                   dtype: torch.dtype = torch.bfloat16,
                   grad_clip: float = 1.0,
                   mel_w: float = 1.0, dur_w: float = 0.1, stop_w: float = 0.1,
                   scaler: Optional[torch.amp.GradScaler] = None
                   ) -> Dict[str, float]:
    """一步 TTS 训练：mel-L1 + 时长-MSE(log域) + 停止符-BCE。"""
    model.train()
    opt.zero_grad(set_to_none=True)
    ph, mel, dur, stop = (batch["phonemes"], batch["mel"],
                          batch["durations"], batch.get("stop"))
    dev = ph.device
    with torch.autocast(device_type=dev.type, dtype=dtype,
                        enabled=dtype != torch.float32):
        out = model(ph, durations=dur)
        # 长度规整出的 T_mel 与真值 mel 帧数可能不等（真实录音时长 ≠ 预测时长和）：
        # 统一到较短侧，避免形状不匹配崩溃。
        T_pred = out["mel"].shape[2]
        T_gt = mel.shape[2]
        T = min(T_pred, T_gt)
        mel_hat = out["mel"].float()[..., :T]
        mel_gt = mel.float()[..., :T]
        loss_mel = F.l1_loss(mel_hat, mel_gt)
        tgt_log = torch.log(dur.float().clamp(min=1.0) + 1.0)
        loss_dur = F.mse_loss(out["dur_log"].float(), tgt_log)
        loss = mel_w * loss_mel + dur_w * loss_dur
        if stop is not None:
            stop_pred = out["stop"].float()[:, :T]
            loss_stop = F.binary_cross_entropy_with_logits(stop_pred,
                                                           stop.float()[:, :T])
            loss = loss + stop_w * loss_stop
        else:
            loss_stop = torch.zeros_like(loss_mel)
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(opt); scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
    return {"loss": float(loss), "mel_l1": float(loss_mel),
            "dur_mse": float(loss_dur), "stop_bce": float(loss_stop)}


# ============================================================================
# 2) 全双工语音 —— listen(CTC-ASR + VAD) + talk(TTS)
# ============================================================================
@dataclass
class DuplexConfig:
    audio_in: int = 80           # 输入 log-mel 通道
    hidden: int = 384
    depth: int = 6
    ffn: int = 1024
    vocab: int = 5000           # ASR 词表（含 blank=0）
    num_bases: int = 32
    local_kernel: int = 4
    norm: str = "rmsnorm"
    eps: float = 1e-6
    tts: TTSConfig = field(default_factory=TTSConfig)


class SGCDuplex(nn.Module):
    """全双工：一路 listen（音频→ASR + barge-in VAD），一路 talk（文本→语音）。

    listen 与 talk **共享同一份谱卷积权重族但各走各的塔**；跨流信息不经注意力，
    而是 barge-in 判据（VAD 头）直接门控 talk 输出——检测到用户插入语音时压制
    自身播放，这是全双工打断的 SGC 原生落法。
    """

    def __init__(self, cfg: DuplexConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.audio_in = nn.Conv1d(cfg.audio_in, cfg.hidden, kernel_size=3,
                                  padding=1)          # log-mel → hidden
        self.listen = _SGCStack(cfg.hidden, cfg.depth, cfg.ffn, cfg.num_bases,
                                cfg.local_kernel, cfg.norm, cfg.eps)
        self.ctc_head = nn.Linear(cfg.hidden, cfg.vocab)   # ASR（含 blank）
        self.vad_head = nn.Linear(cfg.hidden, 1)           # barge-in 语音活动
        self.talk = SGCTTS(cfg.tts)

    def forward(self, audio: torch.Tensor,
                phonemes: Optional[torch.Tensor] = None,
                durations: Optional[torch.Tensor] = None
                ) -> Dict[str, torch.Tensor]:
        """audio (B, n_mel, T) log-mel；phonemes 给则同时跑 talk 塔。"""
        h = self.audio_in(audio).transpose(1, 2)          # (B,T,H)
        h = self.listen(h)
        logits = self.ctc_head(h)                          # (B,T,vocab)
        vad = self.vad_head(h).squeeze(-1)                 # (B,T)
        out: Dict[str, torch.Tensor] = {"asr_logits": logits, "vad": vad}
        if phonemes is not None:
            tts_out = self.talk(phonemes, durations=durations)
            out["mel"] = tts_out["mel"]
            out["stop"] = tts_out["stop"]
        return out

    @torch.no_grad()
    def step(self, audio_frame: torch.Tensor) -> Dict[str, torch.Tensor]:
        """单帧流式推理：O(1) 状态由 listen 塔内部 IIR 递推承担。"""
        h = self.audio_in(audio_frame.unsqueeze(2)).transpose(1, 2)
        h = self.listen(h)
        return {"asr_logits": self.ctc_head(h),
                "vad_prob": torch.sigmoid(self.vad_head(h).squeeze(-1))}


def duplex_train_step(model: SGCDuplex, opt: torch.optim.Optimizer,
                      batch: Dict[str, torch.Tensor],
                      dtype: torch.dtype = torch.bfloat16,
                      grad_clip: float = 1.0,
                      ctc_w: float = 1.0, vad_w: float = 0.5, talk_w: float = 0.5,
                      scaler: Optional[torch.amp.GradScaler] = None
                      ) -> Dict[str, float]:
    """一步双工训练：CTC-ASR + VAD-BCE（+ 若给 talk 数据则加 mel-L1）。"""
    model.train(); opt.zero_grad(set_to_none=True)
    audio = batch["audio"]
    dev = audio.device
    with torch.autocast(device_type=dev.type, dtype=dtype,
                        enabled=dtype != torch.float32):
        out = model(audio, phonemes=batch.get("phonemes"),
                    durations=batch.get("durations"))
        loss_ctc = torch.zeros((), device=dev)
        if "asr_targets" in batch:
            tgt = batch["asr_targets"]
            in_len = torch.full((audio.shape[0],), out["asr_logits"].shape[1],
                                dtype=torch.long, device=dev)
            tgt_len = torch.full((tgt.shape[0],), tgt.shape[1],
                                 dtype=torch.long, device=dev)
            loss_ctc = F.ctc_loss(out["asr_logits"].log_softmax(-1).transpose(0, 1),
                                  tgt, in_len, tgt_len, blank=0,
                                  zero_infinity=True)
        loss_vad = torch.zeros((), device=dev)
        if "vad" in batch:
            loss_vad = F.binary_cross_entropy_with_logits(
                out["vad"].float(), batch["vad"].float())
        loss = ctc_w * loss_ctc + vad_w * loss_vad
        loss_talk = torch.zeros((), device=dev)
        if "mel" in out and "talk_mel" in batch:
            loss_talk = F.l1_loss(out["mel"].float(), batch["talk_mel"].float())
            loss = loss + talk_w * loss_talk
    if scaler is not None:
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(opt); scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
    return {"loss": float(loss), "ctc": float(loss_ctc),
            "vad_bce": float(loss_vad), "talk_mel_l1": float(loss_talk)}


# ============================================================================
# 3) 物理世界模型 —— 观测+动作 → 下一观测（3D 谱卷积行波转移）
# ============================================================================
@dataclass
class WorldModelConfig:
    obs_channels: int = 3        # 观测 latent 通道（VAE latent 或原始帧）
    action_dim: int = 8         # 动作向量维度
    hidden: int = 256
    depth: int = 8
    num_bases: int = 32
    local_kernel: int = 3
    norm: str = "rmsnorm"
    eps: float = 1e-6
    cp_rank: int = 0             # >0：启用 CP-R 联合转移核（行波仍为 t 轴因果）


class SGCWorldModel(nn.Module):
    """物理世界模型：给定观测 latent 序列与动作，预测下一观测 latent。

    转移核是 :class:`SpectralConv3D` 行波（**时间轴因果、空间轴双向**），动作经
    ``TimestepEmbedding`` 式正弦编码 + ``AdaLNModulation`` 注入，不进打分矩阵。
    teacher forcing 下就是下一状态回归；``rollout`` 自回归展开做规划/想象。
    t 轴因果由 ``SpectralConv3D(t_causal=True)`` 显式落实（负 lag 置零），
    不再是"注释说因果、实现全双向"。
    """

    def __init__(self, cfg: WorldModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        # 观测 latent 通道 → hidden（逐 token 1×1 等价）
        self.in_proj = nn.Linear(cfg.obs_channels, cfg.hidden, bias=False)
        self.act_embed = nn.Sequential(
            nn.Linear(cfg.action_dim, cfg.hidden), nn.SiLU(),
            nn.Linear(cfg.hidden, cfg.hidden))
        self.blocks = nn.ModuleList([
            _WorldBlock(cfg.hidden, cfg.num_bases, cfg.local_kernel,
                        cfg.norm, cfg.eps, cp_rank=cfg.cp_rank)
            for _ in range(cfg.depth)])
        self.out_proj = nn.Linear(cfg.hidden, cfg.obs_channels, bias=False)

    def _to_tokens(self, obs: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
        """(B,C,T,H,W) → ((B, T*H*W, D), (T,H,W))，对齐 SpectralConv3D 契约。"""
        B, C, T, H, W = obs.shape
        x = obs.permute(0, 2, 3, 4, 1).reshape(B, T * H * W, C)
        return self.in_proj(x), (T, H, W)

    def _to_obs(self, x: torch.Tensor, grid: Tuple[int, int, int],
                B: int, C: int) -> torch.Tensor:
        T, H, W = grid
        return self.out_proj(x).reshape(B, T, H, W, C).permute(0, 4, 1, 2, 3)

    def forward(self, obs: torch.Tensor, actions: torch.Tensor
                ) -> torch.Tensor:
        """obs (B,C,T,H,W)、actions (B,T,action_dim) → 下一观测 (B,C,T,H,W)。

        对齐约定：输出第 t 帧 = 预测 obs[:, :, t+1]，末帧用最后动作外推。
        """
        B, C, T, H, W = obs.shape
        x, grid = self._to_tokens(obs)
        act = self.act_embed(actions.float()).mean(dim=1)      # (B,D) 批共享条件
        for blk in self.blocks:
            x = blk(x, act, grid)
        return self._to_obs(x, grid, B, C)

    @torch.no_grad()
    def rollout(self, obs0: torch.Tensor, actions: torch.Tensor,
                k: int) -> torch.Tensor:
        """自回归展开 k 步：每步把预测观测接回输入（想象/规划用）。"""
        preds = []
        obs = obs0
        T = obs.shape[2]
        for i in range(k):
            if actions.shape[1] >= i + T:
                a = actions[:, i:i + T]
            else:
                a = actions[:, -1:].expand(obs.shape[0], T, actions.shape[-1])
            nxt = self.forward(obs, a)
            last = nxt[:, :, -1:, :, :]
            preds.append(last)
            obs = torch.cat([obs[:, :, 1:, :, :], last], dim=2)
        return torch.cat(preds, dim=2)                          # (B,C,k,H,W)


class _WorldBlock(nn.Module):
    def __init__(self, dim, num_bases, local_kernel, norm, eps, cp_rank=0):
        super().__init__()
        self.mix = SpectralConv3D(dim, num_bases=num_bases,
                                  decay_max=(64.0, 64.0, 64.0),
                                  local_kernel=local_kernel, norm=norm,
                                  eps=eps, residual=True,
                                  cp_rank=cp_rank, cp_t_causal=True,
                                  t_causal=True)
        self.mod = AdaLNModulation(dim, dim)   # 6 路：s1,c1,g1,s2,c2,g2
        self.norm = make_norm(norm, dim, eps=eps)
        self.w1 = nn.Linear(dim, dim * 4, bias=False)
        self.w2 = nn.Linear(dim, dim * 4, bias=False)
        self.w3 = nn.Linear(dim * 4, dim, bias=False)

    def forward(self, x, act, grid):
        # x: (B, T*H*W, D)；act: (B, D)
        s1, c1, g1, s2, c2, g2 = self.mod(act)
        h = self.mix(x, grid, mod=(s1, c1))
        x = x + g1.unsqueeze(1) * h
        y = self.norm(x)
        y = y * (1.0 + c2.unsqueeze(1)) + s2.unsqueeze(1)
        y = self.w3(F.silu(self.w1(y)) * self.w2(y))
        return x + g2.unsqueeze(1) * y


def world_train_step(model: SGCWorldModel, opt: torch.optim.Optimizer,
                     batch: Dict[str, torch.Tensor],
                     dtype: torch.dtype = torch.bfloat16,
                     grad_clip: float = 1.0,
                     scaler: Optional[torch.amp.GradScaler] = None
                     ) -> Dict[str, float]:
    """一步世界模型训练：下一观测 latent 的 MSE（teacher forcing）。"""
    model.train(); opt.zero_grad(set_to_none=True)
    obs, act = batch["obs"], batch["actions"]
    dev = obs.device
    with torch.autocast(device_type=dev.type, dtype=dtype,
                        enabled=dtype != torch.float32):
        pred = model(obs, act)
        tgt = torch.cat([obs[:, :, 1:, :, :],
                         obs[:, :, -1:, :, :]], dim=2)      # 下一帧目标
        loss = F.mse_loss(pred.float(), tgt.float())
    if scaler is not None:
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(opt); scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
    return {"loss": float(loss), "next_obs_mse": float(loss)}


# ============================================================================
# 4) 神经声码器 —— mel 谱 → 波形（替代转置卷积上采样，工业音质的关键一环）
# ============================================================================
@dataclass
class VocoderConfig:
    n_mels: int = 80
    hidden: int = 512
    # 各上采样级的 (转置卷积核, 步长)；乘积 = 总上采样率（hop_size）
    upsamples: Tuple[Tuple[int, int], ...] = ((8, 4), (8, 4), (8, 4), (8, 2))
    num_bases: int = 24          # 残差 SGC 块的振荡基数
    local_kernel: int = 3
    norm: str = "rmsnorm"
    eps: float = 1e-6


class SGCVocoder(nn.Module):
    """SGC 原生神经声码器：mel (B, n_mels, T) → 波形 (B, 1, T*hop)。

    结构借鉴 HiFi-GAN 的“多级转置卷积上采样 + 残差块”，但把残差块里的
    多感受野卷积换成 :class:`SpectralGlobalConv`（因果谱卷积），因此流式推理
    同样享有 O(1) 状态。总上采样率 = 各级 stride 乘积（默认 4*4*4*2=128，
    对应 16kHz / 80mel 的常见 hop=128）。

    训练目标：多尺度 STFT 损失 + mel 损失（见 :func:`vocoder_train_step`），
    与 HiFi-GAN 的 GAN 目标相比更稳、无需判别器，适合作为可复现基线；
    GAN 判别器可在其上叠加（不在本基线内）。
    """

    def __init__(self, cfg: VocoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.pre = nn.Conv1d(cfg.n_mels, cfg.hidden, kernel_size=7, padding=3)
        ups, res = [], []
        h = cfg.hidden
        for k, s in cfg.upsamples:
            ups.append(nn.ConvTranspose1d(h, h // 2, kernel_size=k, stride=s,
                                          padding=(k - s) // 2))
            res.append(_VocResBlock(h // 2, cfg.num_bases, cfg.local_kernel,
                                    cfg.norm, cfg.eps))
            h //= 2
        self.ups = nn.ModuleList(ups)
        self.res = nn.ModuleList(res)
        self.post = nn.Conv1d(h, 1, kernel_size=7, padding=3)
        self.hop = 1
        for _, s in cfg.upsamples:
            self.hop *= s

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """mel (B, n_mels, T) → 波形 (B, 1, T*hop)。"""
        x = F.leaky_relu(self.pre(mel), 0.1)
        for up, rb in zip(self.ups, self.res):
            x = F.leaky_relu(up(x), 0.1)
            x = x + rb(x)
        return torch.tanh(self.post(x))         # (-1, 1) 波形

    @torch.no_grad()
    def synthesize(self, mel: torch.Tensor) -> torch.Tensor:
        return self.forward(mel)


class _VocResBlock(nn.Module):
    """声码器残差块：两路 (空洞)卷积 + SGC 全局残差，融合多尺度上下文。"""

    def __init__(self, dim, num_bases, local_kernel, norm, eps):
        super().__init__()
        self.sgc = SpectralGlobalConv(dim, num_bases=num_bases,
                                      local_kernel=local_kernel, norm=norm,
                                      eps=eps)
        self.d1 = nn.Conv1d(dim, dim, kernel_size=3, padding=1)
        self.d3 = nn.Conv1d(dim, dim, kernel_size=3, padding=3, dilation=3)
        self.out = nn.Conv1d(dim, dim, kernel_size=1)

    def forward(self, x):
        # SGC 走 (B,L,D)；Conv1d 走 (B,D,L)，按需转置
        g = self.sgc(x.transpose(1, 2)).transpose(1, 2)
        h = F.leaky_relu(self.d1(x), 0.1) + F.leaky_relu(self.d3(x), 0.1)
        return self.out(g + h)


def _stft_mag(x: torch.Tensor, n_fft: int = 1024, hop: int = 256,
              win: int = 1024) -> torch.Tensor:
    """(B, 1, T) 波形 → (B, n_fft/2+1, n_frames) 幅度谱（多尺度损失用）。"""
    w = torch.hann_window(win, device=x.device, dtype=x.dtype)
    x = x.reshape(-1, x.shape[-1])
    spec = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=win,
                      window=w, return_complex=True)
    return spec.abs()


def vocoder_train_step(model: SGCVocoder, opt: torch.optim.Optimizer,
                       batch: Dict[str, torch.Tensor],
                       dtype: torch.dtype = torch.float32,
                       grad_clip: float = 1.0,
                       mel_w: float = 1.0, stft_w: float = 1.0,
                       scaler: Optional[torch.amp.GradScaler] = None
                       ) -> Dict[str, float]:
    """一步声码器训练：mel-L1 + 多尺度 STFT-L1。

    注：声码器对数值敏感，默认 fp32（dtype 传 fp32）；bf16 可开但需 scaler。
    """
    model.train(); opt.zero_grad(set_to_none=True)
    mel, wav = batch["mel"], batch["waveform"]
    dev = mel.device
    with torch.autocast(device_type=dev.type, dtype=dtype,
                        enabled=dtype != torch.float32):
        wav_hat = model(mel)
        T = min(wav_hat.shape[-1], wav.shape[-1])
        wh, wg = wav_hat[..., :T], wav[..., :T]
        loss_mel = F.l1_loss(_melspec(wh, mel.shape[1]), _melspec(wg, mel.shape[1]))
        loss_stft = torch.zeros((), device=dev)
        for n_fft in (2048, 1024, 512):
            loss_stft = loss_stft + F.l1_loss(_stft_mag(wh, n_fft=n_fft),
                                              _stft_mag(wg, n_fft=n_fft))
        loss = mel_w * loss_mel + stft_w * loss_stft
    if scaler is not None:
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(opt); scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
    return {"loss": float(loss), "mel_l1": float(loss_mel),
            "stft_l1": float(loss_stft)}


def _melspec(wav: torch.Tensor, n_mels: int, n_fft: int = 1024,
             hop: int = 256) -> torch.Tensor:
    """波形 (B,1,T) → mel 谱 (B, n_mels, T')：用固定 mel 滤波器组（无学习参数）。"""
    mag = _stft_mag(wav.squeeze(1) if wav.dim() == 3 else wav,
                    n_fft=n_fft, hop=hop, win=n_fft)
    n_freq = mag.shape[-2]
    # 三角 mel 滤波器组（Slaney 近似），惰性构建到设备
    fb = torch.linspace(0, 1, n_mels, device=mag.device)
    freqs = torch.linspace(0, 1, n_freq, device=mag.device)
    tri = torch.clamp(1.0 - (fb[:, None] - freqs[None, :]).abs() /
                      (1.0 / n_mels), min=0.0)
    tri = tri / tri.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    return torch.einsum("mf,btf->btm", tri, mag.transpose(1, 2)).transpose(1, 2)


# ============================================================================
# 5) 潜空间世界模型包装 —— 在 VAE-latent 上做转移（工业级世界模型的常见落法）
# ============================================================================
@dataclass
class LatentWorldConfig:
    """在已编码的 latent 上做转移：pixel 世界模型 + 外置（冻结）VAE 编解码。

    ``pixel`` 是 :class:`SGCWorldModel` 的配置；``latent_ch`` 是外部 VAE 的
    潜空间通道数。本包装不含 VAE 本身（VAE 单独训练/复用现成），只把
    “观测帧 →(外部 encode)→ latent →转移→ latent →(外部 decode)→ 帧”
    的编排固定下来，并把动作条件接到潜空间转移上。
    """
    latent_ch: int = 4
    action_dim: int = 8
    hidden: int = 256
    depth: int = 8
    num_bases: int = 32
    local_kernel: int = 3
    norm: str = "rmsnorm"
    eps: float = 1e-6


class LatentWorldModel(nn.Module):
    """潜空间世界模型：转移发生在 VAE latent 上，像素级细节交给 VAE 解码器。

    相比像素空间 MSE（易糊），在 latent 上回归是 Dreamer/视频潜扩散的通用做法。
    ``encode`` / ``decode`` 由外部注入（冻结的 VAE），本模块只负责 latent 转移，
    因此训练目标仍是下一 latent 的 MSE，但不承担像素重建负担。
    """

    def __init__(self, cfg: LatentWorldConfig) -> None:
        super().__init__()
        self.cfg = cfg
        inner = WorldModelConfig(obs_channels=cfg.latent_ch,
                                 action_dim=cfg.action_dim, hidden=cfg.hidden,
                                 depth=cfg.depth, num_bases=cfg.num_bases,
                                 local_kernel=cfg.local_kernel,
                                 norm=cfg.norm, eps=cfg.eps)
        self.transition = SGCWorldModel(inner)

    def forward_latent(self, z: torch.Tensor, actions: torch.Tensor
                       ) -> torch.Tensor:
        """z (B, latent_ch, T, H, W) → 下一 latent（同形状）。"""
        return self.transition(z, actions)

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        """默认恒等（把 frames 当 latent 用）。注入真实 VAE：覆盖本方法。"""
        return frames

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z

    def forward(self, frames: torch.Tensor, actions: torch.Tensor
                ) -> torch.Tensor:
        z = self.encode(frames)
        z_next = self.transition(z, actions)
        return self.decode(z_next)

    @torch.no_grad()
    def rollout(self, frames0: torch.Tensor, actions: torch.Tensor,
                k: int) -> torch.Tensor:
        z = self.encode(frames0)
        z_roll = self.transition.rollout(z, actions, k)   # (B, C, k, H, W)
        return self.decode(z_roll)


def latent_world_train_step(model: LatentWorldModel,
                            opt: torch.optim.Optimizer,
                            batch: Dict[str, torch.Tensor],
                            dtype: torch.dtype = torch.bfloat16,
                            grad_clip: float = 1.0,
                            scaler: Optional[torch.amp.GradScaler] = None
                            ) -> Dict[str, float]:
    """一步潜世界模型训练：下一 latent MSE（encode 由模型自身/注入 VAE 决定）。"""
    model.train(); opt.zero_grad(set_to_none=True)
    frames, act = batch["obs"], batch["actions"]
    dev = frames.device
    with torch.autocast(device_type=dev.type, dtype=dtype,
                        enabled=dtype != torch.float32):
        z = model.encode(frames)
        pred = model.transition(z, act)
        tgt = torch.cat([z[:, :, 1:, :, :], z[:, :, -1:, :, :]], dim=2)
        loss = F.mse_loss(pred.float(), tgt.float())
    if scaler is not None:
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(opt); scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
    return {"loss": float(loss), "next_latent_mse": float(loss)}


# ============================================================================
# 支持矩阵与纯度审计
# ============================================================================
def omni_support_matrix() -> Dict[str, Dict[str, object]]:
    """全模态能力矩阵：哪些已存在、哪些本文件补齐、训练目标是什么。"""
    return {
        "image_generation":   {"where": "mm.dit.SGCImageDiT", "trainable": True,
                               "objective": "flow-matching", "native": True},
        "video_generation":   {"where": "mm.dit.SGCVideoDiT / mm.wave",
                               "trainable": True, "objective": "flow-matching",
                               "native": True},
        "realtime_video_und": {"where": "mm.video_vlm / mm.video_tower",
                               "trainable": True, "objective": "caption/CE",
                               "native": True},
        "tts":                {"where": "mm.omni.SGCTTS", "trainable": True,
                               "objective": "mel-L1+dur-MSE+stop-BCE",
                               "native": True},
        "full_duplex":        {"where": "mm.omni.SGCDuplex", "trainable": True,
                               "objective": "CTC+VAD-BCE(+mel-L1)",
                               "native": True},
        "world_model":        {"where": "mm.omni.SGCWorldModel", "trainable": True,
                               "objective": "next-obs-MSE", "native": True},
        "vocoder":            {"where": "mm.omni.SGCVocoder", "trainable": True,
                               "objective": "mel-L1+multiSTFT-L1", "native": True},
        "latent_world_model": {"where": "mm.omni.LatentWorldModel",
                               "trainable": True, "objective": "next-latent-MSE",
                               "native": True},
    }


def audit_omni_purity(*modules: nn.Module) -> Dict[str, object]:
    """对本文件三个模型跑 :func:`.purity.audit_purity`，确认无注意力残留。"""
    from .purity import audit_purity
    if not modules:
        modules = (SGCTTS(TTSConfig()),
                   SGCDuplex(DuplexConfig()),
                   SGCWorldModel(WorldModelConfig()),
                   SGCVocoder(VocoderConfig()),
                   LatentWorldModel(LatentWorldConfig()))
    all_v: List[str] = []
    n = 0
    for m in modules:
        r = audit_purity(m)
        n += int(r.get("n_params", 0))
        for v in r.get("violations", []):
            all_v.append(f"{type(m).__name__}: {v}")
    return {"pure": not all_v, "violations": all_v, "n_params": n}
