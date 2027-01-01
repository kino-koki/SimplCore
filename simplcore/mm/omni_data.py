# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""全模态数据管线骨架（TTS / 双工 / 世界模型）.

这是“能直接挂真实数据集”的**接口 + 参考实现**，不是占位：每个 Dataset 都给出
明确的样本字段、预处理契约与 collate（变长 padding），可直接被 DataLoader 消费。
但**不内置任何数据集下载**，也不含音频 IO 的硬依赖（torchaudio 可选）：缺依赖时
给出清晰报错而非静默失败。

真实数据落地建议（不在本文件下载）：
* TTS：LibriTTS / AISHELL-3 / 开源中文朗读集 → (音素id, mel, 时长, stop)
* 双工：LibriSpeech + 唤醒词语料 + RIR 混响 → (logmel, ctc标签, vad标签)
* 世界模型：交互轨迹 (obs_t, action_t, obs_{t+1})，或视频+动作标注

mel/波形提取的 ``*_from_audio`` 需要 torchaudio；没有也能用预抽取的 .pt/npy。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import os

import torch
from torch.utils.data import Dataset

__all__ = [
    "TTSDataset", "DuplexDataset", "WorldModelDataset",
    "tts_collate", "duplex_collate", "world_collate",
    "mel_spectrogram_from_audio", "require_torchaudio",
]


def require_torchaudio():
    """延迟导入 torchaudio：缺失时给清晰报错（不静默降级）。"""
    try:
        import torchaudio  # noqa: F401
        return torchaudio
    except Exception as e:  # pragma: no cover - 取决于环境
        raise RuntimeError(
            "音频预处理需要 torchaudio（pip install torchaudio），"
            "或改用预抽取的 mel/波形张量直接构造 Dataset。"
        ) from e


def mel_spectrogram_from_audio(waveform: torch.Tensor, sr: int = 16000,
                               n_mels: int = 80, n_fft: int = 1024,
                               hop: int = 256) -> torch.Tensor:
    """波形 (T,) 或 (1,T) → mel (n_mels, T')。需要 torchaudio。"""
    ta = require_torchaudio()
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    mel_tf = ta.transforms.MelSpectrogram(
        sample_rate=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels)
    mel = mel_tf(waveform)                       # (1, n_mels, T')
    mel = torch.log(mel.clamp(min=1e-5))
    return mel.squeeze(0)


# ----------------------------------------------------------------------------
# TTS：( phonemes, mel, durations, stop )
# ----------------------------------------------------------------------------
class TTSDataset(Dataset):
    """TTS 数据集。

    每个样本是 dict，含：
      * ``phonemes``  : LongTensor (T_ph)        音素/字素 id
      * ``mel``       : FloatTensor (n_mels, T_m) 目标 mel（预抽取或运行时算）
      * ``durations`` : LongTensor (T_ph)        每音素帧数（对齐真值，sum≈T_m）
      * ``stop``      : FloatTensor (T_m)        停止符（末帧区为 1）
    支持从目录读 ``.pt``（每文件一个样本 dict）；或从内存 list[dict] 构造。
    """

    def __init__(self, root: Optional[str] = None,
                 samples: Optional[Sequence[Dict[str, torch.Tensor]]] = None,
                 ext: str = ".pt") -> None:
        self.files: Optional[List[str]] = None
        self.samples = None
        if root is not None:
            self.files = sorted(
                os.path.join(root, f) for f in os.listdir(root)
                if f.endswith(ext))
        else:
            self.samples = list(samples or [])

    def __len__(self) -> int:
        return len(self.files) if self.files is not None else len(self.samples)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        if self.files is not None:
            return torch.load(self.files[i], map_location="cpu")
        return self.samples[i]


def tts_collate(batch: List[Dict[str, torch.Tensor]]
                ) -> Dict[str, torch.Tensor]:
    """变长 padding：phonemes / durations / mel / stop 各自 pad 到批内最大长度。"""
    ph = [b["phonemes"] for b in batch]
    dur = [b["durations"] for b in batch]
    mel = [b["mel"] for b in batch]            # (n_mels, T_m)
    stop = [b.get("stop") for b in batch]
    ph = torch.nn.utils.rnn.pad_sequence(ph, batch_first=True, padding_value=0)
    dur = torch.nn.utils.rnn.pad_sequence(dur, batch_first=True, padding_value=0)
    Tm = max(m.shape[1] for m in mel)
    nmels = mel[0].shape[0]
    mel_pad = torch.zeros(len(batch), nmels, Tm)
    stop_pad = torch.zeros(len(batch), Tm)
    for j, m in enumerate(mel):
        mel_pad[j, :, :m.shape[1]] = m
        if stop[j] is not None:
            stop_pad[j, :stop[j].shape[0]] = stop[j]
    return {"phonemes": ph, "durations": dur, "mel": mel_pad, "stop": stop_pad}


# ----------------------------------------------------------------------------
# 双工：( audio[logmel], asr_targets, vad )
# ----------------------------------------------------------------------------
class DuplexDataset(Dataset):
    """全双工数据集：音频 logmel + CTC 标签 + VAD 帧标签（+ 可选 talk 侧）。"""

    def __init__(self, samples: Sequence[Dict[str, torch.Tensor]]) -> None:
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        return self.samples[i]


def duplex_collate(batch: List[Dict[str, torch.Tensor]]
                   ) -> Dict[str, torch.Tensor]:
    audio = [b["audio"] for b in batch]                 # (n_mel, T)
    Ta = max(a.shape[1] for a in audio)
    nmel = audio[0].shape[0]
    audio_pad = torch.zeros(len(batch), nmel, Ta)
    for j, a in enumerate(audio):
        audio_pad[j, :, :a.shape[1]] = a
    out: Dict[str, torch.Tensor] = {"audio": audio_pad}
    if "asr_targets" in batch[0]:
        out["asr_targets"] = torch.nn.utils.rnn.pad_sequence(
            [b["asr_targets"] for b in batch], batch_first=True, padding_value=0)
    if "vad" in batch[0]:
        vad = [b["vad"] for b in batch]
        vad_pad = torch.zeros(len(batch), Ta)
        for j, v in enumerate(vad):
            vad_pad[j, :v.shape[0]] = v
        out["vad"] = vad_pad
    if "talk_mel" in batch[0]:
        tm = [b["talk_mel"] for b in batch]
        Tt = max(t.shape[1] for t in tm)
        tp = torch.zeros(len(batch), tm[0].shape[0], Tt)
        for j, t in enumerate(tm):
            tp[j, :, :t.shape[1]] = t
        out["talk_mel"] = tp
    if "phonemes" in batch[0]:
        out["phonemes"] = torch.nn.utils.rnn.pad_sequence(
            [b["phonemes"] for b in batch], batch_first=True, padding_value=0)
        out["durations"] = torch.nn.utils.rnn.pad_sequence(
            [b["durations"] for b in batch], batch_first=True, padding_value=0)
    return out


# ----------------------------------------------------------------------------
# 世界模型：( obs[C,T,H,W], actions[T,A] )  —— 注意 obs 通道在前，T 在第 1 维
# ----------------------------------------------------------------------------
class WorldModelDataset(Dataset):
    """世界模型数据集：观测序列 + 动作序列。样本 dict 含：
    ``obs`` (C,T,H,W)、``actions`` (T, A)。轨迹可来自交互或视频+动作标注。"""

    def __init__(self, samples: Sequence[Dict[str, torch.Tensor]]) -> None:
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        return self.samples[i]


def world_collate(batch: List[Dict[str, torch.Tensor]]
                  ) -> Dict[str, torch.Tensor]:
    """世界模型要求批内 (T,H,W) 一致（等长裁剪/缩放由数据集保证）。"""
    obs = torch.stack([b["obs"] for b in batch], dim=0)          # (B,C,T,H,W)
    act = torch.stack([b["actions"] for b in batch], dim=0)      # (B,T,A)
    return {"obs": obs, "actions": act}
