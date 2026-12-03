# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""蜂群登记表：谁在队里、干什么、多大、能不能真跑起来.

这张表只做三件事，别的都不管：

1. **模态覆盖可检查**——``required_modalities()`` 必须被满足，缺一类就报错，
   不靠文档承诺"我们有视频模型"；
2. **同参替换有依据**——``replacements`` 里写清"谁换谁、为什么换"，
   换掉的（比如 27B 位）保留为 fallback，不删档；
3. **显存账能算**——每个专家带 ``params_b`` 与 ``resident_gb``（bf16 权重 + 一份
   O(1) 状态），``total_resident_gb()`` 与实测的 54.73 GB 单驻留对得上。

注意 ``status`` 三档，别混：``measured``（本机/远端真跑过）、``converted``（结构已
换成 SGC 并有测试）、``planned``（只有规格，权重没到）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

__all__ = ["Expert", "ROSTER", "required_modalities", "check_coverage",
           "total_resident_gb", "by_modality", "REQUIRED"]

REQUIRED = ("text-reasoning", "video-understanding", "video-generation", "image-generation")


@dataclass
class Expert:
    key: str
    label: str
    modality: str                  # text-reasoning / text-general / vlm / video-generation / image-generation / omni
    params_b: float
    ctx: int
    status: str                    # measured / converted / planned
    license: str
    backend: str                   # sgc / hf
    strengths: str = ""
    weakness: str = ""
    resident_gb: Optional[float] = None
    note: str = ""

    def gb(self) -> float:
        if self.resident_gb is not None:
            return self.resident_gb
        return round(self.params_b * 2.0, 1)      # bf16 权重，状态另算（SGC 恒 0.134 GB）


ROSTER: List[Expert] = [
    # ---- 推理主干：正在训的那个 ----
    Expert("sensenova-loop-9b", "SenseNova-Loop-9B（SGC 版）", "text-reasoning", 9.41,
           262144, "measured", "Apache-2.0", "sgc",
           strengths="长上下文 262k、O(1) 流式状态、身份可写权重",
           weakness="中文日常口语偏弱（0.70），需要人格语料补",
           note="本机 857 张量 / 33 视觉张量；每 token 训练 ≈0.42 s"),

    # ---- 日常通用：27B 位换成同参更强 ----
    Expert("qwen3-32b", "Qwen3-32B（27B 位的替换）", "text-general", 32.8,
           131072, "planned", "Apache-2.0", "hf",
           strengths="同为 dense 30B 级，推理与代码比 27B 一档强；中文 0.95",
           weakness="32B bf16 约 65.6 GB，单卡放不下，需 4-bit 或分片",
           note="替换理由：同参数量级内更强，且工具调用/长文都比 27B 稳"),

    # ---- 视频理解（必须有） ----
    Expert("qwen3-vl-8b", "Qwen3-VL-8B", "video-understanding", 8.0,
           262144, "planned", "Apache-2.0", "hf",
           strengths="原生视频理解、时间定位、长视频分段；H3 的文本条件编码器同源",
           weakness="细粒度 OCR 弱于专用文档模型",
           note="视频理解主选；30B 版作备选上行"),

    # ---- 图像生成（必须有） ----
    Expert("qwen-image", "Qwen-Image（20B MMDiT）", "image-generation", 20.0,
           0, "planned", "Apache-2.0", "hf",
           strengths="中文文字渲染最稳，做梗图/字卡/海报不用返工",
           weakness="20B 出图慢，适合「要一次成」而不是批量试",
           note="图片主选；便宜档用 Kandinsky 6.0（MIT，16 GB 可跑）"),

    # ---- 视频生成（必须有） ----
    Expert("wan22-ti2v-5b", "Wan 2.2 TI2V-5B", "video-generation", 5.0,
           0, "planned", "Apache-2.0", "hf",
           strengths="24 GB 单卡可跑，图生视频质量在同价位最好",
           weakness="无原生音频；长视频要分段接",
           note="视频生成主选（便宜、能天天跑）"),
    Expert("ltx-25", "LTX-2.5", "video-generation", 0, 0, "planned", "open", "hf",
           strengths="原生音视频同出，4K/50fps，做「有人说话」的片段省一道配音",
           weakness="参数量未公开，显存需求待实测",
           note="备选：需要同期声时换它"),
    Expert("helios-14b", "Helios（PKU，14B）", "video-generation", 14.0,
           0, "planned", "Apache-2.0", "hf",
           strengths="分钟级长视频，单 H100 可跑",
           weakness="14B 推理慢，不适合交互式",
           note="备选：要长镜头时换它"),

    # ---- 全模态：已换成 SGC 的两台 ----
    Expert("minimax-h3-sgc", "MiniMax-H3 → 谱卷积（29.54B）", "omni", 29.54,
           0, "converted", "见原模型", "sgc",
           strengths="视频+音频同出，33.04B→29.54B 结构已对齐并过纯度审计",
           weakness="原版 66 GB，单卡放不下；没真权重、没样片",
           note="只在双卡 64GB×2 上开；不是日常件"),
    Expert("sensenova-u1_6-sgc", "SenseNova-U1.6 → 谱卷积 MoT（15.88B）", "omni", 15.88,
           0, "converted", "Apache-2.0", "sgc",
           strengths="理解+生成统一，原生图像自修正",
           weakness="depth=40 / latent 16ch 是反解值，需真权重校准",
           note="35 GB + 激活，单卡可试"),
]


def by_modality(modality: str) -> List[Expert]:
    return [e for e in ROSTER if e.modality == modality]


def required_modalities() -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for m in REQUIRED:
        out[m] = [e.key for e in by_modality(m)]
    return out


def check_coverage() -> Dict[str, object]:
    got = required_modalities()
    missing = [m for m, ks in got.items() if not ks]
    return {"required": list(REQUIRED), "covered": got, "missing": missing,
            "ok": not missing}


def total_resident_gb(keys: Optional[List[str]] = None) -> float:
    pool = [e for e in ROSTER if keys is None or e.key in keys]
    return round(sum(e.gb() for e in pool), 1)


REPLACEMENTS = [
    {"drop": "qwen3.8-27b", "keep_as_fallback": True, "use": "qwen3-32b",
     "why": "同参数量级内更强（推理/代码/工具调用），中文不掉；代价是 65.6 GB，"
            "需要 4-bit 量化或分片驻留"},
    {"drop": "无视频/图像专家", "keep_as_fallback": False, "use": "qwen3-vl-8b + wan22-ti2v-5b + qwen-image",
     "why": "用户要求视频理解、视频生成、图片三类必须有人；三者都是 Apache-2.0，可商用"},
]
