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

REQUIRED = ("router", "text-reasoning", "video-understanding",
            "video-generation", "image-generation")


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
    # 一台机器能干多个槽时用它：Loop 既跑 text-reasoning，也独占 video-understanding。
    # 之前"视频理解"单列 Qwen3-VL，等于承认视觉在别人家；现在视觉塔长在 Loop 上，
    # 这个槽就该由 Loop 自己申报，而不是留个空位。
    also: tuple = ()

    def gb(self) -> float:
        if self.resident_gb is not None:
            return self.resident_gb
        return round(self.params_b * 2.0, 1)      # bf16 权重，状态另算（SGC 恒 0.134 GB）


ROSTER: List[Expert] = [
    # ---- 推理主干 + 看视频：同一台（2026-12-03 按用户要求，视觉不再单列专家） ----
    Expert("sensenova-loop-9b", "SenseNova-Loop-9B（SGC 版，原生看视频）", "text-reasoning", 9.41,
           262144, "measured", "Apache-2.0", "sgc",
           strengths="长上下文 262k、O(1) 流式状态、身份可写权重；"
                     "视觉塔（SigLIP-so400m 规格的 SGC 塔 0.543B）已接在同一前向里："
                     "图像 729 token、视频 169 token/帧",
           weakness="中文日常口语偏弱（0.70），需要人格语料补；视频理解能力随视觉塔一起上线后才算真",
           note="本机 857 张量 / 33 视觉张量；每 token 训练 ≈0.42 s。"
                "video-understanding 这个槽由它独占，队里不再有 Qwen3-VL",
           also=("video-understanding",)),

    # ---- 路由前端：Overall-8B（2026-12-03 按用户指定换） ----
    Expert("overall-8b", "Overall-8B（前端专家模型路由）", "router", 8.0,
           0, "planned", "用户指定，许可待核", "hf",
           strengths="路由前端专职：判断该找谁、要不要拆两步；8B 够快",
           weakness="上下文与训练细节未公开，路由阈值要自己标定",
           note="替换掉原来的路由前端；ctx 未知故填 0，不编数字"),

    # ---- 快速 Agent：DaisyRose-27B（2026-12-03 按用户指定，弃用 Qwen3-32B） ----
    Expert("daisyrose-27b", "DaisyRose-27B（快速 Agent）", "text-general", 27.0,
           0, "planned", "用户指定，许可待核", "hf",
           strengths="27B 量级做快速 Agent：日常问答、工具编排、低延迟出第一句",
           weakness="规格未公开（ctx/训练数据/许可都要开机后核实），bf16 约 54 GB",
           note="按用户要求替换 Qwen3-32B；Qwen3-32B 已从队里移除，不再作 fallback"),

    # ---- 人物生成主选：Z-Image-Turbo（2026-12-03 按用户指定融入 MoA） ----
    Expert("z-image-turbo", "Z-Image-Turbo（6B S³-DiT，8 步蒸馏）", "image-generation", 6.0,
           0, "planned", "Apache-2.0", "hf",
           strengths="人物/写实向最强性价比：6B、8 NFE、H800 上亚秒级，16GB 显存可跑；"
                     "中英双语文字渲染准（做海报字卡不返工）",
           weakness="只做文生图，没有内置 inpainting；1024² 封顶",
           note="人物生成主选。走流水线：改词 → 多投 4 张 → 打分选优 → 自纠错，"
                "见 simplcore/pipeline/char_flow.py。权重 Tongyi-MAI/Z-Image-Turbo"),

    # ---- 图像生成（备）：SenseNova-U1.6（2026-12-03 按用户改） ----
    Expert("sensenova-u1_6", "SenseNova-U1.6（统一理解+生成，自带自纠错）", "image-generation", 17.53,
           0, "converted", "Apache-2.0", "sgc",
           strengths="同一个模型既能理解又能出图，自带图像自修正（首稿+原提示再审一轮）",
           weakness="depth=40 / latent 16ch 是反解值，需真权重校准；出图速度未实测",
           note="生图第二台（人物以外的复杂构图/需要图像自修正时用）。它就是队里那台"
                "已换成谱卷积 MoT 的 U1.6（15.88B），不是新加一台。它的自纠错能力已"
                "抽成模型无关的 SelfCorrector，Z-Image/Wan 共用"),
    Expert("qwen-image", "Qwen-Image（20B MMDiT，备选）", "image-generation", 20.0,
           0, "planned", "Apache-2.0", "hf",
           strengths="中文文字渲染稳，做字卡/海报不用返工",
           weakness="20B 出图慢",
           note="降为备选：U1.6 出图不满意或要长中文文案时换它"),

    # ---- 视频生成（必须有）：Wan 2.2 A14B（2026-12-03 二次改，Pika 撤下） ----
    Expert("wan22-a14b", "Wan 2.2 A14B", "video-generation", 14.0,
           0, "planned", "Apache-2.0", "hf",
           strengths="14B 档，权重可自持、可离线、可上谱卷积；不再依赖第三方服务",
           weakness="bf16 约 28 GB，单卡要 4-bit 或分片；长视频需分段",
           note="视频生成主选。替代上一条指定的 Pika H3 Flex（闭源 API，已从队里撤下）"),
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
    return [e for e in ROSTER if e.modality == modality or modality in e.also]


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
    {"drop": "仅 Qwen-Image 出人物", "keep_as_fallback": True, "use": "z-image-turbo",
     "why": "用户 2026-12-03：Z-Image-Turbo 融入 MoA 做人物生成。6B/8 步比 20B 便宜一个量级，"
            "人物写实更稳；Qwen-Image 留作字卡/长中文文案备选"},
    {"drop": "qwen3-32b", "keep_as_fallback": False, "use": "daisyrose-27b",
     "why": "用户 2026-12-03 明确：快速 Agent 用 DaisyRose-27B，不要 Qwen3-32B。"
            "32B 不再留 fallback（省 65.6 GB 的驻留预算）"},
    {"drop": "旧路由前端", "keep_as_fallback": False, "use": "overall-8b",
     "why": "前端专家模型路由统一走 Overall-8B：8B 做路由够快，且与主干解耦，"
            "换专家不用动主干"},
    {"drop": "pika-h3-flex", "keep_as_fallback": False, "use": "wan22-a14b",
     "why": "视频生成改用 Wan 2.2 A14B：权重自持、可离线、可迁到谱卷积，"
            "不再依赖闭源 API（Pika 当日指定、当日撤下）"},
    {"drop": "qwen-image（主选）", "keep_as_fallback": True, "use": "sensenova-u1_6",
     "why": "生图改用 SenseNova-U1.6：理解与生成同一台，自带图像自修正；"
            "Qwen-Image 留作中文长文案的备选"},
]
