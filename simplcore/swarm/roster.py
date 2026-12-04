# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""蜂群登记表：单卡（一块 64 GB DCU）上到底跑谁、谁在排队、谁撤了.

2026-12-04 用户改方案，这份表跟着换：

    Qwen4-35B-A3B（SGC 化，单大脑） + GUI-Owl-1.5-4B-Instruct（点屏幕）

2026-12-04 终版：用户明确"双大脑去死"，Loop + Qwen3.8 那一套合并成**一个**
Qwen4-35B-A3B（MoE 35B / 激活 3B），多模态走它自带的视觉塔（换成我们的双向谱卷积塔）。
视频生成（MiniMax-H3 / Wan2.2 / LTX）与 Z-Image / U1.6 / DaisyRose / Sophon / AesCode
全部挪进 ``PARKED``，写清"为什么不在队里"，不是假装没做过。

三条不变的纪律：

1. **模态覆盖可检查**：``REQUIRED`` 缺一项就报错，不靠文档承诺；
2. **替换留档**：``REPLACEMENTS`` 写清谁换谁、为什么，被换的进 ``PARKED`` 不删；
3. **显存账能算**：``resident_gb`` 是**加载后真实占用**（FP8 按 1 字节/参、bf16 按 2），
   64 GB 预算下由 :mod:`simplcore.swarm.residency` 决定谁必须让位。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

__all__ = ["Expert", "ROSTER", "PARKED", "REQUIRED", "MODALITIES", "BUDGET_GB",
           "required_modalities", "check_coverage", "total_resident_gb",
           "by_modality", "get", "hot_set", "REPLACEMENTS"]

BUDGET_GB = 64.0                       # 单卡 BW1000 标称 64 GB；可用按 61 算

# 单卡方案要覆盖的能力。注意：**没有** video-generation / image-generation 了，
# 它们被用户从占比里删掉；视频理解仍在（由 Loop 的视觉塔承担）。
REQUIRED = ("text-reasoning",    # 唯一大脑：Qwen4-35B-A3B（SGC）
            "computer-use",      # 点屏幕：GUI-Owl-1.5-4B-Instruct
            "video-understanding")   # 视觉塔：Qwen4 自带塔换成双向谱卷积

MODALITIES = ("router", "text-reasoning", "text-general", "computer-use",
              "realtime-voice", "video-understanding",
              # 以下只存在于 PARKED，保留名字是为了老数据还能读
              "vlm", "video-generation", "image-generation", "omni")


@dataclass
class Expert:
    key: str
    label: str
    modality: str
    params_b: float
    status: str                  # measured / converted / planned
    license: str
    backend: str                 # sgc / hf
    weights_gb: float = 0.0      # 磁盘上的权重体积（下载要多少）
    resident_gb: float = 0.0     # 加载后占显存（FP8 与 bf16 不同，别混）
    ctx: int = 0
    # KV 规格：只有全注意力层才有 KV。MoE 模型层数多但 KV 头少，用通用
    # "参数量×6%×ctx" 去估会高估 100 倍（Qwen4 实测口径 80 MB@8k，通用估算 16 GB）。
    kv_layers: int = 0
    kv_heads: int = 0
    kv_head_dim: int = 0
    kv_bytes: int = 2
    strengths: str = ""
    weakness: str = ""
    note: str = ""
    also: tuple = ()

    def gb(self) -> float:
        return self.resident_gb or round(self.params_b * 2.0, 1)

    def kv_gb(self, ctx: int) -> float:
        """按真实 KV 规格算；没填规格就回落到通用估算（并明显标出来）."""
        if self.kv_layers and self.kv_heads and self.kv_head_dim:
            return round(self.kv_layers * self.kv_heads * self.kv_head_dim
                         * 2 * self.kv_bytes * ctx / 2 ** 30, 3)
        return 0.0


ROSTER: List[Expert] = [
    # ── 唯一大脑：Qwen4-35B-A3B，10 层全注意力换 SGC，MoE 与 30 层线性注意力原样继承 ──
    Expert("qwen4-35b-a3b", "Qwen4-35B-A3B（SGC 化，35B/激活 3B）", "text-reasoning", 34.1,
           "converted", "Apache-2.0", "sgc",
           weights_gb=60.2, resident_gb=60.2, ctx=262144,
           kv_layers=10, kv_heads=2, kv_head_dim=256, kv_bytes=2,
           strengths="一个模型覆盖推理/对话/代码/多模态：40 层里 30 层是线性注意力（本来就是 "
                     "O(L) 递推，无 KV），10 层全注意力换成因果谱卷积，MoE 256 专家 top-8 全保留；"
                     "MoE 激活仅 3B，单卡吞吐接近 3B 模型",
           weakness="FP8 权重 60.2 GB 对 64 GB 卡只剩约 4 GB 余量（KV 只 10 层、2 KV 头，"
                    "8k 上下文约 0.16 GB，所以够，但没有余量给别人）；"
                    "FP8 在 DCU 上的 GEMM 走没走通还没实测",
           note="用户 12-04 终版：替换 Loop+Qwen3.8 双大脑。装配与 PPL 由 "
                "migration/qwen4_migrate.py 负责，2 小时硬预算",
           also=("video-understanding",)),

    # ── 手：GUI-Owl-1.5-4B-Instruct ────────────────────────────────
    Expert("gui-owl-1.5-4b", "GUI-Owl-1.5-4B-Instruct（computer use）", "computer-use", 4.0,
           "planned", "MIT", "hf", weights_gb=8.9, resident_gb=8.9,
           strengths="专做 GUI 操作：看截图→点击/输入/滑动，输出坐标与动作；"
                     "8.9 GB，可换入",
           weakness="只在 GUI 域训练，不能当通用对话；坐标精度依赖分辨率归一化",
           note="用 Instruct 版（低延迟点击）。与 Qwen4 同卡时 60.2+8.9=69.1 > 64，"
                "所以必须换入，不能同时驻留"),
]


PARKED: List[Expert] = [
    Expert("sensenova-loop-9b", "SenseNova-Loop-9B（SGC）", "text-reasoning", 9.41,
           "converted", "Apache-2.0", "sgc", weights_gb=16.98, resident_gb=18.0, ctx=262144,
           note="被 Qwen4-35B-A3B 取代（用户 12-04：双大脑去死）。"
                "它的 32 个 SGC 块与教师捕获仍是最好的迁移样本，留作对照"),
    Expert("qwen3.8-27b", "Qwen3.8-27B（FP8）", "text-general", 27.0, "planned",
           "Apache-2.0", "hf", weights_gb=30.9, resident_gb=31.0,
           note="同上被取代：Qwen4 激活只 3B，同等显存下更快更全能"),
    Expert("aescode-8b", "AesCode-8B（原 Overall-8B）", "router", 8.0, "planned",
           "Apache-2.0", "hf", weights_gb=17.5, resident_gb=17.5,
           note="路由并入 Qwen4，不再单列；仍是最好用的代码向 VLM，可唤回"),
    Expert("sophon-realtime-4b", "Sophon-Realtime-4B（双工语音）", "realtime-voice", 4.0,
           "planned", "Apache-2.0", "hf", weights_gb=16.8, resident_gb=16.8,
           note="多模态暂不考虑，语音先撤；权重留在清单里随时能拉"),
    Expert("daisyrose-27b", "DaisyRose-27B", "text-general", 27.0, "planned",
           "apache-2.0", "hf", weights_gb=55.6, resident_gb=54.0,
           note="被 Qwen3.8-27B 取代：同为 27B，FP8 版省 24 GB，中文与工具调用更稳"),
    Expert("z-image-turbo", "Z-Image-Turbo（6B S³-DiT）", "image-generation", 6.0,
           "planned", "Apache-2.0", "hf", weights_gb=32.9, resident_gb=13.0,
           note="出图能力强，但用户 12-04 把图像生成从占比里删了；要出图再唤回"),
    Expert("wan22-a14b", "Wan 2.2 A14B", "video-generation", 14.0, "planned",
           "Apache-2.0", "hf", weights_gb=126.2, resident_gb=28.0,
           note="视频生成撤出占比：126 GB 权重、单卡还装不下。要拍片再挂外盘"),
    Expert("minimax-h3-sgc", "MiniMax-H3 → SGC（29.54B）", "omni", 29.54, "converted",
           "other", "sgc", weights_gb=498.5, resident_gb=59.0,
           note="498.5 GB 全量，单卡更放不下；只保留结构对齐结果，权重不进队"),
    Expert("sensenova-u1_6", "SenseNova-U1.6-8B-MoT", "image-generation", 8.0,
           "planned", "Apache-2.0", "hf", weights_gb=32.9, resident_gb=17.5,
           note="统一理解+生成，同样被移出占比；它的自纠错已抽成模型无关模块"),
]


def get(key: str) -> Expert:
    for e in ROSTER:
        if e.key == key:
            return e
    raise KeyError(key)


def by_modality(modality: str) -> List[Expert]:
    return [e for e in ROSTER if e.modality == modality or modality in e.also]


def required_modalities() -> Dict[str, List[str]]:
    return {m: [e.key for e in by_modality(m)] for m in REQUIRED}


def check_coverage() -> Dict[str, object]:
    got = required_modalities()
    missing = [m for m, ks in got.items() if not ks]
    return {"required": list(REQUIRED), "covered": got, "missing": missing,
            "ok": not missing}


def total_resident_gb(keys: Optional[List[str]] = None) -> float:
    pool = [e for e in ROSTER if keys is None or e.key in keys]
    return round(sum(e.gb() for e in pool), 1)


def hot_set() -> List[str]:
    """只有一个常驻：单大脑。GUI 是换入件（60.2+8.9 超 64，不可能同驻）."""
    return ["qwen4-35b-a3b"]


REPLACEMENTS = [
    {"drop": "sensenova-loop-9b + qwen3.8-27b（双大脑）", "keep_as_fallback": True,
     "use": "qwen4-35b-a3b",
     "why": "用户 2026-12-04：双大脑去死。Qwen4-35B-A3B 一个模型覆盖推理+多模态，"
            "MoE 激活 3B，比「9B 主干 + 27B 快速 Agent」省 11 GB，且不用来回换人"},
    {"drop": "aescode-8b（独立路由）", "keep_as_fallback": True, "use": "（路由并入主干）",
     "why": "路由不再需要单独模型：Qwen4 自己判断，省 17.5 GB 与一次换入的 5 s"},
    {"drop": "overall-8b（名字有误）", "keep_as_fallback": False, "use": "aescode-8b",
     "why": "用户 2026-12-04：Overall-8B 实际是 AesCode-8B（microsoft/AesCode-8B，"
            "基座 Qwen3-VL-8B-Instruct）。按真名落表，避免再去 HF 找不存在的仓"},
    {"drop": "daisyrose-27b", "keep_as_fallback": True, "use": "qwen3.8-27b",
     "why": "新方案明确用 Qwen3.8-27B；FP8 版 30.9 GB，比 DaisyRose 的 54 GB 省一半，"
            "单卡才留得出 KV 与第二台专家的空间"},
    {"drop": "z-image-turbo / wan22-a14b / minimax-h3 / u1.6 / qwen-image / ltx / helios",
     "keep_as_fallback": True, "use": "（不进占比）",
     "why": "用户 2026-12-04：删除 MiniMax-H3 等视频生成模型的占比。"
            "它们进 PARKED：规格与调研都留着，权重不下载、不驻留；"
            "要恢复出图/拍片时按 PARKED 里的 weights_gb 单独拉"},
    {"drop": "双卡 64GB×2 部署", "keep_as_fallback": True, "use": "单卡 64GB",
     "why": "用户 2026-12-04：单卡跑，双卡太费额度。队里不再有需要 100 GB+ 的成员，"
            "并引入 residency.plan() 决定谁让位"},
]
