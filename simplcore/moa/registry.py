# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""专家注册表：MoA 里的每个模型都要先登记"能干什么、贵多少、能吃多长".

设计原则（与 9B 迁移的纪律一致）：**能力必须可核对**。这里的 ``capabilities``
是 0~1 的显式分值，不是"大概很擅长"，路由决策可以逐项打印出来给人看，
而不是黑箱打分。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

__all__ = ["ExpertSpec", "ExpertResult", "ExpertRegistry", "default_registry",
           "swarm_registry"]


@dataclass
class ExpertSpec:
    """一个可路由的专家模型。"""
    name: str
    role: str                       # reasoning / general / tool / vision
    params_b: float = 0.0
    max_ctx: int = 32768
    capabilities: Dict[str, float] = field(default_factory=dict)
    cost_per_1k: float = 1.0        # 相对成本（1.0 = 基准）
    latency_ms: float = 0.0
    backend: str = "sgc"            # sgc / hf / api
    priority: int = 0               # 同分时的确定性次序（越小越先）

    def score(self, need: Dict[str, float], cost_lambda: float = 0.3) -> float:
        """能力匹配分 - 成本惩罚。缺失的能力项按 0 计（不猜）。"""
        match = sum(need.get(k, 0.0) * v for k, v in self.capabilities.items())
        return match - cost_lambda * self.cost_per_1k


@dataclass
class ExpertResult:
    """一次专家调用的结果。``state`` 是该专家独占的流式状态（不与其他专家共享）。"""
    expert: str
    text: str
    tokens: int = 0
    latency_ms: float = 0.0
    confidence: float = 0.5
    state: Optional[object] = None
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.text)


class ExpertRegistry:
    """专家集合 + 名字解析；同分排序用 ``priority``，保证路由可复现。"""

    def __init__(self) -> None:
        self._items: Dict[str, ExpertSpec] = {}

    def add(self, spec: ExpertSpec) -> "ExpertRegistry":
        if spec.name in self._items:
            raise ValueError(f"duplicate expert {spec.name!r}")
        self._items[spec.name] = spec
        return self

    def get(self, name: str) -> ExpertSpec:
        return self._items[name]

    def all(self) -> List[ExpertSpec]:
        return sorted(self._items.values(), key=lambda s: (s.priority, s.name))

    def by_role(self, role: str) -> List[ExpertSpec]:
        return [s for s in self.all() if s.role == role]

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, name: object) -> bool:
        return name in self._items


def default_registry() -> ExpertRegistry:
    """默认两专家配置：复杂推理走 SenseNova-Loop，日常走 Qwen3.8-27B。

    分值来源说明（不吹）：Loop-9B 的 "longctx / reasoning / tool" 分高，是因为
    它是 loop 56 次访问 + 超长上下文的结构；27B 的 "zh / general / writing"
    分高，是参数量与训练数据面决定的。两者都**没有**多模态分 —— 视觉塔
    尚未迁进 SGC 主干，这条必须显式写 0，否则路由会把图像请求派给看不见的专家。
    """
    return (ExpertRegistry()
            .add(ExpertSpec(
                name="sensenova-loop-9b", role="reasoning", params_b=9.41,
                max_ctx=262144, cost_per_1k=1.4, latency_ms=900, priority=0,
                capabilities={"reasoning": 0.95, "longctx": 0.95, "math": 0.8,
                              "code": 0.7, "tool": 0.85, "zh": 0.7,
                              "multimodal": 0.0}))
            .add(ExpertSpec(
                name="qwen3.8-27b", role="general", params_b=27.0,
                max_ctx=131072, cost_per_1k=1.0, latency_ms=500, priority=1,
                capabilities={"reasoning": 0.6, "longctx": 0.6, "math": 0.65,
                              "code": 0.75, "tool": 0.5, "zh": 0.95,
                              "writing": 0.9, "multimodal": 0.0})))


def swarm_registry() -> ExpertRegistry:
    """三模型蜂群配置（Loop-9B 推理 / Qwen3.8-27B 通用 / WeMM-Video-9B 视觉）.

    与 ``default_registry`` 的区别只有一条：多一个真正的视觉专家。视觉分
    必须写实数——WeMM 是多模态理解模型，所以 ``multimodal=0.9``、``vision=0.9``；
    另外两个仍然显式 0，否则路由会把图像请求派给"看不见"的模型。这是硬约束，
    不是打分偏好（见 ``router_eval`` 的 veto 检查）。
    """
    return (default_registry()
            .add(ExpertSpec(
                name="wemm-video-9b", role="vision", params_b=9.0,
                max_ctx=65536, cost_per_1k=1.2, latency_ms=700, priority=2,
                capabilities={"multimodal": 0.9, "video": 0.9, "reasoning": 0.55,
                              "longctx": 0.4, "zh": 0.6, "writing": 0.4})))


# 预置别名：用户口语里的 "Qwen3.8" / "loop" 都能解析
ALIASES = {
    "qwen3.8": "qwen3.8-27b",
    "qwen3.8-27b": "qwen3.8-27b",
    "loop": "sensenova-loop-9b",
    "sensenova-loop": "sensenova-loop-9b",
    "青小团": "sensenova-loop-9b",
    "wemm": "wemm-video-9b",
    "wemm-video": "wemm-video-9b",
    "视觉": "wemm-video-9b",
}


def resolve(name: str, registry: ExpertRegistry) -> ExpertSpec:
    key = ALIASES.get(name.strip().lower(), name.strip())
    if key not in registry:
        raise KeyError(f"unknown expert {name!r} (resolved {key!r})")
    return registry.get(key)
