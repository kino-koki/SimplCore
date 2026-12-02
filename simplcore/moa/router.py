# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""能力路由：把请求的特征拆成可打印的"需求向量"，再按专家能力打分.

为什么不用一个训练好的小分类器：路由错了要能解释、要能改。这里每条
特征都是**可枚举的规则**（正则/长度/中文占比），决策过程能把每一项分值
打出来；出现误派时改一条规则即可，不需要重训。

MoA 的用法分两档：

* ``single``：一个专家直接答（日常问答、写作、翻译）；
* ``draft_verify``：推理专家出稿 → 通用专家复核改写（复杂推理、长链任务）。
  第二档不是"两个模型都答一遍"——那是浪费；复核只针对草稿里的**具体结论**
  做一致性检查与表达修正。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .registry import ExpertRegistry, ExpertSpec

__all__ = ["extract_needs", "RoutingPolicy", "RouteDecision"]

_CODING = re.compile(r"```|def |class |import |报错|traceback|\bbug\b|编译|正则", re.I)
_MATH = re.compile(r"\\(?:frac|sum|int|sqrt|lim)|∫|∑|√|方程|导数|积分|概率|矩阵|证明|求导|极限")
_REASON = re.compile(r"为什么|推导|证明|步骤|多步|分析|规划|设计|权衡|比较|归因|拆解|"
                     r"step by step|chain of thought", re.I)
_TOOL = re.compile(r"调用|工具|搜索一下|查一下|跑一下|执行|API", re.I)
_WRITE = re.compile(r"写一篇|文案|润色|改写|邮件|标题|脚本|README", re.I)
_MM = re.compile(r"图片|图像|视频|音频|帧|分辨率|图生|文生图")


def extract_needs(text: str, has_image: bool = False,
                  has_video: bool = False, token_estimate: Optional[int] = None
                  ) -> Dict[str, float]:
    """请求 → 需求向量（0~1；不做归一化到总和为 1，缺项就是 0）。"""
    n = token_estimate if token_estimate is not None else max(1, len(text) // 2)
    zh = sum(1 for c in text if "\u4e00" <= c <= "\u9fff") / max(1, len(text))
    needs = {
        "reasoning": 1.0 if _REASON.search(text) else 0.0,
        "math": 1.0 if _MATH.search(text) else 0.0,
        "code": 1.0 if _CODING.search(text) else 0.0,
        "tool": 1.0 if _TOOL.search(text) else 0.0,
        "writing": 1.0 if _WRITE.search(text) else 0.0,
        "zh": zh,
        "longctx": min(1.0, n / 32768.0),
        "multimodal": 1.0 if (has_image or has_video or _MM.search(text)) else 0.0,
    }
    return needs


@dataclass
class RouteDecision:
    needs: Dict[str, float]
    primary: Optional[ExpertSpec]
    secondary: Optional[ExpertSpec]
    mode: str                      # single / draft_verify
    reasons: List[str] = field(default_factory=list)
    scores: Dict[str, float] = field(default_factory=dict)

    def describe(self) -> str:
        hot = ", ".join(f"{k}={v:.2f}" for k, v in self.needs.items() if v > 0.05)
        return (f"mode={self.mode} primary={getattr(self.primary, 'name', None)} "
                f"secondary={getattr(self.secondary, 'name', None)} needs=[{hot}] "
                f"scores={ {k: round(v, 3) for k, v in self.scores.items()} }")


class RoutingPolicy:
    """按需求向量在注册表里选专家，并决定是单专家还是"出稿+复核"。

    Args:
        cost_lambda: 成本惩罚系数（越大越省）。
        complexity_threshold: ``reasoning + math + 0.5*longctx`` 超过它就走复核。
    """

    def __init__(self, cost_lambda: float = 0.3,
                 complexity_threshold: float = 1.2) -> None:
        self.cost_lambda = float(cost_lambda)
        self.complexity_threshold = float(complexity_threshold)

    def route(self, needs: Dict[str, float], registry: ExpertRegistry,
              token_estimate: int = 0) -> RouteDecision:
        reasons: List[str] = []
        candidates: List[ExpertSpec] = []
        for spec in registry.all():
            if token_estimate and token_estimate > spec.max_ctx:
                reasons.append(f"skip {spec.name}: ctx {token_estimate} > {spec.max_ctx}")
                continue
            if needs.get("multimodal", 0) > 0 and spec.capabilities.get("multimodal", 0) <= 0:
                reasons.append(f"skip {spec.name}: no multimodal capability (declared 0)")
                continue
            candidates.append(spec)
        if not candidates:
            return RouteDecision(needs, None, None, "single",
                                 reasons + ["no expert satisfies hard constraints"], {})

        scores = {s.name: s.score(needs, self.cost_lambda) for s in candidates}
        ordered = sorted(candidates, key=lambda s: (-scores[s.name], s.priority, s.name))
        complexity = (needs.get("reasoning", 0) + needs.get("math", 0)
                      + 0.5 * needs.get("longctx", 0))
        primary = ordered[0]
        mode = "single"
        secondary: Optional[ExpertSpec] = None
        if complexity >= self.complexity_threshold and len(ordered) > 1:
            # 复核者优先选 role=general 的（表达/一致性检查强），否则取次优
            general = [s for s in ordered[1:] if s.role == "general"]
            secondary = general[0] if general else ordered[1]
            mode = "draft_verify"
            reasons.append(f"complexity {complexity:.2f} >= {self.complexity_threshold}"
                           f" -> {primary.name} drafts, {secondary.name} verifies")
        else:
            reasons.append(f"complexity {complexity:.2f} -> single expert {primary.name}")
        return RouteDecision(needs, primary, secondary, mode, reasons, scores)
