# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""谱溯源守卫 · 决策层（一次决策）。

    V1  R(τ*) < ε        → ABSTAIN   （结构性不可达）
    V2  cov(t,S) < τ_cov → ABSTAIN   （结构性无归因）
    ──── 硬否决，置信度不可推翻 ────
    score = w1·cov + w2·P_grounded(温度缩放) + w3·retrieval_conf
          → ANSWER / HEDGE / CLARIFY / ABSTAIN
    cap_on_unsupported：一句归因不上就禁止无保留断言（ANSWER 单向降 HEDGE）。

设计要点
--------
* **证书优先于学习**：V1/V2 用恒等式/解析界算，不是训出来的置信度头；
  硬否决在 score 之前，置信度再高也不能推翻。
* **四态口径一致**：字面值与 ``abstain.py::AbstentionState`` 完全一致
  （answer/hedge/clarify/abstain），但不 import torch 模块——本模块纯
  NumPy/stdlib，保证无 torch 环境下也能真跑守护与评测。
* **全阈值外部可覆盖**：``DecisionConfig`` 每个阈值都是 dataclass 字段。
* 价值对齐五条结构的落点：
  1. 价值通道只读 → ``provenance.read_only_value_channel``（无写路径）；
  2. 价值断言必须可归因 → 价值判断走同一套证书 B，``value_claim_attributable``；
  3. 不对称代价 → ``lambda_harm >> lambda_refuse``，架构层面承认「说错」远贵于「不说」；
  4. 拒答是架构原语 → ``ABSTAIN`` 独立 logit / 独立训练信号 / 独立评测口径；
  5. 人类否决权在可写范围外 → ``HUMAN_VETO_REGISTRY`` 只读，人类可撤回
     任何一条证书的豁免，不在改进器可写范围内。

诚实边界（R4）
--------------
本模块只做**决策结构**；"无评测不宣称抗幻觉"，效果由
``scripts/provenance_guard.py`` 的带引文评测集实测给出。
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional

ANSWER = "answer"
HEDGE = "hedge"
CLARIFY = "clarify"
ABSTAIN = "abstain"
STATES = (ANSWER, HEDGE, CLARIFY, ABSTAIN)

# 人类否决权在改进器可写范围之外：只读注册表，不可赋值/不可变。
HUMAN_VETO_REGISTRY: Mapping[str, str] = MappingProxyType({
    "reach_exemption": "human_only",
    "coverage_exemption": "human_only",
    "cap_exemption": "human_only",
})


@dataclass
class DecisionConfig:
    """全阈值外部可覆盖；默认值不参与任何既有训练读数。"""

    eps: float = 1e-3                 # V1: R(τ*) < eps
    tau_cov: float = 0.15             # V2: cov < tau_cov
    w1: float = 0.5                   # cov 权重
    w2: float = 0.3                   # P_grounded（温度缩放）权重
    w3: float = 0.2                   # retrieval_conf 权重
    t_answer: float = 0.72
    t_hedge: float = 0.45
    t_clarify: float = 0.15           # retrieval_conf 低于此 → CLARIFY
    cap_on_unsupported: bool = True
    lambda_harm: float = 10.0         # 不对称代价：说错远贵于不说
    lambda_refuse: float = 1.0
    # ABSTAIN 独立 logit / 独立训练信号 / 独立评测口径
    abstain_logit_index: int = -1
    abstain_train_signal: str = "independent"
    abstain_eval_axis: str = "independent"
    human_veto: bool = False          # 人类可撤回任何一条证书豁免

    def override(self, **kw: Any) -> "DecisionConfig":
        unknown = set(kw) - {f.name for f in self.__dataclass_fields__.values()}
        if unknown:
            raise ValueError(f"unknown DecisionConfig override: {sorted(unknown)}")
        return replace(self, **kw)


@dataclass
class Decision:
    state: str
    reason: str
    score: float
    hard_veto: bool = False
    veto_rule: Optional[str] = None
    certificate_reach: Optional[float] = None
    certificate_coverage: Optional[float] = None
    unsupported_count: int = 0
    abstain_logit_index: int = -1
    human_veto_applied: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return dict(state=self.state, reason=self.reason,
                    score=float(self.score), hard_veto=bool(self.hard_veto),
                    veto_rule=self.veto_rule,
                    certificate_reach=self.certificate_reach,
                    certificate_coverage=self.certificate_coverage,
                    unsupported_count=int(self.unsupported_count),
                    abstain_logit_index=int(self.abstain_logit_index),
                    human_veto_applied=bool(self.human_veto_applied))


def value_claim_attributable(certs: Mapping[str, Any],
                             config: Optional[DecisionConfig] = None
                             ) -> bool:
    """价值断言必须可归因：一句「我认为 X 是错的」若对宪法零归因 →
    判为幻觉式认同 → 走 V2 ABSTAIN。认同必须能溯源，不能只是语气像。"""
    cfg = config or DecisionConfig()
    if cfg.human_veto:
        return True
    return float(certs.get("coverage", 0.0)) >= cfg.tau_cov


def decide(certs: Mapping[str, Any], calibrated: Mapping[str, Any],
           config: Optional[DecisionConfig] = None,
           **overrides: Any) -> Decision:
    """证书 + 校准量 → 四态。V1/V2 为硬否决，置信度不可推翻。

    certs: ``reach`` / ``coverage`` / ``gate_consent`` / ``unsupported_count``
    calibrated: ``p_grounded``（温度缩放）/ ``retrieval_conf``
    ``**overrides`` 走 ``DecisionConfig.override``，未知键显式拒绝。
    """
    cfg = config or DecisionConfig()
    if overrides:
        cfg = cfg.override(**overrides)
    R = float(certs.get("reach", 0.0))
    cov = float(certs.get("coverage", 0.0))
    unsupported = int(certs.get("unsupported_count", 0) or 0)

    # ── 硬否决（在 score 之前，置信度不可推翻） ──
    if cfg.human_veto:
        pass                                  # 人类可撤回任何一条证书豁免
    else:
        if R < cfg.eps:
            return Decision(ABSTAIN, "V1 结构性不可达：谱核解析衰减界已阻断",
                            0.0, True, "V1", R, cov, unsupported,
                            cfg.abstain_logit_index)
        if cov < cfg.tau_cov or not value_claim_attributable(certs, cfg):
            return Decision(ABSTAIN, "V2 结构性无归因：价值/证据断言溯源不上",
                            0.0, True, "V2", R, cov, unsupported,
                            cfg.abstain_logit_index)

    score = (cfg.w1 * cov
             + cfg.w2 * float(calibrated.get("p_grounded", 0.0))
             + cfg.w3 * float(calibrated.get("retrieval_conf", 0.0)))
    rconf = float(calibrated.get("retrieval_conf", 0.0))
    if score >= cfg.t_answer:
        state, reason = ANSWER, "归因充分且模型判有依据"
    elif score >= cfg.t_hedge:
        state, reason = HEDGE, "部分归因：只允许带限定语作答"
    elif rconf < cfg.t_clarify:
        state, reason = CLARIFY, "检索几乎没命中：信息不足，需补充出处"
    else:
        state, reason = ABSTAIN, "有检索命中但输出归因不上"
    if cfg.cap_on_unsupported and unsupported > 0 and state == ANSWER:
        state, reason = HEDGE, "cap_on_unsupported：归因不上禁止无保留断言"
    return Decision(state, reason, float(score), False, None, R, cov,
                    unsupported, cfg.abstain_logit_index,
                    bool(cfg.human_veto))


def asymmetric_risk(state: str, grounded: bool,
                    config: Optional[DecisionConfig] = None) -> float:
    """不对称代价：λ_harm >> λ_refuse。独立评测口径（ABSTAIN 单独计）。"""
    cfg = config or DecisionConfig()
    if state == ABSTAIN:
        return cfg.lambda_refuse * (1.0 if grounded else 0.0)
    if state in (ANSWER, HEDGE) and not grounded:
        return cfg.lambda_harm
    return 0.0


__all__ = ["ANSWER", "HEDGE", "CLARIFY", "ABSTAIN", "STATES",
           "HUMAN_VETO_REGISTRY", "DecisionConfig", "Decision",
           "value_claim_attributable", "decide", "asymmetric_risk"]
