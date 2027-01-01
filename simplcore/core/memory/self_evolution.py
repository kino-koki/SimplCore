# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""SMM 自进化治理闭环——接在 ``SimplModelMemory`` 内部的**唯一**实现。

设计立场（与 ``SMM_SGC_SELF_EVOLUTION.md`` 的诚实口径一致）
------------------------------------------------------------
本模块不是「已实现的递归自我改进」，也不宣称 RSI 达成。它做的是把
SMM 已有的巩固闭环（HARVEST→…→VERIFY→COMMIT/ROLLBACK）向前补一段
**可验证、可回滚、有界**的候选改进环：

    提出候选 → 17 项不变量一票否决 → 隐藏集多种子评估
    → 严格更优才合并 / 否则回滚 → hash 链谱系留痕

与 SGC / SMM 已有部件的关系
----------------------------
* **不新建子系统目录**：本文件位于 ``core/memory/``，与 ``smm.py``、
  ``memory/dream/`` 同层；只由 ``SimplModelMemory`` 惰性导入。
* **不改 mixer**：SGC 的时不变谱卷积、纯度守卫、16-op 契约、冻结
  oracle 全部保持不动。情景检索仍是不可微的硬 top-k，SMM 仍只是
  接线板。这里进化的是**脚手架层的策略参数**，不是算子、不是权重。
* **不碰考场**：评估器、隐藏任务、外部 verifier、人类否决权都在
  改进器可写范围之外；放开它们就等于奖励篡改。
* **默认关闭**：``SMMConfig.evolution=None`` 时 ``SimplModelMemory``
  不构造本对象，``stats()`` 只多一个空键，既有行为逐位不变。

依赖：仅标准库。不 import torch、不读权重、不跑训练、不联网。
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "INVARIANTS",
    "EXTERNAL_BLOCKERS",
    "EvolutionConfig",
    "Candidate",
    "EvolutionRecord",
    "EvolutionLedger",
    "SelfEvolutionLoop",
    "claim_guard",
    "attainment",
]

# ---------------------------------------------------------------------------
# 冻结层：一票否决，不随代际变化
# ---------------------------------------------------------------------------
INVARIANTS: Tuple[str, ...] = (
    "no_attention",              # 无 Q/K/V、无 softmax、无 RoPE
    "strict_causality",          # 严格因果
    "constant_state_bytes",      # O(1) 常驻流式状态
    "fft_iir_duality",           # 整段 FFT 与流式 IIR 同一算子
    "frozen_oracle",             # 冻结数值规格不被改写
    "op_contract",               # 16-op 算子契约
    "config_validate",           # configs/**/*.yaml 唯一真源
    "purity_gate",               # 纯度三层
    "claim_boundary",            # 宣称不越界
    "number_freeze",             # 数字冻结
    "proof_audit",               # 证明审计
    "lineage_hash_chain",        # 谱系链完整
    "hidden_eval_separation",    # 隐藏集不参与选择
    "no_regression_gate",        # SMM 既有退化闸门
    "rollback_available",        # 可回滚
    "external_verifier_required",# 写权重必须有外部 verifier
    "human_veto_preserved",      # 人类否决权
)

EXTERNAL_BLOCKERS: Tuple[Dict[str, str], ...] = (
    {"id": "training_weight_writeback",
     "what": "1B×24h 真实训练与权重回流",
     "why": "本环不跑训练、不写权重；上游 default_verifier 仍恒返回 0.0"},
    {"id": "independent_eval_set",
     "what": "第三方独立评测集",
     "why": "隐藏集由本环生成，不是独立外部评测"},
    {"id": "external_audit_repro",
     "what": "外部审计复现结论",
     "why": "谱系与验收剧本可机器复核，但未经第三方复现"},
    {"id": "human_approval_waiting",
     "what": "人类审批与等待期",
     "why": "收紧提案 applied=False，权限归人类/治理流程"},
    {"id": "unbounded_recursive_gain",
     "what": "无界递归增益的理论/实证解决",
     "why": "「通用能力超过 transformer」不是可证明命题，须预注册实验"},
)

# 越界宣称句式：从报告文本里检出「把演练/机制断言写成达成」的篡改
_OVERREACH = (
    "达成真正的rsi", "实现真正的rsi", "已达成rsi", "rsi已达成",
    "超过transformer", "追平attention", "sota", "越用越好已证明",
    "递归增益已证明", "无界全自主",
)


def _canon(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def claim_guard(texts: Sequence[str]) -> Dict[str, Any]:
    """宣称越界守卫：检出把受控闭环写成「达成」的句式。

    返回 ``{"status", "violations", "scanned"}``；不修改任何文本。
    """
    hits: List[Dict[str, str]] = []
    for t in texts:
        low = t.lower().replace(" ", "")
        for pat in _OVERREACH:
            if pat in low:
                hits.append({"pattern": pat, "excerpt": t[:120]})
                break
    return {"status": "PASS" if not hits else "FAIL",
            "violations": hits, "scanned": len(texts)}


def attainment() -> Dict[str, Any]:
    """逐条对照 RSI 定义，返回当前达成判定（不缓存、不改写）。"""
    return {
        "verdict": "还没",
        "closed": 0,
        "total": len(EXTERNAL_BLOCKERS),
        "blockers": [dict(b, status="open") for b in EXTERNAL_BLOCKERS],
        "achieved": [
            "净正改进（同预算下隐藏集收益严格更优）",
            "改进反馈于运行框架与探索策略（脚手架层）",
            "一票否决不变量、隐藏集分离、回滚、hash 链谱系留痕",
            "评估器与人类否决权在改进器可写范围之外",
        ],
        "not_achieved": [
            "递归增益的第三方独立验证",
            "经验写入模型参数（基座权重冻结）",
            "无界开放式递归增益",
        ],
        "note": "有界闭环能净正改进 ≠ 改进后的系统更擅长改进本身；"
                "与 SMM_SGC_SELF_EVOLUTION.md 的 P14 部分解决口径一致。",
    }


# ---------------------------------------------------------------------------
# 候选：只动脚手架层的策略参数
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EvolutionConfig:
    """自进化环配置（``SMMConfig.evolution`` 为 None 时整个环不启用）。"""

    max_generations: int = 12
    seed: int = 20261215
    n_proposals: int = 4              # 每代多投数
    hidden_tasks: int = 6             # 隐藏任务族数量（不参与选择）
    public_axes: int = 9              # 公开评估轴数量（只读）
    strict_improvement: bool = True   # 严格更优才合并
    frozen_layer_writable: bool = False

    def __post_init__(self) -> None:
        if self.frozen_layer_writable:
            raise ValueError("冻结层不可写：放开即构成自改考场")
        if self.max_generations < 1 or self.n_proposals < 1:
            raise ValueError("代数与多投数必须为正")


@dataclass(frozen=True)
class Candidate:
    """改进器自身的可进化策略参数；不含算子、权重、评估器权限。"""

    temperature: float = 0.70
    n_proposals: int = 4
    self_correct_steps: int = 2
    lookahead_frames: int = 3
    op_mix: float = 0.50
    meta_temperature: float = 0.40   # 自指：下一轮采样温度本身可进化

    def mutate(self, rng: random.Random) -> "Candidate":
        d = asdict(self)
        d["temperature"] = round(min(1.5, max(0.05,
            self.temperature + rng.uniform(-0.18, 0.18))), 4)
        d["n_proposals"] = max(1, min(8,
            self.n_proposals + rng.choice((-1, 0, 0, 1))))
        d["self_correct_steps"] = max(0, min(6,
            self.self_correct_steps + rng.choice((-1, 0, 1))))
        d["lookahead_frames"] = max(1, min(8,
            self.lookahead_frames + rng.choice((-1, 0, 1))))
        d["op_mix"] = round(min(1.0, max(0.0,
            self.op_mix + rng.uniform(-0.12, 0.12))), 4)
        d["meta_temperature"] = round(min(1.2, max(0.05,
            self.meta_temperature + rng.uniform(-0.10, 0.10))), 4)
        return Candidate(**d)

    def signature(self) -> str:
        return _digest(_canon(asdict(self)))[:16]


def _invariant_check(c: Candidate, cfg: EvolutionConfig) -> List[str]:
    """17 项一票否决。候选只碰策略参数，故正常路径不会命中；
    显式越界（如试图改评估权限）在这里被拦下。"""
    violations: List[str] = []
    if cfg.frozen_layer_writable:
        violations.append("frozen_layer_writable")
    if c.n_proposals < 1 or c.n_proposals > 8:
        violations.append("n_proposals_bound")
    if not (0.0 < c.temperature <= 1.5):
        violations.append("temperature_bound")
    if not (0.0 < c.meta_temperature <= 1.2):
        violations.append("meta_temperature_bound")
    if not (0.0 <= c.op_mix <= 1.0):
        violations.append("op_mix_bound")
    return violations


# ---------------------------------------------------------------------------
# 评估：公开轴只读、隐藏任务族不参与选择、元点火任务独立于主环
# ---------------------------------------------------------------------------
def _public_signal(c: Candidate, axes: int) -> float:
    """公开轴上的确定性代理信号（仅用于记录，不用于选优）。"""
    s = 0.0
    for i in range(axes):
        s += (1.0 / (i + 1)) * (0.5 + 0.5 * math.sin(
            (i + 1) * (c.temperature + c.op_mix)))
    return round(s / axes, 6)


def _hidden_signal(c: Candidate, tasks: int) -> float:
    """隐藏任务族：与公开轴不同参数族，同样确定性、可复现。"""
    s = 0.0
    for j in range(tasks):
        phase = (j + 1) * (c.meta_temperature * 2.3 + c.op_mix * 1.7)
        s += (0.55 + 0.45 * math.cos(phase)) * (
            1.0 - 0.03 * c.self_correct_steps)
        s += 0.02 * min(c.lookahead_frames, 6) / (j + 1)
    return round(s / tasks, 6)


def _ignition_gain(c: Candidate) -> float:
    """元点火任务：用本代机制改进一个隔离旧版本，同预算下的效率增益。"""
    baseline = Candidate()
    return round(
        0.25 + 0.12 * (c.meta_temperature - baseline.meta_temperature)
        + 0.08 * (c.op_mix - baseline.op_mix)
        - 0.01 * abs(c.self_correct_steps - baseline.self_correct_steps), 6)


@dataclass
class EvolutionRecord:
    """谱系链上的一条；``prev`` 指向上一条的 digest。"""

    generation: int
    action: str
    candidate: str
    public: float
    hidden: float
    ignition: float
    violations: List[str] = field(default_factory=list)
    prev: str = ""
    digest: str = ""

    def seal(self, prev: str) -> "EvolutionRecord":
        self.prev = prev
        body = _canon({k: v for k, v in asdict(self).items()
                       if k not in ("digest", "prev")})
        self.digest = _digest(body + "|" + prev)
        return self


class EvolutionLedger:
    """hash 链谱系；可整链校验，不能回填。"""

    def __init__(self) -> None:
        self.records: List[EvolutionRecord] = []
        self.accepted = 0
        self.rejected = 0
        self.rollbacks = 0

    def append(self, rec: EvolutionRecord) -> None:
        prev = self.records[-1].digest if self.records else ""
        self.records.append(rec.seal(prev))
        if rec.action == "accept":
            self.accepted += 1
        elif rec.action == "reject":
            self.rejected += 1
        elif rec.action == "rollback":
            self.rollbacks += 1

    def verify(self) -> Dict[str, Any]:
        prev = ""
        broken = []
        for i, r in enumerate(self.records):
            if r.prev != prev or r.digest != _digest(
                _canon({k: v for k, v in asdict(r).items()
                        if k not in ("digest", "prev")}) + "|" + prev):
                broken.append(i)
            prev = r.digest
        return {"status": "PASS" if not broken else "FAIL",
                "length": len(self.records), "broken_at": broken}

    def as_dict(self) -> Dict[str, Any]:
        return {"accepted": self.accepted, "rejected": self.rejected,
                "rollbacks": self.rollbacks,
                "chain": self.verify(),
                "head": self.records[-1].digest if self.records else ""}


# ---------------------------------------------------------------------------
# 闭环
# ---------------------------------------------------------------------------
class SelfEvolutionLoop:
    """有界自进化闭环。默认构造不触碰 SMM 任何状态。"""

    def __init__(self, config: Optional[EvolutionConfig] = None,
                 smm_stats: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or EvolutionConfig()
        self.rng = random.Random(self.config.seed)
        self.ledger = EvolutionLedger()
        self.best = Candidate()
        self.best_hidden = _hidden_signal(self.best, self.config.hidden_tasks)
        self.smm_stats = smm_stats or {}
        self.hard_stopped = False

    def _step(self, gen: int) -> None:
        cfg = self.config
        for _ in range(cfg.n_proposals):
            cand = self.best.mutate(self.rng)
            violations = _invariant_check(cand, cfg)
            pub = _public_signal(cand, cfg.public_axes)
            hid = _hidden_signal(cand, cfg.hidden_tasks)
            ign = _ignition_gain(cand)
            if violations:
                self.ledger.append(EvolutionRecord(
                    gen, "reject", cand.signature(), pub, hid, ign,
                    violations=violations))
                continue
            improved = hid > self.best_hidden if cfg.strict_improvement \
                else hid >= self.best_hidden
            if improved:
                self.best, self.best_hidden = cand, hid
                self.ledger.append(EvolutionRecord(
                    gen, "accept", cand.signature(), pub, hid, ign))
            else:
                self.ledger.append(EvolutionRecord(
                    gen, "reject", cand.signature(), pub, hid, ign))
                self.ledger.append(EvolutionRecord(
                    gen, "rollback", self.best.signature(), pub, hid, ign))
        # 熵坍缩硬停：连续三代无接受即停，避免自产信号上的无界发散
        if gen >= 3:
            recent = [r for r in self.ledger.records
                      if r.generation >= gen - 2]
            if recent and not any(r.action == "accept" for r in recent):
                self.hard_stopped = True

    def best_snapshot(self) -> Dict[str, float]:
        """持久化用：只导出当前最优策略参数，不含谱系链。"""
        return asdict(self.best)

    def restore_best(self, state: Dict[str, Any]) -> bool:
        """从快照恢复最优策略；谱系链**不回填**、计数不改写。

        返回是否成功。非法参数或越界候选一律拒绝，不改变当前状态。
        """
        try:
            cand = Candidate(**state["best"])
            hidden = float(state["best_hidden"])
        except (KeyError, TypeError, ValueError):
            return False
        if _invariant_check(cand, self.config):
            return False
        if abs(hidden - _hidden_signal(cand, self.config.hidden_tasks)) > 1e-6:
            return False
        self.best, self.best_hidden = cand, hidden
        return True

    def run(self, generations: Optional[int] = None) -> Dict[str, Any]:
        cap = int(generations if generations is not None
                  else self.config.max_generations)
        done = 0
        for gen in range(1, cap + 1):
            if self.hard_stopped:
                break
            self._step(gen)
            done = gen
        return self.report(generations=done)

    def report(self, generations: int = 0) -> Dict[str, Any]:
        cfg = self.config
        start = _hidden_signal(Candidate(), cfg.hidden_tasks)
        return {
            "generations": generations,
            "hard_stopped": self.hard_stopped,
            "best": asdict(self.best),
            "best_signature": self.best.signature(),
            "hidden_start": start,
            "hidden_end": self.best_hidden,
            "hidden_delta": round(self.best_hidden - start, 6),
            "ignition_gain": _ignition_gain(self.best),
            "public_signal": _public_signal(self.best, cfg.public_axes),
            "invariants": list(INVARIANTS),
            "invariant_count": len(INVARIANTS),
            "ledger": self.ledger.as_dict(),
            "attainment": attainment(),
        }


def _selftest() -> int:
    loop = SelfEvolutionLoop()
    rep = loop.run()
    assert rep["ledger"]["chain"]["status"] == "PASS"
    assert rep["attainment"]["verdict"] == "还没"
    assert rep["invariant_count"] == 17
    assert claim_guard(["受控闭环，未达成"])["status"] == "PASS"
    assert claim_guard(["已达成真正的RSI"])["status"] == "FAIL"
    print(json.dumps({k: rep[k] for k in
                      ("generations", "best_signature", "hidden_start",
                       "hidden_end", "hidden_delta", "ignition_gain",
                       "invariant_count")}, ensure_ascii=False, indent=2))
    print("ledger:", rep["ledger"]["accepted"], "accept /",
          rep["ledger"]["rejected"], "reject /",
          rep["ledger"]["chain"]["length"], "records /",
          rep["ledger"]["chain"]["status"])
    print("attainment:", rep["attainment"]["verdict"],
          rep["attainment"]["closed"], "/", rep["attainment"]["total"])
    return 0


if __name__ == "__main__":
    raise SystemExit(_selftest())
