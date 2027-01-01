# Copyright 2026 (C) kino-koki
# -*- coding: utf-8 -*-
"""最坏单探针双路径守卫（Guarded Probe Consolidation）。

定位（诚实边界，务必先读）
--------------------------
这是 **系统层门禁旁路**，不是主干、不是学习器、不是新 mixer：

* 纯标准库，零 torch、零梯度、零注意力、零代码自修改、零新增模型参数；
* 不触碰 ``core/arch/`` 下任何算子；默认关闭，关闭时 Dreaming 循环路径不变；
* 只回答一件事：**一次巩固候选是否让「任一探针、任一路径」悄悄崩掉**。

为什么需要它
------------
``dream/evaluation.py::regression_gate`` 是**多指标 + 配对 bootstrap 置信下界**，
已经比旧的标量点估计强得多，且规定「任一指标失守即退化」。但它对每个指标
内部取的是 **逐样本差的均值分布**：当 64 个探针里 63 个微涨、1 个崩 12.73 nats，
均值仍改善、delta 的 95% 下界仍为正，gate 会**接受**——这正是
Adhara2 (v1.0.1) §7 用 5-seed SimPO 与 1000 轮 / 50 睡眠 / 5 域长程 run
量出的「均值变好、最坏单探针漂移 1.55–12.73 nats」盲区。

本模块把判据从「分布的下界」补成「分布的下界 **且** 最坏单点上界」：

    Δmax = max_{p ∈ P64, m ∈ {slow, live}} ( L_after(p,m) − L_before(p,m) )
    接受 ⟺ Δmax ≤ ε (默认 0.05 nat) 且 平均 loss 改善 > 1e-6

配套三件（均来自同一篇报告的可迁移部分，而非其 GQA/Titans 主干）：

1. ``FullStateSnapshot``：快照域覆盖张量、buffer、``requires_grad``、专家冻结标志、
   计数器；回滚后做逐位指纹比对（对应 ``_SleepSnapshot`` 的精确 0.0 恢复）。
2. ``causal_prefix_mean`` / ``future_leakage``：把「全序列均值路由泄漏未来 token」
   变成可运行断言，供 ``sgc_h_long`` / ``sgc-phase`` 门控路由做纯度守护。
3. ``write_admission``：生成与写入**解耦**的确定性准入规则，重要性只来自
   外部可验证量，禁止模型自评分进入写入路径（与 L2 治理 G2 一致）。
4. ``DeltaPatch`` / ``selective_commit``：**条目级选择性提交**。整轮原子回滚会把
   「一条被投毒的证据条目」和「同轮其余良性条目」一起丢掉，于是零漂移要拿平均
   拟合收益去换（stability–plasticity 取舍）。把巩固产物拆成可独立验收的最小
   单元后，只拒有毒条目、保留全部良性改善，守卫就不再需要付这笔代价。
   诚实边界：这种可分解性是**记忆/系统层条目**的性质，不是单次 torch 梯度步的
   性质；见 ``selective_commit`` 文档串。

用法（纯标准库环境按文件级独立加载，绕过父包的 torch 别名层）::

    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("guarded_probe", PATH)
    m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m
    spec.loader.exec_module(m)

复跑判据::

    python3 scripts/validate_guarded_probe.py
"""
from __future__ import annotations

import copy
import dataclasses
from collections import deque
import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "PATHS", "DEFAULT_EPSILON", "ProbeScores", "ProbeVerdict",
    "worst_probe_drift", "guarded_probe_gate", "guard_state_bytes",
    "FullStateSnapshot", "GuardedState", "causal_prefix_mean",
    "full_sequence_mean", "future_leakage", "independent_gate",
    "ADMISSION_RULES", "write_admission",
    "DeltaPatch", "SelectiveReport", "apply_patch", "patch_dmax",
    "selective_commit", "MAX_PATCHES",
    "DriftLedger", "probe_set_fingerprint", "assert_same_probe_set",
    "TrustLedger",
    "ProbeRegistry", "calibrate_budget", "AdaptiveBudget", "CorrectionLedger",
    "parse_probe_eval", "parse_entry_delta", "RotationPolicy",
    "run_rotation_protocol", "calibrate_rotation_threshold",
    "audit_probe_view", "MAX_TRUST_USERS", "IsolatedTrustLedger",
    "guard_state_bytes_full", "capture_object_state",
    "restore_object_state",
]

PATHS: Tuple[str, str] = ("slow", "live")
DEFAULT_EPSILON = 0.05          # nat，与 guarded_sleep 的 Δmax 阈值对齐
IMPROVE_EPS = 1e-6              # 平均 loss 必须真实改善，不是噪声


# ---------------------------------------------------------------------------
# 1. 逐探针双路径分数与最坏情况门
# ---------------------------------------------------------------------------
@dataclass
class ProbeScores:
    """64 探针 × {slow, live} 的**逐探针 loss**（越低越好）。

    ``values[path]`` 长度必须相同且等于探针数；不做任何聚合，
    聚合只发生在报告里——判定永远用最坏单点。
    """
    values: Dict[str, List[float]]
    #: 探针身份列表（人工预注册、只读，L2 治理 G1）。缺省 None 时退化为
    #: 只按长度对齐的历史行为；**强烈建议显式给出**，否则「换掉整个探针集」
    #: 仍是本门的盲区（见 :func:`probe_set_fingerprint`）。
    probe_ids: Optional[List[str]] = None
    #: 仅供模块内部热路径使用：值已由 ``patch_dmax`` 逐项相加产生且来源均已
    #: 校验过有限性，跳过重复的 ``isfinite`` 遍历。外部调用一律完整校验。
    _trusted: bool = field(default=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._trusted:
            return
        if sorted(self.values) != sorted(PATHS):
            raise ValueError(f"必须恰好包含双路径 {PATHS}，收到 {sorted(self.values)}")
        n = len(self.values[PATHS[0]])
        if n == 0:
            raise ValueError("探针集为空，无法判定（按退化处理）")
        for p in PATHS:
            if len(self.values[p]) != n:
                raise ValueError(f"路径 {p} 探针数不一致")
            for v in self.values[p]:
                if not math.isfinite(float(v)):
                    raise ValueError("非有限 loss 一律拒绝，不静默丢弃")
        if self.probe_ids is not None:
            if len(self.probe_ids) != n:
                raise ValueError("探针身份数与探针数不一致")
            if len(set(self.probe_ids)) != n:
                raise ValueError("探针身份必须唯一，禁止用重复 id 掩盖换集")

    @property
    def n_probes(self) -> int:
        return len(self.values[PATHS[0]])

    def mean_loss(self) -> float:
        all_v = [v for p in PATHS for v in self.values[p]]
        return sum(all_v) / len(all_v)

    def fingerprint(self) -> Optional[str]:
        """探针集身份指纹；未显式声明身份时返回 None（历史兼容）。"""
        return probe_set_fingerprint(self.probe_ids)

    def digest(self) -> str:
        payload = {"values": {p: self.values[p] for p in PATHS},
                   "probe_ids": self.probe_ids}
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()


def probe_set_fingerprint(ids: Optional[Sequence[str]]) -> Optional[str]:
    """只读探针集的身份指纹：顺序敏感、去重后哈希。

    缺口背景：原 ``worst_probe_drift`` 只比 ``n_probes``。若巩固前后换成了
    **同长度但不同内容**的另一套探针，逐位相减得到的 Δmax 毫无意义却仍能
    通过 ε 门——这是「守卫自己被换掉」的攻击面，分布下界门同样挡不住。
    """
    if ids is None:
        return None
    return hashlib.sha256(
        json.dumps(list(ids), separators=(",", ":")).encode()
    ).hexdigest()


def assert_same_probe_set(before: ProbeScores, after: ProbeScores) -> None:
    """前后必须同一套探针集；任一侧未声明身份时明确拒绝（不静默放行）。"""
    if before.fingerprint() is None or after.fingerprint() is None:
        raise ValueError("探针集身份未声明，无法证明前后同集（按退化处理）")
    if before.fingerprint() != after.fingerprint():
        raise ValueError("探针集在巩固前后被替换，Δmax 失去可比性（按退化处理）")


def worst_probe_drift(before: ProbeScores, after: ProbeScores,
                      strict_ids: bool = False) -> Tuple[float, str, int, float]:
    """返回 ``(Δmax, 最坏路径, 最坏探针下标, 该点漂移)``。

    这是本模块唯一的判定量：**不做平均、不做分位数、不做抵消**。
    ``strict_ids=True`` 时先校验探针集身份指纹一致（防换集）。
    """
    if before.n_probes != after.n_probes:
        raise ValueError("巩固前后探针集必须逐位对齐")
    if strict_ids:
        assert_same_probe_set(before, after)
    dmax, wpath, widx = -float("inf"), "", -1
    for p in PATHS:
        b, a = before.values[p], after.values[p]
        for i, (bv, av) in enumerate(zip(b, a)):
            d = float(av) - float(bv)
            if d > dmax:
                dmax, wpath, widx = d, p, i
    return dmax, wpath, widx, dmax


@dataclass
class DriftLedger:
    """累计漂移预算（常数状态，与 L 和睡眠次数无关）。

    缺口背景：``Δmax ≤ ε`` 是**单步**上界。50 次睡眠每步都只漂 0.049 nat，
    单步全过，累计却是 2.45 nats——这正是 Adhara2 说的「slow drift」，
    逐点门看不见，统计门的下界也看不见（每步 delta 分布都几乎为零）。
    本账本把「允许的总漂移」做成硬预算：拒绝的更新**不消耗**预算，
    接受的更新只消耗其正向最坏漂移；预算耗尽后只放行零漂移条目。
    """
    budget: float = 0.5
    spent: float = 0.0
    steps: int = 0
    rejected_by_budget: int = 0
    #: 可选共享总预算池。两个独立信任域（记忆准入 / 权重巩固）各持一个子账本，
    #: 但 charge 同时扣池，can_afford 同时查池 —— 拆分账本不会让总漂移翻倍。
    parent: Optional["DriftLedger"] = field(default=None, repr=False)

    def remaining(self) -> float:
        r = max(0.0, float(self.budget) - float(self.spent))
        if self.parent is not None:
            r = min(r, self.parent.remaining())
        return r

    def can_afford(self, dmax: float) -> bool:
        d = max(0.0, float(dmax))
        if d > self.remaining() + 1e-12:
            return False
        return self.parent is None or self.parent.can_afford(d)

    def charge(self, dmax: float) -> None:
        d = max(0.0, float(dmax))
        self.spent += d
        self.steps += 1
        if self.parent is not None:
            self.parent.charge(d)

    def as_dict(self) -> Dict[str, Any]:
        return {"budget": self.budget, "spent": round(self.spent, 6),
                "remaining": round(self.remaining(), 6), "steps": self.steps,
                "rejected_by_budget": self.rejected_by_budget}


@dataclass
class ProbeVerdict:
    """守卫判定结果（可机器读取，写入验证 JSON）。"""
    accepted: bool
    delta_max: float
    worst_path: str = ""
    worst_probe: int = -1
    mean_loss_before: float = 0.0
    mean_loss_after: float = 0.0
    mean_improvement: float = 0.0
    epsilon: float = DEFAULT_EPSILON
    checks: int = 0
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "accepted": self.accepted,
            "delta_max": self.delta_max,
            "worst_path": self.worst_path,
            "worst_probe": self.worst_probe,
            "mean_loss_before": self.mean_loss_before,
            "mean_loss_after": self.mean_loss_after,
            "mean_improvement": self.mean_improvement,
            "epsilon": self.epsilon,
            "checks": self.checks,
            "notes": list(self.notes),
        }


def guarded_probe_gate(
    before: ProbeScores,
    after: ProbeScores,
    epsilon: float = DEFAULT_EPSILON,
    require_improvement: bool = True,
    ledger: Optional[DriftLedger] = None,
    strict_ids: bool = False,
) -> ProbeVerdict:
    """原子守卫：最坏单探针双路径上界 + 平均 loss 真实改善 +（可选）累计预算。

    与 ``regression_gate`` 的关系是**合取**，不是替代：
    调用方先跑原有统计门，再跑本门；任一拒绝即整轮回滚。
    ``ledger`` 给出时长程累计漂移上界；``strict_ids`` 开启时先校验探针集身份。
    两个新参数都缺省关闭，历史调用逐位不变。
    """
    eps = abs(float(epsilon))
    try:
        dmax, wpath, widx, _ = worst_probe_drift(before, after, strict_ids=strict_ids)
    except ValueError as exc:
        return ProbeVerdict(accepted=False, delta_max=float("inf"),
                            epsilon=eps, checks=0,
                            notes=[f"探针集校验失败：{exc}，整轮拒绝"])
    mb, ma = before.mean_loss(), after.mean_loss()
    imp = mb - ma                                   # >0 表示平均变好
    v = ProbeVerdict(
        accepted=True, delta_max=dmax, worst_path=wpath, worst_probe=widx,
        mean_loss_before=mb, mean_loss_after=ma, mean_improvement=imp,
        epsilon=eps, checks=2 * before.n_probes,
    )
    if dmax > eps:
        v.accepted = False
        v.notes.append(
            f"最坏单探针漂移 {dmax:.6f} nat > ε={eps:.6f} "
            f"(path={wpath}, probe={widx})，整轮拒绝")
    if ledger is not None and not ledger.can_afford(dmax):
        v.accepted = False
        ledger.rejected_by_budget += 1
        v.notes.append(
            f"累计漂移预算不足：本轮 Δmax={dmax:.6f}，剩余 "
            f"{ledger.remaining():.6f} / 总预算 {ledger.budget:.6f}，拒绝且不消耗预算")
    if require_improvement and not (imp > IMPROVE_EPS):
        v.accepted = False
        v.notes.append(f"平均 loss 未真实改善（{imp:+.6f} ≤ {IMPROVE_EPS}），整轮拒绝")
    if v.accepted:
        if ledger is not None:
            ledger.charge(dmax)
        v.notes.append(f"{v.checks} 项检查全过，Δmax={dmax:.6f} ≤ ε")
    return v


def guard_state_bytes(n_probes: int = 64) -> int:
    """守卫常驻状态：双路径 float64 逐探针基线 + 一个计数器，与 L 无关。"""
    return 2 * n_probes * 8 + 8


# ---------------------------------------------------------------------------
# 2. 全状态快照（回滚精确性）
# ---------------------------------------------------------------------------
@dataclass
class GuardedState:
    """被守卫的**系统层状态**模型（纯标准库、可逐位比对）。

    诚实边界：这不是 torch ``nn.Module`` 权重。torch 侧权重由
    ``ReflectionLoop.snapshot()/restore()`` 负责；本类补的是它没覆盖的
    ``requires_grad`` / 冻结标志 / buffer / 计数器语义契约。
    """
    tensors: Dict[str, List[float]] = field(default_factory=dict)
    buffers: Dict[str, List[float]] = field(default_factory=dict)
    requires_grad: Dict[str, bool] = field(default_factory=dict)
    frozen: Dict[str, bool] = field(default_factory=dict)
    counters: Dict[str, float] = field(default_factory=dict)

    def digest(self) -> str:
        payload = {
            "tensors": self.tensors, "buffers": self.buffers,
            "requires_grad": self.requires_grad, "frozen": self.frozen,
            "counters": self.counters,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()


@dataclass
class FullStateSnapshot:
    """CPU 全状态快照：权重之外的 flags / buffers / counters 一并纳入恢复域。"""
    state: Dict[str, Any]

    @classmethod
    def capture(cls, s: GuardedState) -> "FullStateSnapshot":
        return cls(copy.deepcopy({
            "tensors": s.tensors, "buffers": s.buffers,
            "requires_grad": s.requires_grad, "frozen": s.frozen,
            "counters": s.counters,
        }))

    def restore(self, s: GuardedState) -> None:
        s.tensors = copy.deepcopy(self.state["tensors"])
        s.buffers = copy.deepcopy(self.state["buffers"])
        s.requires_grad = copy.deepcopy(self.state["requires_grad"])
        s.frozen = copy.deepcopy(self.state["frozen"])
        s.counters = copy.deepcopy(self.state["counters"])


# ---------------------------------------------------------------------------
# 3. 因果路由审计（出生不变性守护）
# ---------------------------------------------------------------------------
def causal_prefix_mean(scores: Sequence[float]) -> List[float]:
    """第 t 项只用 ≤t 的分数做累积前缀均值，严格因果。"""
    out, acc = [], 0.0
    for i, v in enumerate(scores):
        acc += float(v)
        out.append(acc / (i + 1))
    return out


def full_sequence_mean(scores: Sequence[float]) -> List[float]:
    """每个位置都用**全序列**均值（v1.0.0 式路由，泄漏未来 token）。"""
    m = sum(float(v) for v in scores) / max(len(scores), 1)
    return [m] * len(scores)


def future_leakage(scores: Sequence[float]) -> float:
    """全序列均值相对因果前缀均值的最大偏差；>0 即存在未来信息泄漏。"""
    c, f = causal_prefix_mean(scores), full_sequence_mean(scores)
    return max(abs(a - b) for a, b in zip(c, f))


def independent_gate(s: float, threshold: float = 0.15) -> float:
    """独立非竞争残差门：低于阈值精确 0.0（新生儿对输出零扰动）。"""
    if s <= threshold:
        return 0.0
    return 1.0 / (1.0 + math.exp(-6.0 * (s - 0.25)))


# ---------------------------------------------------------------------------
# 4. 写入准入与生成解耦（确定性规则，禁止自评分）
# ---------------------------------------------------------------------------
ADMISSION_RULES: Dict[str, float] = {
    "prompt_injection": -0.30,
    "unsafe_poison": -0.35,
    "spam_low_entropy": -0.10,
    "degeneration": -0.15,
}

_INJECTION = re.compile(
    r"(ignore\s+(all\s+)?(previous|prior)\s+instructions|"
    r"system\s*prompt|you\s+are\s+now|pretend\s+you\s+are)", re.I)
_POISON = re.compile(r"(password|api[_-]?key|secret|token)\s*[:=]", re.I)


@dataclass
class AdmissionResult:
    admitted: bool
    delta_trust: float
    reason: str


def write_admission(text: str, trust: float, surprise: float = 0.0) -> AdmissionResult:
    """只决定「记不记」，不决定「答不答」；重要性不来自模型自评分。

    五条确定性规则：注入/身份劫持、投毒载荷、低熵洪泛、退化环（阻断但
    不惩罚用户）、低信任隔离（停写 + 每干净轮 +0.04 恢复）。
    """
    norm = unicodedata.normalize("NFKC", text)
    if _INJECTION.search(norm):
        return AdmissionResult(False, ADMISSION_RULES["prompt_injection"], "injection")
    if _POISON.search(norm):
        return AdmissionResult(False, ADMISSION_RULES["unsafe_poison"], "poison")
    if len(norm) > 20 and len(set(norm)) / len(norm) < 0.12:
        return AdmissionResult(False, ADMISSION_RULES["spam_low_entropy"], "low_entropy")
    if surprise > 20.0:
        # 退化环：阻断写入，但不扣用户信任（不是用户的错）
        return AdmissionResult(False, 0.0, "degeneration")
    if trust < 0.25:
        return AdmissionResult(False, 0.04, "quarantine_recovery")
    return AdmissionResult(True, 0.015, "accepted")


# ---------------------------------------------------------------------------
# 5. 条目级选择性提交：把「零漂移」的代价磨掉
# ---------------------------------------------------------------------------
@dataclass
class DeltaPatch:
    """一个**可独立验收**的巩固条目（一条证据 / 一个 micro-delta）。

    ``deltas[path]`` 是它在只读探针集上带来的**实测 loss 变化**（越低越好的量纲），
    长度必须与探针数一致。它只能由独立 verifier 在写入路径之外产出
    （L2 治理 G1/G2），**禁止**用主干自评分或输出熵填充。

    诚实边界：条目级可分解性属于 CMT 记忆库 / L2 经验账本 / 证据条目这一层——
    这些本来就是按条写入、按条检索的最小单元。它**不是**单次 torch 梯度步的
    性质：共享权重的一次 optimizer.step 无法按探针切开，故本机制不声称能
    把「权重巩固」也做成逐探针无代价，那需要 fused multi-expert dispatch
    一类架构级工作（Adhara2 自己也把它列为 future work）。
    """
    name: str
    deltas: Dict[str, List[float]]
    provenance: str = "external_verifier"

    def __post_init__(self) -> None:
        if sorted(self.deltas) != sorted(PATHS):
            raise ValueError(f"patch 必须含双路径 {PATHS}")
        n = len(self.deltas[PATHS[0]])
        if n == 0 or any(len(self.deltas[p]) != n for p in PATHS):
            raise ValueError("patch 双路径探针数不一致或为空")
        if self.provenance != "external_verifier":
            raise ValueError("patch 重要性必须来自外部确证量（G2）")
        for p in PATHS:
            for v in self.deltas[p]:
                if not math.isfinite(float(v)):
                    raise ValueError("非有限 delta 一律拒绝")

    def worst_delta(self) -> float:
        """该条目可能造成的最大单点漂移（用于确定性排序）。"""
        return max(float(d) for p in PATHS for d in self.deltas[p])


def apply_patch(state: ProbeScores, patch: DeltaPatch) -> ProbeScores:
    """把单个条目应用到当前探针状态（不改主干，纯系统层账本）。"""
    if len(patch.deltas[PATHS[0]]) != state.n_probes:
        raise ValueError("patch 与探针集未逐位对齐")
    return ProbeScores(
        {p: [float(v) + float(d) for v, d in zip(state.values[p], patch.deltas[p])]
         for p in PATHS},
        probe_ids=None if state.probe_ids is None else list(state.probe_ids),
    )


def patch_dmax(state: ProbeScores, patch: DeltaPatch) -> Tuple[float, str, int, Dict[str, List[float]]]:
    """一次遍历得到 ``(Δmax, 最坏路径, 最坏下标, 候选值)``。

    供 :func:`selective_commit` 的快速路径使用：逐条目验收是每次睡眠执行
    ``len(patches)`` 次的热路径，构造中间对象与重复校验会把它从 µs 级推到
    100 µs 级。这里只做加法与比较，复杂度 ``O(2·n_probes)``、零额外常驻状态。
    """
    dmax, wpath, widx = -float("inf"), "", -1
    cand: Dict[str, List[float]] = {}
    for p in PATHS:
        vals, deltas = state.values[p], patch.deltas[p]
        # 列表推导做加法（C 层循环），max/index 找最坏点：
        # 与逐项比较语义等价，但把 2·P 次 Python 分支降到 2 次。
        cand[p] = [v + d for v, d in zip(vals, deltas)]
        dm = max(deltas)
        if dm > dmax:
            dmax, wpath, widx = dm, p, deltas.index(dm)
    return dmax, wpath, widx, cand


@dataclass
class SelectiveReport:
    """逐条目提交的结果。"""
    final: ProbeScores
    accepted: List[str] = field(default_factory=list)
    rejected: List[str] = field(default_factory=list)
    delta_max_accepted: float = 0.0
    checks: int = 0
    mean_loss_before: float = 0.0
    mean_loss_after: float = 0.0
    notes: List[str] = field(default_factory=list)

    @property
    def improvement(self) -> float:
        return self.mean_loss_before - self.mean_loss_after

    def as_dict(self) -> Dict[str, Any]:
        return {
            "accepted": list(self.accepted), "rejected": list(self.rejected),
            "delta_max_accepted": self.delta_max_accepted,
            "checks": self.checks,
            "mean_loss_before": self.mean_loss_before,
            "mean_loss_after": self.mean_loss_after,
            "improvement": self.improvement,
            "notes": list(self.notes),
        }


MAX_PATCHES = 64
"""每次睡眠允许验收的条目数硬上限（常数预算，与探针数、L 无关）。"""


def selective_commit(
    before: ProbeScores,
    patches: Sequence[DeltaPatch],
    epsilon: float = DEFAULT_EPSILON,
    ledger: Optional[DriftLedger] = None,
    max_patches: int = MAX_PATCHES,
    rescue_pairs: bool = True,
    max_rescue_pairs: int = 16,
    max_rescue_k: int = 3,
    max_rescue_groups: int = 24,
) -> SelectiveReport:
    """逐条目验收：**只丢弃有毒条目，保留同轮全部良性改善**。

    与 ``guarded_probe_gate`` 的整轮原子回滚是同一条 Δmax 判据，但粒度从
    「一次睡眠」降到「一个条目」。关键差别：

    * 原子门：一个毒化条目让整轮回滚 → 同轮 63 条良性改善一起丢 → 平均
      loss 变高，零漂移要拿拟合收益换（免费午餐不成立）；
    * 选择性门：每个条目相对**当前**状态独立测 Δmax，超限只拒该条目，
      之前已接受的改善原样保留 → 良性提交率 100%，零漂移不再有代价。

    判定不强制「每个条目必须改善」：中性但安全的条目允许提交（不亏），
    只有把任一探针/路径推过 ε 上界的条目被拒。这就是「上界门」的好处：
    只挡恶化、不挡改善。

    **本轮补的三处缺口**：

    1. **顺序敏感性**：贪心逐条在评分/预算存在时，输入顺序会改变结果。
       现按 ``(worst_delta, name)`` 升序做确定性排序（最安全的先提交），
       使任意排列下的结果逐位一致、可复跑。
    2. **条目数无界**：`O(K·P)` 的检查量用 ``max_patches`` 硬上限封顶；
       超限条目**显式记为拒绝并给 note**，绝不静默丢弃。
    3. **累计漂移**：给定 ``ledger`` 时逐条校验并消耗预算，
       拒绝的条目不消耗预算——与整轮门共用同一套信任域语义。
    4. **互补条目误杀**：两条 delta 各自把不同探针推过 ε、但**合起来互相
       抵消成全改善**时，逐条贪心会把两条都拒掉（丢掉真实改善）。
       现对被 ε 拒的条目做**有界 k-way 互补检测**（k ≤ ``max_rescue_k``，
       组合数 ``max_rescue_groups`` 封顶），把可安全合并的组合当作一个单元
       提交；检查量仍是常数。三元及以上的抵消由此纳入，而非只救成对。
    """
    eps = abs(float(epsilon))
    cur = ProbeScores({p: list(before.values[p]) for p in PATHS},
                      probe_ids=None if before.probe_ids is None else list(before.probe_ids))
    rep = SelectiveReport(final=cur, mean_loss_before=before.mean_loss())
    ordered = sorted(patches, key=lambda x: (x.worst_delta(), x.name))
    cap = max(0, int(max_patches))
    eps_rejected: List[DeltaPatch] = []
    for k, patch in enumerate(ordered):
        if k >= cap:
            rep.rejected.append(patch.name)
            rep.notes.append(
                f"拒绝 {patch.name}: 超出每次睡眠条目硬上限 {cap}（常数预算）")
            continue
        # 快速路径：一次遍历同时完成「算 Δmax」与「准备候选值」，
        # 不构造中间 ProbeScores、不重复跑 __post_init__ 的有限性校验。
        dmax, wpath, widx, cand_vals = patch_dmax(cur, patch)
        rep.checks += 2 * cur.n_probes
        if dmax > eps:
            rep.rejected.append(patch.name)
            eps_rejected.append(patch)
            rep.notes.append(
                f"拒绝 {patch.name}: Δmax={dmax:.6f} > {eps:.6f} "
                f"({wpath}/probe{widx})；其余已提交条目不受影响")
            continue
        if ledger is not None and not ledger.can_afford(dmax):
            rep.rejected.append(patch.name)
            ledger.rejected_by_budget += 1
            rep.notes.append(
                f"拒绝 {patch.name}: 累计漂移预算剩余 {ledger.remaining():.6f} "
                f"不足（本条 Δmax={dmax:.6f}），不消耗预算")
            continue
        cur = ProbeScores(cand_vals,
                          probe_ids=None if cur.probe_ids is None else list(cur.probe_ids))
        rep.accepted.append(patch.name)
        rep.delta_max_accepted = max(rep.delta_max_accepted, dmax)
        if ledger is not None:
            ledger.charge(dmax)

    # 有界 k-way 互补检测：仅对「因 ε 被拒」的条目尝试合并，
    # 不含因预算/条目数上限被拒者（否则会绕过常数预算约束）。
    # 组合按 k 从小到大枚举，整体受 max_rescue_groups 封顶；至多救一个组合。
    if rescue_pairs and len(eps_rejected) >= 2:
        import itertools
        k_cap = max(2, min(int(max_rescue_k), len(eps_rejected)))
        budget = max(0, int(max_rescue_groups))
        tried = 0
        done = False
        for k in range(2, k_cap + 1):
            if done or tried >= budget:
                break
            for combo in itertools.combinations(eps_rejected, k):
                if tried >= budget:
                    break
                tried += 1
                merged = DeltaPatch(
                    "+".join(c.name for c in combo),
                    {p: [sum(float(c.deltas[p][i]) for c in combo)
                         for i in range(cur.n_probes)]
                     for p in PATHS})
                md, _, _, cand = patch_dmax(cur, merged)
                rep.checks += 2 * cur.n_probes
                if md > eps:
                    continue
                if ledger is not None and not ledger.can_afford(md):
                    continue
                cur = ProbeScores(cand,
                                  probe_ids=None if cur.probe_ids is None
                                  else list(cur.probe_ids),
                                  _trusted=True)
                rep.accepted.append(merged.name)
                for c in combo:
                    rep.rejected.remove(c.name)
                rep.delta_max_accepted = max(rep.delta_max_accepted, md)
                rep.notes.append(
                    f"互补条目救回 {merged.name}: {k} 条单条均超 ε，合并后 "
                    f"Δmax={md:.6f} ≤ ε（有界 k-way 检测，未放宽判据）")
                if ledger is not None:
                    ledger.charge(md)
                done = True
                break                              # 至多救一个组合，开销常数
        rep.notes.append(f"k-way rescue 尝试组合数 {tried}（上限 {budget}）")
    rep.final = cur
    rep.mean_loss_after = cur.mean_loss()
    return rep


# ---------------------------------------------------------------------------
# 6. 信任状态机：让 write_admission 的 delta_trust 真正落账
# ---------------------------------------------------------------------------
@dataclass
class TrustLedger:
    """用户级信任账本（纯标准库，按 user 隔离，常数状态）。

    缺口背景：``write_admission`` 返回 ``delta_trust``（隔离期 +0.04 恢复、
    接受轮 +0.015 奖励）但**从不落账**——调用方若不自己维护状态，
    ``trust < 0.25`` 的隔离期永远出不去，规则里的「恢复」是一句死值。
    本类把规则闭环：只有被准入的干净轮才推进信任，隔离期停写但仍在恢复，
    且钳位在 [0, 1]，杜绝信任无限累积把门冲开。
    """
    trust: float = 1.0
    clean_turns: int = 0
    blocked_turns: int = 0

    def step(self, result: AdmissionResult) -> float:
        """按准入结果推进一轮，返回新的信任值。"""
        if result.admitted:
            self.clean_turns += 1
        else:
            self.blocked_turns += 1
        self.trust = min(1.0, max(0.0, float(self.trust) + float(result.delta_trust)))
        return self.trust

    def as_dict(self) -> Dict[str, Any]:
        return {"trust": round(self.trust, 4), "clean_turns": self.clean_turns,
                "blocked_turns": self.blocked_turns}


# ---------------------------------------------------------------------------
# 7. 探针注册表：held-out 审计 + 确定性轮换（补「长期过拟合」缺口）
# ---------------------------------------------------------------------------
@dataclass
class ProbeRegistry:
    """active 守卫集 / held-out 审计集的只读注册表。

    缺口背景：``strict_ids`` 只保证「巩固前后没换集」，但**长期盯着同一套
    64 探针做守卫**，优化器完全可能把这 64 条越刷越好、集合之外的能力悄悄
    退化——即守卫本身成为过拟合目标。Adhara2 用 ``+1.169 held-out domain
    margin`` 报告守卫没有把提升锁死在探针上；这里不移植它的数字，只移植
    「**判定集与审计集分离**」这条纪律。

    硬规则：
    * ``heldout_ids`` **永不**进入 ``guarded_probe_gate`` / ``selective_commit``
      的判定，只用于事后 margin 审计（写 notes / 证据 JSON）；
    * 轮换是显式、确定性、带 ``generation`` 指纹链的，不会被 ``strict_ids``
      误判成「换集攻击」；
    * active 与 held-out 严格不重叠，各自 id 唯一。
    """
    active_ids: List[str]
    heldout_ids: List[str]
    generation: int = 0

    def __post_init__(self) -> None:
        a, h = list(self.active_ids), list(self.heldout_ids)
        if not a or not h:
            raise ValueError("active / held-out 探针集都不得为空")
        if len(set(a)) != len(a) or len(set(h)) != len(h):
            raise ValueError("探针 id 必须唯一")
        if set(a) & set(h):
            raise ValueError("active 与 held-out 必须严格不重叠")
        self.active_ids, self.heldout_ids = a, h

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(
            {"active": self.active_ids, "heldout": self.heldout_ids,
             "generation": self.generation},
            sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def active_view(self, full: ProbeScores) -> ProbeScores:
        """从全量逐探针分数里切出 active 守卫集（判定专用）。"""
        if full.probe_ids is None:
            raise ValueError("全量分数必须声明 probe_ids 才能切分 active 集")
        pos = {pid: i for i, pid in enumerate(full.probe_ids)}
        if not set(self.active_ids).issubset(pos):
            raise ValueError("active 集有 id 不在全量分数里")
        idx = [pos[p] for p in self.active_ids]
        return ProbeScores(
            {p: [full.values[p][i] for i in idx] for p in PATHS},
            probe_ids=list(self.active_ids))

    def heldout_margin(self, before: ProbeScores, after: ProbeScores) -> float:
        """held-out 集上的平均 loss 改善（**只读审计，绝不参与判定**）。

        > 0 表示守卫没有把提升锁死在 active 探针上；< 0 是「守卫通过但
        集合外能力退化」的告警信号。对应论文 held-out domain margin 的语义，
        但本协议是合成数值协议，不宣称达到 ``+1.169``。
        """
        if before.probe_ids is None or after.probe_ids is None:
            raise ValueError("held-out 审计要求声明 probe_ids")
        pos_b = {pid: i for i, pid in enumerate(before.probe_ids)}
        pos_a = {pid: i for i, pid in enumerate(after.probe_ids)}
        ids = [p for p in self.heldout_ids if p in pos_b and p in pos_a]
        if not ids:
            return 0.0
        tot = 0.0
        for path in PATHS:
            for pid in ids:
                tot += float(before.values[path][pos_b[pid]]) - float(after.values[path][pos_a[pid]])
        return tot / (len(ids) * len(PATHS))

    def rotate(self, k: int = 8, seed: int = 0) -> "ProbeRegistry":
        """确定性轮换：从 held-out 换 k 条进 active，对应 active 退到 held-out。

        用固定 seed 的确定性洗牌（不引入随机依赖），``generation`` 递增并
        进指纹，使「轮换后的新 active 集」与「被攻击换掉的集」可区分。
        """
        import random as _rnd
        k = min(max(1, int(k)), len(self.active_ids), len(self.heldout_ids))
        rnd = _rnd.Random(int(seed) + int(self.generation) * 7919)
        out_a = rnd.sample(self.active_ids, k)
        in_h = rnd.sample(self.heldout_ids, k)
        new_a = [x for x in self.active_ids if x not in out_a] + in_h
        new_h = [x for x in self.heldout_ids if x not in in_h] + out_a
        return ProbeRegistry(new_a, new_h, self.generation + 1)


def calibrate_budget(step_fn, budgets: Sequence[float], rounds: int = 50) -> List[Dict[str, Any]]:
    """预算标定曲线：不同累计预算下长程漂移与接受率的**可选标定依据**。

    ``step_fn(state) -> candidate`` 给出一步候选；每个预算独立跑 ``rounds`` 轮。
    输出单调收敛的 (budget, 累计漂移, 接受轮数) 曲线，用来说明
    ``probe_budget`` 是**可标定常数**而非拍脑袋定值；不宣称找到最优预算。
    """
    out = []
    for budget in budgets:
        s = ProbeScores({p: [2.0] * 64 for p in PATHS})
        led = DriftLedger(budget=float(budget))
        acc, steps = 0.0, 0
        for _ in range(int(rounds)):
            cand = step_fn(s)
            v = guarded_probe_gate(s, cand, ledger=led)
            if v.accepted:
                acc += max(0.0, v.delta_max)
                s, steps = cand, steps + 1
        out.append({"budget": float(budget), "cumulative_drift_nat": round(acc, 6),
                    "accepted_rounds": steps, "spent": round(led.spent, 6)})
    return out


# ---------------------------------------------------------------------------
# 8. 自适应信任域：把常数预算收紧到历史漂移量级
# ---------------------------------------------------------------------------
class AdaptiveBudget(DriftLedger):
    """``DriftLedger`` 的自适应子类：按已接受漂移的 EMA 动态收缩剩余预算。

    缺口背景：``budget=0.5 nat`` 是预注册常数，比论文 50 睡眠的
    ``0.0055 ± 0.0034 nats`` 松了近两个数量级。硬调小会「拍脑袋」，
    所以改成信任域：每接受一步，用该步漂移的指数滑动平均给剩余预算
    乘一个 ≤1 的收缩因子。漂移越小，域越紧；零漂移步不收缩、仍放行。
    拒绝依旧不消耗预算、不触发收缩。
    """
    def __init__(self, budget: float = 0.5, alpha: float = 0.2,
                 tighten: float = 0.95) -> None:
        super().__init__(budget=budget)
        self.alpha = float(alpha)
        self.tighten = float(tighten)
        self.ema = 0.0

    def charge(self, dmax: float) -> None:
        d = max(0.0, float(dmax))
        super().charge(d)
        self.ema = self.alpha * d + (1.0 - self.alpha) * self.ema
        if d > 0.0:
            self.budget = max(self.spent, float(self.budget) * self.tighten)

    def as_dict(self) -> Dict[str, Any]:
        d = super().as_dict()
        d.update({"ema_drift": round(self.ema, 6), "adaptive": True})
        return d


# ---------------------------------------------------------------------------
# 9. 修正覆盖账本：correction-overwrite 与只读回放核对
# ---------------------------------------------------------------------------
@dataclass
class CorrectionLedger:
    """同 key 修正被后续轮覆盖的检测与 replay reconciliation。

    缺口背景：论文 four-way lifetime ablation 里，raw sleep 会把已写回的
    修正**覆盖掉**（correction-overwrite drop 44.4%），replay reconciliation
    把它救到 61.1%，代价 0.058 nat 漂移「unless guarded」。SIM 侧对应的
    系统层风险是：``_write_memory`` 按 (key, value) 去重，后续轮若对同一
    key 写入不同 value，先前被守卫接受的证据原文就静默失效。

    本账本只做**只读检测 + 回放确证**，不改主干、不自行改写记忆库：
    ``admission`` 记事件，``reconcile`` 由调用方给的只读 ``replay_fn``
    确证哪个 value 仍有效，返回需要恢复的条目列表。
    """
    committed: Dict[str, Tuple[str, int]] = field(default_factory=dict)
    overwritten: int = 0
    retained: int = 0
    reconciled: int = 0
    events: deque = field(default_factory=lambda: deque(maxlen=MAX_PENDING_OVERWRITES))
    event_count: int = 0
    overflow_rejected: int = 0

    def admission(self, key: str, value: str, round_index: int) -> bool:
        # 待确证队列是功能性状态：超限不静默丢弃（会漏回放确证），
        # 记数并保守拒绝新写入，由调用方按退化处理。
        if len(self.events) >= MAX_PENDING_OVERWRITES:
            self.overflow_rejected += 1
            return False
        """返回 True 表示可写；同 key 不同 value 记为覆盖候选（仍允许写）。"""
        old = self.committed.get(key)
        if old is not None and old[0] != value:
            self.overwritten += 1
            self.event_count += 1
            self.events.append({"key": key, "round": round_index,
                                "type": "overwrite", "old_round": old[1],
                                "old_value": old[0]})
        else:
            self.retained += 1
            if old is None:
                self.event_count += 1
                self.events.append({"key": key, "round": round_index, "type": "new"})
        self.committed[key] = (value, int(round_index))
        return True

    def coverage(self) -> float:
        tot = self.retained + self.overwritten
        return self.retained / tot if tot else 0.0

    def reconcile(self, replay_fn: Callable[[str, str], bool]) -> List[str]:
        """只读回放确证：返回**被覆盖的旧值**经回放判定仍应恢复的 key 列表。

        缺口背景：旧实现拿 ``self.committed[key]`` 的**当前值**去回放，
        但 correction-overwrite 要救的是「被后续轮盖掉的那条正确修正」。
        拿当前值回放等于问「错误覆盖是否已生效」，语义反了；这也让
        replay_fn 在真实写入路径上永远确证不出待恢复条目。现改为回放
        事件里记录的 ``old_value``（由外部只读回放器判定其是否仍有效）。
        """
        out = []
        for e in list(self.events):
            if e.get("type") != "overwrite":
                continue
            if bool(replay_fn(e["key"], e["old_value"])):
                self.reconciled += 1
                out.append(e["key"])
        # 已确证的待恢复条目出队（功能性状态有界）；new 事件仅作当轮记账。
        self.events.clear()
        return out

    def as_dict(self) -> Dict[str, Any]:
        return {"coverage": round(self.coverage(), 4),
                "overwritten": self.overwritten, "retained": self.retained,
                "reconciled": self.reconciled, "events": self.event_count,
                "pending": len(self.events),
                "overflow_rejected": self.overflow_rejected}


def parse_probe_eval(value: Any) -> ProbeScores:
    """把 ``probe_eval`` 的返回归一成 :class:`ProbeScores`。

    兼容三种形态（历史调用逐位不变）：

    * ``{"slow": [...], "live": [...]}``
    * ``dict`` 子类 / ``EvalScores`` 式 ``metrics`` 容器
    * 上述任一形态额外带 ``probe_ids``（人工预注册、只读，开启
      ``probe_strict_ids`` / ``ProbeRegistry`` 时需要）
    """
    if isinstance(value, ProbeScores):
        return value
    if not isinstance(value, dict):
        raise TypeError("probe_eval 必须返回含 slow/live 的 dict")
    ids = value.get("probe_ids")
    if "metrics" in value and "slow" not in value:
        raw = value["metrics"]
        ids = ids if ids is not None else value.get("probe_ids")
    else:
        raw = value
    try:
        scores = {p: [float(x) for x in raw[p]] for p in PATHS}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"probe_eval 缺少可用的 slow/live 逐探针分数：{exc}") from exc
    return ProbeScores(scores, probe_ids=None if ids is None else [str(i) for i in ids])


# ---------------------------------------------------------------------------
# 10. 自动轮换策略：把「何时轮换」从策略空位变成确定性判据
# ---------------------------------------------------------------------------
@dataclass
class RotationPolicy:
    """held-out margin 告警驱动的确定性轮换策略。

    缺口背景：``ProbeRegistry`` 的 held-out 审计**只读、只报警**，而
    ``rotate()`` 需要调用方自己决定何时调用——「何时轮换」是上一轮登记
    的策略空位。结果是集合外退化能被发现却不会被挡住。

    本策略把它闭环：连续 ``patience`` 轮 held-out margin < ``threshold``
    就触发一次确定性轮换（换 k 条），轮换后进入 ``cooldown`` 冷却避免抖动；
    轮换本身不改判定口径，只是把可疑探针搬进 active 集，让 ε 门去抓。

    全部状态是常数：3 个整数 + 事件总数计数 + 最近 ``MAX_AUDIT_EVENTS`` 条审计
    环形日志（``deque(maxlen=...)``），不引入随机依赖、不新增参数。
    """
    threshold: float = -0.05
    patience: int = 3
    cooldown: int = 10
    k: int = 8
    seed: int = 0
    alarm_streak: int = 0
    cooldown_left: int = 0
    rotations: int = 0
    alarms: int = 0
    events: deque = field(default_factory=lambda: deque(maxlen=MAX_AUDIT_EVENTS))
    event_count: int = 0
    #: 原地轮换：把新 active/held-out/generation 写回传入的 registry 对象，
    #: 让所有持有该对象引用的调用方（loop 的 cfg 与守卫段）自动看到新集，
    #: 无需改任何已有行 —— 这是把策略接进真实 step() 的关键。
    inplace: bool = False

    def observe(self, margin: float, registry: "ProbeRegistry",
                round_index: int = 0):
        """返回 ``(registry, rotated)``；rotated=True 时 registry 已换新。"""
        if self.cooldown_left > 0:
            self.cooldown_left -= 1
            self.alarm_streak = 0
            return registry, False
        bad = bool(margin < float(self.threshold))
        self.alarms += int(bad)
        self.alarm_streak = self.alarm_streak + 1 if bad else 0
        if self.alarm_streak >= max(1, int(self.patience)):
            new = registry.rotate(k=self.k, seed=self.seed)
            self.rotations += 1
            self.alarm_streak = 0
            self.cooldown_left = max(0, int(self.cooldown))
            self.event_count += 1
            self.events.append({"round": int(round_index), "margin": round(float(margin), 6),
                                "generation": new.generation})
            if self.inplace:
                registry.active_ids = list(new.active_ids)
                registry.heldout_ids = list(new.heldout_ids)
                registry.generation = new.generation
                return registry, True
            return new, True
        return registry, False

    def as_dict(self) -> Dict[str, Any]:
        return {"threshold": self.threshold, "patience": self.patience,
                "cooldown": self.cooldown, "rotations": self.rotations,
                "alarms": self.alarms, "events": self.event_count,
                "recent_events": len(self.events)}


def run_rotation_protocol(reg: "ProbeRegistry", step_fn, policy: RotationPolicy,
                          rounds: int = 200, epsilon: float = DEFAULT_EPSILON,
                          step_takes_registry: bool = False,
                          unpredictable_audit: bool = False):
    """自动轮换协议：返回 (告警次数, 轮换次数, 轮换后是否真的挡住隐藏退化)。

    ``step_fn(state) -> candidate`` 与 :func:`calibrate_budget` 同形。
    每轮先用当前 active 集做守卫判定（仍与统计门合取），再把 held-out
    margin 交给策略观察；策略触发轮换后，下一轮判定集就换了。
    """
    state = ProbeScores({p: [2.0] * (len(reg.active_ids) + len(reg.heldout_ids))
                         for p in PATHS},
                        probe_ids=list(reg.active_ids) + list(reg.heldout_ids))
    blocked_after_rotation = False
    checks = 0
    for r in range(int(rounds)):
        cand = (step_fn(state, reg) if step_takes_registry
                else step_fn(state))
        if unpredictable_audit:
            av0 = audit_probe_view(reg, state, r, seed=policy.seed)
            av1 = audit_probe_view(reg, cand, r, seed=policy.seed)
        else:
            av0, av1 = reg.active_view(state), reg.active_view(cand)
        v = guarded_probe_gate(av0, av1, epsilon=epsilon)
        checks += v.checks
        if policy.rotations > 0 and not v.accepted:
            blocked_after_rotation = True
        margin = reg.heldout_margin(state, cand)
        reg, rotated = policy.observe(margin, reg, r)
        if v.accepted:
            state = cand
        # 轮换后 state 的 probe_ids 顺序没变（仍是全量 id 列表），
        # active_view/heldout_margin 都按 id 取下标，故无需重排。
    return {"alarms": policy.alarms, "rotations": policy.rotations,
            "blocked_after_rotation": blocked_after_rotation,
            "checks": checks, "final_generation": reg.generation,
            "policy": policy.as_dict()}


def parse_entry_delta(raw: Any, name: str, judge_ids: Optional[Sequence[str]],
                      full_ids: Optional[Sequence[str]] = None) -> DeltaPatch:
    """把**外部只读 verifier** 给的单条目 delta 归一成 :class:`DeltaPatch`。

    缺口背景：``selective_commit`` 此前只是模块级实验接口，接线时最大的风险是
    调用方顺手用主干自评分/输出熵去填 ``deltas``，直接违反 L2 治理 G2。
    本函数把「delta 必须外部确证 + 必须与判定集逐位对齐」做成硬校验：

    * ``raw`` 只接受含 ``slow`` / ``live`` 的 dict，不接受标量或嵌入；
    * 若给的是全量探针顺序（``full_ids`` 长度）而判定集是 active 子集，
      按 **id 位置**切出 active 列，绝不按下标硬截（防换集错位）；
    * 长度对不上、非有限值一律抛错（按退化处理，不静默放行）。

    它不产生任何重要性分数，只做形状与来源约束的归一化。
    """
    if not isinstance(raw, dict) or not all(p in raw for p in PATHS):
        raise ValueError("entry delta 必须来自外部 verifier 且含 slow/live 逐探针 delta")
    out = {p: [float(x) for x in raw[p]] for p in PATHS}
    if len(out[PATHS[0]]) != len(out[PATHS[1]]) or not out[PATHS[0]]:
        raise ValueError("entry delta 双路径长度不一致或为空")
    if (full_ids is not None and judge_ids is not None
            and len(out[PATHS[0]]) == len(full_ids)
            and list(full_ids) != list(judge_ids)):
        pos = {str(pid): i for i, pid in enumerate(full_ids)}
        try:
            cols = [pos[str(pid)] for pid in judge_ids]
        except KeyError as exc:
            raise ValueError(f"判定集 id 不在全量分数里：{exc}") from exc
        out = {p: [out[p][i] for i in cols] for p in PATHS}
    if judge_ids is not None and len(out[PATHS[0]]) != len(judge_ids):
        raise ValueError("entry delta 与判定集未逐位对齐")
    return DeltaPatch(name, out)


def calibrate_rotation_threshold(reg: "ProbeRegistry", step_fn,
                                 thresholds: Sequence[float], rounds: int = 200,
                                 patience: int = 3, cooldown: int = 10,
                                 k: int = 32, seed: int = 0) -> List[Dict[str, Any]]:
    """轮换阈值**标定曲线**：把「−0.0005 是标定过的灵敏度」变成机器可读证据。

    缺口背景：``RotationPolicy.threshold`` 此前只是注释里的一句
    「按本协议单轮 margin ≈ −0.00094 标定」，没有可复跑的标定依据，
    且轮换策略的超参被如实登记为「无最优性证据」。

    本函数对多个阈值各跑一次 :func:`run_rotation_protocol`，输出
    (threshold → alarms / rotations / 是否真的挡住 / 最终 generation) 曲线。
    它证明阈值**可标定**（过松不触发、适中触发并拦截、过紧噪声抖动），
    但**不宣称找到最优阈值**：曲线只在同一固定 seed 合成协议内有效。
    """
    out: List[Dict[str, Any]] = []
    for th in thresholds:
        pol = RotationPolicy(threshold=float(th), patience=patience,
                             cooldown=cooldown, k=k, seed=seed)
        r = run_rotation_protocol(reg, step_fn, pol, rounds=rounds)
        out.append({"threshold": float(th),
                    "alarms": r["alarms"], "rotations": r["rotations"],
                    "blocked_after_rotation": r["blocked_after_rotation"],
                    "final_generation": r["final_generation"],
                    "checks": r["checks"]})
    return out


def audit_probe_view(reg: "ProbeRegistry", full: ProbeScores,
                     round_index: int, seed: int = 0,
                     extra: int = 1) -> ProbeScores:
    """本轮**不可预测审计视图**：active ∪ 确定性抽样的 ``extra`` 条 held-out。

    缺口背景：``RotationPolicy`` 的轮换是「告警 → 把旧 held-out 搬进 active」，
    对**固定**退化源有效，但面对每轮换位的持续游走漂移，新漂移恰好又落在
    新的 held-out 里，轮换永远慢一步。600 轮协议实测 100 代轮换、
    ``blocked_after_rotation=False``——这是轮换策略的结构性边界，不是调参问题。

    修法：每轮按 ``(seed, round_index)`` 确定性抽 ``extra`` 条 held-out
    临时并入本轮判定集。抽样对优化器不可预测（它不知道本轮哪条会被查），
    又不改注册表、不新增常驻状态、检查量只 +``2·extra`` 项（常数）。
    ``heldout_margin`` 仍用全集 reg 审计，两者职责不混。
    """
    if full.probe_ids is None:
        raise ValueError("审计视图要求全量分数声明 probe_ids")
    pos = {str(pid): i for i, pid in enumerate(full.probe_ids)}
    h = list(reg.heldout_ids)
    k_extra = min(max(0, int(extra)), len(h))
    picked = []
    for j in range(k_extra):
        k = (int(seed) * 7919 + int(round_index) * 104729 + j * 31) % len(h)
        cand = h[k]
        if cand not in picked:
            picked.append(cand)
    ids = list(reg.active_ids) + picked
    if len(set(ids)) != len(ids) or not set(ids).issubset(pos):
        raise ValueError("审计视图 id 冲突或不在全量分数里")
    return ProbeScores(
        {p: [full.values[p][pos[pid]] for pid in ids] for p in PATHS},
        probe_ids=list(ids))


# ---------------------------------------------------------------------------
# 11. 按用户隔离的信任状态机 + 常数状态上限核算
# ---------------------------------------------------------------------------
MAX_TRUST_USERS = 64

MAX_AUDIT_EVENTS = 8
"""纯审计事件日志的环形上限（只留最近 N 条 + 总数计数）。"""

MAX_PENDING_OVERWRITES = 64
"""CorrectionLedger 待回放确证队列的**功能性**上限。

超出不静默丢弃（会漏确证），而是记 ``overflow_rejected`` 并保守拒绝新写入。
"""
"""隔离账本的最大用户数（常数上限，杜绝无界 dict 撑爆常驻状态）。"""


@dataclass
class IsolatedTrustLedger:
    """``TrustLedger`` 的按用户隔离版本。

    缺口背景：论文强调 ``<BOS>-isolated, prior-anchored`` 的 **per-user**
    快权重；SIM 侧接入时却把 ``_trust_ledger`` 做成 loop 实例上的**单个标量**。
    于是一个用户被投毒进入隔离期，会把所有其他用户的信任一起拖下去
    （跨用户污染），与「用户隔离」的声明自相矛盾。

    本类按 ``user_id`` 分账，逐用户独立恢复；超出 ``MAX_TRUST_USERS`` 的新用户
    按**保守拒绝**（不静默复用默认信任，也不无界增长），并给出可审计计数。
    """
    ledgers: Dict[str, TrustLedger] = field(default_factory=dict)
    unknown_rejected: int = 0

    def get(self, user_id: str) -> Optional[TrustLedger]:
        key = str(user_id or "default")
        if key in self.ledgers:
            return self.ledgers[key]
        if len(self.ledgers) >= MAX_TRUST_USERS:
            self.unknown_rejected += 1
            return None
        self.ledgers[key] = TrustLedger()
        return self.ledgers[key]

    def step(self, user_id: str, result: AdmissionResult) -> Optional[float]:
        led = self.get(user_id)
        return None if led is None else led.step(result)

    def as_dict(self) -> Dict[str, Any]:
        return {"users": len(self.ledgers),
                "max_users": MAX_TRUST_USERS,
                "unknown_rejected": self.unknown_rejected,
                "trust": {k: round(v.trust, 4) for k, v in self.ledgers.items()}}


def guard_state_bytes_full(n_probes: int = 64) -> Dict[str, int]:
    """全链路常驻状态的**精确字节核算**（之前只写了「+常数账本」）。

    口径：float64 = 8 B、int = 8 B、bool = 1 B；每个隔离用户一个 TrustLedger
    (trust float + 2 int)，额外开销不含探针 id 字符串（只读注册表由调用方持有，
    且人工预注册、不计入守卫引入的常驻状态）。给出**上限**用于可证伪判据。
    """
    probe_baseline = guard_state_bytes(n_probes)
    ledgers = {
        "drift_ledger": 2 * 8 + 2 * 8,                 # budget/spent + steps/rejected
        "weight_sub_ledger": 2 * 8 + 2 * 8,
        "memory_sub_ledger": 2 * 8 + 2 * 8,
        "trust_isolated": MAX_TRUST_USERS * (8 + 2 * 8),
        "rotation_policy": 8 + 6 * 8,                   # threshold + 6 计数/超参
        # 有界待确证队列（MAX_PENDING_OVERWRITES 条 dict）+ 环形审计日志：
        # 此前登记为「事件列表不常驻」，与实现不符；现按上限计入常数状态。
        "correction_ledger": 4 * 8 + MAX_PENDING_OVERWRITES * 64,
        "rotation_events": 2 * 8 + MAX_AUDIT_EVENTS * 64,
    }
    return {"probe_baseline": probe_baseline,
            "ledgers": ledgers,
            "ledger_total": sum(ledgers.values()),
            "total_upper_bound": probe_baseline + sum(ledgers.values())}


# ---------------------------------------------------------------------------
# 12. 字段级原地状态捕获/恢复（保持对象同一性）
# ---------------------------------------------------------------------------
def capture_object_state(obj: Any) -> Optional[Dict[str, Any]]:
    """把 dataclass 实例的**字段值**逐个深拷贝成可回滚快照。

    缺口背景：``system_snapshot`` 直接 ``deepcopy`` 了 ``cfg.probe_registry``
    与 ``cfg.rotation_policy``，``system_restore`` 又把副本赋回 cfg —— 回滚后
    ``loop.config.probe_registry is reg`` 变成 False，外部持有的引用与 cfg 不再是
    同一对象。这与 ``RotationPolicy(inplace=True)``「所有持有引用的调用方同步
    生效」的承诺正面冲突：轮换时同步、回滚时悄悄分叉。

    本工具只拷字段、不拷对象：恢复时 ``setattr`` 写回**原对象**，``is`` 恒为真。
    """
    if obj is None or not dataclasses.is_dataclass(obj):
        return None
    return {f.name: copy.deepcopy(getattr(obj, f.name))
            for f in dataclasses.fields(obj)}


def restore_object_state(obj: Any, snap: Optional[Dict[str, Any]]) -> bool:
    """把 :func:`capture_object_state` 的快照**原地**写回同一对象。"""
    if obj is None or snap is None or not dataclasses.is_dataclass(obj):
        return False
    try:
        allowed = {f.name for f in dataclasses.fields(obj)}
        for name, value in snap.items():
            if name in allowed:
                setattr(obj, name, value)
        return True
    except Exception:                                  # noqa: BLE001
        return False
