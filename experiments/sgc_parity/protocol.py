# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""追平判据 —— 把"在完全 SGC 纯度下追平 attention"写成机器可读的裁决。

为什么需要它
------------
"追平"这个词最容易被滥用：换更大的模型、喂更多 token、只挑好看的一列、
或者说"我们的 loss 也能降"。本模块把追平钉死成三个同时成立的量：

1. **预算口径成立**：等 token 或等 FLOPs 由构造/账本满足，参数对齐 ≤ 5%
   （直接复用 ``equal_budget`` 的 ``X-equal-budget`` / ``X-param-budget`` 闸门）。
2. **质量成立**：held-out 逐窗配对下，``ppl_sc / ppl_ts ≤ ppl_ratio_max``，
   且 logloss 差值 ``(sc - ts)`` 的 bootstrap 95% 上界 ``≤ 0``。
   只比点估计不算 —— 那是"两边差不多"而不是"追平"。
3. **成本成立**：等 token 口径下 SGC 的吞吐不低于基线 ``min_throughput_ratio``。
   如果 SGC 要花更多墙钟时间才追平，那就只是"用时间买精度"，不是架构收益。

裁决输出三档：

* ``parity``   —— 三条全过，可以在**限定预算**下说"追平"；
* ``not_yet``  —— 预算/成本过、质量没过，说明差距仍然存在（附差值）；
* ``invalid``  —— 预算口径或纯度不成立，数字一律不可引用。

纯度由调用方注入（``purity`` 字段），本模块不复用 attention 做任何计算。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Optional

__all__ = [
    "ParityCriterion",
    "extract_metrics",
    "judge",
    "VERDICTS",
]

VERDICTS = ("parity", "not_yet", "invalid")


@dataclass(frozen=True)
class ParityCriterion:
    """追平判据的容差。默认值即"严格追平"，放宽必须显式记录在报告里。"""

    #: held-out 困惑度上限：SGC 不超过 TS 的 1.02 倍。
    ppl_ratio_max: float = 1.02
    #: 配对 logloss 差（sc - ts）的 95% CI 上界上限；≤0 表示统计上不劣。
    logloss_ci_upper_max: float = 0.0
    #: 参数对齐偏差上限（非嵌入参数）。
    param_dev_max: float = 0.05
    #: 等 token 口径下吞吐比下限（SGC tokens/s ÷ TS tokens/s）。
    min_throughput_ratio: float = 0.90
    #: 是否要求模型纯净（学生臂无任何 attention 模块/配置）。
    require_purity: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _get(d: Mapping[str, Any], *path: str, default: Any = None) -> Any:
    cur: Any = d
    for key in path:
        if not isinstance(cur, Mapping) or key not in cur:
            return default
        cur = cur[key]
    return cur


def extract_metrics(report: Mapping[str, Any]) -> Dict[str, Any]:
    """从 ``equal_budget`` 报告里抽出判据需要的全部量（缺失即为 ``None``）。"""
    paired = report.get("paired") or {}
    budget_sc = _get(report, "budget", "simplcore", default={}) or {}
    budget_ts = _get(report, "budget", report.get("baseline", "transformer"),
                     default={}) or {}
    sc_tokens = float(budget_sc.get("tokens_trained") or 0)
    ts_tokens = float(budget_ts.get("tokens_trained") or 0)
    sc_wall = float(budget_sc.get("wall_seconds") or 0)
    ts_wall = float(budget_ts.get("wall_seconds") or 0)
    throughput_sc = sc_tokens / sc_wall if sc_wall > 0 else None
    throughput_ts = ts_tokens / ts_wall if ts_wall > 0 else None
    throughput_ratio = (
        throughput_sc / throughput_ts
        if throughput_sc and throughput_ts else None)
    ci = paired.get("ci95_diff")
    return {
        "mode": report.get("mode"),
        "preset": report.get("preset"),
        "baseline": report.get("baseline"),
        "seed": report.get("seed"),
        "dry_run": bool(report.get("dry_run", paired.get("n_windows", 0) == 0)),
        "equal_budget_passed": bool(_get(report, "gates", "X-equal-budget", "passed",
                                        default=False)),
        "param_deviation": _get(report, "gates", "X-param-budget", "actual_deviation"),
        "ppl_sc": paired.get("ppl_simplcore"),
        "ppl_ts": paired.get("ppl_baseline"),
        "ppl_ratio": paired.get("ppl_ratio_sc_over_baseline"),
        "mean_logloss_diff_sc_minus_ts": paired.get("mean_loss_diff_sc_minus_baseline"),
        "ci95_diff": list(ci) if ci is not None else None,
        "paired_windows": paired.get("n_windows"),
        "sc_wins": paired.get("sc_wins"),
        "ts_wins": paired.get("ts_wins"),
        "tokens_sc": sc_tokens,
        "tokens_ts": ts_tokens,
        "wall_seconds_sc": sc_wall,
        "wall_seconds_ts": ts_wall,
        "throughput_ratio_sc_over_ts": throughput_ratio,
    }


def judge(report: Mapping[str, Any], criterion: Optional[ParityCriterion] = None,
          purity: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """裁决一次等预算对照是否"追平"。

    Args:
        report: ``equal_budget.run_comparison`` 的返回值。
        criterion: 容差；``None`` 用严格默认值。
        purity: 学生臂纯度证据，形如
            ``{"attention_free": True, "asserted": {...}}``。``None`` 表示未验证，
            若 ``criterion.require_purity`` 则判 ``invalid``。

    Returns:
        含 ``verdict`` / ``checks`` / ``metrics`` / ``reasons`` / ``criterion`` 的 dict，
        可直接 ``json.dumps`` 进账本。
    """
    crit = criterion or ParityCriterion()
    m = extract_metrics(report)
    checks: Dict[str, Dict[str, Any]] = {}
    reasons: List[str] = []

    # --- 1. 口径有效性 ---------------------------------------------------
    checks["budget_equal"] = {
        "passed": m["equal_budget_passed"] and not m["dry_run"],
        "detail": (f"tokens sc={m['tokens_sc']:.0f} ts={m['tokens_ts']:.0f}"
                   if not m["dry_run"] else "dry_run：无训练、无配对评估"),
    }
    param_dev = m["param_deviation"]
    checks["param_aligned"] = {
        "passed": param_dev is not None and float(param_dev) <= crit.param_dev_max,
        "detail": f"deviation={param_dev}（上限 {crit.param_dev_max}）",
    }
    purity_ok = bool(purity and purity.get("attention_free"))
    checks["purity"] = {
        "passed": purity_ok,
        "detail": ("学生臂 attention_free=True" if purity_ok
                   else "未提供纯度证据（或学生臂含 attention）"),
    }

    # --- 2. 质量 ---------------------------------------------------------
    ratio = m["ppl_ratio"]
    ci = m["ci95_diff"]
    checks["ppl_within_tolerance"] = {
        "passed": ratio is not None and float(ratio) <= crit.ppl_ratio_max,
        "detail": (f"ppl_ratio={ratio}（上限 {crit.ppl_ratio_max}）"
                   if ratio is not None else "无配对 ppl"),
    }
    checks["paired_ci_not_worse"] = {
        "passed": bool(ci is not None and len(ci) == 2 and ci[1] <= crit.logloss_ci_upper_max),
        "detail": (f"ci95_diff={ci}（上界上限 {crit.logloss_ci_upper_max}）"
                   if ci is not None else "无配对 CI"),
    }

    # --- 3. 成本 ---------------------------------------------------------
    thr = m["throughput_ratio_sc_over_ts"]
    checks["throughput_floor"] = {
        "passed": thr is not None and thr >= crit.min_throughput_ratio,
        "detail": (f"throughput_ratio={thr:.3f}（下限 {crit.min_throughput_ratio}）"
                   if thr is not None else "缺墙钟时间，无法比对吞吐"),
    }

    invalid_reasons = [name for name in ("budget_equal", "param_aligned", "purity")
                       if not checks[name]["passed"]]
    quality_reasons = [name for name in ("ppl_within_tolerance", "paired_ci_not_worse",
                                         "throughput_floor")
                       if not checks[name]["passed"]]

    if invalid_reasons:
        verdict = "invalid"
        reasons.append("口径/纯度不成立：" + "、".join(invalid_reasons) + "——数字不可引用")
    elif quality_reasons:
        verdict = "not_yet"
        reasons.append("口径成立但质量/成本未达标：" + "、".join(quality_reasons))
        if m["mean_logloss_diff_sc_minus_ts"] is not None:
            reasons.append(
                f"配对 logloss 差 sc-ts={m['mean_logloss_diff_sc_minus_ts']:+.4f}"
                f"（{(m['sc_wins'] or 0)}/{m['paired_windows'] or 0} 窗 SGC 更优）")
    else:
        verdict = "parity"
        reasons.append("等预算、参数对齐、纯度、ppl 容差、配对 CI、吞吐下限全部通过")

    return {
        "verdict": verdict,
        "claim_scope": (f"仅在 {'等 token' if m['mode'] == 'equal_token' else '等 FLOPs'} "
                        f"口径、preset={m['preset']}、seed={m['seed']} 下成立"
                        if verdict == "parity" else "不支撑任何无限定宣称"),
        "checks": checks,
        "metrics": m,
        "reasons": reasons,
        "criterion": crit.to_dict(),
        "purity": dict(purity) if purity else None,
    }
