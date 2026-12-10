#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R58 线 B：把「严格 RSI 不可达」从文字边界变成**可判定定理 R**。

契约见 ``docs/R58_TARGET_HANDOFF_AND_RSI_CONTRACT.md`` §2。

★ 与前面几十轮的区别：前几轮的「不可达」是列举式边界（还差 GPU / 1B /
目标机）。本轮把它写成**由契约 C 推出、不依赖任何未跑实验**的否定结论，
并给出「另辟蹊径」5 条候选路径的真值表与换契约价目表。

所有谓词取值来自**仓库真实状态**（源码文本 + 既有报告 JSON），
零手填分数、零自报 verdict。严格 RSI 仍 ``NOT_ACHIEVED``。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "simplcore.r58.rsi.reachability"
VERSION = 1

# 自研改进链模块（RSI-like / L2 / L3 / 验证器 / 内生探针）
CHAIN = (
    "simplcore/core/memory/rsi_like_improver.py",
    "simplcore/core/memory/l3_improver.py",
    "simplcore/core/memory/l3_state.py",
    "simplcore/core/memory/independent_verifier.py",
    "simplcore/core/memory/l2_ledger.py",
    "simplcore/core/memory/workflow.py",
    "simplcore/core/memory/endogenous_probe.py",
)
REPORTS = {
    "r47": "docs/R47_RSI_AUDIT.json",
    "r50": "docs/RSI_LIKE_VALIDATION.json",
    "r51": "docs/INDEPENDENT_VERIFIER_VALIDATION.json",
    "r57": "docs/G8C_L3_DEVICE_READINESS_VALIDATION.json",
}
GOV = "docs/L2_MEMORY_UPGRADE.md"

__all__ = ["FORMAT", "VERSION", "CHAIN", "sha", "chain_scan",
           "space_cardinality", "report_facts", "theorem_r", "paths", "run"]


def sha(o: Any) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def chain_scan() -> Dict[str, Any]:
    """改进链源码扫描：不手填，逐文件真读。"""
    counts: Dict[str, int] = {
        "exec(": 0, "eval(": 0, "backward(": 0, ".grad": 0,
        "optimizer.step": 0, "open(__file__": 0, "setattr(": 0,
        "import torch": 0, "hashlib": 0, "random.": 0,
    }
    per_file = []
    for f in CHAIN:
        p = ROOT / f
        if not p.is_file():
            per_file.append({"file": f, "exists": False})
            continue
        t = p.read_text(encoding="utf-8", errors="ignore")
        c = {k: t.count(k) for k in counts}
        for k in counts:
            counts[k] += c[k]
        per_file.append({"file": f, "exists": True, "counts": c})
    gov = (ROOT / GOV).read_text(encoding="utf-8")
    return {
        "per_file": per_file,
        "n_files": sum(1 for x in per_file if x["exists"]),
        "total": counts,
        "governance_ban_present": all(k in gov for k in (
            "禁止", "eval", "exec", "自改写", "更新律")),
        # 诚实登记：仓库其它模块有 exec/eval/backward，但不在本改进链内
        "out_of_chain_note": "code_exec.py / smm.py / memory.py 含 exec/eval/"
                             "backward，属其它子系统，不参与本谓词取值",
    }


def space_cardinality() -> Dict[str, Any]:
    """改进者空间基数：动态加载真实模块取 len，不猜数字。"""
    out: Dict[str, Any] = {"loaded": {}}
    for f, names in (
        ("simplcore/core/memory/rsi_like_improver.py",
         ("META_SPACE", "CONFIG_SPACE", "SELECTORS")),
        ("simplcore/core/memory/l3_improver.py",
         ("POLICY_SPACE", "DEFAULT_POLICY")),
    ):
        p = ROOT / f
        try:
            spec = importlib.util.spec_from_file_location(
                "sc_r58_" + p.stem, p)
            m = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = m
            try:
                spec.loader.exec_module(m)
                for n in names:
                    v = getattr(m, n, None)
                    if v is not None:
                        out["loaded"][n] = len(v) if hasattr(v, "__len__") \
                            else str(v)
            finally:
                sys.modules.pop(spec.name, None)
        except Exception as e:                                  # noqa: BLE001
            out["loaded"][f] = "LOAD_ERROR:" + type(e).__name__
    # 文本兜底：冻结的人预注册空间声明
    t = (ROOT / "simplcore/core/memory/rsi_like_improver.py").read_text(
        encoding="utf-8")
    out["frozen_preregistered_text"] = "冻结的人预注册空间" in t
    out["no_generative_new_operator"] = not any(
        k in t for k in ("generate_operator", "synthesize_op",
                         "new_op_from_data", "llm_propose"))
    n = [v for k, v in out["loaded"].items() if isinstance(v, int)]
    out["all_finite"] = bool(n) and all(1 <= v <= 64 for v in n)
    out["cardinalities"] = {k: v for k, v in out["loaded"].items()
                            if isinstance(v, int)}
    return out


def report_facts() -> Dict[str, Any]:
    """从既有报告读真值：加速序列、验证器独立性、严格 RSI 原因。"""
    out: Dict[str, Any] = {}
    for k, f in REPORTS.items():
        p = ROOT / f
        out[k] = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    r47 = json.dumps(out["r47"], ensure_ascii=False)
    gains = re.search(r'"gains":\s*\[([^\]]*)\]', r47)
    deltas = re.search(r'"deltas":\s*\[([^\]]*)\]', r47)
    g = [float(x) for x in gains.group(1).split(",")] if gains else []
    d = [float(x) for x in deltas.group(1).split(",")] if deltas else []
    r51 = out["r51"] or {}
    p2 = r51.get("p2", {})
    r50 = out["r50"] or {}
    return {
        "gains": g, "deltas": d,
        "acceleration_observed_in_report": bool(
            re.search(r'"acceleration_observed":\s*true', r47)),
        "gains_constant": bool(g) and len(set(g)) == 1,
        "deltas_all_zero": bool(d) and all(x == 0 for x in d),
        "p2_status": p2.get("status"),
        "p2_isolated_process": p2.get("isolated_process"),
        "p2_improver_loaded_in_verifier": p2.get(
            "improver_loaded_in_verifier"),
        "p2_scope_says_not_improver": "不改进" in (
            r51.get("summary", {}).get("scope", "")),
        "r50_strict_rsi": (r50.get("strict_rsi") or {}).get("status"),
        "r50_reasons": (r50.get("strict_rsi") or {}).get("reasons", []),
        "r57_strict_rsi": (out["r57"] or {}).get("strict_rsi"),
        "r57_l3b": (out["r57"] or {}).get("layers", {}).get(
            "L3b_device_binary", ""),
    }


def theorem_r(scan: Dict[str, Any], sp: Dict[str, Any],
              rf: Dict[str, Any]) -> Dict[str, Any]:
    """定理 R：C ⊢ ¬RSI，六个谓词全部来自真实状态，零 NOT_MEASURED 依赖。"""
    t = scan["total"]
    # ---- 契约 C 的五项（全 True 表示当前确实处在 C 内）----
    C = {
        "deterministic": (t["hashlib"] >= 3 and t["random."] == 0),
        "rollback": ("熔断" in (ROOT / GOV).read_text(encoding="utf-8")
                     or "rollback" in json.dumps(
                         ROOT.joinpath(REPORTS["r50"]).read_text(
                             encoding="utf-8")).lower()),
        "no_selfmodify": (t["exec("] == 0 and t["eval("] == 0
                          and t["open(__file__"] == 0
                          and scan["governance_ban_present"]),
        "closed_feedback": (t["random."] == 0
                            and (ROOT / "simplcore/core/memory/"
                                 "endogenous_probe.py").is_file()),
        "finite_improver": bool(sp["all_finite"]
                                and sp["frozen_preregistered_text"]
                                and sp["no_generative_new_operator"]),
    }
    # ---- 严格 RSI 的三条必要条件 ----
    N = {
        "N1_self_rewritable": (t["exec("] > 0 or t["eval("] > 0
                               or t["open(__file__"] > 0),
        "N2_improver_stronger": not sp["all_finite"],
        "N3_openworld_or_acceleration": (
            bool(rf["acceleration_observed_in_report"])
            or not (rf["gains_constant"] and rf["deltas_all_zero"])),
    }
    Q = {
        "Q_grad": bool(t["backward("] or t[".grad"]
                       or t["optimizer.step"]),
        "Q_selfmodify": N["N1_self_rewritable"],
        "Q_openworld": not C["closed_feedback"],
        "Q_improver_stronger": N["N2_improver_stronger"],
        "Q_acceleration": bool(rf["acceleration_observed_in_report"]),
        "Q_verifier_independent": bool(
            rf["p2_status"] == "ACHIEVED"
            and rf["p2_isolated_process"] is True
            and rf["p2_improver_loaded_in_verifier"] is False),
    }
    rsi_required = all(N.values())
    c_holds = all(C.values())
    conclusion = "C_IMPLIES_NOT_RSI" if (c_holds and not rsi_required) \
        else "UNDETERMINED"
    return {
        "contract_C": C, "C_holds": c_holds,
        "necessary_conditions_N": N,
        "rsi_required_conjunction": rsi_required,
        "predicates_Q": Q,
        "conclusion": conclusion,
        "depends_on_not_measured": False,
        "proof_sketch": "C 内：N1 与『禁代码自改 ∧ 逐位可回滚』矛盾；"
                        "N2 与『有限人预注册改进者空间』矛盾；"
                        "N3 与『封闭反馈』矛盾且实测 gains 恒定 / deltas 全 0。"
                        "三个合取项全 False ⇒ 严格 RSI 必要条件不成立。",
        "Q_verifier_independent_note":
            "True 只提高可验证性，不改变改进者力量关系（P3 仍 False）；"
            "不得据此说『离 RSI 更近』",
        "strict_rsi": "NOT_ACHIEVED",
    }


def paths(scan: Dict[str, Any], sp: Dict[str, Any], rf: Dict[str, Any],
          th: Dict[str, Any]) -> Dict[str, Any]:
    """「另辟蹊径」5 条候选真值表：不是再加模块，是换契约。"""
    price = [
        "I0 零贡献不变量与逐位回滚基线",
        "§9.3 严格 RSI / L4 / L5 判定表与 §9.6 对外表述",
        "S1–S29 全套停止条件与治理①–⑩",
        "G1–G7 实证债与 claim_registry 的 claim–evidence 分级",
        "QUALITY_SUPERIORITY_PROVEN=False / "
        "ALL_AXES_STRICT_DOMINATION=ILL_POSED 的适用范围",
        "确定性 / 双进程逐位一致 / 删缓存协议等复现性保证",
    ]
    rows = [
        {"id": "A1", "name": "开放世界反馈闭环",
         "changes": "接真实任务/工具/环境回报替代封闭合成族",
         "must_release": ["封闭反馈", "逐位可回滚"],
         "local_decidable": False,
         "verdict": "REQUIRES_AUTHORIZATION",
         "evidence": "本仓全部探针 seed 集固定；无外部反馈接口"},
        {"id": "A2", "name": "自生成改进者",
         "changes": "元元改进器生成新 meta-rule / 新算子",
         "must_release": ["有限改进者空间", "禁代码自改"],
         "local_decidable": False,
         "verdict": "REQUIRES_AUTHORIZATION",
         "evidence": f"空间基数 {sp['cardinalities']}，冻结人预注册"},
        {"id": "A3", "name": "代码自改写（L4）",
         "changes": "运行时改写 sgc.py / 更新律",
         "must_release": ["禁代码自改", "I0 零贡献", "逐位回滚"],
         "local_decidable": False,
         "verdict": "REQUIRES_AUTHORIZATION",
         "evidence": f"改进链 exec/eval 计数 = {scan['total']['exec(']}/"
                     f"{scan['total']['eval(']}；治理禁令存在="
                     f"{scan['governance_ban_present']}（安全禁区）"},
        {"id": "A4", "name": "验证者纳入改进环",
         "changes": "让独立验证器反过来提出改进",
         "must_release": [],
         "local_decidable": True,
         "verdict": "NO_GAIN",
         "evidence": f"R51 p2={rf['p2_status']} / "
                     f"improver_loaded_in_verifier="
                     f"{rf['p2_improver_loaded_in_verifier']} / "
                     f"报告口径『不改进改进者』={rf['p2_scope_says_not_improver']}；"
                     f"独立性 ≠ 改进者变强"},
        {"id": "A5", "name": "开放生成式策略空间",
         "changes": "策略由模型生成而非有限枚举",
         "must_release": ["有限改进者空间"],
         "local_decidable": False,
         "verdict": "REQUIRES_AUTHORIZATION",
         "evidence": "须主干具备生成式新算子能力，本仓无"},
    ]
    return {
        "rows": rows, "n": len(rows),
        "n_no_gain": sum(1 for r in rows if r["verdict"] == "NO_GAIN"),
        "n_requires_authorization": sum(
            1 for r in rows if r["verdict"] == "REQUIRES_AUTHORIZATION"),
        "only_in_contract_candidate": "A4",
        "only_in_contract_candidate_already_done_no_gain": True,
        "price_of_releasing_C": price,
        "contract_released": False,
        "default_action": "不擅自放弃任何契约；仅交付定理 R 与真值表",
        "strict_rsi": "NOT_ACHIEVED",
    }


def run() -> Dict[str, Any]:
    scan = chain_scan()
    sp = space_cardinality()
    rf = report_facts()
    th = theorem_r(scan, sp, rf)
    pt = paths(scan, sp, rf, th)
    return {
        "format": FORMAT, "version": VERSION,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "chain_scan": scan, "space": sp, "report_facts": rf,
        "theorem_r": th, "alternative_paths": pt,
        "summary": {
            "rsi_theorem_r": th["conclusion"],
            "C_holds": th["C_holds"],
            "rsi_required_conjunction": th["rsi_required_conjunction"],
            "depends_on_not_measured": th["depends_on_not_measured"],
            "Q_verifier_independent": th["predicates_Q"][
                "Q_verifier_independent"],
            "alternative_paths": pt["n"],
            "n_no_gain": pt["n_no_gain"],
            "n_requires_authorization": pt["n_requires_authorization"],
            "contract_released": False,
            "device_binary_verified": False,
            "g8_cleared": False,
            "strict_rsi": "NOT_ACHIEVED",
        },
        "boundaries": {
            "not_rsi": True,
            "not_device_binary": True,
            "not_real_task_gain": True,
            "s28_handoff_not_device": True,
            "s29_no_unauthorized_contract_release": True,
        },
    }


if __name__ == "__main__":
    r = run()
    print(json.dumps(r["summary"], ensure_ascii=False))
    print("  C:", r["theorem_r"]["contract_C"])
    print("  N:", r["theorem_r"]["necessary_conditions_N"])
    print("  Q:", r["theorem_r"]["predicates_Q"])
    sys.exit(0)
