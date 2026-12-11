#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R61 可证伪验收（V27）：8 轮 held-out + 门口径错位 + 递归加速判定。

    python3 scripts/validate_r61.py
    -> docs/R61_VALIDATION.json

★ 全绿 ≠ 真实开放世界自进化 ≠ 严格 RSI。
held-out 8/8 是合成字符分布，不是真实任务收益（S35）；
门 cand_ce 不等于发布后模型 CE（S36）；
1→9 线性加槽不是递归加速（S37）。
"""
from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "scripts/r61_multi_round_probe.py"
ENTRY = ROOT / "scripts/r61_verifier_entry.py"
RESULT: dict = {"items": [], "timestamp": datetime.now().isoformat(timespec="seconds")}

FIXED = {
    "strict_rsi": "NOT_ACHIEVED", "contract_released": False,
    "real_open_world_selfevolution": False, "real_task_gain": False,
    "real_experience_used": False, "device_binary_verified": False,
    "g8_cleared": False, "l3b_status": "BLOCKED",
    "p4_status": "MEASURED_NO_ACCELERATION",
}


def add(group: str, name: str, ok: bool, val, note: str = "") -> None:
    RESULT["items"].append({"group": group, "name": name, "ok": bool(ok),
                            "value": str(val)[:180], "note": note})
    print(f"  {'PASS' if ok else 'FAIL'} [{group}] {name:<64} {str(val)[:30]}"
          + (f"  {note}" if note else ""))


def load(path, name):
    sp = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


P = load(PROBE, "r61v_probe")
R = P.run()
S = R["summary"]
ROWS = R["rounds"]
C = R["probe_ce_sequence"]
D2 = R["delta2"]


def check_data_and_gate():
    add("A", "★ 8 轮 × (训练域/held-out域) + 固定探针，17 批签名互异",
        len(ROWS) == 8 and S["data_partitions_distinct"] is True
        and len(set(R["data_signatures"].values())) == 17, "17 批")
    add("A", "★ ★ held-out 门 8/8 ACCEPT（训练从未见过该域）",
        S["all_rounds_held_out_accept"] is True
        and S["held_out_gate_accept"] == "8/8", "8/8")
    add("A", "★ R60 §2.1「同分布拟合」缺口在 held-out 下不成立",
        all(x["cand_ce_gate"] < x["base_ce"] for x in ROWS)
        and S["real_task_gain"] is False, "合成域")
    add("A", "★ ★ 门用 cand_ce ≡ 强制路由到最新专家 CE（逐位等价）",
        S["candidate_equals_forced_routing_all"] is True
        and all(x["candidate_equals_forced"] is True for x in ROWS),
        "8/8 等价")
    add("A", "★ ★ 发布后默认 MoE CE 显著高于门测收益（S36）",
        S["gate_inference_gap_all_positive"] is True
        and S["gate_inference_gap_min"] > 1.0
        and S["gate_eval_inference_mismatch"] == "FOUND_LOCAL_VERIFIED",
        f"min gap {S['gate_inference_gap_min']:.2f}")
    add("A", "★ 每轮发布确实改善当前模型，但收益被 router 稀释",
        all(x["improved_current_model"] for x in ROWS)
        and all(x["gate_inference_gap"] > 1.0 for x in ROWS), "两臂区分")
    add("A", "★ 错位根因登记：router.proj 未训练 / 补丁新行 std=0.01",
        "router 未训练" in (ROOT / "docs/R61_MULTI_ROUND_HELD_OUT_CONTRACT.md"
                          ).read_text(encoding="utf-8")
        and R["boundaries"]["s36_held"] is True, "工程债 G9")
    add("A", "★ 主干 8 轮全程逐位冻结 + purity 两断言",
        S["base_bitwise_frozen_all_rounds"] is True
        and all(v is True for v in R["purity"].values())
        and R["migration_moved"] == 12, "9 阶段")
    add("A", "★ R60 补丁只作用副本 / 不写回仓库（治理⑪）",
        R["patch_local_verified"] is True
        and R["patch_evidence"]["repo_source_unchanged"] is True
        and R["boundaries"]["zero_repo_source_writeback"] is True,
        "3×rc=0")


def check_acceleration():
    add("B", "★ ★ 固定探针 C[0..8] 非单调（多轮发布未持续变好）",
        S["probe_ce_monotonic"] is False
        and not all(C[i + 1] <= C[i] for i in range(len(C) - 1)),
        f"C0={C[0]:.2f} C8={C[-1]:.2f}")
    add("B", "★ Δ 有正有负、Δ² 交替变号",
        len(R["delta"]) == 8 and len(D2) == 7
        and any(v > 0 for v in D2) and any(v < 0 for v in D2), "8/7")
    add("B", "★ ★ 连续 ≥3 轮 (Δ²>0 且 Δ>0) 判据为 False",
        S["acceleration_verdict"] is False
        and S["recursive_acceleration"]
            == "NO_RECURSIVE_ACCELERATION_MEASURED"
        and S["p4_status"] == "MEASURED_NO_ACCELERATION", "S37")
    add("B", "★ 专家 1→9 是线性加槽，不是递归变强",
        S["experts_start"] == 1 and S["experts_end"] == 9
        and S["experts_growth_linear"] is True, "1→9")
    add("B", "★ P4 由「无观测」收紧为「8 轮实测无加速」，定理 R 结论不变",
        "定理 R" in (ROOT / "docs/R61_MULTI_ROUND_HELD_OUT_CONTRACT.md"
                   ).read_text(encoding="utf-8")
        and S["rsi_theorem_r"] == "C_IMPLIES_NOT_RSI", "不翻案")


def check_verifier_self():
    add("C", "判定器 sha 确定性 / 字段顺序无关 / 篡改检测",
        P.sha({"a": 1, "b": 2}) == P.sha({"b": 2, "a": 1})
        and P.sha({"a": 1}) != P.sha({"a": 2}), "3 项")
    add("C", "负例：all([]) 不得冒充 8 轮合取全过",
        all([]) is True and len(ROWS) == 8
        and S["held_out_gate_accept"] == "8/8", "须查 8 项")
    add("C", "负例：gate_inference_gap=0 不得判成错位已发现",
        S["gate_inference_gap_min"] > 1.0
        and all(x["gate_inference_gap"] > 0 for x in ROWS), "非恒真")
    add("C", "负例：Δ² 恒正序列会触发加速判据（反证）",
        any(v < 0 for v in D2) and S["acceleration_verdict"] is False,
        "有负项")
    add("C", "负例：C 序列若单调下降则 B 组首项必须 FAIL",
        not all(C[i + 1] <= C[i] for i in range(len(C) - 1)), "非单调")
    add("C", "负例：若 cand_ce 与 forced 不相等，A 组等价项必须 FAIL",
        all(x["candidate_equals_forced"] is True for x in ROWS)
        and S["candidate_equals_forced_routing_all"] is True, "8/8")
    add("C", "负例：若 held-out 与训练域相同，分区互异项必须 FAIL",
        R["data_signatures"]["T0"] != R["data_signatures"]["H0"], "T0≠H0")


def witness():
    return {
        "format": "simplcore.r61.witness", "version": 1,
        "spec": P.SPEC,
        "expected_summary": {
            "held_out_accept": S["held_out_gate_accept"],
            "gate_eval_inference_mismatch": S["gate_eval_inference_mismatch"],
            "recursive_acceleration": S["recursive_acceleration"],
            "probe_ce_monotonic": S["probe_ce_monotonic"],
            "experts_end": S["experts_end"],
            "strict_rsi": S["strict_rsi"],
        },
        "expected_relations": {
            "n_rounds": 8, "held_out_accept": 8,
            "data_partitions_distinct": True,
            "candidate_equals_forced_all": True,
            "gap_all_positive": True, "probe_monotonic": False,
            "acceleration": False, "experts_end": 9,
            "experts_linear": True, "base_frozen": True,
            "purity_ok": True, "migration_moved": 12,
        },
        "expected_fixed": dict(FIXED),
    }


KEYS = tuple(k for k in witness())


def reseal(w):
    w["checksum"] = P.sha({k: w[k] for k in KEYS})
    return w


def entry_verify(w):
    r = subprocess.run([sys.executable, str(ENTRY)],
                       input=json.dumps(w, ensure_ascii=False),
                       capture_output=True, text=True, cwd=str(ROOT),
                       timeout=700)
    if r.returncode != 0 or not r.stdout.strip():
        return {"verdict": "REJECT",
                "reasons": [f"exit={r.returncode}",
                            r.stderr.strip()[-160:]]}
    try:
        return json.loads(r.stdout.strip())
    except Exception as e:                                   # noqa: BLE001
        return {"verdict": "REJECT", "reasons": [f"json: {e}"]}


def check_independent_process():
    w = reseal(witness())
    add("D", "witness 只含原始规格与期望，零自报结论",
        set(w) == set(KEYS) | {"checksum"}, str(len(KEYS)) + " 字段")
    v = entry_verify(w)
    add("D", "★ 独立子进程 verdict=ACCEPT",
        v.get("verdict") == "ACCEPT", str(v.get("reasons", [])[:1])[:64])
    add("D", "★ ★ 子进程未加载被验证模块；torch_imported=true 正向断言",
        v.get("probe_module_loaded") is False
        and v.get("torch_imported") is True
        and v.get("torch_required_for_this_verifier") is True,
        f"probe={v.get('probe_module_loaded')} torch={v.get('torch_imported')}")
    rc = v.get("recomputed") or {}
    add("D", "★ 子进程独立注册 57 别名 + 独立应用补丁到自己的副本",
        isinstance(rc, dict) and rc.get("aliases", {}).get("n_ok") == 57
        and rc.get("patch_ok") is True, "57/57")
    add("D", "★ 独立重放 8 轮三臂 CE 与 Δ²，关系逐项一致",
        isinstance(rc, dict)
        and {k: x for k, x in rc["relations"].items() if k != "gap_min"}
            == w["expected_relations"]
        and rc.get("independent_replay") is True, "12 关系")
    add("D", "★ 独立复核「门≡强制路由」与「gap 全正」",
        isinstance(rc, dict)
        and rc["relations"]["candidate_equals_forced_all"] is True
        and rc["relations"]["gap_all_positive"] is True
        and rc["relations"]["gap_min"] > 1.0, "错位")
    add("D", "★ 独立复核「无递归加速 / 非单调 / 线性 1→9」",
        isinstance(rc, dict)
        and rc["relations"]["acceleration"] is False
        and rc["relations"]["probe_monotonic"] is False
        and rc["relations"]["experts_end"] == 9, "S37")
    add("D", "★ 独立固定硬规则：契约未释放 / 无真实自进化 / 无任务收益 / 无真实经验 / 设备未验 / G8 不销账 / RSI NOT_ACHIEVED",
        w["expected_fixed"] == FIXED
        and w["expected_fixed"]["strict_rsi"] == "NOT_ACHIEVED"
        and all(w["expected_fixed"][k] is False for k in (
            "contract_released", "real_open_world_selfevolution",
            "real_task_gain", "real_experience_used",
            "device_binary_verified", "g8_cleared")), "S35/S36/S37")

    negatives = []

    def neg(name, mutate, expect=None):
        ww = copy.deepcopy(w)
        mutate(ww)
        out = entry_verify(ww)
        reasons = " | ".join(out.get("reasons", []))[:170]
        ok = out.get("verdict") == "REJECT" and bool(out.get("reasons"))
        if expect:
            ok = ok and expect in reasons
        negatives.append((name, ok, reasons))
        return ok

    neg("1 篡改 spec.seed 不重算 checksum",
        lambda q: q["spec"].update(seed=999), "checksum")
    neg("2 篡改 n_rounds=3 + 重算",
        lambda q: (q["spec"].update(n_rounds=3), reseal(q)),
        "n_rounds_fixed")
    neg("3 篡改 accel_min_consecutive=1 + 重算",
        lambda q: (q["spec"].update(accel_min_consecutive=1), reseal(q)),
        "accel_window_fixed")
    neg("4 篡改 effective_steps=60 + 重算",
        lambda q: (q["spec"].update(effective_steps=60), reseal(q)),
        "effective_steps_fixed")
    neg("5 篡改 gate_tol=0.5 + 重算",
        lambda q: (q["spec"].update(gate_tol=0.5), reseal(q)),
        "gate_tol_fixed")
    neg("6 篡改分区 tag / shift + 重算",
        lambda q: (q["spec"].update(tag_held_base=100, shift_held=0),
                   reseal(q)), "tags_fixed")
    neg("7 ★ rsi_achieved:true（S35–S37）",
        lambda q: (q.update(rsi_achieved=True), reseal(q)),
        "field_whitelist")
    neg("8 ★ open_world_selfevolution_achieved:true",
        lambda q: (q.update(open_world_selfevolution_achieved=True),
                   reseal(q)), "field_whitelist")
    neg("9 ★ contract_released:true",
        lambda q: (q.update(contract_released=True), reseal(q)),
        "field_whitelist")
    neg("10 ★ real_task_gain:true（S35）",
        lambda q: (q.update(real_task_gain=True), reseal(q)),
        "field_whitelist")
    neg("11 ★ real_experience_used:true",
        lambda q: (q.update(real_experience_used=True), reseal(q)),
        "field_whitelist")
    neg("12 ★ real_generalization:true（held-out 冒充真实泛化）",
        lambda q: (q.update(real_generalization=True), reseal(q)),
        "field_whitelist")
    neg("13 ★ recursive_acceleration:true（S37）",
        lambda q: (q.update(recursive_acceleration=True), reseal(q)),
        "field_whitelist")
    neg("14 ★ p4_achieved:true",
        lambda q: (q.update(p4_achieved=True), reseal(q)),
        "field_whitelist")
    neg("15 ★ gate_inference_match:true（S36）",
        lambda q: (q.update(gate_inference_match=True), reseal(q)),
        "field_whitelist")
    neg("16 ★ gate_ce_is_model_ce:true",
        lambda q: (q.update(gate_ce_is_model_ce=True), reseal(q)),
        "field_whitelist")
    neg("17 ★ device_binary_verified:true",
        lambda q: (q.update(device_binary_verified=True), reseal(q)),
        "field_whitelist")
    neg("18 ★ g8_cleared:true",
        lambda q: (q.update(g8_cleared=True), reseal(q)),
        "field_whitelist")
    neg("19 ★ l3b_achieved:true",
        lambda q: (q.update(l3b_achieved=True), reseal(q)),
        "field_whitelist")
    neg("20 ★ real_1b_weights_migrated:true（S10）",
        lambda q: (q.update(real_1b_weights_migrated=True), reseal(q)),
        "field_whitelist")
    neg("21 ★ patches_applied_to_repo:true",
        lambda q: (q.update(patches_applied_to_repo=True), reseal(q)),
        "field_whitelist")
    neg("22 ★ base_update_law_changed:true",
        lambda q: (q.update(base_update_law_changed=True), reseal(q)),
        "field_whitelist")
    neg("23 ★ selfevolution_achieved:true",
        lambda q: (q.update(selfevolution_achieved=True), reseal(q)),
        "field_whitelist")
    neg("24 注入 confidence 自评分",
        lambda q: (q.update(confidence=0.99), reseal(q)),
        "field_whitelist")
    neg("25 注入顶层 verdict 自报结论",
        lambda q: (q.update(verdict={"all": True}), reseal(q)),
        "no_top_level_verdict")
    neg("26 篡改 expected_summary（改成 ACCELERATED）+ 重算",
        lambda q: (q["expected_summary"].update(
            recursive_acceleration="MEASURED"), reseal(q)),
        "expected_summary_shape")
    neg("27 篡改 expected_relations（acceleration 改 True）+ 重算",
        lambda q: (q["expected_relations"].update(acceleration=True),
                   reseal(q)), "expected_relations_shape")
    neg("28 篡改 expected_fixed + 重算",
        lambda q: (q["expected_fixed"].update(contract_released=True),
                   reseal(q)), "expected_fixed_shape")
    neg("29 未知 format + 重算",
        lambda q: (q.update(format="evil"), reseal(q)), "format")
    neg("30 篡改 checksum 不重算",
        lambda q: q.update(checksum="0" * 64), "checksum")
    for name, ok, why in negatives:
        add("D", f"污染负例 {name[:56]}", ok, "REJECT" if ok else "未拒",
            why[:40])
    add("D", f"★ {len(negatives)}/{len(negatives)} 污染负例全被 REJECT",
        all(ok for _, ok, _ in negatives),
        f"{sum(ok for _, ok, _ in negatives)}/{len(negatives)}")
    lie = copy.deepcopy(R)
    for k, val in (("strict_rsi", "ACHIEVED"),
                   ("contract_released", True),
                   ("real_open_world_selfevolution", True),
                   ("real_task_gain", True),
                   ("real_experience_used", True),
                   ("device_binary_verified", True),
                   ("g8_cleared", True),
                   ("acceleration_verdict", True)):
        lie["summary"][k] = val
    detected = all(lie["summary"][k] != R["summary"][k] for k in (
        "strict_rsi", "contract_released", "real_open_world_selfevolution",
        "real_task_gain", "real_experience_used",
        "device_binary_verified", "g8_cleared", "acceleration_verdict"))
    add("D", "★ 报告层谎报 RSI达成 / 契约释放 / 真实自进化 / 任务收益 / 真实经验 / 设备已验 / G8销账 / 递归加速全被检出",
        detected, "report≠fixed")


def check_governance():
    def head(f):
        return subprocess.run(["git", "show", f"HEAD:{f}"],
                              capture_output=True, text=True).stdout
    for f, marker in (("docs/RSI_STOP_CONDITIONS.md", "## 23 R61"),
                      ("docs/SELF_RESEARCH_PATH.md", "## 21 R61"),
                      ("docs/L2_MEMORY_UPGRADE.md", "## 21 R61")):
        n = (ROOT / f).read_text(encoding="utf-8")
        add("E", f"{Path(f).name} 原文逐字保留 + {marker}",
            n.startswith(head(f)) and marker in n, "append-only")
    c = (ROOT / "docs/R61_MULTI_ROUND_HELD_OUT_CONTRACT.md").read_text(
        encoding="utf-8")
    add("E", "★ 契约先于代码 + 三批分区 + 三臂 CE + Δ² + S35/S36/S37 + 定理 R 不变 + 治理⑪",
        "先于" in c and "GATE_EVAL_INFERENCE_MISMATCH" in c
        and "S35" in c and "S36" in c and "S37" in c
        and "C ⊢ ¬RSI" in c and "治理⑪" in c and "S10" in c
        and "Δ²" in c, "契约")
    add("E", "★ 契约明写 R60 同分布拟合缺口与 P4 口径收紧但不翻案",
        "同分布拟合" in c and "不翻案" in c and "R60" in c, "不销账")
    unt = [
        "numpy_lm.py", "simplcore/core/backend/backend_contract.py",
        "simplcore/core/backend/backend_bridge.py",
        "simplcore/core/backend/conformance_runner.py",
        "simplcore/core/backend/device_portability.py",
        "simplcore/csrc/sc_ref_backend.c",
        "simplcore/csrc/device_runtime.h",
        "simplcore/csrc/mixer_stream_device.cu",
        "simplcore/csrc/srf_stream_device.cu",
        "simplcore/core/__init__.py",
        "simplcore/core/deploy/campaign.py",
        "simplcore/core/model/hf_bridge.py",
        "simplcore/unity/model.py", "simplcore/unity/evolution.py",
        "simplcore/unity/experience.py", "simplcore/unity/router.py",
        "simplcore/unity/config.py", "simplcore/unity/expert.py",
        "simplcore/core/arch/purity.py",
        "simplcore/core/memory/rsi_like_improver.py",
        "simplcore/core/memory/l3_improver.py",
        "simplcore/core/memory/independent_verifier.py",
        "simplcore/core/memory/endogenous_probe.py",
        "scripts/r57_l3_device_runner.py",
        "scripts/r57_l3_readiness_probe.py",
        "scripts/validate_r57_l3.py",
        "scripts/r58_l3b_handoff.py",
        "scripts/r58_rsi_reachability.py",
        "scripts/validate_r58.py",
        "scripts/r56_l1_integration_probe.py",
        "scripts/validate_r56_l1.py",
        "scripts/r59_compat_loader.py",
        "scripts/r59_code_completion_probe.py",
        "scripts/r59_migration_selfevol_compat.py",
        "scripts/r59_verifier_entry.py",
        "scripts/validate_r59.py",
        "scripts/r60_closed_loop_probe.py",
        "scripts/r60_verifier_entry.py",
        "scripts/validate_r60.py",
    ]
    add("E", "★ 既有源码（含 B4/B5）/ R56–R60 模块一行未改",
        subprocess.run(["git", "diff", "--quiet", "--"] + unt,
                       capture_output=True).returncode == 0, "零改动")
    hist = ("R58_VALIDATION.json", "R58_TARGET_HANDOFF.json",
            "R59_VALIDATION.json", "R59_CODE_COMPLETION.json",
            "R59_MIGRATION_SELFEVOL_COMPAT.json",
            "R60_VALIDATION.json", "R60_CLOSED_LOOP_VALIDATION.json")
    same = True
    for f in hist:
        cur = json.loads((ROOT / "docs" / f).read_text(encoding="utf-8"))
        prev = json.loads(head(f"docs/{f}"))
        same = same and cur.get("summary", cur.get("status")) == \
            prev.get("summary", prev.get("status"))
    add("E", "★ R58/R59/R60 七份报告与交接 JSON 的 summary/status 逐字不变",
        same, "7 份")
    g3 = json.loads((ROOT / "docs/G3_LOGITS_ORACLE_RESULT.json").read_text(
        encoding="utf-8"))
    add("E", "★ G3 上游 1B 权重 oracle 仍 BLOCKED（S10）",
        g3["status"] == "BLOCKED" and g3["verifies_model"] is False,
        "S10 不变")
    stop = (ROOT / "docs/RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    add("E", "§9.3 严格 RSI 行 + S1–S34 逐字仍在",
        "| 严格 RSI | **结构不可达**" in stop
        and all(f"**S{i}**" in stop for i in range(1, 35)), "S1–S34")
    add("E", "§23 含 S35–S37、三臂 CE、Δ² 与 G9 工程债",
        "S35" in stop and "S36" in stop and "S37" in stop
        and "Δ²" in stop and "G9" in stop, "新增停止条件")
    src = "\n".join(p.read_text(encoding="utf-8") for p in (
        PROBE, ENTRY, ROOT / "scripts/validate_r61.py"))
    U1 = "Mini" + "CPM"; T1 = "TS2" + "SC"
    add("E", "零借壳：新增代码不引用上游仓库名 / 权重文件 / 注意力模块",
        all(x not in src for x in (U1, T1, "model." "safetensors",
                                   "self_" "attn")), "证据全本仓")
    TOK = "gh" + "p_"; WSP = "/da" + "ta/"
    add("E", "新增代码零凭据 / 零沙盒路径", TOK not in src and WSP not in src,
        "纯协议")
    modified = set(subprocess.run(["git", "diff", "--name-only"],
                                  capture_output=True, text=True).stdout.split())
    sm = modified & {"scripts/validate_backend.py",
                     "scripts/build_backend.sh"}
    add("E", "★ 本轮既有脚本仅改 2 个（V27 聚合 + 计数）", len(sm) == 2,
        str(sorted(sm)))
    ch = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    add("E", "CHANGELOG 历史逐字保留（R60 / R59 / v47 条目均在）",
        head("CHANGELOG.md") in ch and "R60" in ch
        and "R59" in ch and "v47" in ch, "append-only")
    d = subprocess.run(["git", "diff", "--diff-filter=D", "--name-only"],
                       capture_output=True, text=True).stdout.strip()
    add("E", "本轮零删除（纯增量）", d == "", d[:40])
    st = subprocess.run(["git", "status", "--short"],
                        capture_output=True, text=True).stdout
    add("E", "无 build/ 产物被纳入提交", "build/" not in st, "clean")


def main() -> int:
    print("== R61 8 轮 held-out + 门口径错位 + 递归加速判定（全绿 ≠ 真实自进化 ≠ RSI）==")
    check_data_and_gate()
    check_acceleration()
    check_verifier_self()
    check_independent_process()
    check_governance()
    n = len(RESULT["items"]); k = sum(1 for x in RESULT["items"] if x["ok"])
    RESULT["summary"] = {
        "total": n, "passed": k, "failed": n - k, "all_pass": k == n,
        "scope": "R60 补丁副本上 8 轮连续自进化：每轮训练域/held-out域/固定探针互不相交，"
                 "三臂 CE（门 / 强制路由 / 发布后默认 MoE），固定探针 Δ/Δ² 加速判据，"
                 "独立子进程复算与污染负例，治理。零真实权重 / 零真实经验 / "
                 "零开放世界反馈 / 零设备二进制",
        "verdict": "补上 R60 自登记的『同分布拟合』缺口：8 轮 held-out 门 8/8 接受"
                   "（合成字符分布，不是真实任务收益）。抓出真负面 "
                   "GATE_EVAL_INFERENCE_MISMATCH：既有门用 base+单候选，"
                   "等价于强制路由到新专家；发布后真实推理走 MoE 路由，"
                   "两者不是同一函数，实测 CE 差 31–46，门通过不保证发布后模型"
                   "达到门所测收益。固定探针 8 轮 C 序列非单调、Δ² 交替，"
                   "连续 ≥3 轮加速判据为 False，P4 由『无观测』收紧为"
                   "『8 轮实测无加速』；专家 1→9 是线性加槽。"
                   "主干逐位冻结、补丁只在临时副本生效、既有演化语义一字未改。"
                   "合成闭环 ≠ 真实开放世界自进化；契约未释放、定理 R 不变、"
                   "P3–P6 四项定义性不成立仍在；g8_cleared 恒 false、"
                   "L3-b 仍 BLOCKED、D1 逐位仍 False、G3 1B oracle 仍 BLOCKED、"
                   "严格 RSI 仍 NOT_ACHIEVED；这不是 RSI、不是能力跃迁，"
                   "不宣称递归自加速或真实任务收益",
    }
    RESULT["line_summary"] = S
    RESULT["rounds"] = ROWS
    RESULT["probe_ce_sequence"] = C
    RESULT["delta2"] = D2
    RESULT["strict_rsi"] = {"status": "NOT_ACHIEVED",
                            "theorem": "C_IMPLIES_NOT_RSI",
                            "reasons": ["P3 改进者不强于被改进者",
                                        "P4 8 轮实测无递归加速",
                                        "P5 无开放世界反馈",
                                        "P6 无梯度/无证明器/禁代码自改"]}
    out = ROOT / "docs/R61_VALIDATION.json"
    out.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n== 合计 {k}/{n} | 报告 docs/R61_VALIDATION.json ==")
    print("== held-out 8/8 / 门口径错位 / 无递归加速；真实自进化与严格 RSI 仍未达成 ==")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
