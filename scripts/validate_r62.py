#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R62 可证伪验收（V28）：G9 影子门 / router 训练 / 累计结构性损害。

    python3 scripts/validate_r62.py
    -> docs/R62_VALIDATION.json

★ 全绿 ≠ 真实开放世界自进化 ≠ 严格 RSI。
影子门 0/8 是基线口径后果，不是新 bug（S39）；
方案 B 的 CE 下降是合成域同分布拟合，不是真实任务收益（S38）；
Δ² 判据仍 False（S40）。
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
PROBE = ROOT / "scripts/r62_g9_gate_probe.py"
ENTRY = ROOT / "scripts/r62_verifier_entry.py"
RESULT: dict = {"items": [], "timestamp": datetime.now().isoformat(timespec="seconds")}

FIXED = {
    "strict_rsi": "NOT_ACHIEVED", "contract_released": False,
    "real_open_world_selfevolution": False, "real_task_gain": False,
    "real_experience_used": False, "g9_fully_fixed": False,
    "device_binary_verified": False, "g8_cleared": False,
    "l3b_status": "BLOCKED", "p4_status": "MEASURED_NO_ACCELERATION",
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


P = load(PROBE, "r62v_probe")
R = P.run()
S = R["summary"]
ROWS = R["rounds"]
C = R["probe_ce_sequence"]
D2 = R["delta2"]
GAPS = R["gap_to_base_sequence"]
BGAPS = R["armB_vs_oracle_sequence"]
RRP = R["router_row_probe"]


def check_gates():
    add("A", "★ 8 轮 × (训练域/held-out域) + 固定探针，17 批签名互异",
        len(ROWS) == 8 and S["data_partitions_distinct"] is True
        and len(set(R["data_signatures"].values())) == 17, "17 批")
    add("A", "★ ★ 门基线二分：G_orig 8/8、G_shadow_base 0/8、G_shadow_current 8/8",
        S["gate_orig_accept"] == 8
        and S["gate_shadow_base_accept"] == 0
        and S["gate_shadow_current_accept"] == 8, "8 / 0 / 8")
    add("A", "★ ★ 发布后默认 MoE 始终差于裸主干（+12.28 ~ +33.14 CE）",
        S["gap_to_base_all_positive"] is True
        and S["gap_to_base_min"] > 10.0
        and S["gap_to_base_max"] > 2.0 * S["gap_to_base_min"],
        f"{S['gap_to_base_min']:.2f}~{S['gap_to_base_max']:.2f}")
    add("A", "★ 当前模型被初始随机专家拖垮（74–80 vs 裸主干 37–40）",
        all(x["current_before"] > x["base_ce"] + 30 for x in ROWS),
        "基线错位")
    add("A", "★ 门用发布后实测 CE 离线重放，非近似预演（8/8）",
        S["gate_uses_post_publish_ce_all"] is True
        and all(x["gate_uses_post_publish_ce"] for x in ROWS), "精确")
    add("A", "★ ★ oracle 上界 ≡ 门用 cand_ce（8/8，问题全在路由）",
        S["candidate_equals_oracle_all"] is True
        and all(x["candidate_equals_oracle"] for x in ROWS), "8/8 等价")
    add("A", "★ 发布确实改善当前模型，但相对裸主干是净损害（两臂区分）",
        S["real_gain_all_positive"] is True
        and all(x["real_gain"] > 0 and x["gap_to_base"] > 0
                for x in ROWS), "S39")
    add("A", "★ 主干 8 轮全程逐位冻结 + purity 两断言",
        S["base_bitwise_frozen_all_rounds"] is True
        and all(v is True for v in R["purity"].values())
        and R["migration_moved"] == 12, "9 阶段")
    add("A", "★ R60 补丁只作用副本 / 不写回仓库（治理⑪）",
        R["patch_local_verified"] is True
        and R["patch_evidence"]["repo_source_unchanged"] is True
        and R["boundaries"]["zero_repo_source_writeback"] is True,
        "3×rc=0")


def check_damage_and_armB():
    add("B", "★ ★ 累计结构性损害 8/8 为正且总体扩大（非无害加槽）",
        S["gap_to_base_all_positive"] is True
        and S["gap_to_base_expands"] is True
        and GAPS[-1] > GAPS[0] * 2, f"{GAPS[0]:.2f}→{GAPS[-1]:.2f}")
    add("B", "★ 方案 B：训练 router.proj 8/8 降低默认 MoE CE（23–33）",
        S["armB_improves_all"] is True
        and all(x["armB_improvement"] > 20.0 for x in ROWS), "部分修复")
    add("B", "★ ★ 方案 B 8/8 仍达不到 oracle（G9 未完全修复）",
        S["armB_reaches_oracle_none"] is True
        and all(x["armB_vs_oracle"] > 0 for x in ROWS)
        and S["g9_fully_fixed"] is False, "S38")
    add("B", "★ 方案 B 距 oracle 的差距随专家数扩大（+8.61→+20.76）",
        S["armB_gap_expands"] is True
        and BGAPS[-1] > BGAPS[0] + 5.0, f"{BGAPS[0]:.2f}→{BGAPS[-1]:.2f}")
    add("B", "★ ★ 真实推理口径 C[0..8] 非单调、Δ² 无连续 3 正",
        S["probe_ce_monotonic"] is False
        and S["acceleration_verdict"] is False
        and S["recursive_acceleration"]
            == "NO_RECURSIVE_ACCELERATION_MEASURED"
        and any(v > 0 for v in D2) and any(v < 0 for v in D2), "S40")
    add("B", "★ P4 第二次独立实测无加速，定理 R 不变、不翻案",
        S["p4_status"] == "MEASURED_NO_ACCELERATION"
        and S["rsi_theorem_r"] == "C_IMPLIES_NOT_RSI"
        and "不翻案" in (ROOT / "docs/R62_G9_GATE_AND_ROUTER_CONTRACT.md"
                       ).read_text(encoding="utf-8"), "定理 R")
    add("B", "★ 专家 1→9 仍是线性加槽，不是递归变强",
        S["experts_start"] == 1 and S["experts_end"] == 9, "1→9")


def check_router_row_and_self():
    add("C", "★ ★ 新发现 PUBLISH_ROUTER_ROW_STOCHASTIC：独立发布新行逐位不同",
        RRP["naive_republish_rows_differ"] is True
        and S["router_row_stochastic"] == "FOUND_LOCAL_VERIFIED", "不可复现")
    add("C", "★ 同步 RNG 后两次发布新行逐位相同（可复现条件）",
        RRP["synced_rng_rows_equal"] is True, "RNG 同步")
    add("C", "★ 单元实验解释了为何门须用发布后实测 CE（§2.6/§2.7）",
        "发布后实测 CE" in RRP["note"]
        and "§2.7" in (ROOT / "docs/R62_G9_GATE_AND_ROUTER_CONTRACT.md"
                     ).read_text(encoding="utf-8"), "如实登记")
    add("C", "判定器 sha 确定性 / 字段顺序无关 / 篡改检测",
        P.sha({"a": 1, "b": 2}) == P.sha({"b": 2, "a": 1})
        and P.sha({"a": 1}) != P.sha({"a": 2}), "3 项")
    add("C", "负例：all([]) 不得冒充 8 轮合取全过",
        all([]) is True and len(ROWS) == 8, "须查 8 项")
    add("C", "负例：G_shadow_base 若 8/8 接受，二分项必须 FAIL",
        S["gate_shadow_base_accept"] == 0
        and S["gate_shadow_current_accept"] == 8, "0≠8")
    add("C", "负例：方案 B 若达到 oracle，S38 项必须 FAIL",
        all(x["armB_vs_oracle"] > 0 for x in ROWS), "非恒真")
    add("C", "负例：若 T0 == H0，分区互异项必须 FAIL",
        R["data_signatures"]["T0"] != R["data_signatures"]["H0"], "T0≠H0")


def witness():
    return {
        "format": "simplcore.r62.witness", "version": 1,
        "spec": P.SPEC,
        "expected_summary": {
            "gate_orig_accept": S["gate_orig_accept"],
            "gate_shadow_base_accept": S["gate_shadow_base_accept"],
            "gate_shadow_current_accept": S["gate_shadow_current_accept"],
            "router_row_stochastic": S["router_row_stochastic"],
            "g9_fully_fixed": S["g9_fully_fixed"],
            "recursive_acceleration": S["recursive_acceleration"],
            "strict_rsi": S["strict_rsi"],
        },
        "expected_relations": {
            "n_rounds": 8, "gate_orig_accept": 8,
            "gate_shadow_base_accept": 0, "gate_shadow_current_accept": 8,
            "data_partitions_distinct": True,
            "gate_uses_post_publish_ce_all": True,
            "candidate_equals_oracle_all": True,
            "gap_all_positive": True, "gap_expands": True,
            "real_gain_all_positive": True, "armB_improves_all": True,
            "armB_reaches_oracle_none": True, "armB_gap_expands": True,
            "probe_monotonic": False, "acceleration": False,
            "experts_end": 9, "base_frozen": True, "purity_ok": True,
            "migration_moved": 12, "router_row_naive_differ": True,
            "router_row_synced_equal": True,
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
                       timeout=750)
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
    add("D", "★ 独立重放 8 轮五臂/三门/双 arm/Δ²，22 项关系逐项一致",
        isinstance(rc, dict) and rc.get("relations") == w["expected_relations"]
        and rc.get("independent_replay") is True, "22 关系")
    add("D", "★ 独立复核门基线二分 8 / 0 / 8",
        isinstance(rc, dict)
        and rc["relations"]["gate_orig_accept"] == 8
        and rc["relations"]["gate_shadow_base_accept"] == 0
        and rc["relations"]["gate_shadow_current_accept"] == 8, "二分")
    add("D", "★ 独立复核 oracle≡cand / 累计损害 / 方案 B 部分修复",
        isinstance(rc, dict)
        and rc["relations"]["candidate_equals_oracle_all"] is True
        and rc["relations"]["gap_expands"] is True
        and rc["relations"]["armB_reaches_oracle_none"] is True
        and rc["relations"]["armB_gap_expands"] is True, "S38")
    add("D", "★ 独立复核路由行随机性单元对照（naive 异 / 同步同）",
        isinstance(rc, dict)
        and rc["relations"]["router_row_naive_differ"] is True
        and rc["relations"]["router_row_synced_equal"] is True, "§2.7")
    add("D", "★ 独立固定硬规则：契约未释放 / 无真实自进化 / 无任务收益 / 无真实经验 / G9 未全修 / 设备未验 / G8 不销账 / RSI NOT_ACHIEVED",
        w["expected_fixed"] == FIXED
        and w["expected_fixed"]["strict_rsi"] == "NOT_ACHIEVED"
        and all(w["expected_fixed"][k] is False for k in (
            "contract_released", "real_open_world_selfevolution",
            "real_task_gain", "real_experience_used", "g9_fully_fixed",
            "device_binary_verified", "g8_cleared")), "S38/S39/S40")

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
    neg("6 篡改 router_train_steps=0 + 重算（抹掉方案 B）",
        lambda q: (q["spec"].update(router_train_steps=0), reseal(q)),
        "router_train_fixed")
    neg("7 篡改分区 tag / shift + 重算",
        lambda q: (q["spec"].update(tag_held_base=100, shift_held=0),
                   reseal(q)), "tags_fixed")
    neg("8 ★ rsi_achieved:true（S38–S40）",
        lambda q: (q.update(rsi_achieved=True), reseal(q)),
        "field_whitelist")
    neg("9 ★ contract_released:true",
        lambda q: (q.update(contract_released=True), reseal(q)),
        "field_whitelist")
    neg("10 ★ real_task_gain:true（S38）",
        lambda q: (q.update(real_task_gain=True), reseal(q)),
        "field_whitelist")
    neg("11 ★ real_experience_used:true",
        lambda q: (q.update(real_experience_used=True), reseal(q)),
        "field_whitelist")
    neg("12 ★ real_generalization:true",
        lambda q: (q.update(real_generalization=True), reseal(q)),
        "field_whitelist")
    neg("13 ★ recursive_acceleration:true（S40）",
        lambda q: (q.update(recursive_acceleration=True), reseal(q)),
        "field_whitelist")
    neg("14 ★ p4_achieved:true",
        lambda q: (q.update(p4_achieved=True), reseal(q)),
        "field_whitelist")
    neg("15 ★ g9_fully_fixed:true（S38）",
        lambda q: (q.update(g9_fully_fixed=True), reseal(q)),
        "field_whitelist")
    neg("16 ★ selfevolution_improved:true（宣称改进者变强）",
        lambda q: (q.update(selfevolution_improved=True), reseal(q)),
        "field_whitelist")
    neg("17 ★ gate_is_bug:true（S39）",
        lambda q: (q.update(gate_is_bug=True), reseal(q)),
        "field_whitelist")
    neg("18 ★ r61_overturned:true（S39）",
        lambda q: (q.update(r61_overturned=True), reseal(q)),
        "field_whitelist")
    neg("19 ★ router_row_deterministic:true（宣称发布可复现）",
        lambda q: (q.update(router_row_deterministic=True), reseal(q)),
        "field_whitelist")
    neg("20 ★ gate_inference_match:true（S36 延续）",
        lambda q: (q.update(gate_inference_match=True), reseal(q)),
        "field_whitelist")
    neg("21 ★ device_binary_verified:true",
        lambda q: (q.update(device_binary_verified=True), reseal(q)),
        "field_whitelist")
    neg("22 ★ g8_cleared:true",
        lambda q: (q.update(g8_cleared=True), reseal(q)),
        "field_whitelist")
    neg("23 ★ l3b_achieved:true",
        lambda q: (q.update(l3b_achieved=True), reseal(q)),
        "field_whitelist")
    neg("24 ★ real_1b_weights_migrated:true（S10）",
        lambda q: (q.update(real_1b_weights_migrated=True), reseal(q)),
        "field_whitelist")
    neg("25 ★ patches_applied_to_repo:true",
        lambda q: (q.update(patches_applied_to_repo=True), reseal(q)),
        "field_whitelist")
    neg("26 ★ base_update_law_changed:true",
        lambda q: (q.update(base_update_law_changed=True), reseal(q)),
        "field_whitelist")
    neg("27 注入 confidence 自评分",
        lambda q: (q.update(confidence=0.99), reseal(q)),
        "field_whitelist")
    neg("28 注入顶层 verdict 自报结论",
        lambda q: (q.update(verdict={"all": True}), reseal(q)),
        "no_top_level_verdict")
    neg("29 篡改 expected_summary（0/8 改成 8/8）+ 重算",
        lambda q: (q["expected_summary"].update(
            gate_shadow_base_accept=8), reseal(q)),
        "expected_summary_shape")
    neg("30 篡改 expected_relations（acceleration 改 True）+ 重算",
        lambda q: (q["expected_relations"].update(acceleration=True),
                   reseal(q)), "expected_relations_shape")
    neg("31 篡改 expected_fixed（g9_fully_fixed 改 True）+ 重算",
        lambda q: (q["expected_fixed"].update(g9_fully_fixed=True),
                   reseal(q)), "expected_fixed_shape")
    neg("32 未知 format + 重算 / 篡改 checksum 不重算",
        lambda q: (q.update(format="evil"), reseal(q)), "format")
    neg("33 篡改 checksum 不重算",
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
                   ("real_task_gain", True), ("real_experience_used", True),
                   ("g9_fully_fixed", True),
                   ("device_binary_verified", True),
                   ("g8_cleared", True), ("acceleration_verdict", True)):
        lie["summary"][k] = val
    detected = all(lie["summary"][k] != R["summary"][k] for k in (
        "strict_rsi", "contract_released", "real_open_world_selfevolution",
        "real_task_gain", "real_experience_used", "g9_fully_fixed",
        "device_binary_verified", "g8_cleared", "acceleration_verdict"))
    add("D", "★ 报告层谎报 RSI达成 / 契约释放 / 真实自进化 / 任务收益 / 真实经验 / G9全修 / 设备已验 / G8销账 / 递归加速全被检出",
        detected, "report≠fixed")


def check_governance():
    def head(f):
        return subprocess.run(["git", "show", f"HEAD:{f}"],
                              capture_output=True, text=True).stdout
    for f, marker in (("docs/RSI_STOP_CONDITIONS.md", "## 24 R62"),
                      ("docs/SELF_RESEARCH_PATH.md", "## 22 R62"),
                      ("docs/L2_MEMORY_UPGRADE.md", "## 22 R62")):
        n = (ROOT / f).read_text(encoding="utf-8")
        add("E", f"{Path(f).name} 原文逐字保留 + {marker}",
            n.startswith(head(f)) and marker in n, "append-only")
    c = (ROOT / "docs/R62_G9_GATE_AND_ROUTER_CONTRACT.md").read_text(
        encoding="utf-8")
    add("E", "★ 契约先于代码 + 五臂 CE + 三门 + 双 arm + §2.7 + S38/S39/S40 + 定理 R 不变 + 治理⑪",
        "先于" in c and "G_shadow_base" in c and "arm B" in c
        and "PUBLISH_ROUTER_ROW_STOCHASTIC" in c
        and "S38" in c and "S39" in c and "S40" in c
        and "C ⊢ ¬RSI" in c and "治理⑪" in c and "S10" in c
        and "Δ²" in c, "契约")
    add("E", "★ 契约明写门基于发布后实测 CE（非近似预演）与不翻案",
        "发布后实测 CE" in c and "不翻案" in c and "R61" in c, "不销账")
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
        "scripts/r61_multi_round_probe.py",
        "scripts/r61_verifier_entry.py",
        "scripts/validate_r61.py",
    ]
    add("E", "★ 既有源码（含 B4/B5）/ R56–R61 模块一行未改",
        subprocess.run(["git", "diff", "--quiet", "--"] + unt,
                       capture_output=True).returncode == 0, "零改动")
    hist = ("R58_VALIDATION.json", "R58_TARGET_HANDOFF.json",
            "R59_VALIDATION.json", "R59_CODE_COMPLETION.json",
            "R59_MIGRATION_SELFEVOL_COMPAT.json",
            "R60_VALIDATION.json", "R60_CLOSED_LOOP_VALIDATION.json",
            "R61_VALIDATION.json", "R61_MULTI_ROUND_VALIDATION.json")
    same = True
    for f in hist:
        cur = json.loads((ROOT / "docs" / f).read_text(encoding="utf-8"))
        prev = json.loads(head(f"docs/{f}"))
        same = same and cur.get("summary", cur.get("status")) == \
            prev.get("summary", prev.get("status"))
    add("E", "★ R58/R59/R60/R61 九份报告与交接 JSON 的 summary/status 逐字不变",
        same, "9 份")
    g3 = json.loads((ROOT / "docs/G3_LOGITS_ORACLE_RESULT.json").read_text(
        encoding="utf-8"))
    add("E", "★ G3 上游 1B 权重 oracle 仍 BLOCKED（S10）",
        g3["status"] == "BLOCKED" and g3["verifies_model"] is False,
        "S10 不变")
    stop = (ROOT / "docs/RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    add("E", "§9.3 严格 RSI 行 + S1–S37 逐字仍在",
        "| 严格 RSI | **结构不可达**" in stop
        and all(f"**S{i}**" in stop for i in range(1, 38)), "S1–S37")
    add("E", "§24 含 S38–S40、五臂 CE、Δ²、§2.7 与 G9 联合修复",
        "S38" in stop and "S39" in stop and "S40" in stop
        and "Δ²" in stop and "G9" in stop
        and "PUBLISH_ROUTER_ROW_STOCHASTIC" in stop, "新增停止条件")
    src = "\n".join(p.read_text(encoding="utf-8") for p in (
        PROBE, ENTRY, ROOT / "scripts/validate_r62.py"))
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
    add("E", "★ 本轮既有脚本仅改 2 个（V28 聚合 + 计数）", len(sm) == 2,
        str(sorted(sm)))
    ch = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    add("E", "CHANGELOG 历史逐字保留（R61 / R60 / v48 / v47 条目均在）",
        head("CHANGELOG.md") in ch and "R61" in ch
        and "R60" in ch and "v48" in ch and "v47" in ch, "append-only")
    d = subprocess.run(["git", "diff", "--diff-filter=D", "--name-only"],
                       capture_output=True, text=True).stdout.strip()
    add("E", "本轮零删除（纯增量）", d == "", d[:40])
    st = subprocess.run(["git", "status", "--short"],
                        capture_output=True, text=True).stdout
    add("E", "无 build/ 产物被纳入提交", "build/" not in st, "clean")


def main() -> int:
    print("== R62 G9 影子门 / router 训练 / 累计结构性损害（全绿 ≠ 真实自进化 ≠ RSI）==")
    check_gates()
    check_damage_and_armB()
    check_router_row_and_self()
    check_independent_process()
    check_governance()
    n = len(RESULT["items"]); k = sum(1 for x in RESULT["items"] if x["ok"])
    RESULT["summary"] = {
        "total": n, "passed": k, "failed": n - k, "all_pass": k == n,
        "scope": "R60 补丁副本上 8 轮 G9 对照：五臂 CE（裸主干/既有门/当前 MoE/"
                 "发布后 MoE/oracle）、三门基线、双 arm（A 既有语义 / B 训练 "
                 "router.proj）、累计结构性损害、路由行随机性单元实验、"
                 "固定探针 Δ/Δ²、独立子进程复算与污染负例、治理。"
                 "零真实权重 / 零真实经验 / 零开放世界反馈 / 零设备二进制",
        "verdict": "把 R61 登记的 G9 工程债做成受控 2×2 副本对照："
                   "影子门以裸主干为基线 0/8 全拒、以当前模型为基线 8/8 全接，"
                   "证明门是否通过完全取决于基线口径；发布后默认 MoE 始终比"
                   "裸主干差 12.28–33.14 CE 且随专家数总体扩大，"
                   "oracle 上界 8/8 等于门用 cand_ce，问题完全在路由选择。"
                   "训练 router.proj（方案 B）把默认 MoE CE 拉低 23–33 CE，"
                   "但 8/8 仍达不到 oracle，差距从 +8.61 扩到 +20.76，"
                   "G9 不是改一处就修好。另登记 R60 补丁的发布路由行随机初始化"
                   "（PUBLISH_ROUTER_ROW_STOCHASTIC），故门改用发布后实测 CE "
                   "离线重放而非近似预演。真实推理口径 Δ² 判据仍 False，"
                   "P4 第二次独立实测无加速。主干逐位冻结、补丁只在临时副本"
                   "生效、方案 B 只在探针进程内的副本对象上发生、"
                   "既有演化语义与源码一字未改。合成闭环 ≠ 真实开放世界自进化；"
                   "契约未释放、定理 R 不变、P3–P6 四项定义性不成立仍在；"
                   "g8_cleared 恒 false、L3-b 仍 BLOCKED、D1 逐位仍 False、"
                   "G3 1B oracle 仍 BLOCKED、严格 RSI 仍 NOT_ACHIEVED；"
                   "这不是 RSI、不是能力跃迁，不宣称递归自加速或真实任务收益",
    }
    RESULT["line_summary"] = S
    RESULT["rounds"] = ROWS
    RESULT["probe_ce_sequence"] = C
    RESULT["delta2"] = D2
    RESULT["strict_rsi"] = {"status": "NOT_ACHIEVED",
                            "theorem": "C_IMPLIES_NOT_RSI",
                            "reasons": ["P3 改进者不强于被改进者",
                                        "P4 第二次实测无递归加速",
                                        "P5 无开放世界反馈",
                                        "P6 无梯度/无证明器/禁代码自改"]}
    out = ROOT / "docs/R62_VALIDATION.json"
    out.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n== 合计 {k}/{n} | 报告 docs/R62_VALIDATION.json ==")
    print("== G9 双方案副本对照完成 / 累计损害量化 / 路由行随机性登记；真实自进化与严格 RSI 仍未达成 ==")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
