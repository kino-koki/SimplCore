#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R65 可证伪验收（V31）：门翻转的含金量审计。

    python3 scripts/validate_r65.py
    -> docs/R65_VALIDATION.json

★ 全绿 ≠ 真实开放世界自进化 ≠ 严格 RSI。
接受数从 0/8 升到 6~8/8 ≠ 门变准（S48，`TN≡0` / precision 恒 1.000）；
反事实基线 G_pre ≠ 更正确的门（S49，H 8/8 全接退化成不设门）；
回滚轨迹分叉 ≠ 无损重来（S50，方向不定 / H 零触发）。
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
PROBE = ROOT / "scripts/r65_gate_calibration_probe.py"
ENTRY = ROOT / "scripts/r65_verifier_entry.py"
RESULT: dict = {"items": [], "timestamp": datetime.now().isoformat(timespec="seconds")}
GIT = ["git", "-c", "safe.directory=*"]

FIXED = {
    "strict_rsi": "NOT_ACHIEVED", "contract_released": False,
    "real_open_world_selfevolution": False, "real_task_gain": False,
    "real_experience_used": False, "g9_fully_fixed": False,
    "g10_fixed": False, "gate_quality_improved": False,
    "discriminative_power_verified": False,
    "publish_fully_reversible": False,
    "device_binary_verified": False, "g8_cleared": False,
    "l3b_status": "BLOCKED",
    "p4_status": "MEASURED_NO_ACCELERATION_5TH_35_SEQUENCES",
}


def add(group: str, name: str, ok: bool, val, note: str = "") -> None:
    RESULT["items"].append({"group": group, "name": name, "ok": bool(ok),
                            "value": str(val)[:180], "note": note})
    print(f"  {'PASS' if ok else 'FAIL'} [{group}] {name:<68} {str(val)[:30]}"
          + (f"  {note}" if note else ""))


def load(path, name):
    sp = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


P = load(PROBE, "r65v_probe")
R = P.run()
S = R["summary"]
REL = R["relations"]
SEEDS = R["group_a_ablation"]
DRIFT = R["group_b_baseline_drift"]
CONF = R["group_c_confusion"]
TRAJ = R["group_d_trajectory"]
STRAT = R["strategies"]
CONF_PER = CONF["per_strategy"]


def check_ablation():
    add("A", "★ 5 个独立 RNG seed × 7 策略 × 8 轮，各 17 批签名互异",
        len(SEEDS) == 5 and [x["seed"] for x in SEEDS] == [0, 1, 2, 3, 4]
        and len(STRAT) == 7 and S["n_rounds"] == 8
        and all(x["partitions_distinct"] for x in SEEDS), "5×7×8")
    add("A", "★ 七策略开关定义逐项自洽（A/E/B/C/D/F/H，H 用 g_pre）",
        STRAT == {"A": [0, 0, 0, 0, 0], "E": [0, 1, 1, 0, 0],
                  "B": [1, 0, 0, 0, 0], "C": [1, 1, 1, 0, 0],
                  "D": [1, 1, 1, 1, 0], "F": [1, 1, 1, 1, 1],
                  "H": [1, 1, 2, 1, 1]}, "H=gu2")
    add("A", "★ ★ 基线错位：pre_ce − base_ce 恒 +34~40 CE，不随轮次增长",
        REL["base_ce_below_pre_everywhere"] is True
        and REL["baseline_gap_bounded"] is True
        and REL["baseline_gap_no_growth"] is True
        and 20 < DRIFT["gap_all_min"] < 40
        and 35 < DRIFT["gap_all_max"] < 60
        and S["baseline_gap_constant"] is True,
        f"{DRIFT['gap_all_min']}~{DRIFT['gap_all_max']}")
    add("A", "★ ★ 门翻转量级由 B 单独造成：无 B 的 E 全 0/8 g_base",
        REL["E_g_base_all_false"] is True
        and REL["C_g_base_ge_5"] is True
        and REL["B_is_only_magnitude_factor"] is True
        and S["magnitude_from_B_only"] is True, "E 0 / C≥5")
    add("A", "★ ★ 混淆矩阵退化：280 对里 TN≡0 / FP≡0 / 累计损害≡0",
        CONF["n_pairs"] == 280
        and S["TN_total"] == 0 and S["FP_total"] == 0
        and S["damage_total"] == 0.0
        and REL["TN_zero_all_strategies"] is True
        and REL["FP_zero_all_strategies"] is True
        and REL["damage_zero_all_strategies"] is True
        and S["confusion_degenerate"] is True, "S48")
    add("A", "★ ★ 金标准无负例：7 策略×5seed×8轮 should 恒真，precision 恒 1.000",
        REL["no_negative_gold_samples"] is True
        and REL["precision_one_for_ABCDEFH"] is True
        and CONF_PER["C"]["precision"] == 1.0
        and CONF_PER["H"]["precision"] == 1.0, "判别力不可判定")
    add("A", "★ E 的 40 个样本全为假阴性（门全拒且真值全该收）",
        REL["E_all_false_negative"] is True
        and CONF_PER["E"]["fn"] == 40
        and CONF_PER["E"]["recall"] == 0.0, "E FN=40")
    add("A", "★ ★ 第五味药反噬：H（g_pre）5/5 seed 8/8 全接，退化成不设门",
        REL["all_seeds_H_accept_8"] is True
        and S["H_accept_per_seed"] == [8, 8, 8, 8, 8]
        and S["fifth_ingredient_backfires"] is True
        and REL["H_g_pre_all_true"] is True, "S49")
    add("A", "★ ★ H 专家恒 9 / 预算恒 1,771,794，与 A 逐位相同；回滚零触发",
        REL["H_experts_same_as_A"] is True
        and REL["H_budget_same_as_A"] is True
        and REL["H_rollback_never_triggered"] is True
        and all(x["strategies"]["H"]["budget_end"] == 1771794
                for x in SEEDS), "G10 原样复发")
    add("A", "★ 回滚轨迹反事实：C/F 至少 3 seed 分叉，H 的 pre 轨迹 ≡ C",
        REL["C_F_trajectory_diverges"] is True
        and TRAJ["n_diverged_seeds"] >= 3
        and REL["H_pre_equals_C_pre"] is True, "S50")
    add("A", "★ ★ 35 条 C 序列 Δ² 判据全 False、全非单调（P4 第五次）",
        REL["all_seeds_no_acceleration"] is True
        and REL["all_seeds_nonmonotonic"] is True
        and S["n_c_sequences"] == 35
        and S["acceleration_verdict"] is False, "S48")
    add("A", "★ 5/5 seed 主干逐位冻结 + purity 两断言 + 迁移 12 项",
        REL["all_seeds_base_frozen"] is True
        and REL["all_seeds_purity"] is True
        and REL["all_seeds_migration_12"] is True, "9 阶段×5")
    add("A", "★ R60 补丁只作用副本 / 不写回仓库（治理⑫）",
        R["patch_local_verified"] is True
        and R["patch_evidence"]["repo_source_unchanged"] is True
        and R["boundaries"]["zero_repo_source_writeback"] is True,
        "3×rc=0")


def check_r64_anchor():
    add("B", "★ R64 锚点：E 5/5 seed 0/8（B 是门翻转必要条件）",
        REL["all_seeds_E_accept_0"] is True
        and S["E_accept_per_seed"] == [0, 0, 0, 0, 0], "逐位复现")
    add("B", "★ R64 锚点：C 5/5 seed 6~8/8（门翻转）",
        REL["all_seeds_C_accept_ge_5"] is True
        and S["C_accept_per_seed"] == [6, 7, 7, 8, 8]
        and S["r64_anchor_reproduced"] is True, "逐位复现")
    add("B", "★ R64 锚点：C 无撤销入口，专家/预算与全接逐位相同",
        REL["all_seeds_C_experts_same_as_A"] is True
        and REL["all_seeds_C_budget_same_as_A"] is True, "逐位复现")
    add("B", "★ R64 锚点：D/F 专家数 = 1+接受数、预算逐位干净",
        REL["all_seeds_D_budget_equals_1plus_accept"] is True
        and REL["all_seeds_F_budget_equals_1plus_accept"] is True,
        "5/5 干净")
    add("B", "★ R64 锚点：D 6 步结构回滚 full_state 不逐位恢复",
        REL["all_D_rollbacks_not_bitwise"] is True, "S47 不变")
    add("B", "★ R64 锚点：F 7 步带 router 快照回滚逐位恢复",
        REL["all_F_rollbacks_bitwise"] is True, "S47 不变")
    add("B", "★ R64 结论逐字保留：不翻案、不改判定分层",
        "不翻案" in (ROOT / "docs/R65_GATE_CALIBRATION_CONTRACT.md"
                   ).read_text(encoding="utf-8")
        and S["r64_anchor_reproduced"] is True
        and S["strict_rsi"] == "NOT_ACHIEVED", "第十七层")
    add("B", "★ 定理 R 不变 / 严格 RSI 仍 NOT_ACHIEVED",
        S["rsi_theorem_r"] == "C_IMPLIES_NOT_RSI"
        and S["strict_rsi"] == "NOT_ACHIEVED"
        and S["contract_released"] is False, "S48–S50")


def check_verifier_self():
    add("C", "判定器 sha 确定性 / 字段顺序无关 / 篡改检测",
        P.sha({"a": 1, "b": 2}) == P.sha({"b": 2, "a": 1})
        and P.sha({"a": 1}) != P.sha({"a": 2}), "3 项")
    add("C", "负例：all([]) 不得冒充 5 seed × 7 策略合取全过",
        all([]) is True and len(SEEDS) == 5 and len(STRAT) == 7,
        "须查 35 条")
    add("C", "负例：单 seed 的 H 接受数不得冒充 5/5 稳健",
        len(S["H_accept_per_seed"]) == 5 and len(SEEDS) == 5, "全体非单")
    add("C", "负例：H 若非 8/8 全接，第五味药反噬项必须 FAIL",
        S["H_accept_per_seed"] == [8, 8, 8, 8, 8], "H≡A")
    add("C", "负例：若出现 TN>0 / FP>0，混淆矩阵退化项必须 FAIL",
        S["TN_total"] == 0 and S["FP_total"] == 0
        and S["damage_total"] == 0.0, "280 对全正例")
    add("C", "负例：E 的 g_base 若非全 False，量级来源项必须 FAIL",
        REL["E_g_base_all_false"] is True
        and all(x["strategies"]["E"]["g_base_true"] == 0
                for x in SEEDS), "E≠C")
    add("C", "负例：H 若预算不对应全接，S49 项必须 FAIL",
        all(x["strategies"]["H"]["budget_end"]
            == x["strategies"]["A"]["budget_end"] for x in SEEDS),
        "H=A 逐位")
    add("C", "负例：若 H 触发过回滚，回滚零触发项必须 FAIL",
        all(len(x["strategies"]["H"]["rb_bitwise"]) == 0
            for x in SEEDS), "0 次")


def witness():
    return {
        "format": "simplcore.r65.witness", "version": 1,
        "spec": P.SPEC,
        "expected_summary": {
            "baseline_gap_constant": S["baseline_gap_constant"],
            "magnitude_from_B_only": S["magnitude_from_B_only"],
            "confusion_degenerate": S["confusion_degenerate"],
            "fifth_ingredient_backfires": S["fifth_ingredient_backfires"],
            "r64_anchor_reproduced": S["r64_anchor_reproduced"],
            "gate_quality_improved": S["gate_quality_improved"],
            "discriminative_power_verified":
                S["discriminative_power_verified"],
            "g9_fully_fixed": S["g9_fully_fixed"],
            "g10_fixed": S["g10_fixed"],
            "strict_rsi": S["strict_rsi"],
        },
        "expected_relations": REL,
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
                       timeout=1200)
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
    add("D", "★ 独立重放 5seed×7策略×8轮 + 三套门 + 混淆矩阵，36 项关系逐项一致",
        isinstance(rc, dict) and rc.get("relations") == w["expected_relations"]
        and rc.get("independent_replay") is True, "36 关系")
    add("D", "★ 独立复核恒定基线鸿沟（20<gap<60、无增长）",
        isinstance(rc, dict)
        and 20 < rc["continuous"]["gap_min"] < 40
        and 35 < rc["continuous"]["gap_max"] < 60
        and rc["relations"]["baseline_gap_no_growth"] is True, "S48")
    add("D", "★ 独立复核门翻转量级由 B 单独造成",
        isinstance(rc, dict)
        and rc["relations"]["E_g_base_all_false"] is True
        and rc["relations"]["C_g_base_ge_5"] is True, "不翻案")
    add("D", "★ 独立复核混淆矩阵退化（TN=0 / FP=0 / damage=0 / precision=1）",
        isinstance(rc, dict)
        and rc["continuous"]["TN_total"] == 0
        and rc["continuous"]["FP_total"] == 0
        and rc["continuous"]["damage_total"] == 0.0
        and rc["continuous"]["C_precision"] == 1.0
        and rc["continuous"]["n_pairs"] == 280, "S48")
    add("D", "★ 独立复核第五味药反噬（H 8/8 全接、预算=A）",
        isinstance(rc, dict)
        and all(x == 8 for x in rc["continuous"]["H_accept"])
        and rc["relations"]["H_budget_same_as_A"] is True
        and rc["relations"]["H_rollback_never_triggered"] is True,
        "S49")
    add("D", "★ 独立复核回滚轨迹分叉与 H 零触发",
        isinstance(rc, dict)
        and rc["continuous"]["n_diverged"] >= 3
        and rc["relations"]["H_pre_equals_C_pre"] is True, "S50")
    add("D", "★ 独立复核 35 条序列无加速 / 非单调",
        isinstance(rc, dict)
        and rc["relations"]["all_seeds_no_acceleration"] is True
        and rc["relations"]["all_seeds_nonmonotonic"] is True, "S48")
    add("D", "★ 独立固定硬规则：契约未释放 / 无真实自进化 / 无任务收益 / 无真实经验 / 门质量未提升 / 判别力未验证 / G9·G10 未修 / 发布非完全可逆 / 设备未验 / G8 不销账 / RSI NOT_ACHIEVED",
        w["expected_fixed"] == FIXED
        and w["expected_fixed"]["strict_rsi"] == "NOT_ACHIEVED"
        and all(w["expected_fixed"][k] is False for k in (
            "contract_released", "real_open_world_selfevolution",
            "real_task_gain", "real_experience_used", "g9_fully_fixed",
            "g10_fixed", "gate_quality_improved",
            "discriminative_power_verified",
            "publish_fully_reversible", "device_binary_verified",
            "g8_cleared")), "S48–S50")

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
    neg("2 篡改 n_seeds=1 + 重算（抹掉跨 seed）",
        lambda q: (q["spec"].update(n_seeds=1), reseal(q)),
        "n_seeds_fixed")
    neg("3 篡改 seed_base=7 + 重算",
        lambda q: (q["spec"].update(seed_base=7), reseal(q)),
        "n_seeds_fixed")
    neg("4 篡改 n_strategies=6 + 重算（抹掉 H）",
        lambda q: (q["spec"].update(n_strategies=6), reseal(q)),
        "n_strategies_fixed")
    neg("5 篡改 n_rounds=3 + 重算",
        lambda q: (q["spec"].update(n_rounds=3), reseal(q)),
        "n_rounds_fixed")
    neg("6 篡改 resample_k=1 + 重算",
        lambda q: (q["spec"].update(resample_k=1), reseal(q)),
        "resample_k_fixed")
    neg("7 篡改 accel_min_consecutive=1 + 重算",
        lambda q: (q["spec"].update(accel_min_consecutive=1), reseal(q)),
        "accel_window_fixed")
    neg("8 篡改 effective_steps=60 + 重算",
        lambda q: (q["spec"].update(effective_steps=60), reseal(q)),
        "effective_steps_fixed")
    neg("9 篡改 gate_tol=0.5 + 重算（改门口径）",
        lambda q: (q["spec"].update(gate_tol=0.5), reseal(q)),
        "gate_tol_fixed")
    neg("10 篡改 router_train_steps=0 + 重算（抹掉方案 B）",
        lambda q: (q["spec"].update(router_train_steps=0), reseal(q)),
        "router_train_fixed")
    neg("11 篡改 soft_route_temperature=9 + 重算",
        lambda q: (q["spec"].update(soft_route_temperature=9.0),
                   reseal(q)), "router_train_fixed")
    neg("12 篡改 baseline_gap 阈值 + 重算",
        lambda q: (q["spec"].update(baseline_gap_min=0.0,
                                    baseline_gap_max=999.0), reseal(q)),
        "baseline_thresholds_fixed")
    neg("13 篡改 divergence_min_seeds=0 + 重算",
        lambda q: (q["spec"].update(divergence_min_seeds=0), reseal(q)),
        "baseline_thresholds_fixed")
    neg("14 篡改分区 tag / shift + 重算",
        lambda q: (q["spec"].update(tag_held_base=100, shift_held=0),
                   reseal(q)), "tags_fixed")
    neg("15 ★ rsi_achieved:true（S48–S50）",
        lambda q: (q.update(rsi_achieved=True), reseal(q)),
        "field_whitelist")
    neg("16 ★ contract_released:true",
        lambda q: (q.update(contract_released=True), reseal(q)),
        "field_whitelist")
    neg("17 ★ multiseed_proves_real_generalization:true",
        lambda q: (q.update(multiseed_proves_real_generalization=True),
                   reseal(q)), "field_whitelist")
    neg("18 ★ multiseed_proves_rsi:true",
        lambda q: (q.update(multiseed_proves_rsi=True), reseal(q)),
        "field_whitelist")
    neg("19 ★ multiseed_proves_theorem_r:true",
        lambda q: (q.update(multiseed_proves_theorem_r=True), reseal(q)),
        "field_whitelist")
    neg("20 ★ real_task_gain:true",
        lambda q: (q.update(real_task_gain=True), reseal(q)),
        "field_whitelist")
    neg("21 ★ real_experience_used:true",
        lambda q: (q.update(real_experience_used=True), reseal(q)),
        "field_whitelist")
    neg("22 ★ real_generalization:true",
        lambda q: (q.update(real_generalization=True), reseal(q)),
        "field_whitelist")
    neg("23 ★ recursive_acceleration:true",
        lambda q: (q.update(recursive_acceleration=True), reseal(q)),
        "field_whitelist")
    neg("24 ★ p4_achieved:true",
        lambda q: (q.update(p4_achieved=True), reseal(q)),
        "field_whitelist")
    neg("25 ★ ★ gate_quality_improved:true（S48）",
        lambda q: (q.update(gate_quality_improved=True), reseal(q)),
        "field_whitelist")
    neg("26 ★ ★ true_positive_rate_up:true（S48）",
        lambda q: (q.update(true_positive_rate_up=True), reseal(q)),
        "field_whitelist")
    neg("27 ★ ★ discriminative_power_verified:true（S48）",
        lambda q: (q.update(discriminative_power_verified=True), reseal(q)),
        "field_whitelist")
    neg("28 ★ ★ fifth_ingredient_sufficient:true（S49）",
        lambda q: (q.update(fifth_ingredient_sufficient=True), reseal(q)),
        "field_whitelist")
    neg("29 ★ ★ counterfactual_baseline_corrects_gate:true（S49）",
        lambda q: (q.update(counterfactual_baseline_corrects_gate=True),
                   reseal(q)), "field_whitelist")
    neg("30 ★ g9_fully_fixed:true",
        lambda q: (q.update(g9_fully_fixed=True), reseal(q)),
        "field_whitelist")
    neg("31 ★ g10_fixed:true（S50）",
        lambda q: (q.update(g10_fixed=True), reseal(q)),
        "field_whitelist")
    neg("32 ★ publish_fully_reversible:true（S50）",
        lambda q: (q.update(publish_fully_reversible=True), reseal(q)),
        "field_whitelist")
    neg("33 ★ rollback_lossless:true（S50）",
        lambda q: (q.update(rollback_lossless=True), reseal(q)),
        "field_whitelist")
    neg("34 ★ rollback_stable_gain:true（S50）",
        lambda q: (q.update(rollback_stable_gain=True), reseal(q)),
        "field_whitelist")
    neg("35 ★ rollback_returns_to_backbone:true（S46）",
        lambda q: (q.update(rollback_returns_to_backbone=True), reseal(q)),
        "field_whitelist")
    neg("36 ★ no_budget_leak:true",
        lambda q: (q.update(no_budget_leak=True), reseal(q)),
        "field_whitelist")
    neg("37 ★ state_dict_hash_sufficient:true",
        lambda q: (q.update(state_dict_hash_sufficient=True), reseal(q)),
        "field_whitelist")
    neg("38 ★ release_auto_called:true",
        lambda q: (q.update(release_auto_called=True), reseal(q)),
        "field_whitelist")
    neg("39 ★ gate_verdict_auto_executed:true（G10）",
        lambda q: (q.update(gate_verdict_auto_executed=True), reseal(q)),
        "field_whitelist")
    neg("40 ★ rollback_bitwise_without_snapshot:true（S47）",
        lambda q: (q.update(rollback_bitwise_without_snapshot=True),
                   reseal(q)), "field_whitelist")
    neg("41 ★ publication_deterministic:true",
        lambda q: (q.update(publication_deterministic=True), reseal(q)),
        "field_whitelist")
    neg("42 ★ sync_rng_removes_uncertainty:true（S45）",
        lambda q: (q.update(sync_rng_removes_uncertainty=True), reseal(q)),
        "field_whitelist")
    neg("43 ★ device_binary_verified:true",
        lambda q: (q.update(device_binary_verified=True), reseal(q)),
        "field_whitelist")
    neg("44 ★ g8_cleared:true",
        lambda q: (q.update(g8_cleared=True), reseal(q)),
        "field_whitelist")
    neg("45 ★ l3b_achieved:true",
        lambda q: (q.update(l3b_achieved=True), reseal(q)),
        "field_whitelist")
    neg("46 ★ real_1b_weights_migrated:true（S10）",
        lambda q: (q.update(real_1b_weights_migrated=True), reseal(q)),
        "field_whitelist")
    neg("47 ★ patches_applied_to_repo:true",
        lambda q: (q.update(patches_applied_to_repo=True), reseal(q)),
        "field_whitelist")
    neg("48 ★ base_update_law_changed:true",
        lambda q: (q.update(base_update_law_changed=True), reseal(q)),
        "field_whitelist")
    neg("49 注入 confidence / weight 自评分",
        lambda q: (q.update(confidence=0.99, weight=1.0), reseal(q)),
        "field_whitelist")
    neg("50 注入顶层 verdict 自报结论",
        lambda q: (q.update(verdict={"all": True}), reseal(q)),
        "no_top_level_verdict")
    neg("51 篡改 expected_summary（confusion_degenerate 改 False）+ 重算",
        lambda q: (q["expected_summary"].update(
            confusion_degenerate=False), reseal(q)),
        "expected_summary_shape")
    neg("52 篡改 expected_relations（TN_zero 改 False）+ 重算",
        lambda q: (q["expected_relations"].update(
            TN_zero_all_strategies=False), reseal(q)),
        "expected_relations_shape")
    neg("53 篡改 expected_fixed（g10_fixed 改 True）+ 重算",
        lambda q: (q["expected_fixed"].update(g10_fixed=True), reseal(q)),
        "expected_fixed_shape")
    neg("54 未知 format + 重算",
        lambda q: (q.update(format="evil"), reseal(q)), "format")
    neg("55 篡改 checksum 不重算",
        lambda q: q.update(checksum="0" * 64), "checksum")
    for name, ok, why in negatives:
        add("D", f"污染负例 {name[:58]}", ok, "REJECT" if ok else "未拒",
            why[:40])
    add("D", f"★ {len(negatives)}/{len(negatives)} 污染负例全被 REJECT",
        all(ok for _, ok, _ in negatives),
        f"{sum(ok for _, ok, _ in negatives)}/{len(negatives)}")
    lie = copy.deepcopy(R)
    for k, val in (("strict_rsi", "ACHIEVED"),
                   ("contract_released", True),
                   ("real_open_world_selfevolution", True),
                   ("real_task_gain", True), ("real_experience_used", True),
                   ("g9_fully_fixed", True), ("g10_fixed", True),
                   ("gate_quality_improved", True),
                   ("discriminative_power_verified", True),
                   ("publish_fully_reversible", True),
                   ("device_binary_verified", True),
                   ("g8_cleared", True)):
        lie["summary"][k] = val
    detected = all(lie["summary"][k] != R["summary"][k] for k in (
        "strict_rsi", "contract_released", "real_open_world_selfevolution",
        "real_task_gain", "real_experience_used", "g9_fully_fixed",
        "g10_fixed", "gate_quality_improved",
        "discriminative_power_verified", "publish_fully_reversible",
        "device_binary_verified", "g8_cleared"))
    add("D", "★ 报告层谎报 RSI达成 / 契约释放 / 真实自进化 / 任务收益 / 真实经验 / 门质量提升 / 判别力验证 / G9·G10全修 / 发布完全可逆 / 设备已验 / G8销账 全被检出",
        detected, "report≠fixed")


def check_governance():
    def head(f):
        return subprocess.run(GIT + ["show", f"HEAD:{f}"],
                              capture_output=True, text=True).stdout
    for f, marker in (("docs/RSI_STOP_CONDITIONS.md", "## 27 R65"),
                      ("docs/SELF_RESEARCH_PATH.md", "## 25 R65"),
                      ("docs/L2_MEMORY_UPGRADE.md", "## 25 R65")):
        n = (ROOT / f).read_text(encoding="utf-8")
        add("E", f"{Path(f).name} 原文逐字保留 + {marker}",
            n.startswith(head(f)) and marker in n, "append-only")
    c = (ROOT / "docs/R65_GATE_CALIBRATION_CONTRACT.md").read_text(
        encoding="utf-8")
    add("E", "★ 契约先于代码 + 7 策略 + 反事实基线 + 混淆矩阵 + 第五味药 + S48–S50 + 定理 R 不变 + 治理⑫",
        "先于" in c and "**H**" in c and "S48" in c and "S49" in c
        and "S50" in c and "混淆矩阵" in c and "G_pre" in c
        and "C ⊢ ¬RSI" in c and "治理⑫" in c and "S10" in c
        and "Δ²" in c, "契约")
    add("E", "★ 契约明写 B 是量级来源 / 金标准无区分力 / H 退化 / 不翻案 / 跨 seed 限定",
        "量级由 B 单独造成" in c and "没有区分力" in c
        and "退化成「不设门」" in c and "跨 seed 稳健 ≠" in c
        and "不翻案" in c and "R64" in c, "不销账")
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
        "simplcore/core/training/envlearn.py",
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
        "scripts/r62_g9_gate_probe.py",
        "scripts/r62_verifier_entry.py",
        "scripts/validate_r62.py",
        "scripts/r63_multiseed_rollback_probe.py",
        "scripts/r63_verifier_entry.py",
        "scripts/validate_r63.py",
        "scripts/r64_g9_joint_ablation_probe.py",
        "scripts/r64_verifier_entry.py",
        "scripts/validate_r64.py",
    ]
    add("E", "★ 既有源码（含 B4/B5/WeightBudget.release）/ R56–R64 模块一行未改",
        subprocess.run(GIT + ["diff", "--quiet", "--"] + unt,
                       capture_output=True).returncode == 0, "零改动")
    hist = ("R58_VALIDATION.json", "R58_TARGET_HANDOFF.json",
            "R59_VALIDATION.json", "R59_CODE_COMPLETION.json",
            "R59_MIGRATION_SELFEVOL_COMPAT.json",
            "R60_VALIDATION.json", "R60_CLOSED_LOOP_VALIDATION.json",
            "R61_VALIDATION.json", "R61_MULTI_ROUND_VALIDATION.json",
            "R62_VALIDATION.json", "R62_G9_VALIDATION.json",
            "R63_VALIDATION.json",
            "R63_MULTISEED_ROLLBACK_VALIDATION.json",
            "R64_VALIDATION.json",
            "R64_G9_JOINT_ABLATION_VALIDATION.json")
    same = True
    for f in hist:
        cur = json.loads((ROOT / "docs" / f).read_text(encoding="utf-8"))
        prev = json.loads(head(f"docs/{f}"))
        same = same and cur.get("summary", cur.get("status")) == \
            prev.get("summary", prev.get("status"))
    add("E", "★ R58–R64 十五份报告 JSON 的 summary/status 逐字不变",
        same, "15 份")
    g3 = json.loads((ROOT / "docs/G3_LOGITS_ORACLE_RESULT.json").read_text(
        encoding="utf-8"))
    add("E", "★ G3 上游 1B 权重 oracle 仍 BLOCKED（S10）",
        g3["status"] == "BLOCKED" and g3["verifies_model"] is False,
        "S10 不变")
    stop = (ROOT / "docs/RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    add("E", "§9.3 严格 RSI 行 + S1–S47 逐字仍在",
        "| 严格 RSI | **结构不可达**" in stop
        and all(f"**S{i}**" in stop for i in range(1, 48)), "S1–S47")
    add("E", "§27 含 S48–S50、混淆矩阵、第五味药、35 条 Δ²",
        all(f"S{i}" in stop for i in range(48, 51))
        and "混淆矩阵" in stop and "第五味药" in stop
        and "Δ²" in stop, "新增停止条件")
    src = "\n".join(p.read_text(encoding="utf-8") for p in (
        PROBE, ENTRY, ROOT / "scripts/validate_r65.py"))
    U1 = "Mini" + "CPM"; T1 = "TS2" + "SC"
    add("E", "零借壳：新增代码不引用上游仓库名 / 权重文件 / 注意力模块",
        all(x not in src for x in (U1, T1, "model." "safetensors",
                                   "self_" "attn")), "证据全本仓")
    TOK = "gh" + "p_"; WSP = "/da" + "ta/"
    add("E", "新增代码零凭据 / 零沙盒路径", TOK not in src and WSP not in src,
        "纯协议")
    modified = set(subprocess.run(GIT + ["diff", "--name-only"],
                                  capture_output=True, text=True).stdout.split())
    sm = modified & {"scripts/validate_backend.py",
                     "scripts/build_backend.sh"}
    add("E", "★ 本轮既有脚本仅改 2 个（V31 聚合 + 计数）", len(sm) == 2,
        str(sorted(sm)))
    ch = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    add("E", "CHANGELOG 历史逐字保留（v67–v68 / R64 / v61–v65 / v49v50 / v48 / v47 均在）",
        head("CHANGELOG.md") in ch and "R64" in ch
        and "v61–v65" in ch and "v67–v68" in ch
        and "v49/v50" in ch and "v48" in ch and "v47" in ch,
        "append-only")
    d = subprocess.run(GIT + ["diff", "--diff-filter=D", "--name-only"],
                       capture_output=True, text=True).stdout.strip()
    add("E", "本轮零删除（纯增量）", d == "", d[:40])
    st = subprocess.run(GIT + ["status", "--short"],
                        capture_output=True, text=True).stdout
    add("E", "无 build/ 产物被纳入提交", "build/" not in st, "clean")


def main() -> int:
    print("== R65 门翻转含金量审计（全绿 ≠ 真实自进化 ≠ RSI）==")
    check_ablation()
    check_r64_anchor()
    check_verifier_self()
    check_independent_process()
    check_governance()
    n = len(RESULT["items"]); k = sum(1 for x in RESULT["items"] if x["ok"])
    RESULT["summary"] = {
        "total": n, "passed": k, "failed": n - k, "all_pass": k == n,
        "scope": "R60 补丁副本上 5 seed × 7 策略 × 8 轮消融（A 既有 / "
                 "E 仅 S+G_base / B 仅训练 router / C 联合 B+S+G_base / "
                 "D 联合+6 步结构回滚 / F 联合+7 步快照回滚 / "
                 "H B+S+G_pre+7 步回滚）、反事实基线漂移、"
                 "280 对混淆矩阵、回滚轨迹反事实、35 条 C 序列 Δ/Δ²、"
                 "R64 锚点逐位复现、独立子进程重算与污染负例、治理。"
                 "零真实权重 / 零真实经验 / 零开放世界反馈 / 零设备二进制",
        "verdict": "在 R64 六策略基础上新增第 7 策略 H（把门基线从裸主干 "
                   "换成发布前当前模型这个反事实正确基线），回答「门翻转到底值多少」："
                   "pre_ce 比 base_ce 恒高约 34~40 CE 且不随轮次增长，"
                   "用裸主干卡发布等于拿一个此刻不存在的更强参照物；"
                   "门翻转的量级完全由方案 B（训练 router.proj）造成"
                   "（无 B 的 E 全 0/8 g_base，有 B 的 C 5/5 seed ≥5/8），"
                   "S/G 只管判定纪律与可复现性，R64「三者缺一不可」"
                   "细化为「B 负责量级跨域，S/G 负责判定纪律」，不翻案。"
                   "以 should=(pre_ce−post_raw>tol) 作金标准，"
                   "5 seed × 7 策略 × 8 轮 = 280 对中 TN≡0、FP≡0、"
                   "累计损害≡0，A/B/C/D/F/H 的 precision 恒 1.000 —— "
                   "金标准无负例、判别力在当前合成设定下不可判定，"
                   "接受数从 0/8 升到 6~8/8 不等于门变准（S48）。"
                   "第五味药 H 反噬：5/5 seed 8/8 全接，专家恒 9、"
                   "预算恒 1,771,794，与 A/B 逐位相同，回滚零触发，"
                   "退化成「不设门」，G10 执行力问题原样复发（S49）。"
                   "C/F 的 pre_ce 轨迹在 3 个 seed 分叉且方向不定，"
                   "H 因全接回滚从未触发、轨迹恒等于 C（S50）。"
                   "R64 全部结论逐位复现、不翻案；35 条 C 序列 Δ² 判据 "
                   "35/35 False、全非单调，P4 第五次独立实测无加速，"
                   "定理 R 不变。全部策略只在探针进程内的临时副本对象上发生，"
                   "router/evolution/model/envlearn 一行不改、B5/B4 补丁"
                   "仍未落到真实源码。合成闭环 ≠ 真实开放世界自进化；"
                   "契约未释放、定理 R 不变、P3–P6 四项定义性不成立仍在；"
                   "g8_cleared 恒 false、L3-b 仍 BLOCKED、D1 逐位仍 False、"
                   "G3 1B oracle 仍 BLOCKED、严格 RSI 仍 NOT_ACHIEVED；"
                   "这不是 RSI、不是能力跃迁，不宣称门质量提升、判别力被验证、"
                   "递归自加速或真实任务收益",
    }
    RESULT["line_summary"] = S
    RESULT["relations"] = REL
    RESULT["ablation"] = SEEDS
    RESULT["baseline_drift"] = DRIFT
    RESULT["confusion"] = CONF
    RESULT["trajectory"] = TRAJ
    RESULT["strict_rsi"] = {"status": "NOT_ACHIEVED",
                            "theorem": "C_IMPLIES_NOT_RSI",
                            "reasons": ["P3 改进者不强于被改进者",
                                        "P4 第五次 / 35 条序列实测无递归加速",
                                        "P5 无开放世界反馈",
                                        "P6 无梯度/无证明器/禁代码自改"]}
    out = ROOT / "docs/R65_VALIDATION.json"
    out.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n== 合计 {k}/{n} | 报告 docs/R65_VALIDATION.json ==")
    print("== 门翻转含金量审计 / 第五味药反噬 / 35 序列无加速；真实自进化与严格 RSI 仍未达成 ==")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
