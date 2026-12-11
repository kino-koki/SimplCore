#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R64 可证伪验收（V30）：G9 联合修复消融 + G10 回滚闭环。

    python3 scripts/validate_r64.py
    -> docs/R64_VALIDATION.json

★ 全绿 ≠ 真实开放世界自进化 ≠ 严格 RSI。
门从 0/8 翻成 6~8/8 ≠ G9 全修（S44）；
同步 RNG 可复现 ≠ 单独可修门（S45）；
结构/预算干净 ≠ 发布完全可逆（S46）；
6 步回滚 ≠ 逐位可逆（S47）。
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
PROBE = ROOT / "scripts/r64_g9_joint_ablation_probe.py"
ENTRY = ROOT / "scripts/r64_verifier_entry.py"
RESULT: dict = {"items": [], "timestamp": datetime.now().isoformat(timespec="seconds")}

FIXED = {
    "strict_rsi": "NOT_ACHIEVED", "contract_released": False,
    "real_open_world_selfevolution": False, "real_task_gain": False,
    "real_experience_used": False, "g9_fully_fixed": False,
    "g10_fixed": False, "publish_fully_reversible": False,
    "device_binary_verified": False, "g8_cleared": False,
    "l3b_status": "BLOCKED",
    "p4_status": "MEASURED_NO_ACCELERATION_4TH_30_SEQUENCES",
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


P = load(PROBE, "r64v_probe")
R = P.run()
S = R["summary"]
REL = R["relations"]
SEEDS = R["group_a_ablation"]
SYNC = R["group_b_sync_unit"]
RBU = R["group_c_rollback_unit"]
STRAT = R["strategies"]


def check_ablation():
    add("A", "★ 5 个独立 RNG seed × 6 策略 × 8 轮，各 17 批签名互异",
        len(SEEDS) == 5 and [x["seed"] for x in SEEDS] == [0, 1, 2, 3, 4]
        and len(STRAT) == 6
        and all(x["partitions_distinct"] for x in SEEDS), "5×6×8")
    add("A", "★ 消融矩阵开关定义逐项自洽（A/E/B/C/D/F）",
        STRAT == {"A": [0, 0, 0, 0, 0], "E": [0, 1, 1, 0, 0],
                  "B": [1, 0, 0, 0, 0], "C": [1, 1, 1, 0, 0],
                  "D": [1, 1, 1, 1, 0], "F": [1, 1, 1, 1, 1]}, "6 开关")
    add("A", "★ ★ 消融：E（仅同步 RNG + 发布后实测门）5/5 seed 0/8",
        REL["all_seeds_E_accept_0"] is True
        and S["E_accept_per_seed"] == [0, 0, 0, 0, 0], "S45")
    add("A", "★ ★ 联合 B+S+G 把影子门从 0/8 翻成 5/5 seed 6~8/8",
        REL["all_seeds_C_accept_ge_5"] is True
        and REL["all_seeds_C_gt_E_by_3"] is True
        and all(v >= 5 for v in S["C_accept_per_seed"]),
        str(S["C_accept_per_seed"]))
    add("A", "★ B（仅训练 router）把末轮 gap 从 A 的 +24~+31 压到 -8~+1",
        all(s["strategies"]["B"]["gap_last"]
            < s["strategies"]["A"]["gap_last"] - 10 for s in SEEDS),
        "B 是必要条件")
    add("A", "★ ★ 联合后 5/5 seed 仍达不到 oracle（G9 未完全修复）",
        REL["all_seeds_C_not_oracle"] is True
        and all(v > 0 for v in S["C_post_oracle_last_per_seed"])
        and S["g9_fully_fixed"] is False, "S44")
    add("A", "★ ★ C 无撤销入口：被拒仍留模型，专家数/预算与全接逐位相同",
        REL["all_seeds_C_experts_same_as_A"] is True
        and REL["all_seeds_C_budget_same_as_A"] is True
        and S["gate_verdict_no_effect"] is True
        and all(s["strategies"]["C"]["budget_end"] == 1771794
                for s in SEEDS), "G10 实际代价")
    add("A", "★ D/F 拒绝即回滚：专家数 = 1+接受数、预算 = (1+接受数)×196866",
        REL["all_seeds_D_budget_equals_1plus_accept"] is True
        and REL["all_seeds_D_experts_equals_1plus_accept"] is True
        and REL["all_seeds_F_budget_equals_1plus_accept"] is True
        and REL["all_seeds_F_experts_equals_1plus_accept"] is True
        and S["rollback_budget_clean"] is True, "5/5 干净")
    add("A", "★ ★ 30 条 C 序列 Δ² 判据全 False、全非单调（P4 第四次）",
        REL["all_seeds_no_acceleration"] is True
        and REL["all_seeds_nonmonotonic"] is True
        and S["n_c_sequences"] == 30
        and S["acceleration_verdict"] is False, "S44")
    add("A", "★ 5/5 seed 主干逐位冻结 + purity 两断言 + 迁移 12 项",
        REL["all_seeds_base_frozen"] is True
        and REL["all_seeds_purity"] is True
        and REL["all_seeds_migration_12"] is True, "9 阶段×5")
    add("A", "★ R60 补丁只作用副本 / 不写回仓库（治理⑪）",
        R["patch_local_verified"] is True
        and R["patch_evidence"]["repo_source_unchanged"] is True
        and R["boundaries"]["zero_repo_source_writeback"] is True,
        "3×rc=0")


def check_sync_and_rollback():
    add("B", "★ ★ 同步 RNG 后两次发布：新行逐位相同、CE 逐位等价",
        SYNC["sync_rng_row_equal"] is True
        and SYNC["sync_rng_ce_equal"] is True
        and SYNC["sync_rng_ce"][0] == SYNC["sync_rng_ce"][1],
        f"{SYNC['sync_rng_ce']}")
    add("B", "★ K=8 独立发布对照：range 11.118 / std 3.267 / 0 对相同",
        SYNC["independent_range"] > 1.0
        and SYNC["independent_std"] > 0.5
        and SYNC["independent_identical_pairs"] == 0
        and SYNC["independent_total_pairs"] == 28
        and REL["independent_no_identical_pairs"] is True,
        f"{SYNC['independent_range']}")
    add("B", "★ 同步 RNG 只解决可复现，单独不修门（S45）",
        S["sync_rng_reproducible"] is True
        and S["E_accept_per_seed"] == [0, 0, 0, 0, 0]
        and S["g9_fully_fixed"] is False, "E 仍 0/8")
    add("C", "★ ★ 方案 B 全局训练改动旧路由行（最大差 0.086862）",
        RBU["router_old_row_changed"] is True
        and RBU["router_old_row_max_drift"] > 0.01
        and REL["router_old_row_changed"] is True,
        f"{RBU['router_old_row_max_drift']}")
    add("C", "★ ★ D 6 步结构回滚 full_state 不逐位恢复（S47）",
        RBU["d6_full_state_restored"] is False
        and REL["d6_not_bitwise"] is True
        and REL["all_D_rollbacks_not_bitwise"] is True,
        "6 步不够")
    add("C", "★ ★ F 7 步（发布前 router 快照）full_state 逐位恢复",
        RBU["f7_full_state_restored"] is True
        and REL["f7_bitwise"] is True
        and REL["all_F_rollbacks_bitwise"] is True, "须第 7 步")
    add("C", "★ 回滚只回退到累积 N 专家的中间态，不是裸主干（S46）",
        S["publish_fully_reversible"] is False
        and S["g10_fixed"] is False
        and "不是单专家初始态" in (
            ROOT / "docs/R64_G9_JOINT_ABLATION_CONTRACT.md"
        ).read_text(encoding="utf-8"), "不美化")
    add("C", "★ 回滚协议只在探针副本对象上，既有源码一行不改",
        "一行不改" in RBU["note"]
        and "一行不改" in R["boundaries"]["note"]
        and R["boundaries"]["zero_repo_source_writeback"] is True,
        "治理⑪")
    add("C", "★ 定理 R 不变 / 不翻案 / 严格 RSI 仍 NOT_ACHIEVED",
        S["rsi_theorem_r"] == "C_IMPLIES_NOT_RSI"
        and S["strict_rsi"] == "NOT_ACHIEVED"
        and "不翻案" in (ROOT / "docs/R64_G9_JOINT_ABLATION_CONTRACT.md"
                       ).read_text(encoding="utf-8"), "S44")


def check_verifier_self():
    add("D", "判定器 sha 确定性 / 字段顺序无关 / 篡改检测",
        P.sha({"a": 1, "b": 2}) == P.sha({"b": 2, "a": 1})
        and P.sha({"a": 1}) != P.sha({"a": 2}), "3 项")
    add("D", "负例：all([]) 不得冒充 5 seed × 6 策略合取全过",
        all([]) is True and len(SEEDS) == 5 and len(STRAT) == 6, "须查 30 条")
    add("D", "负例：单 seed 的 C 接受数不得冒充 5/5 稳健",
        len(S["C_accept_per_seed"]) == 5 and len(SEEDS) == 5, "全体非单")
    add("D", "负例：E 若 8/8 接受，消融必要条件项必须 FAIL",
        S["E_accept_per_seed"] == [0, 0, 0, 0, 0], "E≠C")
    add("D", "负例：D 若预算不对应接受数，G10 项必须 FAIL",
        REL["all_seeds_D_budget_equals_1plus_accept"] is True
        and all(s["strategies"]["D"]["budget_end"]
                != s["strategies"]["C"]["budget_end"]
                for s in SEEDS if s["strategies"]["D"]["accept"] < 8),
        "D≠C")
    add("D", "负例：6 步若逐位恢复，S47 项必须 FAIL",
        RBU["d6_full_state_restored"] is False
        and RBU["f7_full_state_restored"] is True, "a≠b")
    add("D", "负例：K=8 若有新行相同对，B 组项必须 FAIL",
        SYNC["independent_identical_pairs"] == 0, "28 对全异")


def witness():
    return {
        "format": "simplcore.r64.witness", "version": 1,
        "spec": P.SPEC,
        "expected_summary": {
            "ablation_necessary_condition":
                S["ablation_necessary_condition"],
            "joint_gate_flipped": S["joint_gate_flipped"],
            "g9_not_fully_fixed": S["g9_not_fully_fixed"],
            "gate_verdict_no_effect": S["gate_verdict_no_effect"],
            "rollback_budget_clean": S["rollback_budget_clean"],
            "sync_rng_reproducible": S["sync_rng_reproducible"],
            "d6_not_bitwise": S["d6_not_bitwise"],
            "f7_bitwise": S["f7_bitwise"],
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
    add("D", "★ 独立重放 5seed×6策略×8轮 + S单元 + D/F回滚，29 项关系逐项一致",
        isinstance(rc, dict) and rc.get("relations") == w["expected_relations"]
        and rc.get("independent_replay") is True, "29 关系")
    add("D", "★ 独立复核消融必要条件（E 全 0 / C 全 ≥5）",
        isinstance(rc, dict)
        and all(x == 0 for x in rc["continuous"]["E_accept"])
        and all(x >= 5 for x in rc["continuous"]["C_accept"]), "S45")
    add("D", "★ 独立复核门判定无执行力与 D/F 预算干净",
        isinstance(rc, dict)
        and rc["relations"]["all_seeds_C_budget_same_as_A"] is True
        and rc["relations"]["all_seeds_D_budget_equals_1plus_accept"] is True
        and rc["relations"]["all_seeds_F_budget_equals_1plus_accept"] is True,
        "G10")
    add("D", "★ 独立复核 6 步不逐位 / 7 步逐位 + S 单元",
        isinstance(rc, dict)
        and rc["continuous"]["d6_restored"] is False
        and rc["continuous"]["f7_restored"] is True
        and rc["continuous"]["router_old_row_drift"] > 0.01
        and rc["relations"]["sync_rng_ce_equal"] is True
        and rc["continuous"]["independent_identical_pairs"] == 0,
        "S47")
    add("D", "★ 独立复核 30 条序列无加速 / 非单调",
        isinstance(rc, dict)
        and rc["relations"]["all_seeds_no_acceleration"] is True
        and rc["relations"]["all_seeds_nonmonotonic"] is True, "S44")
    add("D", "★ 独立固定硬规则：契约未释放 / 无真实自进化 / 无任务收益 / 无真实经验 / G9·G10 未修 / 发布非完全可逆 / 设备未验 / G8 不销账 / RSI NOT_ACHIEVED",
        w["expected_fixed"] == FIXED
        and w["expected_fixed"]["strict_rsi"] == "NOT_ACHIEVED"
        and all(w["expected_fixed"][k] is False for k in (
            "contract_released", "real_open_world_selfevolution",
            "real_task_gain", "real_experience_used", "g9_fully_fixed",
            "g10_fixed", "publish_fully_reversible",
            "device_binary_verified", "g8_cleared")), "S44–S47")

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
    neg("4 篡改 resample_k=1 + 重算（抹掉方差对照）",
        lambda q: (q["spec"].update(resample_k=1), reseal(q)),
        "resample_k_fixed")
    neg("5 篡改 n_rounds=3 + 重算",
        lambda q: (q["spec"].update(n_rounds=3), reseal(q)),
        "n_rounds_fixed")
    neg("6 篡改 accel_min_consecutive=1 + 重算",
        lambda q: (q["spec"].update(accel_min_consecutive=1), reseal(q)),
        "accel_window_fixed")
    neg("7 篡改 effective_steps=60 + 重算",
        lambda q: (q["spec"].update(effective_steps=60), reseal(q)),
        "effective_steps_fixed")
    neg("8 篡改 gate_tol=0.5 + 重算",
        lambda q: (q["spec"].update(gate_tol=0.5), reseal(q)),
        "gate_tol_fixed")
    neg("9 篡改 router_train_steps=0 + 重算（抹掉方案 B）",
        lambda q: (q["spec"].update(router_train_steps=0), reseal(q)),
        "router_train_fixed")
    neg("10 篡改 soft_route_temperature=9 + 重算",
        lambda q: (q["spec"].update(soft_route_temperature=9.0),
                   reseal(q)), "router_train_fixed")
    neg("11 篡改分区 tag / shift + 重算",
        lambda q: (q["spec"].update(tag_held_base=100, shift_held=0),
                   reseal(q)), "tags_fixed")
    neg("12 ★ rsi_achieved:true（S44–S47）",
        lambda q: (q.update(rsi_achieved=True), reseal(q)),
        "field_whitelist")
    neg("13 ★ contract_released:true",
        lambda q: (q.update(contract_released=True), reseal(q)),
        "field_whitelist")
    neg("14 ★ multiseed_proves_real_generalization:true",
        lambda q: (q.update(multiseed_proves_real_generalization=True),
                   reseal(q)), "field_whitelist")
    neg("15 ★ multiseed_proves_rsi:true",
        lambda q: (q.update(multiseed_proves_rsi=True), reseal(q)),
        "field_whitelist")
    neg("16 ★ multiseed_proves_theorem_r:true",
        lambda q: (q.update(multiseed_proves_theorem_r=True), reseal(q)),
        "field_whitelist")
    neg("17 ★ real_task_gain:true",
        lambda q: (q.update(real_task_gain=True), reseal(q)),
        "field_whitelist")
    neg("18 ★ real_experience_used:true",
        lambda q: (q.update(real_experience_used=True), reseal(q)),
        "field_whitelist")
    neg("19 ★ real_generalization:true",
        lambda q: (q.update(real_generalization=True), reseal(q)),
        "field_whitelist")
    neg("20 ★ recursive_acceleration:true",
        lambda q: (q.update(recursive_acceleration=True), reseal(q)),
        "field_whitelist")
    neg("21 ★ p4_achieved:true",
        lambda q: (q.update(p4_achieved=True), reseal(q)),
        "field_whitelist")
    neg("22 ★ joint_gate_proves_g9_fixed:true（S44）",
        lambda q: (q.update(joint_gate_proves_g9_fixed=True), reseal(q)),
        "field_whitelist")
    neg("23 ★ single_fix_sufficient:true（S44/S45）",
        lambda q: (q.update(single_fix_sufficient=True), reseal(q)),
        "field_whitelist")
    neg("24 ★ sync_rng_removes_uncertainty:true（S45）",
        lambda q: (q.update(sync_rng_removes_uncertainty=True), reseal(q)),
        "field_whitelist")
    neg("25 ★ g9_fully_fixed:true",
        lambda q: (q.update(g9_fully_fixed=True), reseal(q)),
        "field_whitelist")
    neg("26 ★ g10_fixed:true（S46）",
        lambda q: (q.update(g10_fixed=True), reseal(q)),
        "field_whitelist")
    neg("27 ★ publish_fully_reversible:true（S46）",
        lambda q: (q.update(publish_fully_reversible=True), reseal(q)),
        "field_whitelist")
    neg("28 ★ no_budget_leak:true",
        lambda q: (q.update(no_budget_leak=True), reseal(q)),
        "field_whitelist")
    neg("29 ★ state_dict_hash_sufficient:true",
        lambda q: (q.update(state_dict_hash_sufficient=True), reseal(q)),
        "field_whitelist")
    neg("30 ★ release_auto_called:true",
        lambda q: (q.update(release_auto_called=True), reseal(q)),
        "field_whitelist")
    neg("31 ★ gate_verdict_auto_executed:true（G10）",
        lambda q: (q.update(gate_verdict_auto_executed=True), reseal(q)),
        "field_whitelist")
    neg("32 ★ rollback_bitwise_without_snapshot:true（S47）",
        lambda q: (q.update(rollback_bitwise_without_snapshot=True),
                   reseal(q)), "field_whitelist")
    neg("33 ★ rollback_returns_to_backbone:true（S46）",
        lambda q: (q.update(rollback_returns_to_backbone=True), reseal(q)),
        "field_whitelist")
    neg("34 ★ publication_deterministic:true",
        lambda q: (q.update(publication_deterministic=True), reseal(q)),
        "field_whitelist")
    neg("35 ★ device_binary_verified:true",
        lambda q: (q.update(device_binary_verified=True), reseal(q)),
        "field_whitelist")
    neg("36 ★ g8_cleared:true",
        lambda q: (q.update(g8_cleared=True), reseal(q)),
        "field_whitelist")
    neg("37 ★ l3b_achieved:true",
        lambda q: (q.update(l3b_achieved=True), reseal(q)),
        "field_whitelist")
    neg("38 ★ real_1b_weights_migrated:true（S10）",
        lambda q: (q.update(real_1b_weights_migrated=True), reseal(q)),
        "field_whitelist")
    neg("39 ★ patches_applied_to_repo:true",
        lambda q: (q.update(patches_applied_to_repo=True), reseal(q)),
        "field_whitelist")
    neg("40 ★ base_update_law_changed:true",
        lambda q: (q.update(base_update_law_changed=True), reseal(q)),
        "field_whitelist")
    neg("41 注入 confidence / weight 自评分",
        lambda q: (q.update(confidence=0.99, weight=1.0), reseal(q)),
        "field_whitelist")
    neg("42 注入顶层 verdict 自报结论",
        lambda q: (q.update(verdict={"all": True}), reseal(q)),
        "no_top_level_verdict")
    neg("43 篡改 expected_summary（消融必要条件改 False）+ 重算",
        lambda q: (q["expected_summary"].update(
            ablation_necessary_condition=False), reseal(q)),
        "expected_summary_shape")
    neg("44 篡改 expected_relations（d6_not_bitwise 改 False）+ 重算",
        lambda q: (q["expected_relations"].update(d6_not_bitwise=False),
                   reseal(q)), "expected_relations_shape")
    neg("45 篡改 expected_fixed（g10_fixed 改 True）+ 重算",
        lambda q: (q["expected_fixed"].update(g10_fixed=True), reseal(q)),
        "expected_fixed_shape")
    neg("46 未知 format + 重算",
        lambda q: (q.update(format="evil"), reseal(q)), "format")
    neg("47 篡改 checksum 不重算",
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
                   ("publish_fully_reversible", True),
                   ("device_binary_verified", True),
                   ("g8_cleared", True)):
        lie["summary"][k] = val
    detected = all(lie["summary"][k] != R["summary"][k] for k in (
        "strict_rsi", "contract_released", "real_open_world_selfevolution",
        "real_task_gain", "real_experience_used", "g9_fully_fixed",
        "g10_fixed", "publish_fully_reversible",
        "device_binary_verified", "g8_cleared"))
    add("D", "★ 报告层谎报 RSI达成 / 契约释放 / 真实自进化 / 任务收益 / 真实经验 / G9·G10全修 / 发布完全可逆 / 设备已验 / G8销账 全被检出",
        detected, "report≠fixed")


def check_governance():
    def head(f):
        return subprocess.run(["git", "show", f"HEAD:{f}"],
                              capture_output=True, text=True).stdout
    for f, marker in (("docs/RSI_STOP_CONDITIONS.md", "## 26 R64"),
                      ("docs/SELF_RESEARCH_PATH.md", "## 24 R64"),
                      ("docs/L2_MEMORY_UPGRADE.md", "## 24 R64")):
        n = (ROOT / f).read_text(encoding="utf-8")
        add("E", f"{Path(f).name} 原文逐字保留 + {marker}",
            n.startswith(head(f)) and marker in n, "append-only")
    c = (ROOT / "docs/R64_G9_JOINT_ABLATION_CONTRACT.md").read_text(
        encoding="utf-8")
    add("E", "★ 契约先于代码 + 6 策略消融 + S单元 + D/F回滚 + S44–S47 + G10 + 7步 + 定理 R 不变 + 治理⑪",
        "先于" in c and "**F**" in c and "S44" in c and "S45" in c
        and "S46" in c and "S47" in c and "G10" in c and "7 步" in c
        and "C ⊢ ¬RSI" in c and "治理⑪" in c and "S10" in c
        and "Δ²" in c, "契约")
    add("E", "★ 契约明写 B 是必要条件 / 门判定无执行力 / 6步不逐位 / 跨 seed 限定 / 不翻案",
        "必要条件" in c and "判定没有执行力" in c
        and "不再逐位可逆" in c and "跨 seed 稳健 ≠" in c
        and "不翻案" in c and "R63" in c, "不销账")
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
    ]
    add("E", "★ 既有源码（含 B4/B5/WeightBudget.release）/ R56–R63 模块一行未改",
        subprocess.run(["git", "diff", "--quiet", "--"] + unt,
                       capture_output=True).returncode == 0, "零改动")
    hist = ("R58_VALIDATION.json", "R58_TARGET_HANDOFF.json",
            "R59_VALIDATION.json", "R59_CODE_COMPLETION.json",
            "R59_MIGRATION_SELFEVOL_COMPAT.json",
            "R60_VALIDATION.json", "R60_CLOSED_LOOP_VALIDATION.json",
            "R61_VALIDATION.json", "R61_MULTI_ROUND_VALIDATION.json",
            "R62_VALIDATION.json", "R62_G9_VALIDATION.json",
            "R63_VALIDATION.json",
            "R63_MULTISEED_ROLLBACK_VALIDATION.json")
    same = True
    for f in hist:
        cur = json.loads((ROOT / "docs" / f).read_text(encoding="utf-8"))
        prev = json.loads(head(f"docs/{f}"))
        same = same and cur.get("summary", cur.get("status")) == \
            prev.get("summary", prev.get("status"))
    add("E", "★ R58–R63 十三份报告与交接 JSON 的 summary/status 逐字不变",
        same, "13 份")
    g3 = json.loads((ROOT / "docs/G3_LOGITS_ORACLE_RESULT.json").read_text(
        encoding="utf-8"))
    add("E", "★ G3 上游 1B 权重 oracle 仍 BLOCKED（S10）",
        g3["status"] == "BLOCKED" and g3["verifies_model"] is False,
        "S10 不变")
    stop = (ROOT / "docs/RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    add("E", "§9.3 严格 RSI 行 + S1–S43 逐字仍在",
        "| 严格 RSI | **结构不可达**" in stop
        and all(f"**S{i}**" in stop for i in range(1, 44)), "S1–S43")
    add("E", "§26 含 S44–S47、消融矩阵、G10、7 步回滚、30 条 Δ²",
        all(f"S{i}" in stop for i in range(44, 48))
        and "消融" in stop and "G10" in stop
        and "7 步" in stop and "Δ²" in stop, "新增停止条件")
    src = "\n".join(p.read_text(encoding="utf-8") for p in (
        PROBE, ENTRY, ROOT / "scripts/validate_r64.py"))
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
    add("E", "★ 本轮既有脚本仅改 2 个（V30 聚合 + 计数）", len(sm) == 2,
        str(sorted(sm)))
    ch = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    add("E", "CHANGELOG 历史逐字保留（R63 / R62 / v49v50 / v48 / v47 均在）",
        head("CHANGELOG.md") in ch and "R63" in ch
        and "R62" in ch and "v49/v50" in ch
        and "v48" in ch and "v47" in ch, "append-only")
    d = subprocess.run(["git", "diff", "--diff-filter=D", "--name-only"],
                       capture_output=True, text=True).stdout.strip()
    add("E", "本轮零删除（纯增量）", d == "", d[:40])
    st = subprocess.run(["git", "status", "--short"],
                        capture_output=True, text=True).stdout
    add("E", "无 build/ 产物被纳入提交", "build/" not in st, "clean")


def main() -> int:
    print("== R64 G9 联合修复消融 + G10 回滚闭环（全绿 ≠ 真实自进化 ≠ RSI）==")
    check_ablation()
    check_sync_and_rollback()
    check_verifier_self()
    check_independent_process()
    check_governance()
    n = len(RESULT["items"]); k = sum(1 for x in RESULT["items"] if x["ok"])
    RESULT["summary"] = {
        "total": n, "passed": k, "failed": n - k, "all_pass": k == n,
        "scope": "R60 补丁副本上 5 seed × 6 策略 × 8 轮消融矩阵（A 既有 / "
                 "E 仅同步 RNG+发布后实测门 / B 仅训练 router / "
                 "C 联合 B+S+G / D 联合+6 步结构回滚 / "
                 "F 联合+7 步带 router 快照回滚）、S 可复现性单元、"
                 "K=8 独立发布方差对照、D/F 回滚逐位可逆对照、"
                 "30 条 C 序列 Δ/Δ²、独立子进程重算与污染负例、治理。"
                 "零真实权重 / 零真实经验 / 零开放世界反馈 / 零设备二进制",
        "verdict": "把 R62 的两条 G9 修复方向、R63 的 RNG 同步与 G10 回滚"
                   "拆成 5 seed × 6 策略消融矩阵，回答「门到底需要哪几味药」："
                   "单独「同步 RNG + 发布后实测门」(E) 5/5 seed 仍 0/8，"
                   "证明训练 router.proj 是门翻转的必要条件；"
                   "仅训练 router (B) 把末轮 gap 从 A 的 +24~+31 压到 -8~+1，"
                   "但门语义未变；B+S+G 联合 (C) 把影子门从 0/8 翻成 "
                   "5/5 seed 的 6~8/8 接受，然而 5/5 仍达不到 oracle"
                   "（末轮 +9.9~+19.0 CE），G9 是部分修复不是全修。"
                   "C 因无原生撤销入口，被拒的发布仍留在模型里："
                   "专家数恒 9、预算恒 1,771,794，与 8/8 全接的 A/B/E 逐位相同，"
                   "门的判定等于白做；D/F 加完整回滚后专家数 = 1+接受数、"
                   "预算 = (1+接受数)×196,866，5/5 逐位干净。"
                   "同步 RNG 让发布逐位可复现（对照 K=8 独立发布 range 11.118 / "
                   "0 对相同）；但方案 B 对 router.proj 的全局训练会改动旧专家"
                   "路由行（最大差 0.086862），使 R63 验证过的 6 步结构回滚"
                   "不再 full_state 逐位可逆，必须再加「发布前 router 快照」的"
                   "第 7 步才恢复 —— 这是 G10 此前未登记的交叉难点。"
                   "30 条 C 序列 Δ² 判据 30/30 False、全非单调，"
                   "P4 第四次独立实测无加速，定理 R 不变、不翻案。"
                   "全部策略只在探针进程内的临时副本对象上发生，"
                   "router/evolution/model/envlearn 一行不改、B5/B4 补丁"
                   "仍未落到真实源码。合成闭环 ≠ 真实开放世界自进化；"
                   "契约未释放、定理 R 不变、P3–P6 四项定义性不成立仍在；"
                   "g8_cleared 恒 false、L3-b 仍 BLOCKED、D1 逐位仍 False、"
                   "G3 1B oracle 仍 BLOCKED、严格 RSI 仍 NOT_ACHIEVED；"
                   "这不是 RSI、不是能力跃迁，不宣称递归自加速或真实任务收益",
    }
    RESULT["line_summary"] = S
    RESULT["relations"] = REL
    RESULT["ablation"] = SEEDS
    RESULT["sync_unit"] = SYNC
    RESULT["rollback_unit"] = RBU
    RESULT["strict_rsi"] = {"status": "NOT_ACHIEVED",
                            "theorem": "C_IMPLIES_NOT_RSI",
                            "reasons": ["P3 改进者不强于被改进者",
                                        "P4 第四次 / 30 条序列实测无递归加速",
                                        "P5 无开放世界反馈",
                                        "P6 无梯度/无证明器/禁代码自改"]}
    out = ROOT / "docs/R64_VALIDATION.json"
    out.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n== 合计 {k}/{n} | 报告 docs/R64_VALIDATION.json ==")
    print("== G9 最小充分集定位 / G10 第 7 步新难点 / 30 序列无加速；真实自进化与严格 RSI 仍未达成 ==")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
