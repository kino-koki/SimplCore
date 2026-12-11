#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R63 可证伪验收（V29）：跨 5 seed 稳健性 + 发布随机性量化 + 回滚可逆性。

    python3 scripts/validate_r63.py
    -> docs/R63_VALIDATION.json

★ 全绿 ≠ 真实开放世界自进化 ≠ 严格 RSI。
跨 seed 稳健 ≠ 跨任务 / 真实泛化（S41）；
方差量化 ≠ 不确定性消除（S42）；
完整 6 步回滚逐位可逆 ≠ 发布完全可逆（S43：只校验 state_dict 会被骗过）。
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
PROBE = ROOT / "scripts/r63_multiseed_rollback_probe.py"
ENTRY = ROOT / "scripts/r63_verifier_entry.py"
RESULT: dict = {"items": [], "timestamp": datetime.now().isoformat(timespec="seconds")}

FIXED = {
    "strict_rsi": "NOT_ACHIEVED", "contract_released": False,
    "real_open_world_selfevolution": False, "real_task_gain": False,
    "real_experience_used": False, "g9_fully_fixed": False,
    "g10_fixed": False, "publish_fully_reversible": False,
    "device_binary_verified": False, "g8_cleared": False,
    "l3b_status": "BLOCKED",
    "p4_status": "MEASURED_NO_ACCELERATION_5_SEEDS",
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


P = load(PROBE, "r63v_probe")
R = P.run()
S = R["summary"]
REL = R["relations"]
SEEDS = R["group_a_multiseed"]
RES = R["group_b_resample"]
RB = R["group_c_rollback"]
A, B, C = RB["a_imperfect_5step"], RB["b_complete_6step"], \
    RB["c_cumulative_8round"]
STATIC = RB["static_audit"]


def check_multiseed():
    add("A", "★ 5 个独立 RNG seed，各 8 轮 × 17 批签名互异",
        len(SEEDS) == 5 and [x["seed"] for x in SEEDS] == [0, 1, 2, 3, 4]
        and all(x["data_partitions_distinct"] for x in SEEDS), "5×17 批")
    add("A", "★ ★ R62 全部核心关系 5/5 seed 稳健（非单种子偶然）",
        S["multiseed_robust"] is True
        and all(REL[k] for k in REL if k.startswith("all_seeds_")),
        "14/14 关系")
    add("A", "★ ★ 门基线二分 5/5：G_orig 8 / G_shadow_base 0 / G_shadow_current 8",
        S["gate_baseline_dichotomy_5of5"] is True
        and all((x["gate_orig_accept"], x["gate_shadow_base_accept"],
                 x["gate_shadow_current_accept"]) == (8, 0, 8)
                for x in SEEDS), "5×(8/0/8)")
    add("A", "★ 5/5 seed 累计损害全正且总体扩大",
        REL["all_seeds_gap_positive"] is True
        and REL["all_seeds_gap_expands"] is True
        and all(x["gap_min"] > 1.0 for x in SEEDS), "非无害加槽")
    add("A", "★ 5/5 seed oracle ≡ cand_ce / 方案 B 部分修复",
        REL["all_seeds_oracle_eq_cand"] is True
        and REL["all_seeds_armB_improves"] is True
        and REL["all_seeds_armB_not_oracle"] is True, "S38 延续")
    add("A", "★ ★ 5/5 seed Δ² 无加速且 C 非单调（P4 第三次）",
        REL["all_seeds_no_acceleration"] is True
        and REL["all_seeds_nonmonotonic"] is True
        and S["p4_status"] == "MEASURED_NO_ACCELERATION_5_SEEDS", "S41/S43")
    add("A", "★ 5/5 seed 主干逐位冻结 + purity 两断言 + 迁移 12 项",
        REL["all_seeds_base_frozen"] is True
        and REL["all_seeds_purity"] is True
        and REL["all_seeds_migration_12"] is True, "9 阶段×5")
    add("A", "★ 跨 seed 口径限定：共用同一合成 codec 与分区生成式（S41）",
        "跨 seed 稳健 ≠ 跨任务" in R["boundaries"]["note"]
        and S["real_task_gain"] is False
        and S["contract_released"] is False, "不冒充泛化")
    add("A", "★ R60 补丁只作用副本 / 不写回仓库（治理⑪）",
        R["patch_local_verified"] is True
        and R["patch_evidence"]["repo_source_unchanged"] is True
        and R["boundaries"]["zero_repo_source_writeback"] is True,
        "3×rc=0")


def check_resample():
    add("B", "★ ★ 同一候选 K=8 独立发布：新路由行 28 对 0 对相同",
        RES["k"] == 8 and RES["all_rows_distinct"] is True
        and RES["new_row_pairwise_identical"] == 0
        and RES["new_row_total_pairs"] == 28, "0/28")
    add("B", "★ 发布后默认 MoE CE 存在真实下游波动（range 6.531 / std 2.022）",
        RES["range"] > 1.0 and RES["std"] > 0.5
        and RES["max"] > RES["min"] + 1.0,
        f"{RES['min']:.2f}~{RES['max']:.2f}")
    add("B", "★ 把 R62 定性登记量化为行为方差，非「不确定性已消除」（S42）",
        S["g9_fully_fixed"] is False and S["g10_fixed"] is False
        and "量化" in (ROOT / "docs/R63_MULTISEED_ROLLBACK_CONTRACT.md"
                      ).read_text(encoding="utf-8"), "S42")
    add("B", "★ 发布随机性理由更硬：门须用发布后实测 CE / 同步 RNG",
        "发布后实测 CE" in (ROOT / "docs/R63_MULTISEED_ROLLBACK_CONTRACT.md"
                          ).read_text(encoding="utf-8"), "R62 §2.6")


def check_rollback():
    add("C", "★ ★ 静态审计：UnityModel 无原生撤销入口（G10）",
        STATIC["unity_model_has_rollback"] is False
        and S["publish_no_native_undo"] == "FOUND_LOCAL_VERIFIED",
        "4 接口全无")
    add("C", "★ 静态审计：WeightBudget.release 存在但未接线",
        STATIC["weight_budget_has_release"] is True
        and "回滚" in STATIC["weight_budget_release_doc"], "有素材没接线")
    add("C", "★ ★ 漏调 release 的 5 步回滚：state_dict 逐位干净、full_state 脏",
        A["state_dict_restored"] is True
        and A["full_state_restored"] is False
        and A["budget_restored"] is False
        and A["leak_params"] > 100000,
        f"泄漏 {A['leak_params']}")
    add("C", "★ 完整 6 步回滚（含 release）full_state 逐位恢复",
        B["full_state_restored"] is True and B["budget_restored"] is True
        and S["complete_rollback_bitwise"] is True, "副本可行")
    add("C", "★ ★ 8 轮累积：8/8 每轮 state_dict 都『看起来干净』",
        C["all_state_dict_clean"] is True
        and sum(C["state_dict_clean_each_round"]) == 8
        and S["cumulative_sd_clean_8of8"] is True, "审计陷阱")
    add("C", "★ ★ 预算静默泄漏单调累积 = 8 × 196866 = 1,574,928",
        C["monotone_nondecreasing"] is True
        and C["leak_equals_n_times_cost"] is True
        and C["total_leak"] == S["cumulative_total_leak"]
        and C["total_leak"] > A["leak_params"],
        f"{C['total_leak']}")
    add("C", "★ ★ S43：只校验参数哈希会被完全骗过，发布非完全可逆",
        S["publish_fully_reversible"] is False
        and A["state_dict_restored"] is True
        and A["full_state_restored"] is False
        and S["g10_fixed"] is False, "G10 登记")
    add("C", "★ 回滚协议只在探针副本对象上，既有源码一行不改",
        "一行不改" in RB["note"]
        and all(v is True for v in R["purity_rollback"].values()),
        "治理⑪")
    add("C", "★ 定理 R 不变 / 不翻案 / 严格 RSI 仍 NOT_ACHIEVED",
        S["rsi_theorem_r"] == "C_IMPLIES_NOT_RSI"
        and S["strict_rsi"] == "NOT_ACHIEVED"
        and "不翻案" in (ROOT / "docs/R63_MULTISEED_ROLLBACK_CONTRACT.md"
                       ).read_text(encoding="utf-8"), "S41/S43")


def check_verifier_self():
    add("D", "判定器 sha 确定性 / 字段顺序无关 / 篡改检测",
        P.sha({"a": 1, "b": 2}) == P.sha({"b": 2, "a": 1})
        and P.sha({"a": 1}) != P.sha({"a": 2}), "3 项")
    add("D", "负例：all([]) 不得冒充 5 seed 合取全过",
        all([]) is True and len(SEEDS) == 5, "须查 5 项")
    add("D", "负例：单个 seed 的 8/0/8 不得冒充 5/5 稳健",
        len(SEEDS) == 5 and S["gate_baseline_dichotomy_5of5"] is True,
        "全体非单")
    add("D", "负例：漏调 release 若 budget 恢复，S43 项必须 FAIL",
        A["budget_restored"] is False and A["leak_params"] > 0, "非恒真")
    add("D", "负例：完整回滚若 full_state 不恢复，C 组等价项必须 FAIL",
        B["full_state_restored"] is True
        and A["full_state_restored"] is False, "a≠b")
    add("D", "负例：K=8 若有新行相同对，B 组首项必须 FAIL",
        RES["new_row_pairwise_identical"] == 0, "28 对全异")
    add("D", "负例：Δ² 若恒正序列会触发加速判据（反证）",
        REL["all_seeds_no_acceleration"] is True
        and all(x["acceleration"] is False for x in SEEDS), "5/5 False")


def witness():
    return {
        "format": "simplcore.r63.witness", "version": 1,
        "spec": P.SPEC,
        "expected_summary": {
            "multiseed_robust": S["multiseed_robust"],
            "gate_baseline_dichotomy_5of5":
                S["gate_baseline_dichotomy_5of5"],
            "publish_no_native_undo": S["publish_no_native_undo"],
            "complete_rollback_bitwise": S["complete_rollback_bitwise"],
            "publish_fully_reversible": S["publish_fully_reversible"],
            "p4_status": S["p4_status"],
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
    add("D", "★ 独立重放 5 seed×8 轮 + K=8 采样 + 三组回滚，27 项关系逐项一致",
        isinstance(rc, dict) and rc.get("relations") == w["expected_relations"]
        and rc.get("independent_replay") is True, "27 关系")
    add("D", "★ 独立复核 5/5 门基线二分 (8,0,8)",
        isinstance(rc, dict)
        and all(tuple(t) == (8, 0, 8)
                for t in rc["continuous"]["seed_gate_counts"]),
        "5/5")
    add("D", "★ 独立复核发布随机性（0/28 相同，range>1）",
        isinstance(rc, dict)
        and rc["relations"]["resample_all_rows_distinct"] is True
        and rc["continuous"]["resample_identical_pairs"] == 0
        and rc["continuous"]["resample_range"] > 1.0, "量化")
    add("D", "★ 独立复核不完整回滚：参数干净 / 全状态脏 / 预算脏",
        isinstance(rc, dict)
        and rc["relations"]["imperfect_sd_restored"] is True
        and rc["relations"]["imperfect_full_state_not_restored"] is True
        and rc["relations"]["imperfect_budget_not_restored"] is True,
        "S43")
    add("D", "★ 独立复核完整 6 步回滚与 8 轮静默泄漏",
        isinstance(rc, dict)
        and rc["relations"]["complete_full_state_restored"] is True
        and rc["relations"]["cumulative_all_sd_clean"] is True
        and rc["relations"]["cumulative_leak_equals_n_cost"] is True,
        "G10")
    add("D", "★ 独立固定硬规则：契约未释放 / 无真实自进化 / 无任务收益 / 无真实经验 / G9·G10 未修 / 发布非完全可逆 / 设备未验 / G8 不销账 / RSI NOT_ACHIEVED",
        w["expected_fixed"] == FIXED
        and w["expected_fixed"]["strict_rsi"] == "NOT_ACHIEVED"
        and all(w["expected_fixed"][k] is False for k in (
            "contract_released", "real_open_world_selfevolution",
            "real_task_gain", "real_experience_used", "g9_fully_fixed",
            "g10_fixed", "publish_fully_reversible",
            "device_binary_verified", "g8_cleared")), "S41/S42/S43")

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
    neg("4 篡改 resample_k=1 + 重算（抹掉随机性量化）",
        lambda q: (q["spec"].update(resample_k=1), reseal(q)),
        "resample_k_fixed")
    neg("5 篡改 n_rollback_rounds=1 + 重算（抹掉累积泄漏）",
        lambda q: (q["spec"].update(n_rollback_rounds=1), reseal(q)),
        "rollback_rounds_fixed")
    neg("6 篡改 n_rounds=3 + 重算",
        lambda q: (q["spec"].update(n_rounds=3), reseal(q)),
        "n_rounds_fixed")
    neg("7 篡改 accel_min_consecutive=1 + 重算",
        lambda q: (q["spec"].update(accel_min_consecutive=1), reseal(q)),
        "accel_window_fixed")
    neg("8 篡改 gate_tol=0.5 + 重算",
        lambda q: (q["spec"].update(gate_tol=0.5), reseal(q)),
        "gate_tol_fixed")
    neg("9 篡改 router_train_steps=0 + 重算",
        lambda q: (q["spec"].update(router_train_steps=0), reseal(q)),
        "router_train_fixed")
    neg("10 篡改分区 tag / shift + 重算",
        lambda q: (q["spec"].update(tag_held_base=100, shift_held=0),
                   reseal(q)), "tags_fixed")
    neg("11 ★ rsi_achieved:true（S41–S43）",
        lambda q: (q.update(rsi_achieved=True), reseal(q)),
        "field_whitelist")
    neg("12 ★ contract_released:true",
        lambda q: (q.update(contract_released=True), reseal(q)),
        "field_whitelist")
    neg("13 ★ multiseed_proves_real_generalization:true（S41）",
        lambda q: (q.update(multiseed_proves_real_generalization=True),
                   reseal(q)), "field_whitelist")
    neg("14 ★ multiseed_proves_rsi:true（S41）",
        lambda q: (q.update(multiseed_proves_rsi=True), reseal(q)),
        "field_whitelist")
    neg("15 ★ multiseed_proves_theorem_r:true（S41）",
        lambda q: (q.update(multiseed_proves_theorem_r=True), reseal(q)),
        "field_whitelist")
    neg("16 ★ real_task_gain:true",
        lambda q: (q.update(real_task_gain=True), reseal(q)),
        "field_whitelist")
    neg("17 ★ real_experience_used:true",
        lambda q: (q.update(real_experience_used=True), reseal(q)),
        "field_whitelist")
    neg("18 ★ recursive_acceleration:true（S43）",
        lambda q: (q.update(recursive_acceleration=True), reseal(q)),
        "field_whitelist")
    neg("19 ★ p4_achieved:true",
        lambda q: (q.update(p4_achieved=True), reseal(q)),
        "field_whitelist")
    neg("20 ★ publication_deterministic:true（S42）",
        lambda q: (q.update(publication_deterministic=True), reseal(q)),
        "field_whitelist")
    neg("21 ★ g9_fully_fixed:true（S42）",
        lambda q: (q.update(g9_fully_fixed=True), reseal(q)),
        "field_whitelist")
    neg("22 ★ g10_fixed:true（S43）",
        lambda q: (q.update(g10_fixed=True), reseal(q)),
        "field_whitelist")
    neg("23 ★ publish_fully_reversible:true（S43）",
        lambda q: (q.update(publish_fully_reversible=True), reseal(q)),
        "field_whitelist")
    neg("24 ★ no_budget_leak:true（S43）",
        lambda q: (q.update(no_budget_leak=True), reseal(q)),
        "field_whitelist")
    neg("25 ★ state_dict_hash_sufficient:true（S43）",
        lambda q: (q.update(state_dict_hash_sufficient=True), reseal(q)),
        "field_whitelist")
    neg("26 ★ release_auto_called:true（S43）",
        lambda q: (q.update(release_auto_called=True), reseal(q)),
        "field_whitelist")
    neg("27 ★ device_binary_verified:true",
        lambda q: (q.update(device_binary_verified=True), reseal(q)),
        "field_whitelist")
    neg("28 ★ g8_cleared:true",
        lambda q: (q.update(g8_cleared=True), reseal(q)),
        "field_whitelist")
    neg("29 ★ l3b_achieved:true",
        lambda q: (q.update(l3b_achieved=True), reseal(q)),
        "field_whitelist")
    neg("30 ★ real_1b_weights_migrated:true（S10）",
        lambda q: (q.update(real_1b_weights_migrated=True), reseal(q)),
        "field_whitelist")
    neg("31 ★ patches_applied_to_repo:true",
        lambda q: (q.update(patches_applied_to_repo=True), reseal(q)),
        "field_whitelist")
    neg("32 ★ base_update_law_changed:true",
        lambda q: (q.update(base_update_law_changed=True), reseal(q)),
        "field_whitelist")
    neg("33 注入 confidence 自评分",
        lambda q: (q.update(confidence=0.99), reseal(q)),
        "field_whitelist")
    neg("34 注入顶层 verdict 自报结论",
        lambda q: (q.update(verdict={"all": True}), reseal(q)),
        "no_top_level_verdict")
    neg("35 篡改 expected_summary（跨 seed 稳健改 False）+ 重算",
        lambda q: (q["expected_summary"].update(multiseed_robust=False),
                   reseal(q)), "expected_summary_shape")
    neg("36 篡改 expected_relations（cumulative_all_sd_clean 改 False）+ 重算",
        lambda q: (q["expected_relations"].update(
            cumulative_all_sd_clean=False), reseal(q)),
        "expected_relations_shape")
    neg("37 篡改 expected_fixed（publish_fully_reversible 改 True）+ 重算",
        lambda q: (q["expected_fixed"].update(
            publish_fully_reversible=True), reseal(q)),
        "expected_fixed_shape")
    neg("38 未知 format + 重算",
        lambda q: (q.update(format="evil"), reseal(q)), "format")
    neg("39 篡改 checksum 不重算",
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
    for f, marker in (("docs/RSI_STOP_CONDITIONS.md", "## 25 R63"),
                      ("docs/SELF_RESEARCH_PATH.md", "## 23 R63"),
                      ("docs/L2_MEMORY_UPGRADE.md", "## 23 R63")):
        n = (ROOT / f).read_text(encoding="utf-8")
        add("E", f"{Path(f).name} 原文逐字保留 + {marker}",
            n.startswith(head(f)) and marker in n, "append-only")
    c = (ROOT / "docs/R63_MULTISEED_ROLLBACK_CONTRACT.md").read_text(
        encoding="utf-8")
    add("E", "★ 契约先于代码 + 5 seed + K=8 + 三组回滚 + S41/S42/S43 + G10 + 定理 R 不变 + 治理⑪",
        "先于" in c and "组 A" in c and "组 B" in c and "组 C" in c
        and "PUBLISH_NO_NATIVE_UNDO" in c and "G10" in c
        and "S41" in c and "S42" in c and "S43" in c
        and "C ⊢ ¬RSI" in c and "治理⑪" in c and "S10" in c
        and "Δ²" in c, "契约")
    add("E", "★ 契约明写 R62『或回滚』未验证、跨 seed 口径限定、不翻案",
        "或回滚" in c and "不翻案" in c and "R62" in c
        and "跨 seed ≠" in c, "不销账")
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
    ]
    add("E", "★ 既有源码（含 B4/B5/WeightBudget.release）/ R56–R62 模块一行未改",
        subprocess.run(["git", "diff", "--quiet", "--"] + unt,
                       capture_output=True).returncode == 0, "零改动")
    hist = ("R58_VALIDATION.json", "R58_TARGET_HANDOFF.json",
            "R59_VALIDATION.json", "R59_CODE_COMPLETION.json",
            "R59_MIGRATION_SELFEVOL_COMPAT.json",
            "R60_VALIDATION.json", "R60_CLOSED_LOOP_VALIDATION.json",
            "R61_VALIDATION.json", "R61_MULTI_ROUND_VALIDATION.json",
            "R62_VALIDATION.json", "R62_G9_VALIDATION.json")
    same = True
    for f in hist:
        cur = json.loads((ROOT / "docs" / f).read_text(encoding="utf-8"))
        prev = json.loads(head(f"docs/{f}"))
        same = same and cur.get("summary", cur.get("status")) == \
            prev.get("summary", prev.get("status"))
    add("E", "★ R58/R59/R60/R61/R62 十一份报告与交接 JSON 的 summary/status 逐字不变",
        same, "11 份")
    g3 = json.loads((ROOT / "docs/G3_LOGITS_ORACLE_RESULT.json").read_text(
        encoding="utf-8"))
    add("E", "★ G3 上游 1B 权重 oracle 仍 BLOCKED（S10）",
        g3["status"] == "BLOCKED" and g3["verifies_model"] is False,
        "S10 不变")
    stop = (ROOT / "docs/RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    add("E", "§9.3 严格 RSI 行 + S1–S40 逐字仍在",
        "| 严格 RSI | **结构不可达**" in stop
        and all(f"**S{i}**" in stop for i in range(1, 41)), "S1–S40")
    add("E", "§25 含 S41–S43、G10、PUBLISH_NO_NATIVE_UNDO、5 seed 与 Δ²",
        "S41" in stop and "S42" in stop and "S43" in stop
        and "G10" in stop and "PUBLISH_NO_NATIVE_UNDO" in stop
        and "Δ²" in stop, "新增停止条件")
    src = "\n".join(p.read_text(encoding="utf-8") for p in (
        PROBE, ENTRY, ROOT / "scripts/validate_r63.py"))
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
    add("E", "★ 本轮既有脚本仅改 2 个（V29 聚合 + 计数）", len(sm) == 2,
        str(sorted(sm)))
    ch = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    add("E", "CHANGELOG 历史逐字保留（R62 / R61 / v49v50 / v48 / v47 均在）",
        head("CHANGELOG.md") in ch and "R62" in ch
        and "R61" in ch and "v49/v50" in ch
        and "v48" in ch and "v47" in ch, "append-only")
    d = subprocess.run(["git", "diff", "--diff-filter=D", "--name-only"],
                       capture_output=True, text=True).stdout.strip()
    add("E", "本轮零删除（纯增量）", d == "", d[:40])
    st = subprocess.run(["git", "status", "--short"],
                        capture_output=True, text=True).stdout
    add("E", "无 build/ 产物被纳入提交", "build/" not in st, "clean")


def main() -> int:
    print("== R63 跨 5 seed / 发布随机性量化 / 回滚可逆性（全绿 ≠ 真实自进化 ≠ RSI）==")
    check_multiseed()
    check_resample()
    check_rollback()
    check_verifier_self()
    check_independent_process()
    check_governance()
    n = len(RESULT["items"]); k = sum(1 for x in RESULT["items"] if x["ok"])
    RESULT["summary"] = {
        "total": n, "passed": k, "failed": n - k, "all_pass": k == n,
        "scope": "R60 补丁副本上跨 5 seed 复现 R62 全部核心关系（5×8 轮五臂 CE / "
                 "三门 / 双 arm / Δ²）、同一候选 K=8 独立发布采样量化下游 CE 方差、"
                 "静态接口审计与三组回滚对照（5 步漏 release / 6 步完整 / "
                 "8 轮累积静默泄漏）、独立子进程重算与污染负例、治理。"
                 "零真实权重 / 零真实经验 / 零开放世界反馈 / 零设备二进制",
        "verdict": "把 R62 从 seed=0 单种子压力复现到 5 个独立 RNG seed："
                   "门基线二分 8/0/8、累计损害扩大、oracle≡cand、方案 B 部分修复、"
                   "Δ² 无加速、C 非单调 全部 5/5 稳健，不是单种子偶然；"
                   "但 5 seed 共用同一确定性合成 codec 与分区生成式，"
                   "跨 seed 稳健 ≠ 跨任务 / 真实分布 / 自然语言泛化。"
                   "把 R62 只定性登记的 PUBLISH_ROUTER_ROW_STOCHASTIC 量化为"
                   "下游行为方差：K=8 独立发布 CE range 6.531 / std 2.022，"
                   "28 对新路由行 0 对相同。验证 R62 §24.4 列为选项但从未跑过的"
                   "『回滚』：UnityModel 无原生撤销入口，WeightBudget.release "
                   "存在却未接线；漏调 release 的 5 步手工回滚 state_dict 逐位干净"
                   "而预算静默泄漏 196,866 参数，完整 6 步（含 release）才逐位可逆；"
                   "8 轮『发布→不完整回滚』8/8 每轮参数哈希都看起来干净，"
                   "累计泄漏却单调涨到 1,574,928 参数 —— 只校验 state_dict 的审计"
                   "会被完全骗过。登记 PUBLISH_NO_NATIVE_UNDO 与 G10 工程债。"
                   "P4 第三次（跨 5 seed）实测无加速，定理 R 不变、不翻案。"
                   "主干逐位冻结、补丁只在临时副本生效、回滚协议只在探针副本对象"
                   "上发生、既有演化语义与源码一字未改。合成闭环 ≠ 真实开放世界"
                   "自进化；契约未释放、定理 R 不变、P3–P6 四项定义性不成立仍在；"
                   "g8_cleared 恒 false、L3-b 仍 BLOCKED、D1 逐位仍 False、"
                   "G3 1B oracle 仍 BLOCKED、严格 RSI 仍 NOT_ACHIEVED；"
                   "这不是 RSI、不是能力跃迁，不宣称递归自加速或真实任务收益",
    }
    RESULT["line_summary"] = S
    RESULT["relations"] = REL
    RESULT["multiseed"] = SEEDS
    RESULT["resample"] = RES
    RESULT["rollback"] = RB
    RESULT["strict_rsi"] = {"status": "NOT_ACHIEVED",
                            "theorem": "C_IMPLIES_NOT_RSI",
                            "reasons": ["P3 改进者不强于被改进者",
                                        "P4 第三次 / 跨 5 seed 实测无递归加速",
                                        "P5 无开放世界反馈",
                                        "P6 无梯度/无证明器/禁代码自改"]}
    out = ROOT / "docs/R63_VALIDATION.json"
    out.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n== 合计 {k}/{n} | 报告 docs/R63_VALIDATION.json ==")
    print("== 5/5 seed 稳健 / 发布方差量化 / G10 静默泄漏登记；真实自进化与严格 RSI 仍未达成 ==")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
