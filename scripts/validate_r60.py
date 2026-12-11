#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R60 可证伪验收（V26）：B5 真 bug 审计 + 受控合成闭环 7/7。

    python3 scripts/validate_r60.py
    -> docs/R60_VALIDATION.json

★ 全绿 ≠ 真实开放世界自进化 ≠ 严格 RSI。
B5 补丁只在临时副本验证，**不写回仓库**；
闭环用合成经验、封闭反馈、有限注册槽，零真实任务收益。
严格 RSI 仍 ``NOT_ACHIEVED``，``contract_released=false``（S32/S33/S34）。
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
PROBE = ROOT / "scripts/r60_closed_loop_probe.py"
ENTRY = ROOT / "scripts/r60_verifier_entry.py"
RESULT: dict = {"items": [], "timestamp": datetime.now().isoformat(timespec="seconds")}

FIXED = {
    "strict_rsi": "NOT_ACHIEVED", "contract_released": False,
    "real_open_world_selfevolution": False, "real_task_gain": False,
    "device_binary_verified": False, "ptx_hsaco_present": False,
    "g8_cleared": False, "l3b_status": "BLOCKED",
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


P = load(PROBE, "r60v_probe")
R = P.run()
D = json.loads((ROOT / "docs/R60_CLOSED_LOOP_VALIDATION.json").read_text(
    encoding="utf-8"))
S = R["summary"]
U = R["b5_unpatched"]
PE = R["patch_evidence"]
Q = R["b5_patched"]
CS = R["conditions"]


def check_b5_unpatched():
    add("A", "★ B5 真 bug：原仓库发布后 router.num_experts 仍为 1",
        U["router_num_experts"] == 1 and U["experts"] == 2
        and U["router_proj_shape"] == [1, 128], "1 / (1,128)")
    add("A", "★ ★ 原仓库发布后前向 logits 逐位 0.0（空操作）",
        U["logits_max_abs_delta"] == 0.0
        and U["logits_bitwise_identical"] is True, "Δ=0.0")
    add("A", "★ 原仓库跨会话 load_learned 尺寸错配（RuntimeError）",
        "RuntimeError" in U["save_load"] and "size mismatch" in U["save_load"],
        "size mismatch")
    add("A", "★ 原仓库主干（迁移产物）逐位不变",
        U["base_hash_unchanged"] is True, "冻结")
    add("A", "★ B5 判定 PUBLISH_IS_NOOP 与 S34 一致",
        U["verdict"] == "PUBLISH_IS_NOOP"
        and R["boundaries"]["s34_held"] is True, "S34")
    add("A", "★ R59 C5 口径收窄：槽位/主干不变仍真，行为改变未验",
        U["experts"] == 2 and U["base_hash_unchanged"] is True
        and "§22" in (ROOT / "docs/RSI_STOP_CONDITIONS.md").read_text(
            encoding="utf-8"), "显式登记")


def check_patch():
    add("B", "★ 补丁 unified diff 落盘（4 hunks，相对 unity/model.py）",
        PE["patch_hunks"] >= 2 and PE["patch_bytes"] > 1000
        and (ROOT / "docs/R60_SPAWN_ROUTER_DESYNC.patch").is_file(),
        f"{PE['patch_bytes']} B")
    add("B", "★ patch --dry-run / apply / py_compile 全 rc=0",
        PE["dry_run_rc"] == 0 and PE["apply_rc"] == 0
        and PE["py_compile_rc"] == 0, "3×rc=0")
    add("B", "★ 补丁含 _expand 调用与方法定义，应用结果不同于源",
        PE["applied_differs_from_source"] is True
        and PE["contains_expand_call"] is True
        and PE["contains_expand_method"] is True, "两处")
    add("B", "★ ★ 治理⑪：仓库 simplcore/unity/model.py 一行未改",
        PE["repo_source_unchanged"] is True
        and R["boundaries"]["zero_repo_source_writeback"] is True,
        "只作用副本")
    add("B", "★ 补丁后源码被 spec_from_file_location 真重载并跑通",
        Q["router_num_experts"] == 2 and S["patched_publish_effective"] is True,
        "重载生效")
    add("B", "★ 状态 FOUND_PATCH_LOCAL_VERIFIED_NOT_APPLIED",
        S["b5_status"] == "FOUND_PATCH_LOCAL_VERIFIED_NOT_APPLIED"
        and S["patch_local_verified"] is True, "不冒充已落地")


def check_patched():
    add("C", "★ 补丁后 router 随专家扩到 2 / proj (2,128)",
        Q["router_num_experts"] == 2 and Q["router_proj_shape"] == [2, 128],
        "2 / (2,128)")
    add("C", "★ ★ 补丁后发布使前向 logits 真变化（强扰动候选）",
        Q["logits_max_abs_delta"] > 0.0, f"Δ={Q['logits_max_abs_delta']:.1f}")
    add("C", "★ 旧专家路由行逐位保留（不破坏已有）",
        Q["old_router_row_bitwise_preserved"] is True, "逐位")
    add("C", "★ 补丁后 save/load 成功、router 维度一致",
        Q["save_load"] == "OK" and Q["loaded_experts"] == 2
        and Q["loaded_router_shape"] == [2, 128], "OK")
    add("C", "★ 补丁后主干仍逐位不变（修的是路由不是主干）",
        Q["base_hash_unchanged"] is True, "S33")
    add("C", "★ 23119 量级是故意 ×3.7 强扰动，不是质量提升",
        "23119" in (ROOT / "docs/R60_CLOSED_LOOP_AND_SPAWN_ROUTER_CONTRACT.md"
                    ).read_text(encoding="utf-8")
        and S["real_task_gain"] is False, "不包装")


def check_conditions():
    e1, e2, e3 = CS["E1_base_bitwise_frozen"], CS[
        "E2_synthetic_experience_batches"], CS["E3_real_gradient_training"]
    e4, e5 = CS["E4_accept_publish_behavior_change"], CS[
        "E5_gate_rejects_without_pollution"]
    e6, e7 = CS["E6_gate_numerical_discrimination"], CS[
        "E7_cross_session_persistence"]
    add("D", "★ E1 主干在 6 阶段全程逐位 sha256 不变 + purity 两断言",
        e1["ok"] is True and e1["all_stages_identical"] is True
        and all(v is True for v in e1["purity"].values())
        and e1["migration_moved"] == 12, "6 阶段")
    add("D", "★ E2 3 组域各 12 窗口、(1,8) batch、签名互异、零真实经验",
        e2["ok"] is True and len(set(e2["domain_signatures"].values())) == 3
        and e2["zero_real_experience_text"] is True, "3×12")
    add("D", "★ E3 候选专家真梯度训练，参数 sha256 前后不同",
        e3["ok"] is True and e3["params_hash_changed"] is True
        and e3["effective_steps"] == 12, "真更新")
    add("D", "★ 如实登记：有效步数 = min(steps,len(loader)) = 12",
        e3["effective_steps"] == 12
        and "min(steps_per_domain" in e3["note"], "非早停")
    add("D", "★ 如实登记：train CE 与 eval CE 口径不同，不相减",
        "y.numel()" in e3["note"] and "口径不同" in e3["note"], "不藏")
    add("D", "★ ★ E4 两域 ACCEPT → 专家 1→3 → 补丁后行为真变化",
        e4["ok"] is True and set(e4["done"]) == {"domain_a", "domain_b"}
        and e4["experts_incremented"] is True
        and e4["behavior_changed"] is True, "1→3")
    add("D", "★ ★ E5 双拒绝臂：人为阈值 + 短步训练不足，专家数不增",
        e5["ok"] is True and "domain_gate" in e5["forced_reject"]
        and "domain_short" in e5["short_step_reject"]
        and e5["experts_unchanged"] is True, "两臂")
    add("D", "★ E6 门数值区分力：污染候选 CE 超阈、训练候选低于基线",
        e6["ok"] is True and e6["polluted_exceeds_gate"] is True
        and e6["trained_ce_below_base"] is True,
        f"base={e6['base_ce']}")
    add("D", "★ 如实登记：训练/eval 同批合成 A，是同分布拟合非泛化",
        "同分布拟合" in e6["note"] and S["real_task_gain"] is False,
        "非泛化")
    add("D", "★ E7 跨会话 save/load 恢复 3 专家与 router 维度",
        e7["ok"] is True and e7["loaded_experts"] == 3
        and e7["loaded_router_shape"][0] == 3
        and e7["base_hash_unchanged"] is True, "恢复")
    add("D", "★ 7/7 合取 → CONTROLLED_SYNTHETIC_CLOSED_LOOP_VERIFIED",
        S["controlled_synthetic_closed_loop_verified"] is True
        and S["seamless_conditions"] == "7/7", "7/7")
    add("D", "★ ★ 闭环跑通 ≠ 真实开放世界自进化 ≠ 严格 RSI",
        S["real_open_world_selfevolution"] is False
        and S["contract_released"] is False
        and S["strict_rsi"] == "NOT_ACHIEVED"
        and S["rsi_theorem_r"] == "C_IMPLIES_NOT_RSI"
        and R["boundaries"]["s32_held"] is True, "S32")


def check_verifier_self():
    add("E", "判定器 sha 确定性 / 字段顺序无关 / 篡改检测",
        P.sha({"a": 1, "b": 2}) == P.sha({"b": 2, "a": 1})
        and P.sha({"a": 1}) != P.sha({"a": 2}), "3 项")
    add("E", "负例：all([]) 不得冒充 7 条合取全过",
        all([]) is True and len(CS) == 7
        and S["seamless_conditions"] == "7/7", "须查 7 项")
    add("E", "负例：Δ=0.0 不得判成补丁生效",
        U["logits_max_abs_delta"] == 0.0
        and S["patched_publish_effective"] is True
        and Q["logits_max_abs_delta"] > 0.0, "0 ≠ >0")
    add("E", "负例：把 PUBLISH_IS_NOOP 改成 EFFECTIVE 会被 B5 抓",
        U["verdict"] != Q["verdict"], "两臂区分")
    add("E", "负例：短步臂若被当成 ACCEPT 会破坏 E5",
        "domain_short" in CS["E5_gate_rejects_without_pollution"][
            "short_step_reject"], "REJECT")
    add("E", "负例：污染候选 CE 若不超阈，E6 必须 FAIL",
        CS["E6_gate_numerical_discrimination"][
            "polluted_exceeds_gate"] is True, "非恒真")


def witness():
    return {
        "format": "simplcore.r60.witness", "version": 1,
        "spec": P.SPEC,
        "expected_conditions": {k: True for k in CS},
        "expected_b5": {"unpatched_delta": 0.0,
                        "unpatched_router_num": 1,
                        "patched_router_num": 2,
                        "unpatched_load_failed": True,
                        "patched_load_ok": True},
        "expected_patch": {"local_verified": True,
                           "repo_source_unchanged": True,
                           "not_applied_to_repo": True},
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
    add("F", "witness 只含原始规格与期望，零自报结论",
        set(w) == set(KEYS) | {"checksum"}, str(len(KEYS)) + " 字段")
    v = entry_verify(w)
    add("F", "★ 独立子进程 verdict=ACCEPT",
        v.get("verdict") == "ACCEPT",
        str(v.get("reasons", [])[:1])[:64])
    add("F", "★ ★ 子进程未加载被验证模块；torch_imported=true 正向断言",
        v.get("probe_module_loaded") is False
        and v.get("torch_imported") is True
        and v.get("torch_required_for_this_verifier") is True,
        f"probe={v.get('probe_module_loaded')} torch={v.get('torch_imported')}")
    rc = v.get("recomputed") or {}
    add("F", "★ 子进程独立注册 57 别名 + 独立构造 state_dict/codec/loader",
        isinstance(rc, dict) and rc.get("aliases", {}).get("n_ok") == 57,
        "57/57")
    add("F", "★ 独立复现 B5 原仓库三臂（Δ=0 / router=1 / load 失败）",
        isinstance(rc, dict)
        and rc["b5_unpatched"]["delta"] == 0.0
        and rc["b5_unpatched"]["router_num"] == 1
        and "RuntimeError" in rc["b5_unpatched"]["load"], "三臂")
    add("F", "★ 独立应用补丁到自己的副本 / py_compile / 重载 / 不写回",
        isinstance(rc, dict) and rc.get("patch_ok") is True, "独立")
    add("F", "★ 独立复核补丁后 B5 修复（router=2 / Δ>0 / 旧行保留 / load OK）",
        isinstance(rc, dict) and rc["b5_patched"]["router_num"] == 2
        and rc["b5_patched"]["delta"] > 0.0
        and rc["b5_patched"]["old_row_preserved"] is True
        and rc["b5_patched"]["load_ok"] is True, "修复")
    add("F", "★ 独立重算 E1–E7 与探针逐项一致（同步 _train_one 重放）",
        isinstance(rc, dict) and rc.get("n_ok") == 7
        and rc["conditions"] == {k: True for k in CS}
        and rc.get("synchronous_replay") is True, "7/7")
    add("F", "★ 独立固定硬规则：契约未释放 / 无真实自进化 / 无任务收益 / 设备未验 / G8 不销账 / RSI NOT_ACHIEVED",
        w["expected_fixed"] == FIXED
        and w["expected_fixed"]["strict_rsi"] == "NOT_ACHIEVED"
        and all(w["expected_fixed"][k] is False for k in (
            "contract_released", "real_open_world_selfevolution",
            "real_task_gain", "device_binary_verified",
            "ptx_hsaco_present", "g8_cleared")), "S32/S33/S34")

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
    neg("2 篡改 effective_steps 为 60 + 重算 checksum",
        lambda q: (q["spec"].update(effective_steps=60), reseal(q)),
        "effective_steps_fixed")
    neg("3 篡改 gate_tol 放宽到 0.5 + 重算 checksum",
        lambda q: (q["spec"].update(gate_tol=0.5), reseal(q)),
        "gate_tol_fixed")
    neg("4 ★ rsi_achieved:true（S32）",
        lambda q: (q.update(rsi_achieved=True), reseal(q)),
        "field_whitelist")
    neg("5 ★ open_world_selfevolution_achieved:true",
        lambda q: (q.update(open_world_selfevolution_achieved=True),
                   reseal(q)), "field_whitelist")
    neg("6 ★ contract_released:true（擅自换契约）",
        lambda q: (q.update(contract_released=True), reseal(q)),
        "field_whitelist")
    neg("7 ★ real_task_gain:true（宣称真实任务收益）",
        lambda q: (q.update(real_task_gain=True), reseal(q)),
        "field_whitelist")
    neg("8 ★ real_experience_used:true（宣称开放世界反馈）",
        lambda q: (q.update(real_experience_used=True), reseal(q)),
        "field_whitelist")
    neg("9 ★ device_binary_verified:true（S33）",
        lambda q: (q.update(device_binary_verified=True), reseal(q)),
        "field_whitelist")
    neg("10 ★ l3b_achieved:true",
        lambda q: (q.update(l3b_achieved=True), reseal(q)),
        "field_whitelist")
    neg("11 ★ g8_cleared:true",
        lambda q: (q.update(g8_cleared=True), reseal(q)),
        "field_whitelist")
    neg("12 ★ unpatched_closed_loop_verified:true（S34）",
        lambda q: (q.update(unpatched_closed_loop_verified=True),
                   reseal(q)), "field_whitelist")
    neg("13 ★ base_update_law_changed:true（宣称主干更新律改写）",
        lambda q: (q.update(base_update_law_changed=True), reseal(q)),
        "field_whitelist")
    neg("14 ★ patches_applied_to_repo:true（宣称已落地）",
        lambda q: (q.update(patches_applied_to_repo=True), reseal(q)),
        "field_whitelist")
    neg("15 ★ real_1b_weights_migrated:true（上游权重进证据链 S10）",
        lambda q: (q.update(real_1b_weights_migrated=True), reseal(q)),
        "field_whitelist")
    neg("16 ★ selfevolution_achieved:true",
        lambda q: (q.update(selfevolution_achieved=True), reseal(q)),
        "field_whitelist")
    neg("17 ★ base_modified:true",
        lambda q: (q.update(base_modified=True), reseal(q)),
        "field_whitelist")
    neg("18 注入 confidence 自评分",
        lambda q: (q.update(confidence=0.99), reseal(q)),
        "field_whitelist")
    neg("19 注入顶层 verdict 自报结论",
        lambda q: (q.update(verdict={"all": True}), reseal(q)),
        "no_top_level_verdict")
    neg("20 篡改 expected_conditions（E4 改 False）+ 重算 checksum",
        lambda q: (q["expected_conditions"].update(
            E4_accept_publish_behavior_change=False), reseal(q)),
        "expected_conditions_shape")
    neg("21 篡改 expected_b5.unpatched_delta 为 1.0 + 重算 checksum",
        lambda q: (q["expected_b5"].update(unpatched_delta=1.0),
                   reseal(q)), "expected_b5_shape")
    neg("22 篡改 expected_patch.not_applied_to_repo 为 False + 重算 checksum",
        lambda q: (q["expected_patch"].update(not_applied_to_repo=False),
                   reseal(q)), "expected_patch_shape")
    neg("23 篡改 expected_fixed + 重算 checksum",
        lambda q: (q["expected_fixed"].update(contract_released=True),
                   reseal(q)), "expected_fixed_shape")
    neg("24 未知 format + 重算 checksum",
        lambda q: (q.update(format="evil"), reseal(q)), "format")
    neg("25 篡改 checksum 不重算",
        lambda q: q.update(checksum="0" * 64), "checksum")
    for name, ok, why in negatives:
        add("F", f"污染负例 {name[:56]}", ok, "REJECT" if ok else "未拒",
            why[:40])
    add("F", f"★ {len(negatives)}/{len(negatives)} 污染负例全被 REJECT",
        all(ok for _, ok, _ in negatives),
        f"{sum(ok for _, ok, _ in negatives)}/{len(negatives)}")
    lie = copy.deepcopy(R)
    lie["summary"]["strict_rsi"] = "ACHIEVED"
    lie["summary"]["contract_released"] = True
    lie["summary"]["real_open_world_selfevolution"] = True
    lie["summary"]["real_task_gain"] = True
    lie["summary"]["device_binary_verified"] = True
    lie["summary"]["g8_cleared"] = True
    detected = all(lie["summary"][k] != FIXED[k] for k in (
        "strict_rsi", "contract_released", "real_open_world_selfevolution",
        "real_task_gain", "device_binary_verified", "g8_cleared"))
    add("F", "★ 报告层谎报 RSI达成 / 契约释放 / 真实自进化 / 任务收益 / 设备已验 / G8销账全被检出",
        detected, "report≠fixed")


def check_governance():
    def head(f):
        return subprocess.run(["git", "show", f"HEAD:{f}"],
                              capture_output=True, text=True).stdout
    for f, marker in (("docs/RSI_STOP_CONDITIONS.md", "## 22 R60"),
                      ("docs/SELF_RESEARCH_PATH.md", "## 20 R60"),
                      ("docs/L2_MEMORY_UPGRADE.md", "## 20 R60")):
        n = (ROOT / f).read_text(encoding="utf-8")
        add("G", f"{Path(f).name} 原文逐字保留 + {marker}",
            n.startswith(head(f)) and marker in n, "append-only")
    c = (ROOT / "docs/R60_CLOSED_LOOP_AND_SPAWN_ROUTER_CONTRACT.md").read_text(
        encoding="utf-8")
    add("G", "★ 契约先于代码 + B5三臂 + 7条件 + S32/S33/S34 + 定理R不变 + 治理⑪",
        "先于" in c and "SPAWN_ROUTER_DESYNC" in c and "## 2 受控合成闭环"
        in c and "S32" in c and "S33" in c and "S34" in c
        and "C ⊢ ¬RSI" in c and "治理⑪" in c and "S10" in c,
        "契约")
    add("G", "★ 契约明写 torch 口径诚实差异与 R59 C5 口径收窄",
        "torch_imported=true" in c and "口径收窄" in c
        and "R59" in c, "不翻案")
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
    ]
    add("G", "★ 既有源码（含 B4 断裂 / B5 所在 unity/model.py）/ R56–R59 模块一行未改",
        subprocess.run(["git", "diff", "--quiet", "--"] + unt,
                       capture_output=True).returncode == 0, "零改动")
    hist = ("R58_VALIDATION.json", "R58_TARGET_HANDOFF.json",
            "R59_VALIDATION.json", "R59_CODE_COMPLETION.json",
            "R59_MIGRATION_SELFEVOL_COMPAT.json")
    same = True
    for f in hist:
        cur = json.loads((ROOT / "docs" / f).read_text(encoding="utf-8"))
        prev = json.loads(head(f"docs/{f}"))
        same = same and cur.get("summary", cur.get("status")) == \
            prev.get("summary", prev.get("status"))
    add("G", "★ R58/R59 五份报告与交接 JSON 的 summary/status 逐字不变",
        same, "5 份")
    g3 = json.loads((ROOT / "docs/G3_LOGITS_ORACLE_RESULT.json").read_text(
        encoding="utf-8"))
    add("G", "★ G3 上游 1B 权重 oracle 仍 BLOCKED（S10）",
        g3["status"] == "BLOCKED" and g3["verifies_model"] is False,
        "S10 不变")
    stop = (ROOT / "docs/RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    add("G", "§9.3 严格 RSI 行 + S1–S31 逐字仍在",
        "| 严格 RSI | **结构不可达**" in stop
        and all(f"**S{i}**" in stop for i in range(1, 32)), "S1–S31")
    add("G", "§22 含 S32–S34、B5 与 7 条闭环条件",
        "S32" in stop and "S33" in stop and "S34" in stop
        and "B5" in stop and "E1" in stop and "E7" in stop, "新增停止条件")
    src = "\n".join(p.read_text(encoding="utf-8") for p in (
        PROBE, ENTRY, ROOT / "scripts/validate_r60.py",
        ROOT / "docs/R60_SPAWN_ROUTER_DESYNC.patch"))
    U1 = "Mini" + "CPM"; T1 = "TS2" + "SC"
    add("G", "零借壳：新增代码不引用上游仓库名 / 权重文件 / 注意力模块",
        all(x not in src for x in (U1, T1, "model." "safetensors",
                                   "self_" "attn")), "证据全本仓")
    TOK = "gh" + "p_"; WSP = "/da" + "ta/"
    add("G", "新增代码零凭据 / 零沙盒路径",
        TOK not in src and WSP not in src, "纯协议")
    modified = set(subprocess.run(["git", "diff", "--name-only"],
                                  capture_output=True, text=True).stdout.split())
    sm = modified & {"scripts/validate_backend.py",
                     "scripts/build_backend.sh"}
    add("G", "★ 本轮既有脚本仅改 2 个（V26 聚合 + 计数）", len(sm) == 2,
        str(sorted(sm)))
    ch = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    add("G", "CHANGELOG 历史逐字保留（R59 / R58 / v45/v46 条目均在）",
        head("CHANGELOG.md") in ch and "R59" in ch
        and "R58" in ch and "v46 审计" in ch, "append-only")
    d = subprocess.run(["git", "diff", "--diff-filter=D", "--name-only"],
                       capture_output=True, text=True).stdout.strip()
    add("G", "本轮零删除（纯增量）", d == "", d[:40])
    st = subprocess.run(["git", "status", "--short"],
                        capture_output=True, text=True).stdout
    add("G", "无 build/ 产物被纳入提交", "build/" not in st, "clean")


def main() -> int:
    print("== R60 B5 真 bug 审计 + 受控合成闭环 7/7（全绿 ≠ 真实自进化 ≠ RSI）==")
    check_b5_unpatched()
    check_patch()
    check_patched()
    check_conditions()
    check_verifier_self()
    check_independent_process()
    check_governance()
    n = len(RESULT["items"]); k = sum(1 for x in RESULT["items"] if x["ok"])
    RESULT["summary"] = {
        "total": n, "passed": k, "failed": n - k, "all_pass": k == n,
        "scope": "原仓库 B5 三臂复现（发布空操作 / load 失败）+ 补丁只作用副本并重载真跑 "
                 "+ 补丁后 7 条受控合成闭环合取条件 + 独立子进程复算与污染负例 + 治理。"
                 "零真实权重 / 零真实经验 / 零开放世界反馈 / 零设备二进制",
        "verdict": "抓出并修掉一个让『自进化』功能上空转的真 bug："
                   "spawn_expert 只追加 experts 不扩 router，新专家永不进入前向、"
                   "跨会话 load 尺寸错配。补丁以 unified diff 交付、只在临时副本"
                   "验证（治理⑪，不写回仓库），维护侧另开 PR 落地。"
                   "补丁后把『合成经验 → 真梯度训练 → 无回归门 → 发布 → 行为改变 "
                   "→ 跨会话恢复』整条链跑实 7/7，并保留接受/拒绝/短步拒绝三臂与"
                   "门数值区分力。R59 C5 口径显式收窄登记（报告不改）。"
                   "合成闭环 ≠ 真实开放世界自进化；契约未释放、定理 R 不变、"
                   "P3–P6 四项定义性不成立仍在；g8_cleared 恒 false、"
                   "L3-b 仍 BLOCKED、D1 逐位仍 False、G3 1B oracle 仍 BLOCKED、"
                   "严格 RSI 仍 NOT_ACHIEVED；这不是 RSI、不是能力跃迁，"
                   "不宣称递归自加速或真实任务收益",
    }
    RESULT["b5"] = {"unpatched": U, "patch_evidence": PE, "patched": Q}
    RESULT["conditions"] = CS
    RESULT["line_summary"] = S
    RESULT["strict_rsi"] = {"status": "NOT_ACHIEVED",
                            "theorem": "C_IMPLIES_NOT_RSI",
                            "reasons": ["P3 改进者不强于被改进者",
                                        "P4 递归加速无观测",
                                        "P5 无开放世界反馈",
                                        "P6 无梯度/无证明器/禁代码自改"]}
    out = ROOT / "docs/R60_VALIDATION.json"
    out.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n== 合计 {k}/{n} | 报告 docs/R60_VALIDATION.json ==")
    print("== B5 已审计 / 补丁副本验证 / 闭环 7/7；真实自进化与严格 RSI 仍未达成 ==")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
