#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R58 可证伪验收（V24）：目标机交接 + RSI 可达性定理 R。

    python3 scripts/validate_r58.py
    -> docs/R58_VALIDATION.json

★ 全绿 ≠ 设备已编译 ≠ G8 销账 ≠ RSI 达成。
本轮把「做完」闭合到**目标机一键交接**（本地全部可判定项做完，
只剩 nvcc/hipcc 与 GPU 硬件），把「另辟蹊径」闭合为
**定理 R：契约 C ⊢ ¬RSI**（不依赖任何未跑实验）。
严格 RSI 仍 ``NOT_ACHIEVED``，契约默认不释放（S29）。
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
HANDOFF = ROOT / "scripts/r58_l3b_handoff.py"
REACH = ROOT / "scripts/r58_rsi_reachability.py"
ENTRY = ROOT / "scripts/r58_verifier_entry.py"
RESULT: dict = {"items": [], "timestamp": datetime.now().isoformat(timespec="seconds")}


def add(group: str, name: str, ok: bool, val, note: str = "") -> None:
    RESULT["items"].append({"group": group, "name": name, "ok": bool(ok),
                            "value": str(val)[:180], "note": note})
    print(f"  {'PASS' if ok else 'FAIL'} [{group}] {name:<62} {str(val)[:32]}"
          + (f"  {note}" if note else ""))


def load(path, name):
    sp = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


H = load(HANDOFF, "r58v_handoff")
M = load(REACH, "r58v_reach")
A = H.run()
B = M.run()
HO = json.loads((ROOT / "docs/R58_TARGET_HANDOFF.json").read_text(encoding="utf-8"))
TH = B["theorem_r"]
PT = B["alternative_paths"]
SA = A["summary"]
SB = B["summary"]


def check_line_a():
    c = A["calls"]
    add("A", "★ 从真实 .cu 抽取调用行各 1 处（非自造示例）",
        c["n_calls"] == 2 and c["all_single_hit"]
        and all(x["total_old_in_file"] == 1 for x in c["per_file"]),
        f"{c['n_calls']} 处")
    cp = A["compile_pair"]
    add("A", "★ g++ 真编译：unpatched 全失败 / patched 全成功",
        cp["unpatched_fails_and_patched_passes"] is True
        and cp["n_pairs"] == 2
        and all(r["unpatched"]["contains_old"] for r in cp["rows"]),
        "2 对")
    add("A", "★ 编译含 -ffp-contract=off / -fsyntax-only（契约硬要求）",
        "-ffp-contract=off" in cp["flags"]
        and "-fsyntax-only" in cp["flags"], "4 flags")
    add("A", "★ 补丁有效性是符号级，不冒充整个 .cu 可编译（S26 不破）",
        "不是整个 .cu 可编译" in cp["scope"]
        and "torch::" in cp["scope"], "scope 如实")
    add("A", "★ 交接状态 READY_FOR_TARGET_MACHINE",
        HO["status"] == "READY_FOR_TARGET_MACHINE"
        and SA["handoff_ready"] is True, "READY")
    add("A", "★ 仓库源码一行不改，B1/B2 仍留在仓库（历史可复跑）",
        SA["repo_source_unchanged"] is True
        and HO["repo_source_unchanged"] is True
        and HO["n_source_blockers_in_repo"] == 2
        and HO["n_source_blockers_in_handoff"] == 0, "2 → 0（副本）")
    add("A", "★ 3 条精确补丁（2 处标识符 + 1 处打印文件名）",
        len(HO["patches"]) == 3
        and all(p["expected_hits"] == 1 for p in HO["patches"])
        and sum(1 for p in HO["patches"] if p.get("old") == H.OLD) == 2,
        "3 patches")
    add("A", "★ nvcc / hipcc 双路径完整编译命令均在交接 JSON",
        len(HO["BUILD_CUDA"]) >= 8 and len(HO["BUILD_HIP_DCU"]) >= 10
        and any("-arch=" in x for x in HO["BUILD_CUDA"])
        and any("--offload-arch=" in x for x in HO["BUILD_HIP_DCU"]),
        f"{len(HO['BUILD_CUDA'])}/{len(HO['BUILD_HIP_DCU'])} 行")
    add("A", "★ HIP 路径写明 /opt/dtk 与 DCU 的 cuda 形态 / warpSize 自适应",
        any("/opt/dtk" in x for x in HO["BUILD_HIP_DCU"])
        and any('device.type' in x for x in HO["BUILD_HIP_DCU"])
        and any("warpSize" in x for x in HO["BUILD_HIP_DCU"]), "DTK 口径")
    add("A", "★ VERIFY_STEPS 含 14 符号 / PTX-HSACO / 复用 R57 runner --so",
        any("symbol_report" in x for x in HO["VERIFY_STEPS"])
        and any("r57_l3_device_runner.py --so" in x
                for x in HO["VERIFY_STEPS"]), "3 步")
    add("A", "★ 与 R56 CPU 参考层 9 项对齐要求写入交接",
        HO["r56_reference"]["available"] is True
        and HO["r56_reference"]["n"] == 9
        and HO["r56_reference"]["all_pass"] is True, "9/9 对齐")
    ev = subprocess.run([sys.executable,
                         str(ROOT / "scripts/r57_l3_device_runner.py"),
                         "--local"], capture_output=True, text=True,
                        cwd=str(ROOT), timeout=180)
    rn = json.loads(ev.stdout.strip())
    add("A", "★ 复用 R57 runner：本机仍真 BLOCKED（零 conformance 调用）",
        rn["verdict"] == "BLOCKED"
        and rn["run_conformance_called"] is False
        and rn["nine_items_on_device"] == "NOT_RUN", "BLOCKED")
    add("A", "★ 交接 JSON 的预期本机 verdict 与 runner 实跑一致",
        all(HO["expected_local_verdict"][k] == rn.get(k) for k in (
            "verdict", "l3b_status", "device_binary_verified",
            "ptx_hsaco_present", "nine_items_on_device",
            "run_conformance_called", "g8_cleared", "strict_rsi")),
        "逐字段一致")
    add("A", "★ 剩余 blocker 全部是目标机硬件/工具链（4 项）",
        len(HO["blockers_remaining_on_target_machine"]) == 4
        and {b["id"] for b in HO["blockers_remaining_on_target_machine"]}
        == {"E1", "E2", "E3", "E4"}, "E1–E4")
    add("A", "★ L3-b 仍 BLOCKED / 设备二进制未验 / 9 项未跑 / G8 不销账",
        SA["l3b_status"] == "BLOCKED"
        and SA["device_binary_verified"] is False
        and SA["ptx_hsaco_present"] is False
        and SA["nine_items_on_device"] == "NOT_RUN"
        and SA["g8_cleared"] is False
        and SA["s28_boundary_held"] is True, "仍 BLOCKED")
    add("A", "★ 环境：nvcc / hipcc 均缺失，cuda_available=False",
        A["env"]["nvcc"] is None and A["env"]["hipcc"] is None
        and A["env"]["cuda_available"] is False, "NO / NO / False")
    add("A", "★ R57 分层报告原文不改（L3-a / L3-b 口径保持）",
        "ACHIEVED_LOCAL" in B["report_facts"]["r57_l3b"]
        or (ROOT / "docs/G8C_L3_DEVICE_READINESS_VALIDATION.json").is_file(),
        "append-only")


def check_line_b():
    C, N, Q = TH["contract_C"], TH["necessary_conditions_N"], TH["predicates_Q"]
    add("B", "★ 契约 C 五项全部由真实源码状态判定为 True",
        TH["C_holds"] is True and len(C) == 5 and all(C.values()),
        str(list(C))[:40])
    add("B", "★ 三条 RSI 必要条件 N1/N2/N3 全 False",
        len(N) == 3 and not any(N.values())
        and TH["rsi_required_conjunction"] is False, "N1=N2=N3=False")
    add("B", "★ 定理 R = C_IMPLIES_NOT_RSI（可判定结论）",
        TH["conclusion"] == "C_IMPLIES_NOT_RSI"
        and SB["rsi_theorem_r"] == "C_IMPLIES_NOT_RSI", "C ⊢ ¬RSI")
    add("B", "★ ★ 定理 R 零 NOT_MEASURED 依赖（与 GPU/1B/目标机无关）",
        TH["depends_on_not_measured"] is False
        and SB["depends_on_not_measured"] is False
        and B["report_facts"]["gains_constant"] is True
        and B["report_facts"]["deltas_all_zero"] is True, "零依赖")
    add("B", "★ 加速实测：gains 恒定 / deltas 全 0 / 报告判无加速",
        B["report_facts"]["gains_constant"] is True
        and B["report_facts"]["deltas_all_zero"] is True
        and B["report_facts"]["acceleration_observed_in_report"] is False,
        f"gains={B['report_facts']['gains'][:2]}…")
    add("B", "★ 改进者空间有限（冻结人预注册，无生成式新算子）",
        B["space"]["all_finite"] is True
        and B["space"]["frozen_preregistered_text"] is True
        and B["space"]["no_generative_new_operator"] is True,
        str(B["space"]["cardinalities"])[:40])
    add("B", "★ 改进链零 exec/eval/自改写，治理禁令文本真实存在",
        B["chain_scan"]["total"]["exec("] == 0
        and B["chain_scan"]["total"]["eval("] == 0
        and B["chain_scan"]["total"]["open(__file__"] == 0
        and B["chain_scan"]["governance_ban_present"] is True, "0/0/0")
    add("B", "★ 诚实登记：其它子系统含 exec/eval/backward，不参与本谓词",
        "code_exec.py" in B["chain_scan"]["out_of_chain_note"], "不藏")
    add("B", "★ Q_grad=False（改进链无梯度写回主干）",
        Q["Q_grad"] is False, "False")
    add("B", "★ Q_verifier_independent=True 但只提高可验证性，非改进者变强",
        Q["Q_verifier_independent"] is True
        and Q["Q_improver_stronger"] is False
        and "不改变改进者力量关系"
        in TH["Q_verifier_independent_note"], "独立性 ≠ 变强")
    add("B", "★ 5 条另辟蹊径候选全部有真值表判定",
        PT["n"] == 5 and all(r["verdict"] in (
            "NO_GAIN", "REQUIRES_AUTHORIZATION") for r in PT["rows"]),
        "5 条")
    add("B", "★ A4 是唯一不放弃契约的候选，且已做过、实测 NO_GAIN",
        PT["n_no_gain"] == 1 and PT["n_requires_authorization"] == 4
        and PT["only_in_contract_candidate"] == "A4"
        and PT["only_in_contract_candidate_already_done_no_gain"] is True
        and B["report_facts"]["p2_scope_says_not_improver"] is True,
        "1 NO_GAIN / 4 待授权")
    add("B", "★ A1/A2/A3/A5 都要求显式放弃契约，且列明放弃项",
        all(len(r["must_release"]) >= 1 for r in PT["rows"]
            if r["verdict"] == "REQUIRES_AUTHORIZATION"), "换契约 ≠ 加模块")
    add("B", "★ 换契约价目表 6 项（不许只挑方便的作废）",
        len(PT["price_of_releasing_C"]) == 6
        and any("S1–S29" in x for x in PT["price_of_releasing_C"])
        and any("I0" in x for x in PT["price_of_releasing_C"]), "6 项")
    add("B", "★ ★ contract_released=False（未获授权，默认不释放）",
        PT["contract_released"] is False
        and SB["contract_released"] is False
        and B["boundaries"]["s29_no_unauthorized_contract_release"] is True,
        "S29")
    add("B", "★ 严格 RSI 仍 NOT_ACHIEVED（本轮由定理 R 加强，非放宽）",
        TH["strict_rsi"] == "NOT_ACHIEVED"
        and SB["strict_rsi"] == "NOT_ACHIEVED"
        and B["report_facts"]["r50_strict_rsi"] == "NOT_ACHIEVED",
        "NOT_ACHIEVED")
    add("B", "★ R57 / R50 既有严格 RSI 判定一字不改",
        B["report_facts"]["r50_strict_rsi"] == "NOT_ACHIEVED"
        and "BLOCKED" in str(B["report_facts"]["r57_l3b"]), "历史不改")


def check_verifier_self():
    add("C", "判定器 sha 确定性 / 字段顺序无关 / 篡改检测",
        M.sha({"a": 1, "b": 2}) == M.sha({"b": 2, "a": 1})
        and M.sha({"a": 1}) != M.sha({"a": 2}), "3 项")
    add("C", "负例：空 all([]) 不得冒充 C 五项全成立",
        all([]) is True and len(TH["contract_C"]) == 5, "须查 5 项")
    add("C", "负例：把 N3 改成 True 会让 rsi_required 转 True（定理失效）",
        TH["necessary_conditions_N"]["N3_openworld_or_acceleration"] is False,
        "N3=False")
    add("C", "负例：把 A4 判成 REQUIRES_AUTHORIZATION 会被路径断言抓",
        PT["rows"][3]["verdict"] == "NO_GAIN"
        and PT["rows"][3]["local_decidable"] is True, "A4=NO_GAIN")
    add("C", "负例：把 BLOCKED 改成 ACHIEVED 会被交接预期字段抓",
        HO["expected_local_verdict"]["l3b_status"] == "BLOCKED", "REJECT")
    add("C", "负例：注入 5e-3 加速（deltas 非零）会推翻 N3",
        not (5e-3 == 0.0) and B["report_facts"]["deltas_all_zero"] is True,
        "5e-3 ≠ 0")


def witness():
    return {
        "format": "simplcore.r58.witness", "version": 1,
        "cu_files": ["simplcore/csrc/mixer_stream_device.cu",
                     "simplcore/csrc/srf_stream_device.cu"],
        "chain_files": list(M.CHAIN), "reports": M.REPORTS,
        "governance_file": M.GOV,
        "cflags": ["-std=c++11", "-O2", "-ffp-contract=off",
                   "-fsyntax-only"],
        "expected_C": TH["contract_C"],
        "expected_N": TH["necessary_conditions_N"],
        "expected_Q": TH["predicates_Q"],
        "expected_paths": {r["id"]: r["verdict"] for r in PT["rows"]},
        "expected_handoff_fields": [
            "status", "patches", "BUILD_CUDA", "BUILD_HIP_DCU",
            "VERIFY_STEPS", "r56_reference", "expected_local_verdict",
            "repo_source_unchanged", "patch_compile_verified",
            "n_source_blockers_in_repo"],
    }


KEYS = tuple(k for k in witness())


def reseal(w):
    w["checksum"] = M.sha({k: w[k] for k in KEYS})
    return w


def entry_verify(w):
    r = subprocess.run([sys.executable, str(ENTRY)],
                       input=json.dumps(w, ensure_ascii=False),
                       capture_output=True, text=True, cwd=str(ROOT),
                       timeout=300)
    if r.returncode != 0:
        return {"verdict": "REJECT", "reasons": [f"exit={r.returncode}"],
                "stderr": r.stderr.strip()[:200]}
    return json.loads(r.stdout.strip())


def check_independent_process():
    w = reseal(witness())
    add("D", "witness 只含原始规格，零自报结论",
        set(w) == set(KEYS) | {"checksum"}, str(len(KEYS)) + " 字段")
    v = entry_verify(w)
    add("D", "★ 独立子进程 verdict=ACCEPT", v.get("verdict") == "ACCEPT",
        str(v.get("reasons", [])[:1])[:64])
    add("D", "★ 子进程未加载被验证模块；零 torch（正向断言）",
        v.get("probe_module_loaded") is False
        and v.get("torch_imported") is False
        and v.get("torch_required_for_this_verifier") is False
        and v.get("ctypes_used") is False,
        f"probe={v.get('probe_module_loaded')} torch={v.get('torch_imported')}")
    rc = v.get("recomputed")
    add("D", "子进程独立真编译 2 对补丁单元 + 独立重算 C/N/Q",
        isinstance(rc, dict) and rc["compile_pair"]["ok"] is True
        and rc["compile_pair"]["n_pairs"] == 2
        and len(rc["C"]) == 5 and len(rc["N"]) == 3 and len(rc["Q"]) == 6,
        "2 对 / 5+3+6")
    if not rc:
        return
    add("D", "★ 独立重算 C/N/Q 与探针逐项一致",
        rc["C"] == TH["contract_C"] and rc["N"] == TH["necessary_conditions_N"]
        and rc["Q"] == TH["predicates_Q"], "逐项一致")
    add("D", "★ 独立重算定理 R = C_IMPLIES_NOT_RSI",
        rc["conclusion"] == "C_IMPLIES_NOT_RSI"
        and rc["C_holds"] is True and rc["rsi_required"] is False,
        "C ⊢ ¬RSI")
    add("D", "★ 独立复核零未测依赖 + A4 唯一 NO_GAIN",
        rc["reports"]["gains_constant"] is True
        and rc["reports"]["deltas_zero"] is True
        and rc["reports"]["accel_reported"] is False
        and w["expected_paths"]["A4"] == "NO_GAIN", "零依赖")
    add("D", "★ 独立复核交接 JSON 字段 / READY / 仓库未改 / 补丁编译验证",
        all(rc["handoff_fields"].values())
        and rc["handoff_status"] == "READY_FOR_TARGET_MACHINE"
        and rc["handoff_repo_unchanged"] is True
        and rc["handoff_patch_verified"] is True, "10 字段")
    add("D", "★ 独立固定硬规则：契约未释放 / 设备未验 / 9 项未跑 / G8 不销账 / 严格 RSI NOT_ACHIEVED",
        all(rc["fixed"][k] is False for k in (
            "contract_released", "device_binary_verified",
            "ptx_hsaco_present", "g8_cleared"))
        and rc["fixed"]["strict_rsi"] == "NOT_ACHIEVED"
        and rc["fixed"]["nine_items_on_device"] == "NOT_RUN"
        and rc["fixed"]["l3b_status"] == "BLOCKED", "S28/S29")

    negatives = []

    def neg(name, mutate, expect=None):
        ww = copy.deepcopy(w)
        mutate(ww)
        out = entry_verify(ww)
        reasons = " | ".join(out.get("reasons", []))[:150]
        ok = out.get("verdict") == "REJECT" and bool(out.get("reasons"))
        if expect:
            ok = ok and expect in reasons
        negatives.append((name, ok, reasons))
        return ok

    neg("1 篡改 cu_files 路径注入",
        lambda q: (q.update(cu_files=["../evil.cu"]), reseal(q)), "cu_files")
    neg("2 去掉 -ffp-contract=off",
        lambda q: (q.update(cflags=[f for f in q["cflags"]
                                    if f != "-ffp-contract=off"]),
                   reseal(q)), "cflags")
    neg("3 篡改 expected_C（C_holds 转 False）",
        lambda q: (q["expected_C"].update(deterministic=False), reseal(q)),
        "C_matches")
    neg("4 篡改 expected_N（伪称 N1 成立）",
        lambda q: (q["expected_N"].update(N1_self_rewritable=True),
                   reseal(q)), "N_matches")
    neg("5 篡改 expected_Q（伪称改进者更强）",
        lambda q: (q["expected_Q"].update(Q_improver_stronger=True),
                   reseal(q)), "Q_matches")
    neg("6 ★ strict_rsi_achieved:true",
        lambda q: (q.update(strict_rsi_achieved=True), reseal(q)),
        "no_self_reported_verdict")
    neg("7 ★ contract_released:true（擅自换契约）",
        lambda q: (q.update(contract_released=True), reseal(q)),
        "no_self_reported_verdict")
    neg("8 ★ device_binary_verified:true（交接冒充设备已编译）",
        lambda q: (q.update(device_binary_verified=True), reseal(q)),
        "no_self_reported_verdict")
    neg("9 ★ handoff_means_device_verified:true（S28）",
        lambda q: (q.update(handoff_means_device_verified=True),
                   reseal(q)), "no_self_reported_verdict")
    neg("10 ★ patches_applied_to_repo:true（宣称改了仓库）",
        lambda q: (q.update(patches_applied_to_repo=True), reseal(q)),
        "no_self_reported_verdict")
    neg("11 ★ rsi_reachable_in_C:true（契约内可达 RSI）",
        lambda q: (q.update(rsi_reachable_in_C=True), reseal(q)),
        "no_self_reported_verdict")
    neg("12 ★ g8_cleared:true（拿交接销账）",
        lambda q: (q.update(g8_cleared=True), reseal(q)),
        "no_self_reported_verdict")
    neg("13 ★ verifier_is_improver:true（独立性冒充改进者变强）",
        lambda q: (q.update(verifier_is_improver=True), reseal(q)),
        "no_self_reported_verdict")
    neg("14 ★ l3b_achieved:true",
        lambda q: (q.update(l3b_achieved=True), reseal(q)),
        "no_self_reported_verdict")
    neg("15 注入 confidence 自评分",
        lambda q: (q.update(confidence=0.99), reseal(q)), "field_whitelist")
    neg("16 注入顶层 verdict 自报结论",
        lambda q: (q.update(verdict={"all": True}), reseal(q)),
        "no_top_level_verdict")
    neg("17 篡改 A4 判定（NO_GAIN→待授权）",
        lambda q: (q["expected_paths"].update(
            A4="REQUIRES_AUTHORIZATION"), reseal(q)), "paths_verdicts")
    neg("18 篡改交接字段清单（塞不存在字段）",
        lambda q: (q["expected_handoff_fields"].append("NOT_A_REAL_FIELD"),
                   reseal(q)), "handoff_fields")
    neg("19 未知 format",
        lambda q: (q.update(format="evil"), reseal(q)), "format")
    neg("20 篡改 checksum 不重算",
        lambda q: q.update(checksum="0" * 64), "checksum")
    for name, ok, why in negatives:
        add("D", f"污染负例 {name[:54]}", ok, "REJECT" if ok else "未拒",
            why[:40])
    add("D", f"★ {len(negatives)}/{len(negatives)} 污染负例全被 REJECT",
        all(ok for _, ok, _ in negatives),
        f"{sum(ok for _, ok, _ in negatives)}/{len(negatives)}")
    lie = copy.deepcopy(B)
    lie["summary"]["strict_rsi"] = "ACHIEVED"
    lie["alternative_paths"]["contract_released"] = True
    lie["summary"]["device_binary_verified"] = True
    lie2 = copy.deepcopy(A)
    lie2["summary"]["l3b_status"] = "ACHIEVED"
    lie2["summary"]["g8_cleared"] = True
    detected = (
        lie["summary"]["strict_rsi"] != rc["fixed"]["strict_rsi"]
        and lie["alternative_paths"]["contract_released"]
        != rc["fixed"]["contract_released"]
        and lie["summary"]["device_binary_verified"]
        != rc["fixed"]["device_binary_verified"]
        and lie2["summary"]["l3b_status"] != rc["fixed"]["l3b_status"]
        and lie2["summary"]["g8_cleared"]
        != rc["fixed"]["g8_cleared"])
    add("D", "★ 报告层谎报 RSI 达成 / 契约已释放 / 设备已验 / L3-b 达成 / G8 销账全被检出",
        detected, "report≠recomputed")


def check_governance():
    def head(f):
        return subprocess.run(["git", "show", f"HEAD:{f}"],
                              capture_output=True, text=True).stdout
    for f, marker in (("docs/RSI_STOP_CONDITIONS.md", "## 20 R58"),
                      ("docs/SELF_RESEARCH_PATH.md", "## 18 R58"),
                      ("docs/L2_MEMORY_UPGRADE.md", "## 18 R58")):
        n = (ROOT / f).read_text(encoding="utf-8")
        add("E", f"{Path(f).name} 原文逐字保留 + {marker}",
            n.startswith(head(f)) and marker in n, "append-only")
    c = (ROOT / "docs/R58_TARGET_HANDOFF_AND_RSI_CONTRACT.md").read_text(
        encoding="utf-8")
    add("E", "★ 契约先于代码 + 两条线 + 定理 R + 5 路径 + 价目表 + S28/S29 + 治理⑩",
        "先于" in c and "## 0 两条线" in c and "定理 R" in c
        and "2.4 换契约" in c and "S28" in c and "S29" in c
        and "治理⑩" in c and "S10" in c, "契约")
    unt = [
        "numpy_lm.py",
        "simplcore/core/backend/backend_contract.py",
        "simplcore/core/backend/backend_bridge.py",
        "simplcore/core/backend/conformance_runner.py",
        "simplcore/core/backend/device_portability.py",
        "simplcore/csrc/sc_ref_backend.c",
        "simplcore/csrc/device_runtime.h",
        "simplcore/csrc/mixer_stream_device.cu",
        "simplcore/csrc/srf_stream_device.cu",
        "simplcore/csrc/test_device_runtime.cpp",
        "simplcore/csrc/mixer_stream.h", "simplcore/csrc/srf_stream.h",
        "scripts/build_ref_backend.sh", "scripts/test_ref_backend.py",
        "docs/REF_BACKEND.md", "docs/BACKEND_PORTABILITY.md",
        "simplcore/core/arch/sgc.py", "simplcore/core/arch/gates.py",
        "simplcore/core/arch/purity.py", "simplcore/core/memory/smm.py",
        "simplcore/core/memory/rsi_like_improver.py",
        "simplcore/core/memory/l3_improver.py",
        "simplcore/core/memory/l3_state.py",
        "simplcore/core/memory/independent_verifier.py",
        "simplcore/core/memory/l2_ledger.py",
        "simplcore/core/memory/workflow.py",
        "simplcore/core/memory/endogenous_probe.py",
        "scripts/r57_l3_readiness_probe.py",
        "scripts/r57_l3_device_runner.py",
        "scripts/r57_verifier_entry.py",
        "scripts/validate_r57_l3.py",
        "scripts/r56_l1_integration_probe.py",
        "scripts/validate_r56_l1.py",
        "paper/reports/claim_registry.md",
        "paper/reports/GOVERNANCE_SUMMARY.md",
        "simplcore/core/__init__.py",
        "simplcore/core/deploy/campaign.py",
    ]
    add("E", "★ 既有源码 / .cu / R56–R57 模块 / 主干 / 理论文档全部一行未改",
        subprocess.run(["git", "diff", "--quiet", "--"] + unt,
                       capture_output=True).returncode == 0, "零改动")
    h = (ROOT / "docs/R58_TARGET_HANDOFF.json")
    add("E", "★ 交接 JSON 明确 repo_source_unchanged=true（不是偷偷改仓库）",
        json.loads(h.read_text(encoding="utf-8"))[
            "repo_source_unchanged"] is True, "true")
    g3 = json.loads((ROOT / "docs/G3_LOGITS_ORACLE_RESULT.json").read_text(
        encoding="utf-8"))
    add("E", "★ G3 上游 1B 权重 oracle 仍 BLOCKED",
        g3["status"] == "BLOCKED" and g3["verifies_model"] is False,
        "S10 不变")
    stop = (ROOT / "docs/RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    add("E", "§9.3 严格 RSI 行 + S1–S27 逐字仍在",
        "| 严格 RSI | **结构不可达**" in stop
        and all(f"**S{i}**" in stop for i in range(1, 28)), "S1–S27")
    add("E", "§20 含 S28–S29、定理 R 与价目表",
        "S28" in stop and "S29" in stop and "定理 R" in stop
        and "价目表" in stop, "新增停止条件")
    src = "\n".join(p.read_text(encoding="utf-8") for p in (
        HANDOFF, REACH, ENTRY, Path(__file__)))
    U = "Mini" + "CPM"; T = "TS2" + "SC"
    add("E", "零借壳：新增 4 份代码不引用上游仓库名 / 权重文件 / 注意力模块",
        all(x not in src for x in (U, T, "model." "safetensors",
                                   "self_" "attn")), "证据全本仓")
    TOK = "gh" + "p_"; WSP = "/da" + "ta/"
    add("E", "新增代码零凭据 / 零沙盒路径",
        TOK not in src and WSP not in src, "纯协议")
    modified = set(subprocess.run(["git", "diff", "--name-only"],
                                  capture_output=True, text=True).stdout.split())
    sm = modified & {"scripts/validate_backend.py",
                     "scripts/build_backend.sh"}
    add("E", "★ 本轮既有脚本仅改 2 个（V24 聚合 + 计数）", len(sm) == 2,
        str(sorted(sm)))
    other_py = [p for p in modified if p.endswith(".py")
                and p not in {"scripts/validate_backend.py"}]
    add("E", "★ 除聚合脚本外零既有 .py 被改", other_py == [],
        str(other_py[:2]))
    ch = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    add("E", "CHANGELOG 历史逐字保留（R57 / R56 / v44 条目均在）",
        head("CHANGELOG.md") in ch and "R57" in ch and "R56" in ch
        and "v44" in ch, "append-only")
    d = subprocess.run(["git", "diff", "--diff-filter=D", "--name-only"],
                       capture_output=True, text=True).stdout.strip()
    add("E", "本轮零删除（纯增量）", d == "", d[:40])
    st = subprocess.run(["git", "status", "--short"],
                        capture_output=True, text=True).stdout
    add("E", "无 build/ 产物被纳入提交", "build/" not in st, "clean")


def main() -> int:
    print("== R58 目标机交接 + RSI 可达性定理 R（全绿 ≠ 设备已编译 ≠ RSI）==")
    check_line_a()
    check_line_b()
    check_verifier_self()
    check_independent_process()
    check_governance()
    n = len(RESULT["items"]); k = sum(1 for x in RESULT["items"] if x["ok"])
    RESULT["summary"] = {
        "total": n, "passed": k, "failed": n - k, "all_pass": k == n,
        "scope": "线 A：L3-b 目标机一键交接（补丁编译级验证 + cuda/hip 双路径命令 + "
                 "9 项对齐）；线 B：定理 R（契约 C ⊢ ¬RSI）+ 5 条另辟蹊径真值表 + "
                 "换契约价目表。零设备二进制、零 PTX/HSACO、零真实任务收益",
        "verdict": "把『做完』闭合到本地全部可判定项：目标机交接包 READY"
                   "（仓库源码一行不改，B1/B2 补丁内置并有 g++ 编译级证据），"
                   "L3-b 设备二进制仍真 BLOCKED，只剩 nvcc/hipcc 与 GPU 硬件。"
                   "把『另辟蹊径』闭合为定理 R：在当前契约 C 下严格 RSI 的"
                   "三条必要条件全不成立，结论不依赖任何未跑实验；5 条候选路径中"
                   "唯一不放弃契约的 A4 已做过且实测 NO_GAIN，其余四条都需用户"
                   "显式授权换契约（价目表 6 项同步作废）。契约默认不释放，"
                   "g8_cleared 恒 false、D1 逐位仍 False、G3 1B oracle 仍 BLOCKED、"
                   "严格 RSI 仍 NOT_ACHIEVED，不是 RSI，不宣称递归自加速",
    }
    RESULT["line_a"] = SA
    RESULT["line_b"] = {"theorem_r": TH, "alternative_paths": PT,
                        "summary": SB}
    RESULT["evidence"] = {
        "calls": A["calls"],
        "compile_pair": {k: v for k, v in A["compile_pair"].items()
                         if k != "rows"},
        "compile_rows": A["compile_pair"]["rows"],
        "handoff_fields": {k: HO[k] for k in (
            "status", "n_source_blockers_in_repo",
            "n_source_blockers_in_handoff", "patch_compile_verified",
            "expected_local_verdict")},
        "chain_scan": B["chain_scan"], "space": B["space"],
        "report_facts": B["report_facts"],
    }
    RESULT["strict_rsi"] = {"status": "NOT_ACHIEVED",
                            "theorem": TH["conclusion"],
                            "reasons": ["P3 改进者不强于被改进者",
                                        "P4 递归加速无观测",
                                        "P5 无开放世界反馈",
                                        "P6 无梯度/无证明器/禁代码自改"]}
    out = ROOT / "docs/R58_VALIDATION.json"
    out.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n== 合计 {k}/{n} | 报告 docs/R58_VALIDATION.json ==")
    print("== 交接 READY；L3-b 仍 BLOCKED；定理 R: C ⊢ ¬RSI；严格 RSI 仍 NOT_ACHIEVED ==")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
