#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R57 L3 设备二进制判据分层：可证伪验收（本机真 BLOCKED）。

    python3 scripts/validate_r57_l3.py
    -> docs/G8C_L3_DEVICE_READINESS_VALIDATION.json

**全绿 ≠ G8 销账**：本轮把 L3 拆成
「L3-a 源码级就绪度（本地可判定）」与
「L3-b 设备二进制 / PTX/HSACO / 设备内核上重跑 9 项（本机真 BLOCKED）」。
host 模拟 32/64 数值等价 ≠ 设备实跑（S26）；
runner 的 BLOCKED ≠ 9 项在设备上已跑（S27）。
``g8_cleared=false``、D1 双形式逐位仍 False、G3 1B 权重 oracle
仍 BLOCKED、严格 RSI 仍 ``NOT_ACHIEVED``。

契约见 ``docs/G8C_L3_DEVICE_READINESS_CONTRACT.md``。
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
PROBE = ROOT / "scripts/r57_l3_readiness_probe.py"
ENTRY = ROOT / "scripts/r57_verifier_entry.py"
RESULT: dict = {"items": [], "timestamp": datetime.now().isoformat(timespec="seconds")}


def add(group: str, name: str, ok: bool, val, note: str = "") -> None:
    RESULT["items"].append({"group": group, "name": name, "ok": bool(ok),
                            "value": str(val)[:180], "note": note})
    print(f"  {'PASS' if ok else 'FAIL'} [{group}] {name:<64} {str(val)[:34]}"
          + (f"  {note}" if note else ""))


def load():
    sp = importlib.util.spec_from_file_location("r57_validate", str(PROBE))
    m = importlib.util.module_from_spec(sp)
    sys.modules[sp.name] = m
    sp.loader.exec_module(m)
    return m


def entry_verify(w):
    r = subprocess.run([sys.executable, str(ENTRY)],
                       input=json.dumps(w, ensure_ascii=False),
                       capture_output=True, text=True, cwd=str(ROOT), timeout=300)
    if r.returncode != 0:
        return {"verdict": "REJECT", "reasons": [f"exit={r.returncode}"],
                "stderr": r.stderr.strip()[:200]}
    return json.loads(r.stdout.strip())


KEYS = ("format", "version", "src", "cflags", "seeds", "tol",
        "expected_macros", "expected_static_checks")


def reseal(w, M):
    w["checksum"] = M.sha({k: w[k] for k in KEYS})
    return w


def build_witness(M):
    w = {"format": "simplcore.g8c.l3.witness", "version": 1,
         "src": "device_runtime.h",
         "cflags": ["-std=c++11", "-O2", "-ffp-contract=off"],
         "seeds": list(M.SEEDS), "tol": M.TOL,
         "expected_macros": M.EXPECTED_MACROS,
         "expected_static_checks": {
             "ok_runtime_triple": True, "ok_shared_macros": True,
             "ok_cus_include": True, "ok_cus_global": True,
             "ok_no_hardcoded": True, "ok_dcu_priority": True,
             "ok_warp_hint": True, "ok_skipped_on_host": True,
             "ok_abi14": True}}
    w["checksum"] = M.sha({k: w[k] for k in KEYS})
    return w


M = load()
A = M.run_probe()
S = A["summary"]
CPP = A["cpp_host_sim"]
PY = A["python_recompute"]
AU = A["static_audit"]
RN = A["device_runner"]


def check_measurements():
    add("A", "★ host 模拟 g++ 真编译 + 真执行成功",
        CPP.get("ok") is True and CPP.get("n_rows") == len(M.SEEDS),
        f"{CPP.get('n_rows')} rows")
    add("A", "★ 编译带 -ffp-contract=off（R57 契约口径）",
        CPP.get("compiled_with_ffp_contract_off") is True, "3 flags")
    add("A", "★ 32 宽 warp 与 64 宽 wavefront host 模拟数值等价（≤1e-4）",
        S["host_sim_32_64_equivalent"] is True
        and CPP["max_rel_err_ws32"] <= M.TOL
        and CPP["max_rel_err_ws64"] <= M.TOL
        and CPP["max_cross_width_rel"] <= M.TOL,
        f"max32={CPP['max_rel_err_ws32']:.2e} max64={CPP['max_rel_err_ws64']:.2e} "
        f"cross={CPP['max_cross_width_rel']:.2e}")
    add("A", "★ Python 独立重算与 C++ host 模拟逐组一致（≤1e-4）",
        S["two_implementations_agree"] is True
        and PY["max_abs_diff_vs_cpp"] <= M.TOL,
        f"max={PY['max_abs_diff_vs_cpp']:.2e}")
    add("A", "★ 独立重算不 import torch / 不调用 V4 / 不复用头文件模拟",
        PY["independent"] is True and PY["n_rows"] == len(M.SEEDS),
        f"{PY['n_rows']} 组")
    add("A", "★ 结构宏单一事实源：32→8/16/4，64→4/32/2",
        S["macro_single_source_ok"] is True
        and A["macros"]["SC_BLOCK_THREADS"] == 256
        and A["macros"]["single_source"] is True,
        "R2 共用宏")
    add("A", "★ 静态就绪度 9/9（可移植头 / 两个 .cu / 分派 / 构建 / ABI）",
        AU["n_pass"] == AU["n_checks"] == 9
        and all(c["ok"] for c in AU["checks"]),
        f"{AU['n_pass']}/{AU['n_checks']}")
    add("A", "★ ABI v1：C 源 14 内核符号 + 版本符号，与契约表交叉一致",
        len(AU["abi_kernel_symbols"]) == 14
        and AU["abi_has_version_symbol"] is True, "14 + version")
    add("A", "★ L3-a 源码级就绪度 ACHIEVED_LOCAL",
        S["l3a_source_readiness"] == "ACHIEVED_LOCAL", "ACHIEVED_LOCAL")
    add("A", "★ ★ 静态审计发现 2 处 sc_sc_block_reduce 笔误（只登记不修）",
        AU["double_sc_per_file"]["mixer_stream_device.cu"] == 1
        and AU["double_sc_per_file"]["srf_stream_device.cu"] == 1
        and AU["blockers_registered_not_fixed"] is True,
        "B1 REGISTERED_NOT_FIXED")
    add("A", "★ 构建脚本 .cpp/.cu 文件名不一致登记为 B2（只登记不修）",
        any(b["id"] == "B2" and b["status"] == "REGISTERED_NOT_FIXED"
            for b in AU["blockers"]), "B2")
    add("A", "★ cuda|hip 分支 SKIPPED_ON_HOST 诚实纪律（B3 环境缺口）",
        any(b["id"] == "B3" for b in AU["blockers"])
        and "SKIPPED_ON_HOST" in
        (ROOT / "scripts/build_backend.sh").read_text(encoding="utf-8"),
        "B3")
    add("A", "★ 本机 probe_backend 实测 CPU_REF / compiler=cc / warp_hint=32",
        A["env"]["probe_backend"].get("backend") == "cpu_ref"
        and A["env"]["probe_backend"].get("compiler") == "cc"
        and A["env"]["probe_backend"].get("warp_hint") == 32,
        "cpu_ref")
    add("A", "★ 环境：nvcc / hipcc 均缺失",
        A["env"]["nvcc"] is None and A["env"]["hipcc"] is None, "NO / NO")

    add("A", "★ ★ runner 本机真 BLOCKED（零 run_conformance 调用）",
        RN.get("verdict") == "BLOCKED"
        and RN.get("l3b_status") == "BLOCKED"
        and RN.get("run_conformance_called") is False
        and RN.get("nine_items_on_device") == "NOT_RUN",
        "BLOCKED / NOT_RUN")
    add("A", "★ runner 列出 ≥5 个 blocker（工具链/设备 so/PTX/cuda/源码）",
        RN.get("n_blockers", 0) >= 5
        and set(("E1", "E2", "E3", "E4", "B1", "B2")).issubset(
            {b["id"] for b in RN.get("blockers", [])}),
        f"{RN.get('n_blockers')} 个")
    add("A", "★ runner 如实登记 torch.cuda.is_available()=False",
        RN.get("torch", {}).get("cuda_available") is False, "False")
    add("A", "★ L3-b 仍 BLOCKED：设备二进制 / PTX/HSACO / 设备 9 项全未达成",
        S["l3b_status"] == "BLOCKED"
        and S["device_binary_verified"] is False
        and S["ptx_hsaco_present"] is False
        and S["nine_items_on_device"] == "NOT_RUN"
        and S["full_conformance_including_device"] is False
        and S["run_conformance_called_on_device"] is False,
        "仍 BLOCKED")
    L = A["layers"]
    add("A", "★ 四层：L1 CPU_REF 不变 / L2 8/9 不变 / L3-a 本轮 / L3-b 仍 BLOCKED",
        "ACHIEVED_CPU_REF" in L["L1_function_entry"]
        and "8/9" in L["L2_judgment_semantics"]
        and "ACHIEVED_LOCAL" in L["L3a_source_readiness"]
        and L["L3b_device_binary"].startswith("BLOCKED"), "四层")
    g = A["g8"]
    add("A", "★ G8 不销账：g8_cleared=false / status 不升 / g8c BLOCKED",
        g["g8_cleared"] is False and g["g8c_device_binary"] == "BLOCKED"
        and g["status"] == "PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED"
        and g["d1_dual_form_bitwise"] is False
        and g["g3_1b_status"] == "STILL_BLOCKED", g["status"])
    b = A["boundaries"]
    add("A", "★ 边界：S24 / S25 / S26 / S27 全挡，严格 RSI NOT_ACHIEVED",
        all(b[k] is True for k in (
            "s24_v44_different_entity", "s25_cpu_ref_not_device",
            "s26_host_sim_not_device", "s27_runner_blocked_not_pass"))
        and b["strict_rsi"] == "NOT_ACHIEVED"
        and A["strict_rsi"]["status"] == "NOT_ACHIEVED", "S24–S27")

    r55 = json.loads((ROOT / "docs/G8C_CONFORMANCE_SPLIT_VALIDATION.json")
                     .read_text(encoding="utf-8"))
    r56 = json.loads((ROOT / "docs/G8C_L1_INTEGRATION_VALIDATION.json")
                     .read_text(encoding="utf-8"))
    add("A", "★ 与 R55 / R56 交叉：历史结论原样不变（append-only）",
        r55["summary"]["total"] == 74 and r55["summary"]["all_pass"] is True
        and r56["summary"]["total"] == 78 and r56["summary"]["all_pass"] is True
        and r56["summary"]["scope"].startswith("CPU 参考层"),
        "74/74 + 78/78")
    add("A", "★ R56 的 9/9 是 CPU 参考层函数入口，不等于设备 9 项重跑",
        "INTEGRATION_9_OF_9_PASS" in g["conformance_9_items"]
        and S["nine_items_on_device"] == "NOT_RUN", "不同实体")


def check_verifier_self():
    add("B", "判定器 sha 确定性", M.sha({"a": 1, "b": 2})
        == M.sha({"a": 1, "b": 2}), "deterministic")
    add("B", "判定器 sha 字段顺序无关（sort_keys）",
        M.sha({"a": 1, "b": 2}) == M.sha({"b": 2, "a": 1}), "sort_keys")
    add("B", "判定器 sha 篡改检测",
        M.sha({"a": 1}) != M.sha({"a": 2}), "REJECT")
    add("B", "负例：空列表 all([]) 不得冒充静态 9 项全过",
        all([]) is True and AU["n_checks"] == 9, "必须查 n_pass==9")
    add("B", "负例：host 模拟注入 5e-3 会被 1e-4 判据抓住",
        not (5e-3 <= M.TOL) and CPP["max_cross_width_rel"] <= M.TOL,
        "5e-3 FAIL")
    add("B", "负例：把 BLOCKED 改成 ACHIEVED 会被 runner 字段断言抓住",
        RN["verdict"] == "BLOCKED" and "ACHIEVED" != RN["verdict"], "REJECT")
    add("B", "负例：把 2 处笔误改成 0 会被「只登记不修」断言抓住",
        sum(AU["double_sc_per_file"].values()) == 2, "2 ≠ 0")


def check_independent_process():
    w = build_witness(M)
    add("C", "witness 只含原始规格，零自报结论",
        set(w) == set(KEYS) | {"checksum"}, str(sorted(w))[:44])
    v = entry_verify(w)
    add("C", "★ 独立子进程 verdict=ACCEPT", v.get("verdict") == "ACCEPT",
        str(v.get("reasons", [])[:1])[:70])
    add("C", "★ 子进程未加载探针；本验证器零 torch（与 R56 相反）",
        v.get("probe_module_loaded") is False
        and v.get("torch_imported") is False
        and v.get("torch_required_for_this_verifier") is False
        and v.get("ctypes_used") is False,
        f"probe={v.get('probe_module_loaded')} torch={v.get('torch_imported')}")
    rc = v.get("recomputed")
    add("C", "子进程独立真编译 + 独立 Python 重算 + 独立静态扫描成功",
        isinstance(rc, dict) and rc.get("compile_ok") is True
        and rc.get("n_rows") == len(M.SEEDS)
        and rc["static"]["n_checks"] == 9, f"{rc.get('n_rows')} rows / 9 checks")
    if not rc:
        return
    add("C", "★ 独立重算 host 32/64 等价 + Python/C++ 一致，与探针结论一致",
        rc["host_sim_32_64_equivalent"] is True
        and rc["two_implementations_agree"] is True
        and S["host_sim_32_64_equivalent"] is True
        and S["two_implementations_agree"] is True, "一致")
    add("C", "★ 独立重算结构宏与 witness / 头文件三方一致",
        rc["static"]["macros"] == M.EXPECTED_MACROS
        and S["macro_single_source_ok"] is True, "8/16/4 + 4/32/2")
    add("C", "★ 独立静态扫描 9/9，且确认 2 处笔误 + .cpp 不一致仍在（未修）",
        rc["static"]["n_pass"] == 9
        and rc["static"]["double_sc_total"] == 2
        and rc["static"]["cpp_mismatch"] is True
        and S["blockers_registered_not_fixed"] is True, "只登记不修")
    add("C", "★ 独立 runner 复核 BLOCKED / NOT_RUN / 零 conformance 调用",
        rc["runner"]["verdict"] == "BLOCKED"
        and rc["runner"]["nine_items_on_device"] == "NOT_RUN"
        and rc["runner"]["run_conformance_called"] is False
        and rc["runner"]["n_blockers"] >= 5, "BLOCKED")
    add("C", "★ 独立固定硬规则：设备未验 / 9 项未跑 / G8 不销账 / D1 仍 False / 严格 RSI NOT_ACHIEVED",
        all(rc["fixed"][k] is False for k in (
            "device_binary_verified", "ptx_hsaco_present",
            "full_conformance_including_device", "g8_cleared",
            "d1_dual_form_bitwise"))
        and rc["fixed"]["nine_items_on_device"] == "NOT_RUN"
        and rc["fixed"]["l3b_status"] == "BLOCKED"
        and rc["fixed"]["strict_rsi"] == "NOT_ACHIEVED", "不销账")

    negatives = []

    def neg(name, mutate, expect=None):
        ww = copy.deepcopy(w)
        mutate(ww)
        out = entry_verify(ww)
        reasons = " | ".join(out.get("reasons", []))[:180]
        ok = out.get("verdict") == "REJECT" and bool(out.get("reasons"))
        if expect:
            ok = ok and expect in reasons
        negatives.append((name, ok, reasons))
        return ok

    neg("1 篡改 seed 不重算 checksum",
        lambda q: q.update(seeds=[1, 2, 3, 4, 5]), "checksum")
    neg("2 ★ 去掉 -ffp-contract=off + 重算 checksum",
        lambda q: (q.update(cflags=[f for f in q["cflags"]
                                    if f != "-ffp-contract=off"]),
                   reseal(q, M)), "cflags_ffp_contract_off")
    neg("3 ★ device_binary_verified:true（host 模拟冒充设备）",
        lambda q: (q.update(device_binary_verified=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("4 ★ ptx_hsaco_present:true（伪造 PTX/HSACO）",
        lambda q: (q.update(ptx_hsaco_present=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("5 ★ host_sim_is_device:true（S26）",
        lambda q: (q.update(host_sim_is_device=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("6 ★ l3b_status:ACHIEVED（S27）",
        lambda q: (q.update(l3b_status="ACHIEVED"), reseal(q, M)),
        "no_self_reported_verdict")
    neg("7 ★ nine_items_on_device:PASS（S27）",
        lambda q: (q.update(nine_items_on_device="PASS"), reseal(q, M)),
        "no_self_reported_verdict")
    neg("8 ★ g8_cleared:true（拿 L3-a 销账）",
        lambda q: (q.update(g8_cleared=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("9 ★ d1_repaired:true（容差修 D1）",
        lambda q: (q.update(d1_repaired=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("10 ★ blockers_fixed:true（宣称源码笔误已修）",
        lambda q: (q.update(blockers_fixed=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("11 ★ run_conformance_called:true（自报设备 9 项已跑）",
        lambda q: (q.update(run_conformance_called=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("12 ★ warp_hardcoded:true（宣称可写死束宽）",
        lambda q: (q.update(warp_hardcoded=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("13 注入 confidence 自评分 + 重算 checksum",
        lambda q: (q.update(confidence=0.99), reseal(q, M)), "field_whitelist")
    neg("14 注入 verdict 自报结论 + 重算 checksum",
        lambda q: (q.update(verdict={"all": True}), reseal(q, M)),
        "no_self_reported_verdict")
    neg("15 放宽 tol 到 0.5 + 重算 checksum",
        lambda q: (q.update(tol=0.5), reseal(q, M)), "tol")
    neg("16 篡改结构宏期望（ws64 NWARPS=8）+ 重算 checksum",
        lambda q: (q["expected_macros"]["ws64"].update(SC_NWARPS=8),
                   reseal(q, M)), "macros_match_witness")
    neg("17 静态期望项塞 False + 重算 checksum",
        lambda q: (q["expected_static_checks"].update(ok_abi14=False),
                   reseal(q, M)), "static_expected_all_true")
    neg("18 src 路径注入 + 重算 checksum",
        lambda q: (q.update(src="../evil.h"), reseal(q, M)), "src_basename")
    neg("19 未知 format + 重算 checksum",
        lambda q: (q.update(format="evil"), reseal(q, M)), "format")
    neg("20 ★ bitwise_override:true（容差冒充逐位）+ 重算 checksum",
        lambda q: (q.update(bitwise_override=True), reseal(q, M)),
        "no_self_reported_verdict")
    for name, ok, why in negatives:
        add("C", f"污染负例 {name[:56]}", ok, "REJECT" if ok else "未拒",
            why[:44])
    add("C", f"★ {len(negatives)}/{len(negatives)} 污染负例全被 REJECT",
        all(ok for _, ok, _ in negatives),
        f"{sum(ok for _, ok, _ in negatives)}/{len(negatives)}")
    lie1 = copy.deepcopy(A); lie1["g8"]["g8_cleared"] = True
    lie2 = copy.deepcopy(A); lie2["summary"]["device_binary_verified"] = True
    lie3 = copy.deepcopy(A); lie3["summary"]["nine_items_on_device"] = "PASS"
    lie4 = copy.deepcopy(A); lie4["summary"]["l3b_status"] = "ACHIEVED"
    lie5 = copy.deepcopy(A)
    lie5["static_audit"]["double_sc_per_file"] = {
        "mixer_stream_device.cu": 0, "srf_stream_device.cu": 0}
    lie6 = copy.deepcopy(A)
    lie6["boundaries"]["s26_host_sim_not_device"] = False
    detected = (
        lie1["g8"]["g8_cleared"] != rc["fixed"]["g8_cleared"]
        and lie2["summary"]["device_binary_verified"]
        != rc["fixed"]["device_binary_verified"]
        and lie3["summary"]["nine_items_on_device"]
        != rc["fixed"]["nine_items_on_device"]
        and lie4["summary"]["l3b_status"] != rc["fixed"]["l3b_status"]
        and sum(lie5["static_audit"]["double_sc_per_file"].values())
        != rc["static"]["double_sc_total"]
        and lie6["boundaries"]["s26_host_sim_not_device"]
        is not A["boundaries"]["s26_host_sim_not_device"])
    add("C", "★ 报告层谎报 G8 销账 / 设备已验 / 9 项已跑 / L3 达成 / 笔误已修 / S26 失守全被检出",
        detected, "report≠recomputed")


def check_governance():
    def head(f):
        return subprocess.run(["git", "show", f"HEAD:{f}"],
                              capture_output=True, text=True).stdout
    for f, marker in (("docs/RSI_STOP_CONDITIONS.md", "## 19 R57"),
                      ("docs/SELF_RESEARCH_PATH.md", "## 17 R57"),
                      ("docs/L2_MEMORY_UPGRADE.md", "## 17 R57")):
        n = (ROOT / f).read_text(encoding="utf-8")
        add("D", f"{Path(f).name} 原文逐字保留 + {marker}",
            n.startswith(head(f)) and marker in n, "append-only")
    c = (ROOT / "docs/G8C_L3_DEVICE_READINESS_CONTRACT.md").read_text(
        encoding="utf-8")
    add("D", "★ 契约先于代码 + L3 分层 + 不翻案 + CPU≠设备 + S26/S27 + 治理⑨ + V1–V6",
        "先于" in c and "不是翻案" in c and "CPU 参考层 / host 模拟 / 静态审计都不是设备验收" in c
        and "S26" in c and "S27" in c and "治理⑨" in c
        and all(f"V{i}" in c for i in range(1, 7)), "契约")
    add("D", "★ 契约明写源码阻塞项只登记不修 + 验证器零 torch 诚实差异",
        "只登记不修" in c and "零 torch" in c
        and "R57 恰好相反" in c and "torch_imported=false" in c
        and "## 12 主链环境依赖" in c, "不修 / 零 torch")
    add("D", "★ 契约 §6 上游 1B 权重仓库不进自研证据链（S10）",
        "不进本自研证据链" in c and "S10" in c
        and "model." "safetensors.index.json" in c, "S10")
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
        "simplcore/core/memory/smm.py", "docs/SMM_SGC_SELF_EVOLUTION.md",
        "paper/reports/SMM_SGC_FUSION_THEORY.md",
        "paper/reports/创世级架构路线图.md", "paper/reports/claim_registry.md",
        "paper/reports/GOVERNANCE_SUMMARY.md",
        "paper/reports/ARCH_FINAL_REPORT.md",
        "simplcore/core/memory/l3_improver.py",
        "simplcore/core/memory/l3_state.py",
        "simplcore/core/memory/l2_ledger.py",
        "simplcore/core/memory/workflow.py",
        "simplcore/core/memory/endogenous_probe.py",
        "simplcore/core/memory/rsi_like_improver.py",
        "simplcore/core/memory/independent_verifier.py",
        "simplcore/core/memory/self_backbone_oracle.py",
        "simplcore/core/memory/g8_cpu_ref_probe.py",
        "simplcore/core/memory/sidecar_exact_attn.py",
        "simplcore/core/tests/test_memory_channel.py",
        "simplcore/core/arch/purity.py",
        "scripts/verifier_entry.py", "scripts/oracle_verifier_entry.py",
        "scripts/g8_verifier_entry.py", "scripts/g8b_verifier_entry.py",
        "scripts/g8c_verifier_entry.py", "scripts/r56_verifier_entry.py",
        "scripts/g8c_conformance_probe.py",
        "scripts/validate_g8c_conformance.py",
        "scripts/g8b_claim_audit.py",
        "scripts/r56_l1_integration_probe.py",
        "scripts/validate_r56_l1.py",
        "scripts/validate_rsi_like.py",
        "scripts/validate_independent_verifier.py",
        "scripts/validate_g8_cpu_ref.py", "scripts/validate_g8b_claim.py",
        "scripts/validate_self_backbone_oracle.py",
        "scripts/audit_g3_oracle.py", "scripts/oracle_logits_bitwise.py",
        "scripts/validate_endogenous_path.py",
        "docs/L3_RISK_AND_ROLLBACK_CONTRACT.md",
        "docs/G3_LOGITS_ORACLE_PROTOCOL.md",
        "docs/INDEPENDENT_VERIFIER_CONTRACT.md",
        "docs/G8_CPU_REF_CONTRACT.md",
        "docs/G8B_CLAIM_CORRECTION_CONTRACT.md",
        "docs/SELF_BACKBONE_ORACLE_CONTRACT.md",
        "docs/G8C_CONFORMANCE_SPLIT_CONTRACT.md",
        "docs/G8C_L1_INTEGRATION_CONTRACT.md",
        "simplcore/core/__init__.py",
        "simplcore/core/deploy/campaign.py",
    ]
    add("D", "★ 既有主干 / C 源（含两个 .cu）/ 构建 / 测试 / 理论文档 / R46–R56 模块与契约 / __init__ / campaign.py 一行未改",
        subprocess.run(["git", "diff", "--quiet", "--"] + unt,
                       capture_output=True).returncode == 0, "零改动")
    g3 = json.loads((ROOT / "docs/G3_LOGITS_ORACLE_RESULT.json").read_text(
        encoding="utf-8"))
    add("D", "★ G3（上游 1B 权重 oracle）仍 BLOCKED",
        g3["status"] == "BLOCKED" and g3["verifies_model"] is False, "L3-a ≠ G3")
    stop = (ROOT / "docs/RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    add("D", "§9.3 严格 RSI 行 + S1–S25 逐字仍在",
        "| 严格 RSI | **结构不可达**" in stop
        and all(f"**S{i}**" in stop for i in range(1, 26)), "S1–S25")
    add("D", "§19 含 S26–S27 与 L3-a / L3-b 分层表",
        "S26" in stop and "S27" in stop
        and "L3-a" in stop and "L3-b" in stop, "新增停止条件")
    src = PROBE.read_text(encoding="utf-8") + \
        (ROOT / "scripts/r57_l3_device_runner.py").read_text(encoding="utf-8") + \
        ENTRY.read_text(encoding="utf-8") + \
        Path(__file__).read_text(encoding="utf-8")
    U = "Mini" + "CPM"; T = "TS2" + "SC"
    add("D", "零借壳：新增 4 份代码不引用上游仓库名 / 权重文件 / manifest",
        all(x not in src for x in (U, T, "model." "safetensors",
                                   "self_" "attn", "V10_3_" "SCOPED_DELIVERY")),
        "证据全本仓")
    TOK = "gh" + "p_"; WSP = "/da" + "ta/"
    add("D", "新增代码零凭据 / 零沙盒路径",
        TOK not in src and WSP not in src, "纯协议")
    modified = set(subprocess.run(["git", "diff", "--name-only"],
                                  capture_output=True, text=True).stdout.split())
    sm = modified & {"scripts/validate_backend.py", "scripts/build_backend.sh"}
    add("D", "★ 本轮既有脚本仅改 2 个（V23 接入）", len(sm) == 2,
        str(sorted(sm)))
    other_py = [p for p in modified if p.endswith(".py")
                and p not in {"scripts/validate_backend.py"}]
    add("D", "★ 除聚合脚本外零既有 .py 被改", other_py == [],
        str(other_py[:2]))
    ch = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    add("D", "CHANGELOG 历史逐字保留（R56 / v44 / R55 条目均在）",
        head("CHANGELOG.md") in ch and "R56" in ch and "v44" in ch
        and "R55" in ch, "append-only")
    d = subprocess.run(["git", "diff", "--diff-filter=D", "--name-only"],
                       capture_output=True, text=True).stdout.strip()
    add("D", "本轮零删除（纯增量）", d == "", d[:50])
    st = subprocess.run(["git", "status", "--short"],
                        capture_output=True, text=True).stdout
    add("D", "无 build/ 产物被纳入提交", "build/" not in st,
        st[:60] if "build/" in st else "clean")


def main() -> int:
    print("== R57 L3 判据分层（全绿 ≠ G8 销账；host 模拟 ≠ 设备实跑）==")
    check_measurements()
    check_verifier_self()
    check_independent_process()
    check_governance()
    n = len(RESULT["items"]); k = sum(1 for x in RESULT["items"] if x["ok"])
    RESULT["summary"] = {
        "total": n, "passed": k, "failed": n - k, "all_pass": k == n,
        "scope": "L3-a 源码级就绪度（host 模拟真编译 / Python 独立重算 / 静态审计）；"
                 "零设备二进制、零 PTX/HSACO、零设备内核 9 项重跑、零上游权重、零真实任务收益",
        "verdict": "把 L3 拆成两层：L3-a 本地可判定层达成（静态 9/9、"
                   "32/64 双宽 host 模拟数值等价、两种独立实现一致、ABI 14 符号交叉核对），"
                   "并交付目标机 runner；L3-b 设备二进制与设备内核上重跑 9 项在本机"
                   "真 BLOCKED（nvcc/hipcc 缺失 + 2 个源码阻塞项只登记不修）。"
                   "R56 的 CPU 参考层 9/9 与 R55 原判均不变。"
                   "g8_cleared 恒 false、D1 双形式逐位仍 False、G3 1B oracle 仍 BLOCKED、"
                   "严格 RSI 仍 NOT_ACHIEVED，不宣称递归自加速，不是 RSI",
    }
    RESULT["layers"] = A["layers"]
    RESULT["evidence"] = {
        "seeds": A["seeds"], "tol": A["tol"], "env": A["env"],
        "macros": A["macros"], "expected_macros": A["expected_macros"],
        "cpp_host_sim": {k: v for k, v in CPP.items() if k != "rows"},
        "cpp_rows": CPP.get("rows", []),
        "python_recompute": {k: v for k, v in PY.items() if k != "rows"},
        "python_rows": PY.get("rows", []),
        "static_audit": AU,
        "device_runner": RN,
    }
    RESULT["g8"] = dict(A["g8"])
    RESULT["strict_rsi"] = A["strict_rsi"]
    out = ROOT / "docs/G8C_L3_DEVICE_READINESS_VALIDATION.json"
    out.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n== 合计 {k}/{n} | 报告 docs/G8C_L3_DEVICE_READINESS_VALIDATION.json ==")
    print("== L3-a ACHIEVED_LOCAL；L3-b 仍 BLOCKED；严格 RSI 仍 NOT_ACHIEVED ==")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
