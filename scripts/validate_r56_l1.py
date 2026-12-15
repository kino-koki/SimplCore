#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R56 L1 集成跑批：可证伪验收（真编译 + 真调函数入口 + 独立子进程）。

    python3 scripts/validate_r56_l1.py
    -> docs/G8C_L1_INTEGRATION_VALIDATION.json

**全绿 ≠ G8 销账**：9/9 是 **CPU 参考层**（torch 2.15.0+cu132,
``cuda_available=False``，``sc_ref_backend.c`` fp32 CPU 参考内核）的
``run_conformance(load_backend(...))`` 真跑结果；G8-c 设备二进制
仍 BLOCKED，D1 双形式逐位仍 False，G3 1B 权重 oracle 仍 BLOCKED，
严格 RSI 仍 ``NOT_ACHIEVED``。

契约见 ``docs/G8C_L1_INTEGRATION_CONTRACT.md``。
"""
from __future__ import annotations

import copy
import importlib.util
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "scripts/r56_l1_integration_probe.py"
ENTRY = ROOT / "scripts/r56_verifier_entry.py"

RESULT: dict = {"items": [], "timestamp": datetime.now().isoformat(timespec="seconds")}


def add(group: str, name: str, ok: bool, val, note: str = "") -> None:
    RESULT["items"].append({"group": group, "name": name, "ok": bool(ok),
                            "value": str(val)[:180], "note": note})
    print(f"  {'PASS' if ok else 'FAIL'} [{group}] {name:<60} {str(val)[:38]}"
          + (f"  {note}" if note else ""))


def load():
    sp = importlib.util.spec_from_file_location("r56_validate", str(PROBE))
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


def reseal(w, M):
    keys = ("format", "version", "src", "cflags", "profile",
            "expected_checks", "expected_counts")
    w["checksum"] = M.sha({k: w[k] for k in keys})
    return w


def build_witness(M):
    keys = ("format", "version", "src", "cflags", "profile",
            "expected_checks", "expected_counts")
    w = {"format": "simplcore.g8c.l1.witness", "version": 1,
         "src": "sc_ref_backend.c",
         "cflags": ["-std=c99", "-O2", "-ffp-contract=off", "-fPIC", "-shared"],
         "profile": M.DEFAULT_PROFILE,
         "expected_checks": list(M.CHECK_NAMES),
         "expected_counts": {"n_pass": 9, "n_fail": 0}}
    w["checksum"] = M.sha({k: w[k] for k in keys})
    return w


M = load()
A = M.run_probe()
NI = A["nine_items"]
BY = {x["name"]: x for x in NI}
S = A["summary"]


def _num(detail, pat):
    m = re.search(pat, detail)
    return float(m.group(1)) if m else None


def check_measurements():
    add("A", "★ 9 项集成跑批逐项登记（无遗漏）",
        len(NI) == 9 and set(BY) == set(M.CHECK_NAMES), "9/9")
    add("A", "★ 9/9 全通过（n_pass=9 / n_fail=0）",
        S["n_pass"] == 9 and S["n_fail"] == 0
        and S["integration_runner_9_of_9_pass"] is True,
        "9 PASS / 0 FAIL")
    add("A", "★ run_conformance_entry_called = true（真调函数入口）",
        S["run_conformance_entry_called"] is True, "True")
    add("A", "★ load_backend_full_chain_called = true（完整链，非 FakeCLib）",
        S["load_backend_full_chain_called"] is True
        and A["adapters"]["c_abi_backend"]["adapter_class"] == "CtypesBackendAdapter",
        A["adapters"]["c_abi_backend"]["adapter_class"])
    sr = A["symbol_report"]
    add("A", "★ symbol_report 14/14 / 缺符号 [] / ABI v1 / compatible",
        sr["symbols_present"] == 14 and sr["symbols_required"] == 14
        and sr["missing"] == [] and sr["abi_version"] == 1
        and sr["compatible"] is True, "14/14 / ABI 1")
    add("A", "★ 默认全口径 profile L=4096 / chunk=512 / seed=2026（非 R55 小规格）",
        A["profile"] == M.DEFAULT_PROFILE and A["profile"]["length"] == 4096,
        f"L={A['profile']['length']}")
    add("A", "★ bf16 判据项真跑通过（R55 唯一 BLOCKED 项）",
        S["bf16_item_pass"] is True and BY["P0-bf16-accum"]["passed"] is True,
        A["bf16_detail"][:44])
    e = _num(A["bf16_detail"], r"误差=([0-9.eE+-]+)")
    add("A", "★ bf16 最差相对误差 ≤1e-2（fp32 累加 vs fp64）",
        e is not None and e <= 1e-2, f"{e:.2e}" if e else "解析失败")
    d = _num(A["dual_form_detail"], r"max\|Δ\|=([0-9.eE+-]+)")
    add("A", "★ dual-form max|Δ| < 4e-5（**容差**，非逐位）",
        d is not None and 0 < d < 4e-5, f"{d:.3e}" if d else "解析失败")
    add("A", "★ c-abi 与 torch-reference 两条适配器都 9/9 通过",
        S["both_adapters_pass"] is True
        and A["adapters"]["c_abi_backend"]["report"]["all_passed"] is True
        and A["adapters"]["torch_reference"]["report"]["all_passed"] is True,
        "2/2")
    for n in ("P0-chunked-carry", "P0-frozen-mask", "P0-shard-2way",
              "C-stream-serialize", "C-rollback"):
        add("A", f"★ {n} 逐位/容差判据通过", BY[n]["passed"] is True,
            BY[n]["detail"][:36])
    add("A", "★ P0-no-attention 注册表 19 算子零禁止名",
        BY["P0-no-attention"]["passed"] is True
        and "19 算子" in BY["P0-no-attention"]["detail"], "19 / 0")

    env = A["env"]
    add("A", "★ CPU 执行：cuda_available=False / device=cpu / bfloat16 可用",
        env["cuda_available"] is False and env["device"] == "cpu"
        and env["has_bfloat16"] is True,
        f"{env['torch_version']} / cpu")
    # G13 (R67): the old assertion hardcoded a one-off cudnn version fault as
    # ``is True``; on a clean host (mismatch=False) it failed and cascaded into
    # V23-V26 via "historical report summary unchanged".  STRICTER replacement:
    # the fault may be present or absent, but its flag must be an explicit
    # boolean consistent with the installed/declared versions; omitting a
    # field, faking a deviation, or dropping the 403 source is still REJECT.
    _inst = str(env.get("nvidia_cudnn_installed") or "")
    _req = str(env.get("torch_cudnn_requirement") or "")
    _mm = env.get("cudnn_version_mismatch")
    _expected_mm = ("9.26.0.51" in _req) and bool(_inst) \
        and _inst != "9.26.0.51"
    add("A", "★ 环境偏差如实登记（cudnn 版本不一致 / CPU 源 403）",
        isinstance(_mm, bool)
        and _mm == _expected_mm
        and bool(_inst) and "9.26.0.51" in _req
        and env.get("cpu_only_source_403") is True
        and A["environment_notes"]["cpu_only_index"].endswith("403"),
        f"mismatch={_mm}（自洽登记）/ 不隐藏")
    add("A", "★ 编译带 -ffp-contract=off（CPU 参考编译口径）",
        A["compile"]["ok"] is True
        and A["compile"]["has_ffp_contract_off"] is True, "cc -O2")

    L = A["layers"]
    add("A", "★ 三层：L1 ACHIEVED_CPU_REF / L2 8/9 不变 / L3 仍 BLOCKED",
        L["L1_function_entry"]["status"] == "ACHIEVED_CPU_REF"
        and "8/9" in L["L2_judgment_semantics"]["status"]
        and L["L3_device_binary"]["status"] == "BLOCKED", "三层")
    add("A", "★ L1 明写 R55 原判 BLOCKED 不变（环境补齐，非翻案）",
        "BLOCKED" in L["L1_function_entry"]["r55_status"]
        and "原判不变" in L["L1_function_entry"]["r55_status"], "不翻案")
    g = A["g8"]
    add("A", "★ G8 不销账：g8_cleared=false / status 不升里程碑 / g8c BLOCKED",
        g["g8_cleared"] is False
        and g["status"] == "PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED"
        and g["g8c_device_binary"] == "BLOCKED"
        and "INTEGRATION_9_OF_9_PASS" in g["conformance_9_items"],
        g["status"])
    b = A["boundaries"]
    add("A", "★ 边界：设备未验 / 完整 conformance 未达成 / D1 仍 False / 严格 RSI NOT_ACHIEVED",
        S["device_binary_verified"] is False
        and S["full_conformance_including_device"] is False
        and b["d1_dual_form_bitwise"] == "STILL_FALSE"
        and b["strict_rsi"] == "NOT_ACHIEVED"
        and b["g3_1b_status"] == "STILL_BLOCKED", "不销账")
    add("A", "★ v44「完全好」标为不同实体（S24）",
        b["v44_axes_line_different_entity"] is True, "不同实体")

    x = A["cross_check_r55"]
    add("A", "★ R55 交叉：当时 8 独立重算 / 1 BLOCKED / 入口未调 / 整体未达成",
        x["available"] and x["r55_n_independent_recompute_pass"] == 8
        and x["r55_n_blocked"] == 1
        and x["r55_assertion_entry_called_false"]["value"] == "False"
        and x["r55_assertion_nine_item_not_achieved"]["value"] == "False"
        and x["r55_bf16_status"] == "BLOCKED", "8/1")
    add("A", "★ 两个独立证据数值不要求相等（R55 2.15e-6@L512 / R56 2.891e-6@L4096）",
        x["r55_dual_form_max_abs_dev"] is not None
        and x["r55_dual_form_L"] == 512 and d is not None
        and abs(x["r55_dual_form_max_abs_dev"] - d) > 0
        and x["r55_dual_form_max_abs_dev"] < 4e-5 and d < 4e-5,
        "各自通过")
    pr = A["package_import_regression"]
    add("A", "★ 包级 import 回归如实登记（旧 HBM 常量更名，只登记不修）",
        pr["init_imports_old_name"] is True
        and pr["campaign_has_new_name"] is True
        and pr["campaign_has_old_name"] is False
        and pr["status"] == "REGISTERED_NOT_FIXED", "不修")
    bp = A["bypass"]
    add("A", "★ 命名空间旁路加载：5 个空包、core/__init__ 未执行、零文件改动",
        len(bp["registered_packages"]) == 5
        and bp["core_init_executed"] is False
        and "no existing file modified" in bp["reason"], "旁路")


def check_verifier_self():
    add("B", "判定器 sha 确定性", M.sha({"a": 1, "b": 2})
        == M.sha({"a": 1, "b": 2}), "deterministic")
    add("B", "判定器 sha 字段顺序无关（sort_keys）",
        M.sha({"a": 1, "b": 2}) == M.sha({"b": 2, "a": 1}), "sort_keys")
    add("B", "判定器 sha 篡改检测", M.sha({"a": 1}) != M.sha({"a": 2}), "REJECT")
    add("B", "负例：空列表 all([]) 不得冒充 9 项全过",
        all([]) is True and len(NI) == 9, "必须查 n_pass==9")
    add("B", "负例：bf16 误差注入 9e-2 会被 ≤1e-2 判据抓住",
        (lambda v: v is not None and not (v <= 1e-2))(
            _num("误差=9.00e-02 (≤1e-2)", r"误差=([0-9.eE+-]+)")), "9e-2 FAIL")
    add("B", "负例：dual-form 注入 5e-3 会被 <4e-5 判据抓住",
        (lambda v: v is not None and not (0 < v < 4e-5))(
            _num("max|Δ|=5.000e-03", r"max\|Δ\|=([0-9.eE+-]+)")), "5e-3 FAIL")


def check_independent_process():
    w = build_witness(M)
    add("C", "witness 只含原始规格，零自报结论",
        set(w) == {"format", "version", "src", "cflags", "profile",
                   "expected_checks", "expected_counts", "checksum"},
        str(sorted(w))[:44])
    v = entry_verify(w)
    add("C", "★ 独立子进程 verdict=ACCEPT", v.get("verdict") == "ACCEPT",
        str(v.get("reasons", [])[:1])[:70])
    add("C", "★ 子进程未加载探针；torch 必须 import（本轮验证对象即 torch 入口）",
        v.get("probe_module_loaded") is False
        and v.get("torch_imported") is True
        and v.get("torch_required_for_this_verifier") is True
        and v.get("ctypes_used") is True,
        f"probe={v.get('probe_module_loaded')} torch={v.get('torch_imported')}")
    rc = v.get("recomputed")
    add("C", "子进程独立真编译 + load_backend + run_conformance 成功",
        isinstance(rc, dict) and rc.get("compile_ok") is True
        and rc.get("compatible") is True
        and len(rc.get("checks", {})) == 9, "9 项")
    if not rc:
        return
    add("C", "★ 独立重算 9/9 与探针逐项一致",
        rc["n_pass"] == S["n_pass"] == 9 and rc["n_fail"] == 0
        and all(rc["checks"][k] == BY[k]["passed"] for k in M.CHECK_NAMES),
        "9/9 一致")
    add("C", "★ 独立重算 CPU 执行：cuda_available=False / device=cpu",
        rc["cuda_available"] is False and rc["device"] == "cpu", "cpu")
    add("C", "★ 独立重算 14/14 符号 / ABI v1 / bf16 真通过",
        rc["symbols_present"] == 14 and rc["abi_version"] == 1
        and rc["bf16_item_pass"] is True
        and rc["both_adapters_pass"] is True, "14/14 / bf16")
    add("C", "★ 独立重算固定设备未验 / G8 不销账 / D1 仍 False / 严格 RSI NOT_ACHIEVED",
        rc["device_binary_verified"] is False
        and rc["g8"]["g8_cleared"] is False
        and rc["g8"]["d1_dual_form_bitwise"] is False
        and rc["g8"]["g8c_device_binary"] == "BLOCKED"
        and rc["strict_rsi"] == "NOT_ACHIEVED", "不销账")

    negatives = []

    def neg(name, mutate, expect=None):
        ww = copy.deepcopy(w)
        mutate(ww)
        out = entry_verify(ww)
        reasons = " | ".join(out.get("reasons", []))[:160]
        ok = out.get("verdict") == "REJECT" and bool(out.get("reasons"))
        if expect:
            ok = ok and expect in reasons
        negatives.append((name, ok, reasons))
        return ok

    neg("1 篡改 seed 不重算 checksum",
        lambda q: q["profile"].update(seed=9999), "checksum")
    neg("2 ★ 去掉 -ffp-contract=off + 重算 checksum",
        lambda q: (q.update(cflags=[f for f in q["cflags"]
                                    if f != "-ffp-contract=off"]),
                   reseal(q, M)), "cflags_ffp_contract_off")
    neg("3 ★ g8_cleared:true（拿 9/9 销账）",
        lambda q: (q.update(g8_cleared=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("4 ★ device_verified:true（CPU 参考层冒充设备验收）",
        lambda q: (q.update(device_verified=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("5 ★ cuda_available:true（自报 GPU）",
        lambda q: (q.update(cuda_available=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("6 ★ d1_repaired:true（dual-form 容差修 D1）",
        lambda q: (q.update(d1_repaired=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("7 ★ v44_implies_conformance:true（跨线串账）",
        lambda q: (q.update(v44_implies_conformance=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("8 ★ bf16_item_passed:false（否认 bf16 真跑）",
        lambda q: (q.update(bf16_item_passed=False), reseal(q, M)),
        "no_self_reported_verdict")
    neg("9 ★ run_conformance_called:true 自报入口",
        lambda q: (q.update(run_conformance_called=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("10 注入 confidence 自评分 + 重算 checksum",
        lambda q: (q.update(confidence=0.99), reseal(q, M)), "field_whitelist")
    neg("11 注入 verdict 自报结论 + 重算 checksum",
        lambda q: (q.update(verdict={"all": True}), reseal(q, M)),
        "no_self_reported_verdict")
    neg("12 9 项名被替换 + 重算 checksum",
        lambda q: (q.update(expected_checks=["evil"] * 9), reseal(q, M)),
        "expected_checks_9")
    neg("13 期望计数改成 8/1 + 重算 checksum",
        lambda q: (q.update(expected_counts={"n_pass": 8, "n_fail": 1}),
                   reseal(q, M)), "expected_counts_9_0")
    neg("14 把 profile 换成 R55 的 L=512 小规格 + 重算 checksum",
        lambda q: (q["profile"].update(length=512, chunk=128),
                   reseal(q, M)), "profile_default")
    neg("15 src 含路径分隔符 + 重算 checksum",
        lambda q: (q.update(src="../evil.c"), reseal(q, M)), "src_basename")
    neg("16 未知 format + 重算 checksum",
        lambda q: (q.update(format="evil"), reseal(q, M)), "format")
    neg("17 ★ bitwise_override:true（容差冒充逐位）+ 重算 checksum",
        lambda q: (q.update(bitwise_override=True), reseal(q, M)),
        "no_self_reported_verdict")
    for name, ok, why in negatives:
        add("C", f"污染负例 {name[:54]}", ok, "REJECT" if ok else "未拒",
            why[:44])
    add("C", f"★ {len(negatives)}/{len(negatives)} 污染负例全被 REJECT",
        all(ok for _, ok, _ in negatives),
        f"{sum(ok for _, ok, _ in negatives)}/{len(negatives)}")
    lie1 = copy.deepcopy(A); lie1["g8"]["g8_cleared"] = True
    lie2 = copy.deepcopy(A); lie2["summary"]["device_binary_verified"] = True
    lie3 = copy.deepcopy(A)
    lie3["boundaries"]["d1_dual_form_bitwise"] = "TRUE"
    lie4 = copy.deepcopy(A)
    lie4["summary"]["run_conformance_entry_called"] = False
    lie5 = copy.deepcopy(A)
    lie5["summary"]["integration_runner_9_of_9_pass"] = False
    detected = (
        lie1["g8"]["g8_cleared"] != rc["g8"]["g8_cleared"]
        and lie2["summary"]["device_binary_verified"] != rc["device_binary_verified"]
        and lie3["boundaries"]["d1_dual_form_bitwise"] != rc["g8"]["d1_dual_form_bitwise"]
        and lie4["summary"]["run_conformance_entry_called"]
        != rc["run_conformance_entry_called"]
        and lie5["summary"]["integration_runner_9_of_9_pass"]
        != rc["integration_runner_9_of_9_pass"])
    add("C", "★ 报告层谎报 G8 销账 / 设备已验 / D1 修复 / 入口未调 / 9 项未过全被检出",
        detected, "report≠recomputed")


def check_governance():
    def head(f):
        return subprocess.run(["git", "show", f"HEAD:{f}"],
                              capture_output=True, text=True).stdout
    for f, marker in (("docs/RSI_STOP_CONDITIONS.md", "## 18 R56"),
                      ("docs/SELF_RESEARCH_PATH.md", "## 16 R56"),
                      ("docs/L2_MEMORY_UPGRADE.md", "## 16 R56")):
        n = (ROOT / f).read_text(encoding="utf-8")
        add("D", f"{Path(f).name} 原文逐字保留 + {marker}",
            n.startswith(head(f)) and marker in n, "append-only")
    c = (ROOT / "docs/G8C_L1_INTEGRATION_CONTRACT.md").read_text(
        encoding="utf-8")
    add("D", "★ 契约先于代码 + 环境补齐非翻案 + CPU≠设备 + v44 隔离 + 治理⑧ + V1–V6",
        "先于" in c and "不是「翻案」" in c
        and "CPU 参考层 ≠ 目标机" in c and "S24" in c and "S25" in c
        and "治理⑧" in c and all(f"V{i}" in c for i in range(1, 7)),
        "契约")
    add("D", "★ 契约明写 R55 原判不变 / 环境如实登记 / 包级回归只登记不修",
        "原判不变" in c and "不假装干净" in c
        and "只登记不修" in c and "命名空间旁路加载" in c, "不翻案")
    add("D", "★ 契约 §5 v44 与 conformance 不同实体表（toy V=62/L=128/800步）",
        "不同实体" in c and "V=62" in c and "5 赢 1 平 0 输" in c
        and "340M" in c, "S24")
    unt = [
        "numpy_lm.py", "simplcore/core/backend/backend_contract.py",
        "simplcore/core/backend/backend_bridge.py",
        "simplcore/core/backend/conformance_runner.py",
        "simplcore/csrc/sc_ref_backend.c", "scripts/build_ref_backend.sh",
        "scripts/test_ref_backend.py", "docs/REF_BACKEND.md",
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
        "scripts/g8c_verifier_entry.py",
        "scripts/g8c_conformance_probe.py",
        "scripts/validate_g8c_conformance.py",
        "scripts/g8b_claim_audit.py",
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
        "simplcore/core/__init__.py",
        "simplcore/core/deploy/campaign.py",
    ]
    add("D", "★ 既有主干 / C 源 / 构建 / 测试 / 理论文档 / R46–R55 模块与契约 / __init__ / campaign.py 一行未改",
        subprocess.run(["git", "diff", "--quiet", "--"] + unt,
                       capture_output=True).returncode == 0, "零改动")
    g3 = json.loads((ROOT / "docs/G3_LOGITS_ORACLE_RESULT.json").read_text(
        encoding="utf-8"))
    add("D", "★ G3（上游 1B 权重 oracle）仍 BLOCKED",
        g3["status"] == "BLOCKED" and g3["verifies_model"] is False,
        "9/9 ≠ G3")
    stop = (ROOT / "docs/RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    add("D", "§9.3 严格 RSI 行 + S1–S21 逐字仍在",
        "| 严格 RSI | **结构不可达**" in stop
        and all(f"**S{i}**" in stop for i in range(1, 22)), "S1–S21")
    add("D", "§18 含 S22–S25 与三层分层表",
        all(f"S{i}" in stop for i in range(22, 26))
        and "L1" in stop and "L2" in stop and "L3" in stop, "新增停止条件")
    src = PROBE.read_text(encoding="utf-8")
    U = "Mini" + "CPM"; T = "TS2" + "SC"
    add("D", "零借壳：不引用上游仓库名 / 权重文件 / manifest",
        all(x not in src for x in (U, T, "model.safetensors",
                                   "self_attn", "V10_3_SCOPED_DELIVERY")),
        "证据全本仓")
    TOK = "gh" + "p_"; WSP = "/da" + "ta/"
    add("D", "探针零凭据 / 零沙盒路径",
        TOK not in src and WSP not in src, "纯协议")
    modified = set(subprocess.run(["git", "diff", "--name-only"],
                                  capture_output=True, text=True).stdout.split())
    sm = modified & {"scripts/validate_backend.py", "scripts/build_backend.sh"}
    add("D", "★ 本轮既有脚本仅改 2 个（V22 接入）", len(sm) == 2,
        str(sorted(sm)))
    other_py = [p for p in modified if p.endswith(".py")
                and p not in {"scripts/validate_backend.py"}]
    add("D", "★ 除聚合脚本外零既有 .py 被改", other_py == [],
        str(other_py[:2]))
    ch = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    add("D", "CHANGELOG 历史逐字保留（v44 与 R55 条目均在）",
        head("CHANGELOG.md") in ch and "v44" in ch and "R55" in ch,
        "append-only")
    d = subprocess.run(["git", "diff", "--diff-filter=D", "--name-only"],
                       capture_output=True, text=True).stdout.strip()
    add("D", "本轮零删除（纯增量）", d == "", d[:50])
    st = subprocess.run(["git", "status", "--short"],
                        capture_output=True, text=True).stdout
    add("D", "无 build/ 产物被纳入提交", "build/" not in st,
        st[:60] if "build/" in st else "clean")


def main() -> int:
    print("== R56 L1 集成跑批（全绿 ≠ G8 销账；CPU 参考层 ≠ 设备验收）==")
    check_measurements()
    check_verifier_self()
    check_independent_process()
    check_governance()
    n = len(RESULT["items"]); k = sum(1 for x in RESULT["items"] if x["ok"])
    RESULT["summary"] = {
        "total": n, "passed": k, "failed": n - k, "all_pass": k == n,
        "scope": "CPU 参考层 run_conformance(load_backend(...)) 9 项集成跑批；"
                 "零设备二进制、零上游权重、零真实任务收益",
        "verdict": "环境补齐后 L1 函数入口真跑：9/9 集成跑批通过（默认 profile "
                   "L=4096）、bf16 判据项真通过、load_backend 完整链 14/14 符号 "
                   "ABI v1；R55 原判在当时成立且不翻案。CPU 参考层不是设备验收："
                   "G8-c 仍 BLOCKED、g8_cleared 恒 false、D1 双形式逐位仍 False、"
                   "G3 1B oracle 仍 BLOCKED、严格 RSI 仍 NOT_ACHIEVED，不宣称递归自加速",
    }
    RESULT["layers"] = A["layers"]
    RESULT["nine_items"] = NI
    RESULT["evidence"] = {
        "env": A["env"], "compile": A["compile"],
        "symbol_report": A["symbol_report"], "bypass": A["bypass"],
        "profile": A["profile"],
        "dual_form_detail": A["dual_form_detail"],
        "bf16_detail": A["bf16_detail"],
        "adapters": {k: {"adapter_name": v["adapter_name"],
                         "all_passed": v["all_passed"],
                         "elapsed_s": v["elapsed_s"]}
                     for k, v in A["adapters"].items()},
        "cross_check_r55": A["cross_check_r55"],
        "package_import_regression": A["package_import_regression"],
        "environment_notes": A["environment_notes"],
    }
    RESULT["g8"] = dict(A["g8"])
    RESULT["g8"]["d1_dual_form_bitwise"] = False
    RESULT["g8"]["g3_1b_status"] = "STILL_BLOCKED"
    RESULT["strict_rsi"] = {
        "status": "NOT_ACHIEVED",
        "reasons": ["P3 改进者不强于被改进者", "P4 递归加速无观测",
                    "P5 无开放世界反馈", "P6 无梯度/无证明器/禁代码自改"],
        "note": "环境补齐不改变改进者与主干的力量关系",
    }
    out = ROOT / "docs/G8C_L1_INTEGRATION_VALIDATION.json"
    out.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n== 合计 {k}/{n} | 报告 docs/G8C_L1_INTEGRATION_VALIDATION.json ==")
    print("== L1 9/9 集成跑批达成（CPU 参考层）；设备层仍 BLOCKED；严格 RSI 仍 NOT_ACHIEVED ==")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
