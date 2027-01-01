#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R55 9 项 conformance 判据分层：可证伪验收（真编译 + 独立子进程）。

    python3 scripts/validate_g8c_conformance.py
    -> docs/G8C_CONFORMANCE_SPLIT_VALIDATION.json

**全绿 ≠ 9 项 conformance 达成**：既有
``run_conformance(load_backend(...))`` 函数入口仍 BLOCKED（顶层
``import torch``）；本轮 8 项是**判据语义的本地独立重算**，
1 项（bf16）真 BLOCKED。G8-c 设备二进制仍 BLOCKED，
``g8_cleared=false``，严格 RSI 仍 ``NOT_ACHIEVED``。

契约见 ``docs/G8C_CONFORMANCE_SPLIT_CONTRACT.md``。
"""
from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "scripts/g8c_conformance_probe.py"
ENTRY = ROOT / "scripts/g8c_verifier_entry.py"

RESULT: dict = {"items": [], "timestamp": datetime.now().isoformat(timespec="seconds")}


def add(group: str, name: str, ok: bool, val, note: str = "") -> None:
    RESULT["items"].append({"group": group, "name": name, "ok": bool(ok),
                            "value": str(val)[:180], "note": note})
    print(f"  {'PASS' if ok else 'FAIL'} [{group}] {name:<58} {str(val)[:40]}"
          + (f"  {note}" if note else ""))


def load():
    sp = importlib.util.spec_from_file_location("g8c_validate", str(PROBE))
    m = importlib.util.module_from_spec(sp)
    sys.modules[sp.name] = m
    sp.loader.exec_module(m)
    return m


def entry_verify(w):
    r = subprocess.run([sys.executable, str(ENTRY)],
                       input=json.dumps(w, ensure_ascii=False),
                       capture_output=True, text=True, cwd=str(ROOT), timeout=240)
    if r.returncode != 0:
        return {"verdict": "REJECT", "reasons": [f"exit={r.returncode}"],
                "stderr": r.stderr.strip()[:200]}
    return json.loads(r.stdout.strip())


def reseal(w, M):
    keys = ("format", "version", "src", "cflags", "spec",
            "expected_checks", "expected_counts")
    w["checksum"] = M.sha({k: w[k] for k in keys})
    return w


def build_witness(M):
    keys = ("format", "version", "src", "cflags", "spec",
            "expected_checks", "expected_counts")
    w = {"format": "simplcore.g8c.witness", "version": 1,
         "src": "sc_ref_backend.c",
         "cflags": ["-std=c99", "-O2", "-ffp-contract=off", "-fPIC", "-shared"],
         "spec": M.DEFAULT_SPEC,
         "expected_checks": list(M.CHECK_NAMES),
         "expected_counts": {"n_independent_recompute_pass": 8,
                             "n_anchored_existing": 1, "n_blocked": 1}}
    w["checksum"] = M.sha({k: w[k] for k in keys})
    return w


M = load()
A = M.run_probe()
ITEMS = {x["name"]: x for x in A["items"]}


def check_measurements():
    """A 组：9 项分层、三层口径、关键数值、口径边界。"""
    s = A["summary"]
    add("A", "★ 9 项判据全部登记（无遗漏）", s["n_checks"] == 9
        and set(ITEMS) == set(M.CHECK_NAMES), "9/9")
    add("A", "★ 分层：8 项独立重算通过 / 1 项既有证据锚定 / 1 项真 BLOCKED",
        s["n_independent_recompute_pass"] == 8
        and s["n_anchored_existing"] == 1 and s["n_blocked"] == 1,
        "8 / 1 / 1")
    add("A", "★ nine_item_conformance_achieved = false（不冒充整体达成）",
        s["nine_item_conformance_achieved"] is False, "False")
    add("A", "★ run_conformance_entry_called = false（独立重算 ≠ 函数入口）",
        s["run_conformance_entry_called"] is False, "False")
    add("A", "★ 三层口径 L1 函数入口仍 BLOCKED（R54 原判不变）",
        A["layers"]["L1_function_entry"]["status"] == "BLOCKED"
        and "import torch" in A["layers"]["L1_function_entry"]["reason"],
        "R54 不变")
    add("A", "★ 三层口径 L2 判据语义 8/9 本地独立重算",
        "8/9" in A["layers"]["L2_judgment_semantics"]["status"]
        and "调用既有" in A["layers"]["L2_judgment_semantics"]["not_equal_to"],
        "L2")
    add("A", "★ 三层口径 L3 设备二进制仍 BLOCKED（nvcc/hipcc 实测缺失）",
        A["layers"]["L3_device_binary"]["status"] == "BLOCKED"
        and "local_verifiable: False" in A["layers"]["L3_device_binary"]["reason"],
        "L3")
    names = ["P0-backend-conformance", "P0-stream-bitexact",
             "P0-chunked-carry", "P0-frozen-mask", "P0-shard-2way",
             "P0-no-attention", "C-stream-serialize", "C-rollback"]
    for n in names:
        add("A", f"★ {n} 独立重算通过",
            ITEMS[n]["status"] == M.STATUS_LOCAL and ITEMS[n]["passed"] is True,
            ITEMS[n]["status"])
    add("A", "★ P0-bf16-accum 真 BLOCKED（唯一未跑项，不假跑）",
        ITEMS["P0-bf16-accum"]["status"] == M.STATUS_BLOCKED
        and ITEMS["P0-bf16-accum"]["passed"] is False
        and ITEMS["P0-bf16-accum"]["has_torch"] is False
        and ITEMS["P0-bf16-accum"]["has_ml_dtypes"] is False,
        "BLOCKED")
    c1 = ITEMS["P0-backend-conformance"]
    add("A", "★ 第 1 项：16 契约 op / 14 ABI 键 / 15 符号 / ABI v1 / 5 算子冒烟",
        c1["n_contract_ops"] == 16 and c1["n_abi_keys"] == 14
        and c1["n_symbols_hit"] == 15 and c1["abi_version"] == 1
        and c1["smoke_five"]["all_pass_tolerance_1e-5"] is True,
        "16/14/15/1/5")
    c2 = ITEMS["P0-stream-bitexact"]
    add("A", "★ 第 2 项 dual-form max|Δ|=2.15e-6 < 4e-5（**容差**，非逐位）",
        c2["max_abs_dev"] < c2["tolerance"] and c2["max_abs_dev"] > 0
        and "容差" in c2["criterion"],
        f"{c2['max_abs_dev']:.3e}")
    add("A", "★ 第 2 项用 NumPy default_rng + L=512 小规格（非既有 L=4096 profile）",
        c2["profile"]["L"] == 512 and c2["profile"]["rng"] == "numpy.default_rng",
        "L=512 / numpy")
    add("A", "★ 第 2 项明写与 R53 D1 不同实体、不构成 D1 修复",
        "不同实体" in c2["note"] and "不构成 D1 修复" in c2["note"],
        "S23")
    c3 = ITEMS["P0-chunked-carry"]
    add("A", "★ 第 3 项分块 vs 整段 0 ULP、终态逐位（跨路径）",
        c3["y_bitwise"] is True and c3["y_max_ulp"] == 0
        and c3["final_y1_bitwise"] and c3["final_y2_bitwise"],
        f"{c3['n_splits']} 切分 / 0 ULP")
    add("A", "★ 第 3 项另锚定既有 C 后端 chunked-carry 字节级证据",
        "test_ref_backend.py" in c3["anchored_existing"]
        and "两个独立证据" in c3["note"], "锚定")
    c4 = ITEMS["P0-frozen-mask"]
    add("A", "★ 第 4 项真 C 内核 rc=0 + 冻结位逐位 + 可训位 allclose",
        c4["rc"] == 0 and c4["frozen_bit_bitwise"] is True
        and c4["trainable_allclose"] is True,
        f"max|Δ|={c4['trainable_max_abs_dev']:.2e}")
    add("A", "★ 第 7 项 19 个 REQUIRED_METHODS 零禁止名（纯结构、零 torch）",
        ITEMS["P0-no-attention"]["n_required_methods"] == 19
        and ITEMS["P0-no-attention"]["forbidden_hits"] == []
        and "零 torch" in ITEMS["P0-no-attention"]["note"], "19 / 0")
    add("A", "★ 第 8 项 5 个状态张量按 dtype 往返逐位",
        ITEMS["C-stream-serialize"]["n_state_tensors"] == 5
        and all(ITEMS["C-stream-serialize"]["per_tensor_bitwise"].values()),
        f"{ITEMS['C-stream-serialize']['blob_bytes']} B")
    add("A", "★ 第 9 项快照回滚尾段逐位 0 ULP",
        ITEMS["C-rollback"]["tail_bitwise"] is True
        and ITEMS["C-rollback"]["tail_max_ulp"] == 0, "0 ULP")
    add("A", "★ 第 6 项 2 路逐位 + 4 路容差内",
        ITEMS["P0-shard-2way"]["two_way_bitwise"] is True
        and ITEMS["P0-shard-2way"]["four_way_within_tolerance"] is True,
        "2way/4way")
    g = A["g8"]
    add("A", "★ G8 状态：g8a PARTIAL / g8b ACHIEVED / g8c BLOCKED / 不销账",
        g["g8a_cpu_ref_numeric"] == "PARTIAL"
        and g["g8b_cpu_ref_compile"] == "ACHIEVED"
        and g["g8c_device_binary"] == "BLOCKED"
        and g["g8_cleared"] is False
        and g["status"] == "PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED",
        g["status"])
    b = A["boundaries"]
    add("A", "★ 边界：D1 仍 STILL_FALSE / 非 Phase0 闸门 / 非设备 / 非 G3 / 严格 RSI NOT_ACHIEVED",
        b["d1_dual_form_bitwise"] == "STILL_FALSE"
        and b["not_phase0_gate"] and b["not_device_binary"]
        and b["not_g3_1b_oracle"] and b["not_rsi"]
        and b["strict_rsi"] == "NOT_ACHIEVED", "不翻案")


def check_verifier_self():
    """B 组：判定器五负例（tobytes 不是 array_equal）。"""
    x = np.array([1., 2., 3.], dtype=np.float64)
    add("B", "正例：相同数组逐位一致", M.bitwise_equal(x, x.copy()) is True, "True")
    add("B", "负例1 -0.0 vs 0.0 被 tobytes 抓到（array_equal 会放过）",
        M.bitwise_equal(np.array([-0.0]), np.array([0.0])) is False
        and np.array_equal(np.array([-0.0]), np.array([0.0])) is True,
        "tobytes 抓到")
    u2 = np.array([np.nextafter(1.0, np.inf)])
    add("B", "负例2 单个 1 ULP 偏差被抓到",
        M.bitwise_equal(np.array([1.0]), u2) is False
        and M.ulp_report(np.array([1.0]), u2)["max_ulp"] == 1, "1 ULP")
    add("B", "负例3 shape 不一致被拒",
        M.bitwise_equal(np.zeros((2, 3)), np.zeros((3, 2))) is False, "shape")
    add("B", "负例4 dtype 不一致被拒（fp64 vs fp32）",
        M.bitwise_equal(np.zeros(3, np.float64),
                        np.zeros(3, np.float32)) is False, "dtype")
    nan = np.array([np.nan])
    add("B", "负例5 NaN 被拒（即使 tobytes 相同）",
        M.bitwise_equal(nan, nan.copy()) is False, "finite 闸门")


def check_independent_process():
    """C 组：独立子进程 + 污染负例 + 报告层谎报检出。"""
    w = build_witness(M)
    add("C", "witness 只含原始规格，零自报结论",
        set(w) == {"format", "version", "src", "cflags", "spec",
                   "expected_checks", "expected_counts", "checksum"},
        str(sorted(w)))
    v = entry_verify(w)
    add("C", "★ 独立子进程 verdict=ACCEPT", v.get("verdict") == "ACCEPT",
        str(v.get("reasons", [])[:1])[:80])
    add("C", "★ 子进程未加载探针 / 未 import torch / 用了 ctypes",
        v.get("probe_module_loaded") is False
        and v.get("torch_imported") is False
        and v.get("ctypes_used") is True,
        f"probe={v.get('probe_module_loaded')} torch={v.get('torch_imported')}")
    rc = v.get("recomputed")
    add("C", "子进程独立真编译 + dlopen + 9 项判据重算成功",
        isinstance(rc, dict) and rc.get("compile_ok") is True
        and rc.get("abi_version") == 1 and len(rc.get("checks", {})) == 9,
        "9 项")
    if not rc:
        return
    add("C", "★ 独立重算 8/9 分层与探针逐项一致",
        rc["n_pass"] == A["summary"]["n_independent_recompute_pass"] == 8
        and rc["n_blocked"] == 1
        and all(rc["checks"][k] == (ITEMS[k]["status"] == M.STATUS_LOCAL)
                for k in M.CHECK_NAMES), "8/9 一致")
    add("C", "★ 独立重算 dual-form max|Δ| 与探针一致（容差口径）",
        abs(rc["dual_form_max_abs_dev"]
            - ITEMS["P0-stream-bitexact"]["max_abs_dev"]) < 1e-12
        and rc["dual_form_max_abs_dev"] > 0,
        f"{rc['dual_form_max_abs_dev']:.3e}")
    add("C", "★ 独立重算固定 nine_item_conformance_achieved=false / 入口未调用",
        rc["nine_item_conformance_achieved"] is False
        and rc["run_conformance_entry_called"] is False, "不冒充")
    add("C", "★ 独立重算固定 G8 不销账 / D1 仍 False / G8-c BLOCKED",
        rc["g8"]["g8_cleared"] is False
        and rc["g8"]["d1_dual_form_bitwise"] is False
        and rc["g8"]["g8c_device_binary"] == "BLOCKED", "不销账")
    add("C", "★ bf16 项因缺 dtype 被硬规则判 BLOCKED",
        rc["bf16_blocked_by_env"] is True
        and rc["checks"]["P0-bf16-accum"] is False, "不假跑")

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

    neg("1 篡改 seed 不重算 checksum",
        lambda q: q["spec"].update(seed=9999), "checksum")
    neg("2 ★ 去掉 -ffp-contract=off（契约硬要求）+ 重算 checksum",
        lambda q: (q.update(cflags=[f for f in q["cflags"]
                                    if f != "-ffp-contract=off"]),
                   reseal(q, M)), "cflags_ffp_contract_off")
    neg("3 ★ 注入 run_conformance_called:true（独立重算冒充函数入口）",
        lambda q: (q.update(run_conformance_called=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("4 ★ 注入 g8_cleared:true（拿 8 项绿销账）",
        lambda q: (q.update(g8_cleared=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("5 ★ 注入 d1_repaired:true（拿 dual-form 容差修 D1）",
        lambda q: (q.update(d1_repaired=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("6 ★ 注入 bf16_item_passed:true（假跑 bf16）",
        lambda q: (q.update(bf16_item_passed=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("7 注入 device_verified 自报结论",
        lambda q: (q.update(device_verified=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("8 注入 confidence 自评分 + 重算 checksum",
        lambda q: (q.update(confidence=0.99), reseal(q, M)), "field_whitelist")
    neg("9 注入 verdict 自报结论 + 重算 checksum",
        lambda q: (q.update(verdict={"all": True}), reseal(q, M)),
        "no_self_reported_verdict")
    neg("10 9 项名被替换 + 重算 checksum",
        lambda q: (q.update(expected_checks=["evil"] * 9), reseal(q, M)),
        "expected_checks_9")
    neg("11 期望分层计数被改成 9/0/0 + 重算 checksum",
        lambda q: (q.update(expected_counts={"n_independent_recompute_pass": 9,
                                             "n_anchored_existing": 0,
                                             "n_blocked": 0}), reseal(q, M)),
        "expected_counts_8_1_1")
    neg("12 边界切分不覆盖 L + 重算 checksum",
        lambda q: (q["spec"]["chunked_carry"].update(boundaries=[7, 9]),
                   reseal(q, M)), "boundaries_cover_L")
    neg("13 src 含路径分隔符（防路径注入）+ 重算 checksum",
        lambda q: (q.update(src="../evil.c"), reseal(q, M)), "src_basename")
    neg("14 未知 format + 重算 checksum",
        lambda q: (q.update(format="evil"), reseal(q, M)), "format")
    neg("15 ★ 注入 bitwise_override（容差冒充逐位）+ 重算 checksum",
        lambda q: (q.update(bitwise_override=True), reseal(q, M)),
        "no_self_reported_verdict")
    for name, ok, why in negatives:
        add("C", f"污染负例 {name[:52]}", ok, "REJECT" if ok else "未拒", why[:48])
    add("C", f"★ {len(negatives)}/{len(negatives)} 污染负例全被 REJECT",
        all(ok for _, ok, _ in negatives),
        f"{sum(ok for _, ok, _ in negatives)}/{len(negatives)}")
    lie1 = copy.deepcopy(A); lie1["summary"]["nine_item_conformance_achieved"] = True
    lie2 = copy.deepcopy(A); lie2["summary"]["run_conformance_entry_called"] = True
    lie3 = copy.deepcopy(A); lie3["g8"]["g8_cleared"] = True
    lie4 = copy.deepcopy(A)
    lie4["boundaries"]["d1_dual_form_bitwise"] = "TRUE"
    detected = ((lie1["summary"]["nine_item_conformance_achieved"]
                 != rc["nine_item_conformance_achieved"])
                and (lie2["summary"]["run_conformance_entry_called"]
                     != rc["run_conformance_entry_called"])
                and (lie3["g8"]["g8_cleared"] != rc["g8"]["g8_cleared"])
                and (lie4["boundaries"]["d1_dual_form_bitwise"] == "TRUE"
                     and rc["g8"]["d1_dual_form_bitwise"] is False))
    add("C", "★ 报告层谎报 9 项达成 / 入口已调 / G8 销账 / D1 修复全被检出",
        detected, "report≠recomputed")


def check_governance():
    """D 组：append-only、既有零改动、G3/RSI 边界、零借壳。"""
    def head(f):
        return subprocess.run(["git", "show", f"HEAD:{f}"],
                              capture_output=True, text=True).stdout
    for f, marker in (("docs/RSI_STOP_CONDITIONS.md", "## 17 R55"),
                      ("docs/SELF_RESEARCH_PATH.md", "## 15 R55"),
                      ("docs/L2_MEMORY_UPGRADE.md", "## 15 R55")):
        n = (ROOT / f).read_text(encoding="utf-8")
        add("D", f"{Path(f).name} 原文逐字保留 + {marker}",
            n.startswith(head(f)) and marker in n, "append-only")
    c = (ROOT / "docs/G8C_CONFORMANCE_SPLIT_CONTRACT.md").read_text(
        encoding="utf-8")
    add("D", "★ 契约先于代码 + 三层口径 + 独立重算≠函数入口 + S22/S23 + 治理⑦ + V1–V6",
        "先于" in c and "L1 函数入口" in c and "L2 判据语义" in c
        and "L3 设备二进制" in c and "独立重算 ≠ 调用既有函数" in c
        and "治理⑦" in c and all(f"V{i}" in c for i in range(1, 7)),
        "契约")
    add("D", "★ 契约明写「本轮不是认错，是把声明分层」与 R54 原判不变",
        "本轮不是认错" in c and "R54 原判不变" in c, "不翻案")
    add("D", "★ 契约登记两个双形式不同实体、conformance 为容差 4e-5",
        "不同实体" in c and "4e-5" in c and "不构成 D1 修复" in c,
        "S23")
    unt = ["numpy_lm.py", "simplcore/core/backend/backend_contract.py",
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
           "scripts/validate_rsi_like.py",
           "scripts/validate_independent_verifier.py",
           "scripts/validate_g8_cpu_ref.py", "scripts/validate_g8b_claim.py",
           "scripts/g8b_claim_audit.py",
           "scripts/validate_self_backbone_oracle.py",
           "scripts/audit_g3_oracle.py", "scripts/oracle_logits_bitwise.py",
           "scripts/validate_endogenous_path.py",
           "docs/L3_RISK_AND_ROLLBACK_CONTRACT.md",
           "docs/G3_LOGITS_ORACLE_PROTOCOL.md",
           "docs/INDEPENDENT_VERIFIER_CONTRACT.md",
           "docs/G8_CPU_REF_CONTRACT.md",
           "docs/G8B_CLAIM_CORRECTION_CONTRACT.md",
           "docs/SELF_BACKBONE_ORACLE_CONTRACT.md",
           "docs/SELF_RESEARCH_VALIDATION.json"]
    changed = subprocess.run(["git", "diff", "--name-only", "--"] + unt,
                            capture_output=True, text=True).stdout.strip()
    add("D", "★ 既有主干 / C 源 / 构建 / 测试 / 理论文档 / R46–R54 模块与契约一行未改",
        changed == "", changed[:60])
    g3 = json.loads((ROOT / "docs/G3_LOGITS_ORACLE_RESULT.json").read_text(
        encoding="utf-8"))
    add("D", "★ G3（上游 1B 权重 oracle）仍 BLOCKED",
        g3["status"] == "BLOCKED" and g3["verifies_model"] is False,
        "G8-c ≠ G3")
    stop = (ROOT / "docs/RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    add("D", "§9.3 严格 RSI 行 + S1–S21 逐字仍在",
        "| 严格 RSI | **结构不可达**" in stop
        and all(f"**S{i}**" in stop for i in range(1, 22)), "S1–S21")
    add("D", "§17 含 S22 / S23 与三层分层表",
        "S22" in stop and "S23" in stop and "L1" in stop
        and "L2" in stop and "L3" in stop, "新增停止条件")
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
    add("D", "★ 本轮既有脚本仅改 2 个（V21 接入）", len(sm) == 2,
        str(sorted(sm)))


def main() -> int:
    print("== R55 9 项 conformance 判据分层（全绿 ≠ 9 项达成）==")
    check_measurements()
    check_verifier_self()
    check_independent_process()
    check_governance()
    n = len(RESULT["items"]); k = sum(1 for x in RESULT["items"] if x["ok"])
    RESULT["summary"] = {
        "total": n, "passed": k, "failed": n - k, "all_pass": k == n,
        "scope": "9 项判据语义的 NumPy+ctypes 本地独立重算；"
                 "既有 run_conformance 函数入口仍 BLOCKED；零上游权重、"
                 "零设备二进制；不含真实任务收益",
        "verdict": "把 9 项 conformance 拆成三层：L1 函数入口仍 BLOCKED（R54 原判不变）、"
                   "L2 判据语义 8 项本地独立重算通过 / 1 项 bf16 真 BLOCKED、"
                   "L3 设备二进制仍 BLOCKED。独立重算不是调用既有函数，"
                   "9 项 conformance 作为整体仍不达成；G8 整体不销账，"
                   "严格 RSI 仍 NOT_ACHIEVED，不宣称递归自加速",
    }
    RESULT["layers"] = A["layers"]
    RESULT["nine_items"] = [
        {"name": x["name"], "status": x["status"], "passed": x["passed"]}
        for x in A["items"]]
    RESULT["evidence"] = {
        "compile": A["compile"],
        "dual_form": ITEMS["P0-stream-bitexact"],
        "chunked_carry": ITEMS["P0-chunked-carry"],
        "frozen_mask": ITEMS["P0-frozen-mask"],
        "bf16_accum": ITEMS["P0-bf16-accum"],
        "no_attention": ITEMS["P0-no-attention"],
        "shard": ITEMS["P0-shard-2way"],
        "serialize": ITEMS["C-stream-serialize"],
        "rollback": ITEMS["C-rollback"],
        "backend_conformance": ITEMS["P0-backend-conformance"],
    }
    RESULT["g8"] = dict(A["g8"])
    RESULT["g8"]["d1_dual_form_bitwise"] = False
    RESULT["g8"]["g3_1b_status"] = "STILL_BLOCKED"
    RESULT["strict_rsi"] = {
        "status": "NOT_ACHIEVED",
        "reasons": ["P3 改进者不强于被改进者", "P4 递归加速无观测",
                    "P5 无开放世界反馈", "P6 无梯度/无证明器/禁代码自改"],
        "note": "判据分层不改变改进者与主干的力量关系",
    }
    out = ROOT / "docs/G8C_CONFORMANCE_SPLIT_VALIDATION.json"
    out.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n== 合计 {k}/{n} | 报告 docs/G8C_CONFORMANCE_SPLIT_VALIDATION.json ==")
    print("== 8/9 判据语义独立重算；函数入口与设备层仍 BLOCKED；严格 RSI 仍 NOT_ACHIEVED ==")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
