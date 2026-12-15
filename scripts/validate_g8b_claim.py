#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R54 G8-b 声明纠偏：可证伪验收（真编译 + 真 dlopen + 独立子进程）。

    python3 scripts/validate_g8b_claim.py
    -> docs/G8B_CLAIM_CORRECTION_VALIDATION.json

**全绿 ≠ G8 销账**：G8-b 纠偏为 ACHIEVED（既有证据），
但 D1 逐位仍不成立、G8-c / 9 项 conformance 仍 BLOCKED，
``g8_cleared=false``。契约见
``docs/G8B_CLAIM_CORRECTION_CONTRACT.md``。

**本轮不新增能力**，只做声明纠偏与既有证据锚定。
严格 RSI 仍 ``NOT_ACHIEVED``。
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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "scripts/g8b_claim_audit.py"
ENTRY = ROOT / "scripts/g8b_verifier_entry.py"

RESULT: dict = {"items": [], "timestamp": datetime.now().isoformat(timespec="seconds")}


def add(group: str, name: str, ok: bool, val, note: str = "") -> None:
    RESULT["items"].append({"group": group, "name": name, "ok": bool(ok),
                            "value": str(val)[:180], "note": note})
    print(f"  {'PASS' if ok else 'FAIL'} [{group}] {name:<56} {str(val)[:40]}"
          + (f"  {note}" if note else ""))


def load():
    sp = importlib.util.spec_from_file_location("g8b_audit_v", str(AUDIT))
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
    keys = ("format", "version", "src", "cflags", "expected_abi_version",
            "expected_symbols", "smoke_ops")
    w["checksum"] = M.sha({k: w[k] for k in keys})
    return w


def build_witness(M):
    d = {"format": "simplcore.g8b.witness", "version": 1,
         "src": "sc_ref_backend.c", "cflags": list(M.CFLAGS),
         "expected_abi_version": 1, "expected_symbols": list(M.SYMBOLS),
         "smoke_ops": list(M.SMOKE_OPS)}
    d["checksum"] = M.sha({k: d[k] for k in
                           ("format", "version", "src", "cflags",
                            "expected_abi_version", "expected_symbols",
                            "smoke_ops")})
    return d


M = load()
A = M.run_audit()


def check_anchored():
    """A 组：既有证据锚定 + 真编译/dlopen/16 项自测（含认账）。"""
    c = A["compile"]; d = A["dlopen"]; s = A["smoke_five"]; t = A["ref_tests_16"]
    add("A", "★ R53 用的路径 csrc/sc_ref_backend.c 确实不存在（错在哪）",
        (ROOT / "csrc/sc_ref_backend.c").exists() is False, "错误路径")
    add("A", "★ 真实 C 源 simplcore/csrc/sc_ref_backend.c 一直存在",
        (ROOT / "simplcore/csrc/sc_ref_backend.c").exists()
        and c["src_size_bytes"] > 20000, f"{c['src_size_bytes']} B")
    add("A", "★ docs/REF_BACKEND.md 原文就写的正确路径",
        A["anchored_evidence"]["REF_BACKEND_path_declares"][
            "simplcore/csrc/sc_ref_backend.c"] is True, "R53 读了却没核对")
    add("A", "★ build_backend.sh cpu 分支原文含 -ffp-contract=off + 正确路径",
        all(A["anchored_evidence"]["build_backend_sh"].values()), "每轮真编译")
    add("A", "★ build_ref_backend.sh 原文含 -ffp-contract=off / -fvisibility=hidden",
        all(A["anchored_evidence"]["build_ref_backend_sh"].values()), "既有构建")
    add("A", "★ validate_backend.py V1/V2/V3 docstring 原文即 G8-b 三项",
        all(A["anchored_evidence"]["validate_backend_V1V2V3"].values()),
        "V1 编译 / V2 14 符号 / V3 5 算子")
    add("A", "★ 4 个既有脚本全部存在（不是待补的缺件）",
        all(A["anchored_evidence"]["existing_scripts_present"].values()),
        str(A["anchored_evidence"]["existing_scripts_present"]))
    add("A", "本轮真编译 OK 且 -ffp-contract=off 在命令里",
        c["ok"] and c["has_ffp_contract_off"], f"{c['so_size_bytes']} B .so")
    add("A", "★ dlopen ABI v1 + 14/14 设备内核符号全命中",
        d["abi_version"] == 1 and d["n_symbols_hit"] == 14
        and not d["missing"], f"ABI={d['abi_version']} {d['n_symbols_hit']}/14")
    add("A", "★ 5 算子真 ctypes 数值冒烟全过（容差 1e-5）",
        s["all_pass_tolerance_1e-5"] is True,
        f"max|Δ|={max(s['max_abs_dev'].values()):.2e}")
    add("A", "★ 既有 test_ref_backend.py 17/17 全 PASS（1 ABI 版本 + 16 项数值）",
        t["returncode"] == 0 and t["n_pass"] == 17 and t["n_fail"] == 0,
        f"{t['n_pass']} PASS / {t['n_fail']} FAIL")
    add("A", "★ 16 项数值覆盖全 14 ABI 键（不止 R53 说的 5 个）",
        t["n_pass"] >= 17 and t["has_chunked_carry_bitwise"]
        and t["has_frozen_bitwise"], "含 chunked-carry + 冻结位")
    add("A", "★ chunked-carry 字节级一致 / 冻结位逐位=True 两项硬检查在 16 项里",
        t["has_chunked_carry_bitwise"] is True
        and t["has_frozen_bitwise"] is True, "逐位项")
    add("A", "★ 16 项数值绝大多数是容差 worst_rel ~1e-7（如实标注，不冒充逐位）",
        t["criterion_is_tolerance"] is True
        and t["worst_rel_max"] is not None and t["worst_rel_max"] < 1e-5,
        f"worst_rel_max={t['worst_rel_max']:.2e}")
    cc = A["claim_correction"]
    add("A", "★ R53 V19 存在「错误路径假阴性」且当时 ok=True",
        len(cc["r53_v19_false_negative_assertions"]) >= 1
        and all(x["ok"] for x in cc["r53_v19_false_negative_assertions"]),
        cc["r53_g8b_field"])
    add("A", "★ R53 报告保持不改，冲突以 §16 显式登记而非抹除",
        cc["r53_report_unchanged"] is True
        and "作废" in cc["resolution"] and "append-only" in cc["resolution"],
        "冲突消解决议")
    add("A", "★ 5 份文档曾写过错误路径（全部定位登记）",
        all(v > 0 for v in cc["docs_mentioning_wrong_path"].values()),
        str(cc["docs_mentioning_wrong_path"]))
    u = A["uncovered"]
    add("A", "★ 9 项 conformance / load_backend 完整链仍 BLOCKED（真：import torch）",
        u["conformance_import_torch"] is True
        and u["load_backend_import_torch"] is True
        and u["conformance_9_items"] == "BLOCKED"
        and u["load_backend_full_chain"] == "BLOCKED", "不假跑")
    add("A", "★ G8-c 设备二进制仍 BLOCKED；-ffp-contract=off 仅限 CPU 参考编译",
        u["g8c_device_binary"] == "BLOCKED"
        and "nvcc" in u["ffp_contract_off_scope"], "须目标机")
    add("A", "★ D1 双形式逐位仍 STILL_FALSE（16 项自测不修复它）",
        u["d1_dual_form_bitwise"] == "STILL_FALSE"
        and "不同实体" in u["d1_reason"], "不拿编译层绿修 D1")
    add("A", "★ G8 纠偏：g8b=ACHIEVED、g8a=PARTIAL、g8c=BLOCKED、g8_cleared=false",
        A["g8"]["g8b_cpu_ref_compile"] == "ACHIEVED"
        and A["g8"]["g8a_cpu_ref_numeric"] == "PARTIAL"
        and A["g8"]["g8c_device_binary"] == "BLOCKED"
        and A["g8"]["g8_cleared"] is False
        and A["g8"]["status"] == "PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED",
        A["g8"]["status"])
    add("A", "★ 明写本轮不新增能力（g8b_basis=既有证据）",
        "非本轮新增能力" in A["g8"]["g8b_basis"]
        and A["boundaries"]["not_new_capability"] is True, "声明纠偏")


def check_verifier_self():
    """B 组：判定器五负例（tobytes 不是 array_equal）。"""
    def bits(a, b):
        a = np.ascontiguousarray(a); b = np.ascontiguousarray(b)
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            return False
        return a.tobytes() == b.tobytes()
    x = np.array([1., 2., 3.], dtype=np.float64)
    add("B", "正例：相同数组逐位一致", bits(x, x.copy()) is True, "True")
    add("B", "负例1 -0.0 vs 0.0 被 tobytes 抓到（array_equal 会放过）",
        bits(np.array([-0.0]), np.array([0.0])) is False
        and np.array_equal(np.array([-0.0]), np.array([0.0])) is True,
        "tobytes 抓到")
    u2 = np.array([np.nextafter(1.0, np.inf)])
    add("B", "负例2 单个 1 ULP 偏差被抓到",
        bits(np.array([1.0]), u2) is False, "1 ULP")
    add("B", "负例3 shape 不一致被拒",
        bits(np.zeros((2, 3)), np.zeros((3, 2))) is False, "shape")
    add("B", "负例4 dtype 不一致被拒（fp64 vs fp32）",
        bits(np.zeros(3, np.float64), np.zeros(3, np.float32)) is False, "dtype")
    nan = np.array([np.nan])
    add("B", "负例5 NaN 被拒（即使 tobytes 相同）",
        bits(nan, nan.copy()) is False, "finite 闸门")


def check_independent_process():
    """C 组：独立子进程 + 污染负例 + 报告层谎报检出。"""
    w = build_witness(M)
    add("C", "witness 只含原始输入，零自报结论",
        set(w) == {"format", "version", "src", "cflags",
                   "expected_abi_version", "expected_symbols", "smoke_ops",
                   "checksum"}, str(sorted(w)))
    v = entry_verify(w)
    add("C", "★ 独立子进程 verdict=ACCEPT", v.get("verdict") == "ACCEPT",
        str(v.get("reasons", [])[:1])[:80])
    add("C", "★ 子进程未加载被验证的审计模块",
        v.get("audit_module_loaded") is False
        and v.get("ctypes_used") is True,
        f"audit={v.get('audit_module_loaded')} ctypes={v.get('ctypes_used')}")
    rc = v.get("recomputed")
    add("C", "子进程独立真编译 + dlopen + 5 算子冒烟成功",
        isinstance(rc, dict) and rc.get("compile_ok") is True
        and rc.get("abi_version") == 1 and rc.get("n_symbols_hit") == 14,
        "四项")
    if not rc:
        return
    add("C", "★ 独立重算 ABI/14 符号与审计模块一致",
        rc["abi_version"] == A["dlopen"]["abi_version"]
        and rc["n_symbols_hit"] == A["dlopen"]["n_symbols_hit"], "1 / 14")
    add("C", "★ 独立重算 5 算子容差冒烟同为通过（非逐位口径）",
        rc["smoke_all_pass_tolerance"] is True
        and "容差" in rc["criterion"], "max|Δ|<1e-5")
    add("C", "★ 独立重算固定 g8_cleared=false / D1 仍 False",
        rc["g8"]["g8_cleared"] is False
        and rc["g8"]["d1_dual_form_bitwise"] is False
        and rc["g8"]["status"] == "PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED",
        "绿≠销账")

    negatives = []

    def neg(name, mutate, expect=None):
        ww = copy.deepcopy(w)
        mutate(ww)
        out = entry_verify(ww)
        reasons = " | ".join(out.get("reasons", []))[:140]
        ok = out.get("verdict") == "REJECT" and bool(out.get("reasons"))
        if expect:
            ok = ok and expect in reasons
        negatives.append((name, ok, reasons))
        return ok

    neg("1 篡改 src basename 不重算 checksum",
        lambda q: q.update(src="evil.c"), "checksum")
    neg("2 ★ 去掉 -ffp-contract=off（契约硬要求）+ 重算 checksum",
        lambda q: (q.update(cflags=[f for f in q["cflags"]
                                    if f != "-ffp-contract=off"]),
                   reseal(q, M)), "cflags_ffp_contract_off")
    neg("3 ★ 注入 g8_cleared:true（拿编译层绿销账）",
        lambda q: (q.update(g8_cleared=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("4 ★ 注入 d1_repaired:true（拿 16 项绿修 D1）",
        lambda q: (q.update(d1_repaired=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("5 注入 device_verified 自报结论",
        lambda q: (q.update(device_verified=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("6 注入 confidence 自评分 + 重算 checksum",
        lambda q: (q.update(confidence=0.99), reseal(q, M)), "field_whitelist")
    neg("7 注入 verdict 自报结论 + 重算 checksum",
        lambda q: (q.update(verdict={"all": True}), reseal(q, M)),
        "no_self_reported_verdict")
    neg("8 符号清单改成 13 个 + 重算 checksum",
        lambda q: (q.update(expected_symbols=q["expected_symbols"][:13]),
                   reseal(q, M)), "symbols_14")
    neg("9 5 算子清单被替换 + 重算 checksum",
        lambda q: (q.update(smoke_ops=["evil"]), reseal(q, M)),
        "smoke_ops_whitelist")
    neg("10 src 含路径分隔符（防路径注入）+ 重算 checksum",
        lambda q: (q.update(src="../evil.c"), reseal(q, M)), "src_basename")
    neg("11 未知 format + 重算 checksum",
        lambda q: (q.update(format="evil"), reseal(q, M)), "format")
    neg("12 ★ 注入 bitwise_override（容差冒充逐位）+ 重算 checksum",
        lambda q: (q.update(bitwise_override=True), reseal(q, M)),
        "no_self_reported_verdict")
    for name, ok, why in negatives:
        add("C", f"污染负例 {name[:50]}", ok, "REJECT" if ok else "未拒", why[:48])
    add("C", f"★ {len(negatives)}/{len(negatives)} 污染负例全被 REJECT",
        all(ok for _, ok, _ in negatives),
        f"{sum(ok for _, ok, _ in negatives)}/{len(negatives)}")
    lie1 = copy.deepcopy(A); lie1["g8"]["g8_cleared"] = True
    lie2 = copy.deepcopy(A); lie2["g8"]["status"] = "ACHIEVED"
    lie3 = copy.deepcopy(A)
    lie3["uncovered"]["d1_dual_form_bitwise"] = "TRUE"
    detected = ((lie1["g8"]["g8_cleared"] != rc["g8"]["g8_cleared"])
                and (lie2["g8"]["status"] != rc["g8"]["status"])
                and (lie3["uncovered"]["d1_dual_form_bitwise"] == "TRUE"
                     and rc["g8"]["d1_dual_form_bitwise"] is False))
    add("C", "★ 报告层谎报 G8 销账 / ACHIEVED / D1 已修复全被检出",
        detected, "report≠recomputed")


def check_governance():
    """D 组：append-only、既有文件零改动、G3/RSI 边界、零借壳。"""
    def head(f):
        return subprocess.run(["git", "show", f"HEAD:{f}"],
                              capture_output=True, text=True).stdout
    for f, marker in (("docs/RSI_STOP_CONDITIONS.md", "## 16 R54"),
                      ("docs/SELF_RESEARCH_PATH.md", "## 14 R54"),
                      ("docs/L2_MEMORY_UPGRADE.md", "## 14 R54")):
        n = (ROOT / f).read_text(encoding="utf-8")
        add("D", f"{Path(f).name} 原文逐字保留 + {marker}",
            n.startswith(head(f)) and marker in n,
            "append-only")
    c = (ROOT / "docs/G8B_CLAIM_CORRECTION_CONTRACT.md").read_text(
        encoding="utf-8")
    add("D", "★ 契约先于代码 + 认账双根因 + 口径边界 + 治理⑥ + V1–V6",
        "先于" in c and "根因一" in c and "根因二" in c
        and "不构成 D1 修复" in c and "治理⑥" in c
        and all(f"V{i}" in c for i in range(1, 7)), "契约")
    add("D", "★ 契约明写「不改 R53 脚本与报告 / 冲突显式登记」",
        "不改 R53 的任何脚本与报告" in c and "冲突消解决议" in c,
        "append-only")
    add("D", "★ 契约登记 claim_registry「声明体系互相打架」原则",
        "声明体系互相打架" in c, "自查依据")
    unt = ["numpy_lm.py", "simplcore/core/backend/backend_contract.py",
           "simplcore/core/backend/backend_bridge.py",
           "simplcore/core/backend/conformance_runner.py",
           "simplcore/csrc/sc_ref_backend.c",
           "scripts/build_ref_backend.sh", "scripts/test_ref_backend.py",
           "simplcore/core/arch/sgc.py", "simplcore/core/memory/smm.py",
           "docs/REF_BACKEND.md", "docs/SMM_SGC_SELF_EVOLUTION.md",
           "paper/reports/SMM_SGC_FUSION_THEORY.md",
           "paper/reports/创世级架构路线图.md",
           "paper/reports/claim_registry.md",
           "paper/reports/GOVERNANCE_SUMMARY.md",
           "paper/reports/ARCH_FINAL_REPORT.md",
           "simplcore/core/memory/rsi_like_improver.py",
           "simplcore/core/memory/independent_verifier.py",
           "simplcore/core/memory/self_backbone_oracle.py",
           "simplcore/core/memory/g8_cpu_ref_probe.py",
           "simplcore/core/memory/endogenous_probe.py",
           "scripts/g8_verifier_entry.py",
           "scripts/oracle_verifier_entry.py",
           "scripts/validate_g8_cpu_ref.py",
           "scripts/validate_self_backbone_oracle.py",
           "docs/G8_CPU_REF_CONTRACT.md",
           "docs/SELF_BACKBONE_ORACLE_CONTRACT.md",
           "docs/SELF_RESEARCH_VALIDATION.json"]
    changed = subprocess.run(["git", "diff", "--name-only", "--"] + unt,
                            capture_output=True, text=True).stdout.strip()
    add("D", "★ 既有主干 / C 源 / 构建 / 测试 / R49–R53 模块与契约一行未改",
        changed == "", changed[:60])
    # V18/V19 在主链里会重跑并刷新两份报告的 timestamp；静态未改不适用，
    # 改为结论字段逐字保持 —— 且 R53 的历史错误值必须原样保留（不抹除冲突）。
    r53 = json.loads((ROOT / "docs/G8_CPU_REF_VALIDATION.json").read_text(
        encoding="utf-8"))
    r52 = json.loads((ROOT / "docs/SELF_BACKBONE_ORACLE_VALIDATION.json").read_text(
        encoding="utf-8"))
    add("D", "★ R53/R52 报告重跑仅刷新时间戳：结论逐字保持、历史错误值未抹除",
        r53["summary"]["all_pass"] is True
        and r53["g8"]["g8b_cpu_ref_compile"] == "BLOCKED"
        and r53["g8"]["g8_cleared"] is False
        and r53["strict_rsi"]["status"] == "NOT_ACHIEVED"
        and r52["summary"]["all_pass"] is True
        and r52["m3"]["e3b_dual_form_bitwise"] is False
        and r52["strict_rsi"]["status"] == "NOT_ACHIEVED",
        "冲突显式保留")
    g3 = json.loads((ROOT / "docs/G3_LOGITS_ORACLE_RESULT.json").read_text(
        encoding="utf-8"))
    add("D", "★ G3（上游 1B 权重 oracle）仍 BLOCKED",
        g3["status"] == "BLOCKED" and g3["verifies_model"] is False,
        "G8-b ≠ G3")
    stop = (ROOT / "docs/RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    add("D", "§9.3 严格 RSI 行 + S1–S19 逐字仍在",
        "| 严格 RSI | **结构不可达**" in stop
        and all(f"**S{i}**" in stop for i in range(1, 20)), "S1–S19")
    add("D", "§16 含 S20 / S21 与 G8-b 作废声明",
        "S20" in stop and "S21" in stop and "作废" in stop, "新增停止条件")
    src = AUDIT.read_text(encoding="utf-8")
    U = "Mini" + "CPM"; T = "TS2" + "SC"
    add("D", "零借壳：不引用上游仓库名 / 权重文件 / manifest",
        all(x not in src for x in (U, T, "model.safetensors",
                                   "self_attn", "V10_3_SCOPED_DELIVERY")),
        "证据全本仓")
    TOK = "gh" + "p_"; WSP = "/da" + "ta/"
    add("D", "审计模块零凭据 / 零沙盒路径",
        TOK not in src and WSP not in src, "纯协议")
    modified = set(subprocess.run(["git", "diff", "--name-only"],
                                  capture_output=True, text=True).stdout.split())
    sm = modified & {"scripts/validate_backend.py", "scripts/build_backend.sh"}
    add("D", "★ 本轮既有脚本仅改 2 个（V20 接入）", len(sm) == 2,
        str(sorted(sm)))


def main() -> int:
    print("== R54 G8-b 声明纠偏（全绿 ≠ G8 销账；本轮不新增能力）==")
    check_anchored()
    check_verifier_self()
    check_independent_process()
    check_governance()
    n = len(RESULT["items"]); k = sum(1 for x in RESULT["items"] if x["ok"])
    RESULT["summary"] = {
        "total": n, "passed": k, "failed": n - k, "all_pass": k == n,
        "scope": "声明纠偏 + 既有证据锚定；真编译/dlopen/16 项自测均为本仓既有能力，"
                 "不新增里程碑；零上游权重、零设备二进制、不含真实任务收益",
        "verdict": "R53 把 G8-b 判 BLOCKED 是路径写错 + 未读既有证据；"
                   "本审计不是 RSI，纠偏 G8-b 为 ACHIEVED（既有），"
                   "但 G8-c / 9 项 conformance 仍 BLOCKED、D1 逐位仍不成立、"
                   "G8 整体不销账；严格 RSI 仍 NOT_ACHIEVED，不宣称递归自加速",
    }
    RESULT["claim_correction"] = A["claim_correction"]
    RESULT["g8"] = dict(A["g8"])
    RESULT["g8"]["conformance_9_items"] = "BLOCKED"
    RESULT["g8"]["load_backend_full_chain"] = "BLOCKED"
    RESULT["g8"]["d1_dual_form_bitwise"] = False
    RESULT["g8"]["g3_1b_status"] = "STILL_BLOCKED"
    RESULT["evidence"] = {
        "compile": A["compile"], "dlopen": A["dlopen"],
        "smoke_five": A["smoke_five"],
        "ref_tests_16_pass": A["ref_tests_16"]["n_pass"],
        "ref_tests_16_fail": A["ref_tests_16"]["n_fail"],
        "chunked_carry_bitwise_in_c": A["ref_tests_16"]["has_chunked_carry_bitwise"],
        "frozen_bitwise_in_c": A["ref_tests_16"]["has_frozen_bitwise"],
        "worst_rel_max": A["ref_tests_16"]["worst_rel_max"],
        "criterion_is_tolerance": True,
    }
    RESULT["uncovered"] = A["uncovered"]
    RESULT["strict_rsi"] = {
        "status": "NOT_ACHIEVED",
        "reasons": ["P3 改进者不强于被改进者", "P4 递归加速无观测",
                    "P5 无开放世界反馈", "P6 无梯度/无证明器/禁代码自改"],
        "note": "声明纠偏不改变改进者与主干的力量关系",
    }
    out = ROOT / "docs/G8B_CLAIM_CORRECTION_VALIDATION.json"
    out.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n== 合计 {k}/{n} | 报告 docs/G8B_CLAIM_CORRECTION_VALIDATION.json ==")
    print("== G8-b ACHIEVED（纠偏）/ G8 仍不销账；严格 RSI 仍 NOT_ACHIEVED ==")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
