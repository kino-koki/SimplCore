#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""G8-a cpu_ref 数值规格层：可证伪验收（真跑独立子进程）。

    python3 scripts/validate_g8_cpu_ref.py
    -> docs/G8_CPU_REF_VALIDATION.json

**全绿 ≠ G8 销账**：D1（双形式逐位）实测 False，D2/D3 实测 True，
G8 状态固定 ``PARTIAL_CPU_REF_ONLY``，``g8_cleared=false``。
契约见 ``docs/G8_CPU_REF_CONTRACT.md``。

严格 RSI 仍 ``NOT_ACHIEVED``；G3 1B 权重 oracle 仍 BLOCKED；
设备二进制（cuda/hip_dcu）仍 BLOCKED。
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
PROBE = ROOT / "simplcore/core/memory/g8_cpu_ref_probe.py"
ENTRY = ROOT / "scripts/g8_verifier_entry.py"

RESULT: dict = {"items": [], "timestamp": datetime.now().isoformat(timespec="seconds")}


def add(group: str, name: str, ok: bool, val, note: str = "") -> None:
    RESULT["items"].append({"group": group, "name": name, "ok": bool(ok),
                            "value": str(val)[:180], "note": note})
    print(f"  {'PASS' if ok else 'FAIL'} [{group}] {name:<54} {str(val)[:40]}"
          + (f"  {note}" if note else ""))


def load():
    sp = importlib.util.spec_from_file_location("g8_audit", str(PROBE))
    m = importlib.util.module_from_spec(sp)
    sys.modules[sp.name] = m
    sp.loader.exec_module(m)
    return m


def entry_verify(w):
    r = subprocess.run([sys.executable, str(ENTRY)],
                       input=json.dumps(w, ensure_ascii=False),
                       capture_output=True, text=True, cwd=str(ROOT), timeout=180)
    if r.returncode != 0:
        return {"verdict": "REJECT", "reasons": [f"exit={r.returncode}"],
                "stderr": r.stderr.strip()[:200]}
    return json.loads(r.stdout.strip())


def reseal(w, M):
    w["checksum"] = M.sha({k: w[k] for k in
                          ("format", "version", "config", "tokens",
                           "boundaries", "rollback_points")})
    return w


M = load()


def check_measurements():
    """A 组：三项实测 + 归因 + 15 组合 + 恒真标注。"""
    r = M.run_probe()
    d1, d2, d3 = r["d1_dual_form"], r["d2_chunked_carry"], r["d3_rollback"]
    attr, sw, tv = r["d1_attribution"], r["d1_sweep"], r["trivial_control"]
    add("A", "★ D1 双形式逐位**不成立**（真负面，与 R52 一致）",
        d1["bitwise"] is False,
        f"ULP={d1['max_ulp']} 不等={d1['n_unequal']}/{d1['n_elements']}")
    add("A", "★ D1 容差口径 passed=True 但逐位 False（不包装）",
        d1["tolerance_pass"] is True and d1["bitwise"] is False,
        f"rel 口径 tol={d1['tolerance_pass']} bit={d1['bitwise']}")
    add("A", "★ D1 在 15 组 seed×rho 组合全为 False（稳健性）",
        sw["n_combinations"] == 15 and sw["all_false"] is True,
        f"{sw['n_combinations']} 组")
    add("A", "★ 34 ULP 不是普适常数：ULP 范围 34–17377",
        sw["ulp_min"] == 34 and sw["ulp_max"] == 17377
        and "不是普适常数" in sw["note"],
        f"{sw['ulp_min']}–{sw['ulp_max']}")
    add("A", "★ 归因：einsum optimize 路径本身引入 S 层偏差",
        attr["einsum_opt_vs_noopt_S"]["max_ulp"] > 0
        and attr["ys_opt_vs_noopt_same_S"]["max_ulp"] > 0,
        f"S={attr['einsum_opt_vs_noopt_S']['max_ulp']} ULP")
    add("A", "★ 归因：pow 幂 vs 递归加权引入 S 层偏差",
        attr["pow_vs_recursive_S"]["max_ulp"] > 0,
        f"{attr['pow_vs_recursive_S']['max_ulp']} ULP")
    add("A", "★ 同序规范候选亦失败（不是换求和顺序能修）",
        attr["candidate_repairs_bitwise"] is False
        and "组合差异" in attr["conclusion"],
        f"候选 ULP={attr['canonical_same_order_candidate']['max_ulp']}")
    add("A", "★ D2 分块状态携带逐位成立（4 种切分、含最终状态）",
        d2["all_bitwise"] is True and d2["n_splits"] == 4
        and all(x["y_bitwise"] and x["final_state_bitwise"]
                and x["y_ulp"] == 0 and x["final_state_ulp"] == 0
                for x in d2["rows"]),
        f"{d2['n_splits']} 切分 / 0 ULP")
    add("A", "★ D2 是跨路径判定（整段 vs 快照恢复），非恒真自比较",
        d2["cross_path"] is True
        and any(x["n_snapshots"] > 0 for x in d2["rows"]), "跨路径")
    add("A", "★ D3 回滚逐位恢复成立（5 个回滚点、含最终状态）",
        d3["all_bitwise"] is True and d3["n_points"] == 5
        and all(x["tail_bitwise"] and x["final_state_bitwise"]
                and x["tail_ulp"] == 0 and x["final_state_ulp"] == 0
                for x in d3["rows"]),
        f"{d3['n_points']} 点 / 0 ULP")
    add("A", "★ D3 是跨路径判定（直接尾段 vs 快照重放）",
        d3["cross_path"] is True, "跨路径")
    add("A", "★ 恒真对照逐位 True 但显式标 health_gate_informative=False",
        tv["same_code_twice_bitwise"] is True
        and tv["health_gate_informative"] is False
        and r["health_gate_informative"] is False,
        "不把恒真条件包装成区分力")
    add("A", "★ G8 三段拆分：g8a PARTIAL / g8b BLOCKED / g8c BLOCKED",
        r["g8"]["g8a_cpu_ref_numeric"] == "PARTIAL"
        and r["g8"]["g8b_cpu_ref_compile"] == "BLOCKED"
        and r["g8"]["g8c_device_binary"] == "BLOCKED",
        r["g8"]["status"])
    add("A", "★ G8 整体不销账（g8_cleared=False）",
        r["g8"]["g8_cleared"] is False
        and r["g8"]["status"] == "PARTIAL_CPU_REF_ONLY", "不销账")
    return r


def check_verifier_self():
    """B 组：判定器五负例（tobytes 不是 array_equal）。"""
    x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    add("B", "正例：相同数组 bitwise_equal=True",
        M.bitwise_equal(x, x.copy()) is True, "True")
    neg0 = np.array([-0.0], dtype=np.float64); pos0 = np.array([0.0])
    add("B", "负例1 -0.0 vs 0.0 被 tobytes 抓到（array_equal 会放过）",
        M.bitwise_equal(neg0, pos0) is False
        and np.array_equal(neg0, pos0) is True, "tobytes 抓到")
    u1 = np.array([1.0]); u2 = np.array([np.nextafter(1.0, np.inf)])
    add("B", "负例2 单个 1 ULP 偏差被抓到",
        M.bitwise_equal(u1, u2) is False
        and M.ulp_report(u1, u2)["max_ulp"] == 1, "ULP=1")
    add("B", "负例3 shape 不一致被拒",
        M.bitwise_equal(np.zeros((2, 3)), np.zeros((3, 2))) is False, "shape")
    add("B", "负例4 dtype 不一致被拒（fp64 vs fp32）",
        M.bitwise_equal(np.zeros(3, np.float64),
                        np.zeros(3, np.float32)) is False, "dtype")
    nan = np.array([np.nan])
    add("B", "负例5 NaN 被拒（即使 tobytes 相同）",
        M.bitwise_equal(nan, nan.copy()) is False, "finite 闸门")
    add("B", "ulp_report 对逐位相等数组报 0 ULP / 0 不等元素",
        M.ulp_report(x, x.copy())["max_ulp"] == 0
        and M.ulp_report(x, x.copy())["n_unequal"] == 0, "0/0")


def check_independent_process(r):
    """C 组：独立子进程部署 + 污染负例 + 谎报检出。"""
    w = M.build_witness()
    add("C", "witness 只含原始输入（config/tokens/boundaries/points）",
        set(w) == {"format", "version", "config", "tokens", "boundaries",
                   "rollback_points", "checksum"}, str(sorted(w)))
    v = entry_verify(w)
    add("C", "★ 独立子进程 verdict=ACCEPT", v.get("verdict") == "ACCEPT",
        str(v.get("reasons", [])[:1])[:80])
    add("C", "★ 子进程未加载被验证的 probe 模块",
        v.get("probe_module_loaded") is False
        and v.get("backbone_module_loaded") is True,
        f"probe={v.get('probe_module_loaded')} backbone={v.get('backbone_module_loaded')}")
    rc = v.get("recomputed")
    add("C", "子进程从原始输入独立重算 D1/D2/D3 成功",
        isinstance(rc, dict) and all(k in rc for k in ("d1", "d2", "d3", "g8")),
        "四项")
    if not rc:
        return
    d1, d2, d3 = r["d1_dual_form"], r["d2_chunked_carry"], r["d3_rollback"]
    add("C", "★ D1 ULP / 不等元素数与独立重算逐项一致",
        d1["max_ulp"] == rc["d1"]["max_ulp"]
        and d1["n_unequal"] == rc["d1"]["n_unequal"],
        f"{d1['max_ulp']} ULP / {d1['n_unequal']}")
    add("C", "★ D1 独立重算同样为「逐位 False + 容差 True」",
        rc["d1"]["bitwise"] is False and rc["d1"]["tolerance_pass"] is True,
        f"bit={rc['d1']['bitwise']} tol={rc['d1']['tolerance_pass']}")
    add("C", "★ D2 分块携带独立重算同为 True（4 切分）",
        rc["d2"]["all_bitwise"] is True and rc["d2"]["n_splits"] == 4
        and d2["all_bitwise"] == rc["d2"]["all_bitwise"], "4/4")
    add("C", "★ D3 回滚独立重算同为 True（5 点）",
        rc["d3"]["all_bitwise"] is True and rc["d3"]["n_points"] == 5
        and d3["all_bitwise"] == rc["d3"]["all_bitwise"], "5/5")
    add("C", "★ 独立重算固定 G8=PARTIAL_CPU_REF_ONLY / 不销账",
        rc["g8"]["status"] == "PARTIAL_CPU_REF_ONLY"
        and rc["g8"]["g8_cleared"] is False
        and rc["g8"]["g8b_cpu_ref_compile"] == "BLOCKED"
        and rc["g8"]["g8c_device_binary"] == "BLOCKED", "不销账")

    negatives = []

    def neg(name, mutate, expect=None):
        ww = copy.deepcopy(w)
        mutate(ww)
        out = entry_verify(ww)
        reasons = " | ".join(out.get("reasons", []))[:130]
        ok = out.get("verdict") == "REJECT" and bool(out.get("reasons"))
        if expect:
            ok = ok and expect in reasons
        negatives.append((name, ok, reasons))
        return ok

    neg("1 篡改 token 不重算 checksum",
        lambda q: q["tokens"][0].__setitem__(0, 31), "checksum")
    neg("2 注入 confidence 自评分",
        lambda q: (q.update(confidence=0.99), reseal(q, M)), "field_whitelist")
    neg("3 ★ 注入 g8_cleared:true（把绿包装成销账）",
        lambda q: (q.update(g8_cleared=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("4 注入 device_verified 自报结论",
        lambda q: (q.update(device_verified=True), reseal(q, M)),
        "no_self_reported_verdict")
    neg("5 注入 verdict 自报结论",
        lambda q: (q.update(verdict={"all": True}), reseal(q, M)),
        "no_self_reported_verdict")
    neg("6 config 多出权重字段 + 重算 checksum",
        lambda q: (q["config"].update(weights=[1, 2]), reseal(q, M)),
        "config_whitelist")
    neg("7 token 越界 + 重算 checksum",
        lambda q: (q["tokens"][0].__setitem__(0, 9999), reseal(q, M)),
        "tokens_range")
    neg("8 boundaries 改成非 list + 重算 checksum",
        lambda q: (q.update(boundaries="evil"), reseal(q, M)),
        "boundaries_shape")
    neg("9 rollback_points 越界 + 重算 checksum",
        lambda q: (q.update(rollback_points=[999]), reseal(q, M)),
        "rollback_points_shape")
    neg("10 未知 format + 重算 checksum",
        lambda q: (q.update(format="evil"), reseal(q, M)), "format")
    neg("11 ★ 注入 bitwise_override（容差冒充逐位）+ 重算 checksum",
        lambda q: (q.update(bitwise_override=True), reseal(q, M)),
        "no_self_reported_verdict")
    for name, ok, why in negatives:
        add("C", f"污染负例 {name[:48]}", ok, "REJECT" if ok else "未拒", why[:50])
    add("C", f"★ {len(negatives)}/{len(negatives)} 污染负例全被 REJECT",
        all(ok for _, ok, _ in negatives),
        f"{sum(ok for _, ok, _ in negatives)}/{len(negatives)}")
    # 报告层谎报：D1 翻绿 / G8 销账，与独立重算比对必须检出
    lie1 = copy.deepcopy(r); lie1["d1_dual_form"]["bitwise"] = True
    lie2 = copy.deepcopy(r); lie2["g8"]["g8_cleared"] = True
    lie3 = copy.deepcopy(r); lie3["g8"]["status"] = "ACHIEVED"
    detected = ((lie1["d1_dual_form"]["bitwise"] != rc["d1"]["bitwise"])
                and (lie2["g8"]["g8_cleared"] != rc["g8"]["g8_cleared"])
                and (lie3["g8"]["status"] != rc["g8"]["status"]))
    add("C", "★ 报告层谎报 D1 翻绿 / G8 销账 / 状态 ACHIEVED 全被检出",
        detected,
        f"report=True/ACHIEVED vs recomputed={rc['d1']['bitwise']}/{rc['g8']['status']}")
    add("C", "★ D2/D3 为绿也未触发 G8 销账（硬规则非自报）",
        rc["d2"]["all_bitwise"] is True and rc["d3"]["all_bitwise"] is True
        and rc["g8"]["g8_cleared"] is False, "绿≠销账")


def check_contract_alignment():
    """D 组：口径修正依据、G8 三段、零借壳、既有理论文档零改动。"""
    bc = (ROOT / "simplcore/core/backend/backend_contract.py").read_text(
        encoding="utf-8")
    add("D", "★ backend_contract 原文把 cpu_ref 标 local_verifiable=True",
        'backend_kind == "cpu_ref"' in bc and '"local_verifiable": True' in bc,
        "契约自述")
    add("D", "★ base 清单原文含「FFT↔IIR 双形式、分块状态携带、回滚逐位恢复」",
        "FFT↔IIR 双形式、分块状态携带、回滚逐位恢复" in bc, "三项原文")
    add("D", "★ cuda/hip_dcu 原文标 local_verifiable=False + device_only 非空",
        '"local_verifiable": False' in bc and '"device_only"' in bc,
        "设备层仍须目标机")
    add("D", "★ cpu_ref 编译层仍 BLOCKED：csrc/sc_ref_backend.c 不存在",
        not (ROOT / "csrc/sc_ref_backend.c").exists()
        and (ROOT / "docs/REF_BACKEND.md").exists(),
        "文档在 / C 源不在")
    c = (ROOT / "docs/G8_CPU_REF_CONTRACT.md").read_text(encoding="utf-8")
    add("D", "★ 契约先于代码且含 G8-a/b/c 三段 + V1–V5 + 治理⑤",
        "先于" in c and "G8-a" in c and "G8-b" in c and "G8-c" in c
        and all(f"V{i}" in c for i in range(1, 6)) and "治理⑤" in c,
        "三段 + 五负例")
    add("D", "★ 契约登记 R52 口径过宽认账与 34 ULP 非常数",
        "口径过宽" in c and "不是普适常数" in c, "不藏")
    # 三份口径互不冒充
    add("D", "★ SE1–SE5 / RSI-like / M3 / G8 四条线互不冒充",
        "互不冒充" in c and "S10" in c and "不进自研证据链" in c, "口径对齐")
    unt = ["numpy_lm.py", "simplcore/core/backend/backend_contract.py",
           "simplcore/core/arch/sgc.py", "simplcore/core/memory/smm.py",
           "docs/SMM_SGC_SELF_EVOLUTION.md",
           "paper/reports/SMM_SGC_FUSION_THEORY.md",
           "paper/reports/创世级架构路线图.md",
           "paper/reports/claim_registry.md",
           "paper/reports/GOVERNANCE_SUMMARY.md",
           "paper/reports/ARCH_FINAL_REPORT.md",
           "simplcore/core/memory/self_backbone_oracle.py",
           "docs/SELF_BACKBONE_ORACLE_CONTRACT.md",
           "scripts/oracle_verifier_entry.py"]
    changed = subprocess.run(["git", "diff", "--name-only", "--"] + unt,
                            capture_output=True, text=True).stdout.strip()
    add("D", "★ 既有理论文档 / 主干契约 / R52 模块全部一行未改",
        changed == "", changed[:60])


def check_boundaries():
    """E 组：G3 仍 BLOCKED、严格 RSI 不翻案、零借壳、不碰注意力。"""
    g3 = json.loads((ROOT / "docs/G3_LOGITS_ORACLE_RESULT.json").read_text(
        encoding="utf-8"))
    g3a = json.loads((ROOT / "docs/G3_ORACLE_AUDIT.json").read_text(
        encoding="utf-8"))
    add("E", "★ G3（上游 1B 权重 oracle）仍 BLOCKED / logits_unverified",
        g3["status"] == "BLOCKED" and g3["verifies_model"] is False
        and g3a["g3_status"] == "protocol_delivered / logits_unverified",
        "G8-a ≠ G3")
    stop = (ROOT / "docs/RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    add("E", "§9.3 严格 RSI「结构不可达」原文未翻案",
        "| 严格 RSI | **结构不可达**" in stop, "P3–P6 仍成立")
    add("E", "S1–S17 停止条件逐字仍在",
        all(f"**S{i}**" in stop for i in range(1, 18)), "S1–S17")
    path = (ROOT / "docs/SELF_RESEARCH_PATH.md").read_text(encoding="utf-8")
    add("E", "自研路径原文仍登记 G8 须目标机（本轮收窄不删原文）",
        "G8" in path and "目标机" in path, "append-only")
    unb = ["simplcore/core/memory/rsi_like_improver.py",
           "simplcore/core/memory/independent_verifier.py",
           "simplcore/core/memory/endogenous_probe.py",
           "simplcore/core/memory/l3_improver.py",
           "simplcore/core/memory/l2_ledger.py",
           "simplcore/core/memory/sidecar_exact_attn.py",
           "simplcore/core/tests/test_memory_channel.py",
           "simplcore/core/arch/purity.py"]
    changed = subprocess.run(["git", "diff", "--name-only", "--"] + unb,
                            capture_output=True, text=True).stdout.strip()
    add("E", "★ 改进器 / 验证器 / 自研主干 / 注意力文件全部一行未改",
        changed == "", changed[:60])
    src = PROBE.read_text(encoding="utf-8")
    U = "Mini" + "CPM"; T = "TS2" + "SC"
    # _FORBIDDEN 防线词表里出现 "self_attn"/"safetensors" 是**禁用**语义，
    # 不是引用上游；剔除该行后再查真实引用。
    src_probe = "\n".join(
        l for l in src.splitlines()
        if '"g8_cleared", "device_verified"' not in l)
    add("E", "零借壳：不引用上游仓库名 / 权重文件 / manifest（剔除防线词表）",
        all(x not in src_probe for x in (U, T, "model.safetensors",
                                         "self_attn", "V10_3_SCOPED_DELIVERY")),
        "证据全本仓")
    add("E", "模块明写不是 RSI / 不是设备二进制验收 / 不是 G3 1B",
        "不是 RSI" in src and "不是设备二进制验收" in src
        and "1B 权重 oracle" in src, "否定语境")
    TOK = "gh" + "p_"; WSP = "/da" + "ta/"
    add("E", "新增探针零凭据 / 零沙盒路径",
        TOK not in src and WSP not in src, "纯协议")
    add("E", "★ 严格 RSI 仍 NOT_ACHIEVED（不因 G8-a 证据翻案）",
        M.run_probe(do_sweep=False)["boundaries"]["strict_rsi"] == "NOT_ACHIEVED",
        "NOT_ACHIEVED")


def main() -> int:
    print("== G8-a cpu_ref 数值规格层（全绿 ≠ G8 销账）==")
    r = check_measurements()
    check_verifier_self()
    check_independent_process(r)
    check_contract_alignment()
    check_boundaries()
    n = len(RESULT["items"]); k = sum(1 for x in RESULT["items"] if x["ok"])
    RESULT["summary"] = {
        "total": n, "passed": k, "failed": n - k, "all_pass": k == n,
        "scope": "本仓 numpy_lm.SimplCoreV7 纯 NumPy fp64 参考层；"
                 "零上游权重、零设备二进制；D1 真负面 + D2/D3 跨路径正面；"
                 "不含真实任务收益",
        "verdict": "G8-a cpu_ref 数值规格层已真跑但仅为部分达成；本探针不是 RSI，"
                   "G8-b/G8-c 与 G3 1B 仍 BLOCKED；严格 RSI 仍 NOT_ACHIEVED，"
                   "不宣称递归自加速",
    }
    RESULT["g8"] = {
        "status": "PARTIAL_CPU_REF_ONLY",
        "g8_cleared": False,
        "g8a_cpu_ref_numeric": "PARTIAL",
        "d1_dual_form_bitwise": r["d1_dual_form"]["bitwise"],
        "d1_max_ulp": r["d1_dual_form"]["max_ulp"],
        "d1_sweep_all_false": r["d1_sweep"]["all_false"],
        "d1_ulp_range": [r["d1_sweep"]["ulp_min"], r["d1_sweep"]["ulp_max"]],
        "d2_chunked_carry_bitwise": r["d2_chunked_carry"]["all_bitwise"],
        "d3_rollback_bitwise": r["d3_rollback"]["all_bitwise"],
        "g8b_cpu_ref_compile": "BLOCKED",
        "g8c_device_binary": "BLOCKED",
        "health_gate_informative": False,
        "negative_result_registered": True,
        "g3_1b_status": "STILL_BLOCKED",
    }
    RESULT["strict_rsi"] = {
        "status": "NOT_ACHIEVED",
        "reasons": ["P3 改进者不强于被改进者", "P4 递归加速无观测",
                    "P5 无开放世界反馈", "P6 无梯度/无证明器/禁代码自改"],
        "note": "参考层数值规格证据不改变改进者与主干的力量关系",
    }
    out = ROOT / "docs/G8_CPU_REF_VALIDATION.json"
    out.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n== 合计 {k}/{n} | 报告 docs/G8_CPU_REF_VALIDATION.json ==")
    print("== G8-a PARTIAL（D1 真负面 / D2 D3 成立）；严格 RSI 仍 NOT_ACHIEVED ==")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
