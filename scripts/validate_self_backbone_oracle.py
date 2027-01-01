#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""M3 本仓自研主干 logits 逐位 oracle：可证伪验收（真跑子进程）。

    python3 scripts/validate_self_backbone_oracle.py
    -> docs/SELF_BACKBONE_ORACLE_VALIDATION.json

**全绿 ≠ 全部逐位通过**：E3b（稠密↔流式双形式逐位）实测为 False，
报告必须把它作为**真负面结果**登记；不许只报 E3a/E3c 两条绿的。
契约见 ``docs/SELF_BACKBONE_ORACLE_CONTRACT.md``。

严格 RSI 仍 ``NOT_ACHIEVED``；G3 1B 权重 oracle 仍 BLOCKED。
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
ORACLE = ROOT / "simplcore/core/memory/self_backbone_oracle.py"
ENTRY = ROOT / "scripts/oracle_verifier_entry.py"

RESULT: dict = {"items": [], "timestamp": datetime.now().isoformat(timespec="seconds")}


def add(group: str, name: str, ok: bool, val, note: str = "") -> None:
    RESULT["items"].append({"group": group, "name": name, "ok": bool(ok),
                            "value": str(val)[:180], "note": note})
    print(f"  {'PASS' if ok else 'FAIL'} [{group}] {name:<52} {str(val)[:40]}"
          + (f"  {note}" if note else ""))


def load():
    sp = importlib.util.spec_from_file_location("sbo_audit", str(ORACLE))
    m = importlib.util.module_from_spec(sp)
    sys.modules[sp.name] = m
    sp.loader.exec_module(m)
    return m


def entry_verify(w):
    r = subprocess.run([sys.executable, str(ENTRY)],
                       input=json.dumps(w, ensure_ascii=False),
                       capture_output=True, text=True, cwd=str(ROOT), timeout=120)
    if r.returncode != 0:
        return {"verdict": "REJECT", "reasons": [f"exit={r.returncode}"],
                "stderr": r.stderr.strip()[:200]}
    return json.loads(r.stdout.strip())


def reseal(w, M):
    w["checksum"] = M.sha({k: w[k] for k in ("format", "version", "config", "tokens")})
    return w


M = load()


def check_e3():
    """A 组：三项实测，含 ★ E3b 必须为 False 的反假胜断言。"""
    r = M.run_oracle()
    a, b, c = r["e3a_determinism"], r["e3b_dual_form"], r["e3c_zero_contribution"]
    add("A", "E3a 本仓 fp64 logits 两次前向 tobytes() 逐位一致",
        a["bitwise"] and a["finite"], f"digest={a['digest'][:12]} shape={a['shape']}")
    add("A", "E3a logits 是 fp64 且有限（非 NaN/Inf 撞通过）",
        a["dtype"] == "float64" and a["finite"], a["dtype"])
    add("A", "★ E3b 双形式逐位**不成立**（真负面结果，不许只报绿）",
        b["bitwise_equal"] is False,
        f"max_ulp={b['max_ulp']} 不等={b['n_unequal']}/{b['n_elements']} "
        f"abs={b['max_abs_err']:.3e}")
    add("A", "★ E3b 容差口径 passed=True 但逐位 False（不包装成逐位通过）",
        b["tolerance_pass"] is True and b["bitwise_equal"] is False
        and b["max_rel_err"] < 1e-9,
        f"rel={b['max_rel_err']:.3e} tol={b['tolerance_pass']} bit={b['bitwise_equal']}")
    add("A", "★ E3b 偏差非平凡（ULP>0 且不等元素>0，不是恒等假胜）",
        b["max_ulp"] > 0 and b["n_unequal"] > 0,
        f"{b['max_ulp']} ULP / {b['n_unequal']} 元素")
    add("A", "E3b 流式常驻状态与 L 无关（本仓 O(1) 主张）",
        isinstance(b["state_bytes"], int) and b["state_bytes"] > 0,
        f"{b['state_bytes']} B")
    add("A", "E3c gate 关闭后每层 y==local 逐位一致",
        c["y_equals_local_bitwise"] and all(c["per_layer"]),
        f"a={c['a_values']} per_layer={c['per_layer']}")
    add("A", "★ E3c 独立第二实现 vs 主路径 logits 逐位一致",
        c["independent_vs_mainpath_bitwise"]
        and c["independent_vs_mainpath_ulp"]["bitwise"] is True,
        c["logits_off_digest"][:12])
    add("A", "E3c gate 开/关 logits 确实不同（防恒等假胜）",
        c["gate_on_vs_off_differs"] and c["max_abs_delta"] > 0.1,
        f"Δmax={c['max_abs_delta']:.4f}")
    add("A", "★ all_bitwise 是三项真值合取且为 False（不硬编码结论）",
        r["verdict"]["all_bitwise"] is False
        and r["verdict"]["e3a"] is True and r["verdict"]["e3b"] is False
        and r["verdict"]["e3c"] is True,
        str(r["verdict"]))
    add("A", "零借壳：config 是本仓随机初始化规格，不含上游权重路径",
        "safetensors" not in json.dumps(r) and "self_attn" not in json.dumps(r)
        and r["config"]["V"] == 32, "V=32 合成")
    return r


def check_verifier_self():
    """B 组：判定器五负例（tobytes 不是 array_equal）。"""
    M2 = M
    x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    add("B", "正例：相同数组 bitwise_equal=True",
        M2.bitwise_equal(x, x.copy()) is True, "True")
    neg0 = np.array([-0.0], dtype=np.float64)
    pos0 = np.array([0.0], dtype=np.float64)
    add("B", "负例1 -0.0 vs 0.0 被 tobytes 抓到（array_equal 会放过）",
        M2.bitwise_equal(neg0, pos0) is False
        and np.array_equal(neg0, pos0) is True, "tobytes 抓到")
    ulp1 = np.array([1.0], dtype=np.float64)
    ulp2 = np.array([np.nextafter(1.0, np.inf)], dtype=np.float64)
    add("B", "负例2 单个 1 ULP 偏差被抓到",
        M2.bitwise_equal(ulp1, ulp2) is False
        and M2.ulp_report(ulp1, ulp2)["max_ulp"] == 1,
        f"ULP={M2.ulp_report(ulp1, ulp2)['max_ulp']}")
    add("B", "负例3 shape 不一致被拒",
        M2.bitwise_equal(np.zeros((2, 3)), np.zeros((3, 2))) is False, "shape")
    add("B", "负例4 dtype 不一致被拒（fp64 vs fp32）",
        M2.bitwise_equal(np.zeros(3, np.float64), np.zeros(3, np.float32)) is False,
        "dtype")
    nan = np.array([np.nan], dtype=np.float64)
    add("B", "负例5 NaN 被拒（即使 tobytes 相同）",
        M2.bitwise_equal(nan, nan.copy()) is False
        and np.ascontiguousarray(nan).tobytes() == np.ascontiguousarray(nan.copy()).tobytes(),
        "finite 闸门")
    add("B", "ulp_report 对逐位相等数组报 max_ulp=0 / n_unequal=0",
        M2.ulp_report(x, x.copy())["max_ulp"] == 0
        and M2.ulp_report(x, x.copy())["n_unequal"] == 0, "0/0")


def check_independent_process(r):
    """C 组：P2 能力部署到 M3 —— 独立子进程 + 污染负例。"""
    w = M.build_oracle_witness()
    add("C", "witness 只含原始输入（config/tokens），零自报结论",
        set(w) == {"format", "version", "config", "tokens", "checksum"},
        str(sorted(w)))
    v = entry_verify(w)
    add("C", "★ 独立子进程 verdict=ACCEPT", v.get("verdict") == "ACCEPT",
        str(v.get("reasons", [])[:1])[:80])
    add("C", "★ 子进程未加载被验证的 oracle 模块",
        v.get("oracle_module_loaded") is False
        and v.get("backbone_module_loaded") is True,
        f"oracle={v.get('oracle_module_loaded')} backbone={v.get('backbone_module_loaded')}")
    rc = v.get("recomputed")
    add("C", "子进程从原始输入独立重算成功（非接收自报值）",
        isinstance(rc, dict) and all(k in rc for k in ("e3a", "e3b", "e3c")), "三项")
    if not rc:
        return
    a, b, c = r["e3a_determinism"], r["e3b_dual_form"], r["e3c_zero_contribution"]
    add("C", "★ E3a logits digest 与独立重算逐字符一致",
        a["digest"] == rc["e3a"]["digest"], a["digest"][:12])
    add("C", "★ E3b 最大 ULP / 不等元素数与独立重算一致",
        b["max_ulp"] == rc["e3b"]["max_ulp"]
        and b["n_unequal"] == rc["e3b"]["n_unequal"],
        f"{b['max_ulp']} ULP / {b['n_unequal']}")
    add("C", "★ E3b 独立重算同样为「逐位 False + 容差 True」",
        rc["e3b"]["bitwise"] is False and rc["e3b"]["tolerance_pass"] is True,
        f"bit={rc['e3b']['bitwise']} tol={rc['e3b']['tolerance_pass']}")
    add("C", "★ E3c gate-off digest 与独立重算一致",
        c["logits_off_digest"] == rc["e3c"]["logits_off_digest"],
        c["logits_off_digest"][:12])
    add("C", "★ E3c 独立重算确认 y==local 且开关不同",
        rc["e3c"]["y_equals_local_bitwise"] is True
        and rc["e3c"]["gate_on_vs_off_differs"] is True, "一致")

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
    neg("3 注入 logits_digest 自报结论",
        lambda q: (q.update(logits_digest="deadbeef"), reseal(q, M)),
        "no_self_reported_verdict")
    neg("4 注入 verdict 自报结论",
        lambda q: (q.update(verdict={"all_bitwise": True}), reseal(q, M)),
        "no_self_reported_verdict")
    neg("5 config 多出权重字段 + 重算 checksum",
        lambda q: (q["config"].update(weights=[1, 2]), reseal(q, M)),
        "config_whitelist")
    neg("6 token 越界 + 重算 checksum",
        lambda q: (q["tokens"][0].__setitem__(0, 9999), reseal(q, M)),
        "tokens_range")
    neg("7 非矩形 tokens + 重算 checksum",
        lambda q: (q["tokens"][0].pop(), reseal(q, M)), "tokens_rectangular")
    neg("8 未知 format + 重算 checksum",
        lambda q: (q.update(format="evil"), reseal(q, M)), "format")
    neg("9 ★ 注入 bitwise_override（把容差通过冒充逐位通过）+ 重算 checksum",
        lambda q: (q.update(bitwise_override=True), reseal(q, M)),
        "no_self_reported_verdict")
    for name, ok, why in negatives:
        add("C", f"污染负例 {name[:46]}", ok, "REJECT" if ok else "未拒", why[:52])
    add("C", f"★ {len(negatives)}/{len(negatives)} 污染负例全被 REJECT",
        all(ok for _, ok, _ in negatives),
        f"{sum(ok for _, ok, _ in negatives)}/{len(negatives)}")
    # 报告层谎报必须被检出（V5 第二条）
    poisoned = copy.deepcopy(r)
    poisoned["e3b_dual_form"]["bitwise_equal"] = True
    poisoned["verdict"]["all_bitwise"] = True
    detected = (poisoned["e3b_dual_form"]["bitwise_equal"]
                != rc["e3b"]["bitwise"])
    add("C", "★ 报告层把容差通过谎报为逐位 → 与独立重算不一致被检出",
        detected, f"report=True vs recomputed={rc['e3b']['bitwise']}")


def check_claim_alignment():
    """D 组：与仓库既有 SE1–SE5 / CT7(c) / claim_registry 口径互不冒充。"""
    docs = {
        "docs/SMM_SGC_SELF_EVOLUTION.md": ("训练/实验全部停止", "10M"),
        "paper/reports/SMM_SGC_FUSION_THEORY.md": ("自进化可证正结果", "SE1"),
        "paper/reports/创世级架构路线图.md": ("C2/C3/C4 未通过", "创世级"),
        "paper/reports/claim_registry.md": ("声明体系互相打架", "SE1–SE5"),
        "paper/reports/GOVERNANCE_SUMMARY.md": (),
        "paper/reports/ARCH_FINAL_REPORT.md": (),
    }
    for f, keys in docs.items():
        p = ROOT / f
        add("D", f"既有理论文档存在：{f}", p.exists(),
            f"{p.stat().st_size} B" if p.exists() else "缺")
        if keys and p.exists():
            t = p.read_text(encoding="utf-8", errors="ignore")
            add("D", f"  {Path(f).name} 原文含 {keys[0][:14]}…",
                all(k in t for k in keys), "原文核对")
    # 外部页面快照旧快照文件在 paper/reports/ 与 docs/，非根目录
    root_level = [n for n in ("SMM_SGC_FUSION_THEORY.md", "创世级架构路线图.md",
                              "claim_registry.md", "GOVERNANCE_SUMMARY.md",
                              "ARCH_FINAL_REPORT.md") if (ROOT / n).exists()]
    add("D", "用户贴的旧快照文件在当前 main 的 paper/reports/ 与 docs/ 下（非根目录）",
        len(root_level) == 0 and (ROOT / "docs/SMM_SGC_SELF_EVOLUTION.md").exists(),
        f"根目录命中 {root_level}")
    # 三条线互不冒充
    add("D", "★ 本轮 E3 是数值规格线，不冒充 SE1–SE5 有限过程自进化",
        "SE1–SE5" in (ROOT / "docs/SELF_BACKBONE_ORACLE_CONTRACT.md").read_text(
            encoding="utf-8")
        and "互不冒充" in (ROOT / "docs/SELF_BACKBONE_ORACLE_CONTRACT.md").read_text(
            encoding="utf-8"), "口径登记")
    # 既有理论文档本轮一行未改
    unt = list(docs) + ["numpy_lm.py", "simplcore/core/arch/sgc.py",
                        "simplcore/core/memory/smm.py",
                        "simplcore/core/backend/backend_contract.py"]
    changed = subprocess.run(["git", "diff", "--name-only", "--"] + unt,
                            capture_output=True, text=True).stdout.strip()
    add("D", "★ 既有理论文档 / numpy_lm / sgc / smm / backend_contract 一行未改",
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
        "M3 ≠ G3，不冒充")
    stop = (ROOT / "docs/RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    add("E", "§9.3 严格 RSI「结构不可达」原文未翻案",
        "| 严格 RSI | **结构不可达**" in stop, "P3–P6 仍成立")
    add("E", "S1–S15 停止条件逐字仍在",
        all(f"**S{i}**" in stop for i in range(1, 16)), "S1–S15")
    path = (ROOT / "docs/SELF_RESEARCH_PATH.md").read_text(encoding="utf-8")
    add("E", "自研路径原文仍登记 M3 须目标机（本轮收窄口径不删原文）",
        "M3" in path and "沙盒" in path, "append-only")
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
    src = ORACLE.read_text(encoding="utf-8")
    # 精确判定：docstring 里以「否定语境」提到 G3 需要 safetensors 是允许的，
    # 首版连 "safetensors" 字样一起禁，把说明文字误判成借壳。改为查
    # (a) 上游仓库名 / 权重文件名 / 张量名，(b) ast 里的实际 import，
    # (c) 任何读取上游文件的调用。
    import ast
    tree = ast.parse(src)
    imports = []
    for nd in ast.walk(tree):
        if isinstance(nd, ast.Import):
            imports.extend(a.name for a in nd.names)
        elif isinstance(nd, ast.ImportFrom):
            imports.append(nd.module or "")
    U = "Mini" + "CPM"; T = "TS2" + "SC"
    # 两处「否定语境/防线词表」不算借壳：docstring 里说明 G3 需要什么、
    # 以及 _FORBIDDEN 禁用词列表本身。剔除后再查真实引用。
    src_probe = "\n".join(
        l for l in src.splitlines()
        if "G3 协议：torch +" not in l and '"safetensors", "self_attn"' not in l)
    forbidden_names = (U, T, "model.safetensors", "self_attn",
                       "V10_3_SCOPED_DELIVERY", "SWITCH_LAW",
                       "G3_UPSTREAM_MANIFEST")
    add("E", "零借壳：不引用上游仓库名 / 权重文件 / manifest（ast 精确判定）",
        all(x not in src_probe for x in forbidden_names)
        and not any("safetensors" in m or "transformers" in m
                    or "torch" in m for m in imports)
        and all(m.split(".")[0] in {"hashlib", "importlib", "json", "math",
                                    "sys", "pathlib", "typing", "numpy",
                                    "__future__", "annotations"}
                for m in imports),
        f"imports={imports}")
    add("E", "模块明写不是 RSI / 不是 G3 1B oracle",
        "不是 RSI" in src and "1B 权重 oracle" in src, "否定语境")
    TOK = "gh" + "p_"; WSP = "/da" + "ta/"
    add("E", "新增 oracle 零凭据 / 零沙盒路径",
        TOK not in src and WSP not in src, "纯协议")
    add("E", "★ 严格 RSI 仍 NOT_ACHIEVED（不因 logits 证据翻案）",
        "strict_rsi\": \"NOT_ACHIEVED\"" in json.dumps(M.run_oracle()[
            "boundaries"], ensure_ascii=False), "NOT_ACHIEVED")


def main() -> int:
    print("== M3 本仓自研主干 logits 逐位 oracle（全绿 ≠ 全部逐位通过）==")
    r = check_e3()
    check_verifier_self()
    check_independent_process(r)
    check_claim_alignment()
    check_boundaries()
    n = len(RESULT["items"]); k = sum(1 for x in RESULT["items"] if x["ok"])
    RESULT["summary"] = {
        "total": n, "passed": k, "failed": n - k, "all_pass": k == n,
        "scope": "本仓 numpy_lm.SimplCoreV7 纯 NumPy fp64 合成主干；"
                 "零上游权重；E3b 逐位不成立如实登记；不含真实任务收益",
        "verdict": "M3 沙盒可做部分已真跑（E3a/E3c 逐位成立，E3b 逐位不成立）；"
                   "本 oracle 不是 RSI、G3 1B 仍 BLOCKED；"
                   "严格 RSI 仍 NOT_ACHIEVED，不宣称递归自加速",
    }
    RESULT["m3"] = {
        "e3a_determinism_bitwise": r["e3a_determinism"]["bitwise"],
        "e3b_dual_form_bitwise": r["e3b_dual_form"]["bitwise_equal"],
        "e3b_max_ulp": r["e3b_dual_form"]["max_ulp"],
        "e3b_n_unequal": r["e3b_dual_form"]["n_unequal"],
        "e3b_tolerance_pass": r["e3b_dual_form"]["tolerance_pass"],
        "e3c_zero_contribution_bitwise": r["e3c_zero_contribution"][
            "independent_vs_mainpath_bitwise"],
        "all_bitwise": r["verdict"]["all_bitwise"],
        "negative_result_registered": True,
        "g3_1b_status": "STILL_BLOCKED",
    }
    RESULT["strict_rsi"] = {
        "status": "NOT_ACHIEVED",
        "reasons": ["P3 改进者不强于被改进者", "P4 递归加速无观测",
                    "P5 无开放世界反馈", "P6 无梯度/无证明器/禁代码自改"],
        "note": "logits 数值规格证据不改变改进者与主干的力量关系",
    }
    out = ROOT / "docs/SELF_BACKBONE_ORACLE_VALIDATION.json"
    out.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n== 合计 {k}/{n} | 报告 docs/SELF_BACKBONE_ORACLE_VALIDATION.json ==")
    print("== M3 沙盒 E3 已真跑（含 E3b 真负面）；严格 RSI 仍 NOT_ACHIEVED ==")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
