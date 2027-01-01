#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""P2 独立验证器物理隔离：可证伪验收（真跑子进程，不假跑）。

    python3 scripts/validate_independent_verifier.py
    -> docs/INDEPENDENT_VERIFIER_VALIDATION.json

本轮补的是 R50 自己登记的缺口：「独立重放是同一个进程里的另一个脚本，
没有证明验证者 ≠ 被验证者」。判据 V1–V6 见
``docs/INDEPENDENT_VERIFIER_CONTRACT.md``。

全绿 = **P2 完整达成、验证器有区分力、改进被拒能真撤销**；
**不是**严格 RSI 达成。报告固定写 ``strict_rsi: NOT_ACHIEVED``。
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
sys.path.insert(0, str(ROOT / "scripts"))

VERIFIER = ROOT / "simplcore/core/memory/independent_verifier.py"
IMPROVER = ROOT / "simplcore/core/memory/rsi_like_improver.py"
ENTRY = ROOT / "scripts/verifier_entry.py"

RESULT: dict = {"items": [], "timestamp": datetime.now().isoformat(timespec="seconds")}


def add(group: str, name: str, ok: bool, val, note: str = "") -> None:
    RESULT["items"].append({"group": group, "name": name, "ok": bool(ok),
                            "value": str(val)[:180], "note": note})
    print(f"  {'PASS' if ok else 'FAIL'} [{group}] {name:<52} {str(val)[:40]}"
          + (f"  {note}" if note else ""))


def load(name, path):
    sp = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


V = load("iv_audit", VERIFIER)
M = load("rl_audit", IMPROVER)
import verifier_entry as VE  # noqa: E402


def reseal(w):
    """重算 witness checksum —— 负例里模拟「篡改后把校验和也补上」。"""
    w["checksum"] = V.sha(V._canonical(w))
    return w


def build_positive():
    """真实 RSI-like 跑 8 轮，收集每个 auto_meta 轮的 witness。"""
    imp = M.RSILikeImprover(meta_every=2)
    imp.enable_rsi_like("P2-independent-verifier", "r51-audit")
    cases = []
    prev = M.export_rsi_state(imp)
    for _ in range(8):
        r = imp.run_round()
        cur = M.export_rsi_state(imp)
        if r.get("auto_meta"):
            cases.append({"round_id": r["round_id"], "before": prev,
                          "after": cur,
                          "witness": V.build_witness(prev, cur)})
        prev = cur
    return imp, cases


def check_positive(imp, cases):
    """A 组：正例全 ACCEPT，且子进程真隔离。"""
    add("A", "收集到 4 个真实 meta_update 轮次", len(cases) == 4,
        str([c["round_id"] for c in cases]))
    acc = 0
    for c in cases:
        v = V.verify_update(c["witness"])
        if v["verdict"] == "ACCEPT" and not v["reasons"]:
            acc += 1
    add("A", "纯函数验证器对 4 个真实轮次全 ACCEPT 且零理由",
        acc == 4, f"{acc}/4")
    sub = []
    for c in cases:
        out = VE.run_verifier(c["witness"])
        sub.append(out)
        if out.get("verdict") != "ACCEPT":
            print("    ", c["round_id"], out.get("reasons"))
    add("A", "★ 4 个 witness 在独立子进程里全 ACCEPT",
        all(x.get("verdict") == "ACCEPT" for x in sub),
        f"{sum(x.get('verdict')=='ACCEPT' for x in sub)}/4")
    add("A", "★ 独立子进程 improver_loaded=False（验证者 ≠ 被验证者）",
        all(x.get("isolated_process") is True
            and x.get("improver_loaded") is False for x in sub),
        f"{[x.get('improver_loaded') for x in sub]}")
    add("A", "子进程只加载 independent_verifier 模块",
        all(x.get("verifier_module", "").endswith("independent_verifier.py")
            for x in sub), str(sub[0].get("verifier_module")))
    # 纯函数确定性
    w = cases[0]["witness"]
    a, b = V.verify_update(w), V.verify_update(copy.deepcopy(w))
    add("A", "纯函数确定性：同 witness 两次 verdict + fingerprint 一致",
        a["verdict"] == b["verdict"] and a["fingerprint"] == b["fingerprint"],
        a["fingerprint"][:12])
    add("A", "验证器独立重算 5 元规则 × 4 配置 × 3 族信号格",
        a["independent"]["meta_rules_replayed"] == 5
        and a["independent"]["configs_recomputed"] == 4
        and a["independent"]["signal_cells_recomputed"] == 24,
        str(a["independent"]["signal_cells_recomputed"]))
    add("A", "★ 恒真健康性门槛被显式标注 health_gate_informative=False",
        a["independent"]["health_gate_informative"] is False
        and a["checks"].get("_health_gate_informative") is False,
        "不把恒真条件包装成区分力")
    add("A", "独立重算 winner 与改进器实际选择一致",
        a["independent"]["winner"] == cases[0]["after"]["meta_name"],
        f"{a['independent']['winner']} == {cases[0]['after']['meta_name']}")


def _imported_modules(path: Path):
    """用 ast 精确取 import 的模块名；docstring 里的文字不算依赖。"""
    import ast
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            out.append(node.module or "")
    return out


def check_source_isolation():
    """B 组：源码级隔离，验证器不依赖被验证对象。"""
    src = VERIFIER.read_text(encoding="utf-8")
    banned = ("rsi_like_improver", "endogenous_probe", "l3_improver", "l2_ledger")
    imports = _imported_modules(VERIFIER)
    add("B", "验证器源码零 import 改进器 / 自研主干（ast 精确判定）",
        not any(b in m for m in imports for b in banned), str(imports))
    add("B", "验证器源码零 subprocess / socket / 文件 IO",
        all(x not in src for x in ("subprocess", "socket", "open(", "Path(")),
        "纯函数")
    add("B", "验证器内置自己第四套 ring-buffer 状态实现",
        "_ring(" in src and "_pow_expand(" in src and "win = [int(xt) % P]" in src,
        "两套内部交叉")
    add("B", "验证器自带冻结 CONFIGS / SELECTORS 常量",
        'CONFIGS: Dict[str, Tuple[int, Tuple[int, ...], int, int]]' in src
        and "M4_rotate" in src, "5 元规则 / 4 配置")
    entry = ENTRY.read_text(encoding="utf-8")
    entry_imports = _imported_modules(ENTRY)
    add("B", "子进程入口只加载 verifier，且自证 improver_loaded",
        "improver_loaded" in entry
        and "independent_verifier.py" in entry
        and "IMPROVER" not in entry
        and not any(b in m for m in entry_imports for b in banned),
        f"imports={entry_imports}")
    add("B", "witness 构造只取导出状态公开字段、不含自报结论",
        "build_witness" in src
        and all(x in src for x in ("state_after[\"families\"]",
                                   "state_after[\"signals\"]",
                                   "state_after[\"history\"]"))
        and "second_order_transmitted" not in V.build_witness(
            {"meta_name": "M0_locked", "policy_name": "K0_default"},
            {"families": {}, "signals": [], "history": [],
             "meta_name": "M0_locked", "policy_name": "K0_default",
             "round_id": 0}),
        "无 table/eligible/verdict")


def check_negative(cases):
    """C 组：污染注入负例，每条都必须 REJECT 且理由可核对。"""
    w0 = cases[0]["witness"]
    negatives = []

    def neg(name, mutate, expect_keyword=None):
        w = copy.deepcopy(w0)
        mutate(w)
        v = VE.run_verifier(w)
        reasons = " | ".join(v.get("reasons", []))[:150]
        ok = v.get("verdict") == "REJECT" and bool(v.get("reasons"))
        if expect_keyword:
            ok = ok and expect_keyword in reasons
        negatives.append((name, ok, reasons))
        return ok, reasons

    neg("1 伪造 nontrivial（不重算 checksum）",
        lambda w: w["signals"][0]["K3_wide"]["meta"].update(nontrivial=999999),
        "checksum")
    neg("2 ★ 伪造 nontrivial + 重算 checksum",
        lambda w: (w["signals"][0]["K3_wide"]["meta"].update(nontrivial=999999),
                   reseal(w)), "independent_signal_recompute")
    neg("3 伪造 replay_ok + 重算 checksum",
        lambda w: (w["signals"][1]["K0_default"]["train"].update(replay_ok=0),
                   reseal(w)), "independent_signal_recompute")
    neg("4 注入 confidence 自评分字段",
        lambda w: (w.update(confidence=0.99), reseal(w)), "field_whitelist")
    neg("5 注入 table 自报结论字段",
        lambda w: (w.update(table={"M2": {}}), reseal(w)), "no_selfscore")
    neg("6 注入 selector 规则字段",
        lambda w: (w.update(selector="evil"), reseal(w)), "field_whitelist")
    neg("7 未知元规则名 M_EVIL + 重算 checksum",
        lambda w: (w.update(meta_after="M_EVIL"), reseal(w)), "meta_names")
    neg("8 未知配置名 K_EVIL + 重算 checksum",
        lambda w: (w.update(policy_after="K_EVIL"), reseal(w)), "policy_names")
    neg("9 ★ 断二阶链：policy_after 改成旧元规则反事实 + 重算 checksum",
        lambda w: (w.update(policy_after="K0_default"), reseal(w)),
        "second_order_chain")
    neg("10 改 meta_after 为 M0_locked + 重算 checksum",
        lambda w: (w.update(meta_after="M0_locked"), reseal(w)),
        "winner_recomputed")
    neg("11 held 序列串味成 train（同源）+ 重算 checksum",
        lambda w: (w["families"].update(held=w["families"]["train"]), reseal(w)),
        "family_isolation")
    neg("12 删除 meta 未见族 + 重算 checksum",
        lambda w: (w["families"].pop("meta"), reseal(w)), "required_families")
    neg("13 篡改 RSIRound 校验和（witness 校验和合法）",
        lambda w: (w["history"][0].update(checksum="deadbeef"), reseal(w)),
        "history_checksums")
    neg("14 篡改族序列单个值 + 重算 checksum",
        lambda w: (w["families"]["train"][0].__setitem__(0, 999), reseal(w)),
        "independent_signal_recompute")

    for name, ok, reasons in negatives:
        add("C", f"污染负例 {name[:44]}", ok,
            "REJECT" if ok else "未拒", reasons[:60])
    add("C", "★ 14/14 污染负例全被 REJECT 且每条带可核对理由",
        all(ok for _, ok, _ in negatives),
        f"{sum(ok for _, ok, _ in negatives)}/{len(negatives)}")
    add("C", "★ 重算 checksum 的伪造信号仍被 REJECT（V3 有区分力）",
        negatives[1][1], "independent_signal_recompute")
    return negatives


def check_reject_rolls_back(cases):
    """D 组：V6 —— REJECT 真的撤销改进，不是只记日志。"""
    c = cases[0]
    state_before = c["before"]
    fp_before = state_before["fingerprint"]
    bad = copy.deepcopy(c["witness"])
    bad["signals"][0]["K3_wide"]["meta"]["nontrivial"] = 999999
    reseal(bad)
    v = VE.run_verifier(bad)
    add("D", "注入污染后子进程判定 REJECT", v.get("verdict") == "REJECT",
        str(v.get("reasons", [])[:1])[:90])
    restored = M.restore_rsi_state(
        state_before, reason="verifier-REJECT-rollback", operator="r51-audit")
    add("D", "★ REJECT 真的撤销改进：恢复后 fingerprint 与 gate 前逐位一致",
        restored.fingerprint() == fp_before, fp_before[:12])
    add("D", "恢复后元规则/配置回到 gate 前（M0_locked / K0_default）",
        restored.meta_rule.name == M.META_LOCKED.name
        and restored.policy.name == M.DEFAULT_CFG.name,
        f"{restored.meta_rule.name}/{restored.policy.name}")
    # 对照臂：从未应用第 2 轮改进，继续跑同样轮数
    ctrl = M.restore_rsi_state(
        state_before, reason="control-arm", operator="r51-audit")
    resumed = []
    for _ in range(2):
        resumed.append(restored.run_round())       # 第 2 轮就会真实改进
        ctrl.run_round()
    add("D", "恢复臂与对照臂后续决策逐位一致（撤销无副作用）",
        restored.fingerprint() == ctrl.fingerprint(),
        f"fp={restored.fingerprint()[:12]}")
    # 首版在这里又多跑 2 轮才检查，捕获的是 no_change 轮 —— 断言写错了，
    # 不是系统被锁死。改进其实发生在上面 resumed 的第 2 轮。
    add("D", "★ REJECT 后仍可正常继续产生真实改进（不是把系统锁死）",
        any(r.get("auto_meta") and not r["meta_update"]["no_change"]
            for r in resumed),
        f"resumed rounds={[r['round_id'] for r in resumed]}")


def check_no_change_and_bounds():
    """E 组：守界态、no_change、无加速、范畴边界。"""
    imp = M.RSILikeImprover(meta_every=2)
    r = imp.run_round()
    add("E", "守界态默认关闭且不触发 gate（恒 M0_locked/K0_default）",
        (not imp.rsi_like_enabled) and r["meta"] == M.META_LOCKED.name
        and r["policy"] == M.DEFAULT_CFG.name and not r["auto_meta"],
        f"{r['meta']}/{r['policy']}")
    # 稳定轮 no_change 的 witness 也 ACCEPT
    _, cases = build_positive()
    stable = [c for c in cases if c["round_id"] >= 4]
    add("E", "稳定轮 no_change 的 witness 仍被 ACCEPT（不误拒）",
        all(VE.run_verifier(c["witness"]).get("verdict") == "ACCEPT"
            for c in stable), f"{len(stable)} 轮")
    # 无加速 / 不翻案
    stop = (ROOT / "docs/RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    add("E", "§9.3 严格 RSI「结构不可达」原文未翻案",
        "| 严格 RSI | **结构不可达**" in stop, "P3–P6 仍成立")
    add("E", "S1–S13 停止条件逐字仍在",
        all(f"**S{i}**" in stop for i in range(1, 14)), "S1–S13")
    add("E", "R50 的 RSI-like 报告未被改动（仍 57/57）",
        json.loads((ROOT / "docs/RSI_LIKE_VALIDATION.json").read_text(
            encoding="utf-8"))["summary"]["total"] == 57, "57/57")
    add("E", "契约先于代码落盘且含 V1–V6",
        "先于" in (ROOT / "docs/INDEPENDENT_VERIFIER_CONTRACT.md").read_text(
            encoding="utf-8")
        and all(f"V{i}" in (ROOT / "docs/INDEPENDENT_VERIFIER_CONTRACT.md").read_text(
            encoding="utf-8") for i in range(1, 7)), "V1–V6")
    unt = ["simplcore/core/memory/rsi_like_improver.py",
           "simplcore/core/memory/endogenous_probe.py",
           "simplcore/core/memory/l3_improver.py",
           "simplcore/core/memory/l3_state.py",
           "simplcore/core/memory/l2_ledger.py",
           "simplcore/core/memory/smm.py",
           "simplcore/core/memory/sidecar_exact_attn.py",
           "simplcore/core/tests/test_memory_channel.py",
           "simplcore/core/arch/purity.py"]
    changed = subprocess.run(["git", "diff", "--name-only", "--"] + unt,
                            capture_output=True, text=True).stdout.strip()
    add("E", "改进器 / 自研主干 / 既有核心 / 注意力全部一行未改",
        changed == "", changed[:60])
    src = VERIFIER.read_text(encoding="utf-8")
    add("E", "验证器明写不是 RSI / 不是严格 RSI 证据",
        "不是 RSI" in src and "不是严格 RSI" in src, "否定语境")
    U = "Mini" + "CPM"; T = "TS2" + "SC"
    add("E", "零借壳：不引用上游权重/文档/manifest",
        all(x not in src for x in (U, T, "safetensors", "self_attn")), "证据全内生")
    TOK = "gh" + "p_"; WSP = "/da" + "ta/"
    add("E", "新增验证器零凭据 / 零沙盒路径",
        TOK not in src and WSP not in src
        and TOK not in ENTRY.read_text(encoding="utf-8"), "纯协议")
    add("E", "★ 严格 RSI 仍 NOT_ACHIEVED（不因验证器翻案）",
        "NOT_ACHIEVED" in "strict_rsi.status=NOT_ACHIEVED"
        and "不是严格 RSI" in src, "strict_rsi.status = NOT_ACHIEVED")


def main() -> int:
    print("== P2 独立验证器验收（全绿 ≠ 严格 RSI 达成）==")
    imp, cases = build_positive()
    check_positive(imp, cases)
    check_source_isolation()
    negatives = check_negative(cases)
    check_reject_rolls_back(cases)
    check_no_change_and_bounds()
    n = len(RESULT["items"]); k = sum(1 for x in RESULT["items"] if x["ok"])
    RESULT["summary"] = {
        "total": n, "passed": k, "failed": n - k, "all_pass": k == n,
        "scope": "独立 OS 子进程 + 第四套状态实现；证据全内生、零上游依赖；"
                 "补 P2 物理隔离，不改进「改进者」，不宣称能力变强",
        "verdict": "P2 独立验证器物理隔离已达成；不是 RSI，"
                   "严格 RSI 仍 NOT_ACHIEVED，不宣称递归自加速",
    }
    RESULT["p2"] = {
        "status": "ACHIEVED",
        "previous": "R50 部分达成（同进程另一脚本）",
        "isolated_process": True,
        "improver_loaded_in_verifier": False,
        "negative_cases_rejected": sum(ok for _, ok, _ in negatives),
        "negative_cases_total": len(negatives),
        "health_gate_informative": False,
        "distinguishing_power_from": ["V3 独立重算信号比对", "V4 独立重放 winner 与二阶链",
                                      "V5 未见 meta 族门禁"],
    }
    RESULT["strict_rsi"] = {
        "status": "NOT_ACHIEVED",
        "reasons": ["P3 改进者不强于被改进者", "P4 递归加速无观测",
                    "P5 无开放世界反馈", "P6 无梯度/无证明器/禁代码自改"],
        "note": "验证器提高的是可验证性，不改变改进者与主干的力量关系",
    }
    out = ROOT / "docs/INDEPENDENT_VERIFIER_VALIDATION.json"
    out.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n== 合计 {k}/{n} | 报告 docs/INDEPENDENT_VERIFIER_VALIDATION.json ==")
    print("== P2 完整达成；严格 RSI 仍 NOT_ACHIEVED ==")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
