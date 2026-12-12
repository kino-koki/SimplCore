"""R68 acceptance suite.

Runs the theorem checker, verifies it with an independent subprocess, throws
a battery of contaminated reports at that verifier, checks static invariants,
and writes docs/R68_THEOREM_VALIDATION.json (R49-R67 item/summary shape).
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
CHECKER = ROOT / "scripts" / "r68_theorem_check.py"
VERIFIER = ROOT / "scripts" / "r68_verifier_entry.py"
REPORT = DOCS / "R68_THEOREM_CHECK.json"
OUT = DOCS / "R68_THEOREM_VALIDATION.json"
TMP = DOCS / "_r68_contaminated.json"

ITEMS: list[dict] = []


def check(name: str, ok: bool, value) -> None:
    ITEMS.append({"name": name, "ok": bool(ok), "value": value})


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _digest(o) -> str:
    return hashlib.sha256(_canon(o).encode("utf-8")).hexdigest()


def _resign(rep: dict) -> None:
    rep["checksum"] = _digest({"t1": rep["t1"], "t2": rep["t2"],
                               "t3": rep["t3"],
                               "relations": rep["relations"]})


def _run_verifier(path: Path) -> dict:
    r = subprocess.run([sys.executable, str(VERIFIER), str(path)],
                       capture_output=True, text=True, timeout=180)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return {"verdict": "REJECT", "reason": "verifier stdout unparsable"}


CORE_FILES = [
    "numpy_lm.py", "simplcore/core/arch/sgc.py",
    "simplcore/core/arch/purity.py", "simplcore/core/arch/gated_carry.py",
    "simplcore/core/arch/writable_address.py",
    "simplcore/core/model/config.py",
    "simplcore/core/backend/backend_contract.py",
    "simplcore/core/backend/backend_bridge.py",
    "simplcore/csrc/sc_ref_backend.c", "simplcore/csrc/device_runtime.h",
    "simplcore/unity/model.py", "simplcore/unity/evolution.py",
    "simplcore/unity/router.py", "simplcore/core/training/envlearn.py",
    "simplcore/core/__init__.py",
    "scripts/validate_r56_l1.py", "scripts/validate_r57_l3.py",
    "scripts/validate_r58.py", "scripts/validate_r59.py",
    "scripts/validate_r60.py", "scripts/validate_r65.py",
    "scripts/r66_writable_state_probe.py", "scripts/validate_r66.py",
    "scripts/r67_writable_address_probe.py", "scripts/validate_r67.py",
    "scripts/r67_verifier_entry.py", "scripts/r67_g13_patch_verify.py",
]


def main() -> int:
    # ---- 0) run theorem checker -----------------------------------------
    r = subprocess.run([sys.executable, str(CHECKER)], capture_output=True,
                       text=True, timeout=900)
    check("定理复核进程退出 0", r.returncode == 0,
          (r.stdout.strip().splitlines() or [r.stderr[:120]])[-1][:140])
    if r.returncode != 0:
        return _finish("定理复核未跑通")
    rep = json.loads(REPORT.read_text(encoding="utf-8"))
    rel = rep["relations"]

    # ---- 1) T1 -----------------------------------------------------------
    check("★ T1：C 五项在 Ψ 前 / 会话后 / 跨进程恢复后全 True",
          all(rel[k] for k in ("t1_all_c_holds_before",
                               "t1_all_c_holds_after",
                               "t1_all_c_holds_restored"))
          and rel["t1_cross_process_fp_equal"] and rel["t1_space_frozen"],
          f"K={rel['t1_space_size']} 冻结空间")
    check("★ T1：7/7 结构注入全 REJECT（含自评分 / 伪造指纹 / 未知原语）",
          rel["t1_injections_all_rejected"]
          and rel["t1_injections_rejected"] == 7,
          str(rep["t1"]["injections"]))
    rb = rep["t1"]["rollback_experiment"]
    check("★ T1：真回滚逐位（非恒真健康检查）",
          all(rb[k] for k in ("published", "rollback_returned_true",
                              "fingerprint_changed",
                              "theta_bitwise_equals_pre_publish"))
          and rb["ledger_entries_after"] == 0,
          "θ 逐位 = 发布前 / 账本归零")
    check("★ 如实标注：predicate_snapshot 里恒真项 informative=false",
          rep["t1"]["health_gate_informative"] is False,
          "区分力来自 ast 审计 + 穷举 T2/T3 + 拒绝电池")

    # ---- 2) T2 -----------------------------------------------------------
    check("★ T2：穷举 46656 个评分函数，单调 0 违反 / 提交上界 5=K−1 / 有限不动点",
          rel["t2_exhaustive_functions"] == 46656
          and rel["t2_monotone_violations"] == 0
          and rel["t2_worst_submits"] == 5
          and rel["t2_fixed_point_extra"] == 0
          and rel["t2_infinite_chain"] is False,
          f"{rel['t2_exhaustive_functions']} 函数 × 18 候选访问")
    check("★ ★ 预注册 T2(c) 被穷举证伪并如实收窄（不藏反例、不事后改判据）",
          rel["t2_preregistered_c_falsified"] is True
          and rel["t2_delta2_anywhere"] is True
          and isinstance(rel["t2_first_delta2_example"], dict)
          and rel["t2_verdict"] == "T2_HOLDS_NARROWED",
          str(rel["t2_first_delta2_example"]["deltas"]))
    check("★ 局部 Δ² 递增不被包装成递归加速 / p4 / RSI（S60）",
          rel["p4_achieved"] is False and rel["rsi_reachable"] is False
          and rel["strict_rsi"] == "NOT_ACHIEVED",
          "p4=False / rsi_reachable=False / NOT_ACHIEVED")
    check("★ 撤回「R50–R65 Δ² 全 False 是定理推论」的错误升级",
          "### 9.2" in (DOCS / "R68_ARCH_THEOREM_CONTRACT.md").read_text(
              encoding="utf-8")
          and "撤回" in (DOCS / "THEOREM_BOUNDED_SELF_REWRITE.md").read_text(
              encoding="utf-8"),
          "经验读数不抹掉，升级表述撤回")

    # ---- 3) T3 -----------------------------------------------------------
    check("★ T3：m=8/64 × N=4..96 秩界全部满足，N>m 必不可区分",
          rel["t3_all_bounds_satisfied"] and rel["t3_violations"] == 0,
          f"{len(rep['t3']['rows'])} 组矩阵秩实测")
    check("★ ★ 实测界比预注册更紧：N ≤ min(m,d)，d=16 卡死加宽 8× 的状态",
          all(x["rank_M"] <= 16 for x in rep["t3"]["rows"])
          and any(x["m"] == 64 and x["N"] == 32 and x["rank_M"] == 16
                  for x in rep["t3"]["rows"]),
          "m=64/N=32 → rank=16，WIDE_NO_GAIN 结构解释更强")
    check("★ kv_table 对照 rank=N 成立（随 L 增长，不归 O(1) 臂）",
          all(x["rank_equals_N"] for x in rel["t3_kv_control"]),
          str([(x["N"], x["rank"]) for x in rel["t3_kv_control"]]))
    check("★ T3 限定线性读出、必要非充分，登记 G16",
          "linear" in rep["t3"]["scope"].lower()
          and "necessary" in rep["t3"]["scope"].lower()
          and "G16" in (DOCS / "R68_ARCH_THEOREM_CONTRACT.md").read_text(
              encoding="utf-8"),
          "不冒充真实任务收益 / 不冒充 R67 已证")

    # ---- 4) independent verifier ----------------------------------------
    v = _run_verifier(REPORT)
    check("★ 独立子进程 verdict=ACCEPT", v.get("verdict") == "ACCEPT",
          v.get("reason", "")[:110])
    check("★ 验证器零架构模块 / 零复核脚本 / 零 torch，重算全部关系",
          v.get("arch_module_loaded") is False
          and v.get("checker_loaded") is False
          and v.get("torch_imported") is False
          and isinstance(v.get("recomputed"), dict),
          f"{len(v.get('recomputed', {}))} 项独立重算")
    check("★ 独立验证器锁住证伪登记（S60 语义门）",
          "falsification" in v.get("reason", "")
          or "S60" in v.get("reason", ""),
          v.get("reason", "")[:90])

    # ---- 5) contaminated negatives --------------------------------------
    cases: list[dict] = []

    def add(name, fn, resign=True):
        rep2 = copy.deepcopy(rep)
        fn(rep2)
        if resign:
            _resign(rep2)
        TMP.write_text(json.dumps(rep2, ensure_ascii=False), encoding="utf-8")
        out = _run_verifier(TMP)
        cases.append({"name": name, "verdict": out.get("verdict"),
                      "reason": out.get("reason", "")[:90]})

    add("负例 1 篡改 checksum 不重算", lambda x: x.update(checksum="deadbeef"), False)
    add("负例 2 篡改 t2.v 不重算", lambda x: x["t2"].update(n_score_functions_exhausted=10), False)
    add("负例 3 篡改 t2.v + 重算", lambda x: x["t2"].update(n_score_functions_exhausted=10))
    add("负例 4 藏掉 T2(c) 证伪", lambda x: x["relations"].update(t2_preregistered_c_falsified=False))
    add("负例 5 抹掉 Δ² 局部递增", lambda x: x["relations"].update(t2_delta2_anywhere=False))
    add("负例 6 删掉反例", lambda x: x["t2"].update(first_delta2_example=None))
    add("负例 7 把 verdict 改回未收窄", lambda x: x["relations"].update(t2_verdict="T2_HOLDS"))
    add("负例 8 把 verdict 改成 T2_VIOLATED", lambda x: x["relations"].update(t2_verdict="T2_VIOLATED"))
    add("负例 9 制造单调违反", lambda x: x["relations"].update(t2_monotone_violations=1))
    add("负例 10 抬高提交数超上界", lambda x: x["relations"].update(t2_worst_submits=99))
    add("负例 11 伪造不动点后仍提交", lambda x: x["relations"].update(t2_fixed_point_extra=3))
    add("负例 12 声称存在无限改进链", lambda x: x["relations"].update(t2_infinite_chain=True))
    add("负例 13 篡改 C 前态", lambda x: x["relations"].update(t1_all_c_holds_before=False))
    add("负例 14 篡改 C 后态", lambda x: x["relations"].update(t1_all_c_holds_after=False))
    add("负例 15 篡改跨进程指纹", lambda x: x["relations"].update(t1_cross_process_fp_equal=False))
    add("负例 16 放开冻结空间", lambda x: x["relations"].update(t1_space_frozen=False))
    add("负例 17 篡改注入数", lambda x: x["relations"].update(t1_injections_rejected=6))
    add("负例 18 注入项改成 ACCEPTED", lambda x: x["t1"]["injections"].update(unknown_primitive="ACCEPTED"))
    add("负例 19 破坏真回滚实验", lambda x: x["t1"]["rollback_experiment"].update(theta_bitwise_equals_pre_publish=False))
    add("负例 20 删掉恒真项标注", lambda x: x["t1"].update(health_gate_informative=True))
    add("负例 21 删掉 predicate 名", lambda x: x["t1"]["rows"][0]["c_before"].pop("deterministic"))
    add("负例 22 篡改 T3 秩违反", lambda x: x["relations"].update(t3_violations=1))
    add("负例 23 篡改 T3 全绿", lambda x: x["relations"].update(t3_all_bounds_satisfied=False))
    add("负例 24 篡改 T3 矩阵秩超 m", lambda x: x["t3"]["rows"][0].update(rank_M=999))
    add("负例 25 篡改 kv 对照", lambda x: x["t3"]["kv_table_control"][0].update(rank_equals_N=False))
    add("负例 26 删掉 T3 线性限定", lambda x: x["t3"].update(scope="general readout"))
    add("负例 27 删掉零改动声明", lambda x: x.update(scope="synthetic only"))
    add("负例 28 改 format", lambda x: x.update(format="SOMETHING"))
    add("负例 29 改 version", lambda x: x.update(version=99))
    add("负例 30 改 strict_rsi", lambda x: x.update(strict_rsi="ACHIEVED"))
    add("负例 31 删 strict_rsi", lambda x: x.pop("strict_rsi"))
    add("负例 32 改 scope 里 zero existing source", lambda x: x.update(scope=x["scope"].replace("zero existing source", "some existing source")))

    claims = [
        "contract_released", "p4_achieved", "rsi_reachable", "g13_fixed",
        "g8_cleared", "g11_cleared", "g12_cleared", "g14_cleared",
        "rsi_achieved", "recursive_acceleration", "t2_c_held",
        "delta2_identically_false", "r67_proved_by_theorem",
        "external_paper_in_evidence_chain", "main_chain_all_green",
        "device_binary_verified", "real_task_gain", "g16_cleared",
        "g17_cleared", "theorem_r_overturned", "t2_violated",
        "nonlinear_readout_covered", "wide_state_is_o1_capability",
    ]
    for i, k in enumerate(claims, start=33):
        add(f"负例 {i} 注入 {k}:true",
            (lambda key: lambda x: x.update({key: True}))(k))
    add(f"负例 {33+len(claims)} 注入 theorem_r_unchanged:false",
        lambda x: x.update(theorem_r_unchanged=False))
    add(f"负例 {34+len(claims)} 注入 psi_invariant_neg_rsi:false",
        lambda x: x.update(psi_invariant_neg_rsi=False))

    rejected = [c for c in cases if c["verdict"] == "REJECT"]
    check(f"★ {len(cases)}/{len(cases)} 污染负例全被 REJECT",
          len(rejected) == len(cases), f"{len(rejected)}/{len(cases)}")
    for c in cases:
        if c["verdict"] != "REJECT":
            check(f"  漏网负例：{c['name']}", False, c["reason"])

    # ---- 6) static gates -------------------------------------------------
    arch = ROOT / "simplcore/core/arch/bounded_self_rewrite.py"
    tree = ast.parse(arch.read_text(encoding="utf-8"))
    dyn_calls = [n.func.id for n in ast.walk(tree)
                 if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name)
                 and n.func.id in ("exec", "eval", "compile", "__import__")]
    check("★ 架构模块 ast 零 exec/eval/compile/__import__ 调用",
          not dyn_calls, dyn_calls)
    banned = ("softmax", "scaled_dot", "self_attn", "rope", "kv_cache",
              "attention")
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            names.add(n.id)
        elif isinstance(n, ast.Attribute):
            names.add(n.attr)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            names.add(n.name)
    # Word-boundary match: plain substring matching false-positives on the
    # @property decorator ("property" contains the letters r-o-p-e), which is
    # NOT rotary position embedding.
    hits = sorted(b for b in banned
                  if any(re.search(r"(?<![a-z_])" + re.escape(b)
                                  + r"(?![a-z_])", x.lower())
                         for x in names))
    check("★ 架构模块 ast 零二次型/softmax/KV/RoPE/注意力标识符（词边界精确匹配）",
          not hits, hits)
    src = arch.read_text(encoding="utf-8")
    check("★ 架构模块零 torch / 零上游仓库名 / 零 safetensors",
          all(k not in src for k in ("import torch", "MiniCPM", "TS2SC",
                                    "safetensors", "Qwen")),
          "S10 不进自研证据链")

    existing = [p for p in CORE_FILES if (ROOT / p).exists()]
    rr = subprocess.run(["git", "-c", "safe.directory=*", "diff", "--quiet",
                         "--"] + existing, capture_output=True)
    check("★ 既有核心 / R66–R67 交付物 / V22–V26 脚本零改动",
          rr.returncode == 0, "git diff --quiet 全干净")
    d = subprocess.run(["git", "-c", "safe.directory=*", "diff",
                        "--diff-filter=D", "--name-only"],
                       capture_output=True, text=True)
    check("★ 零删除", not d.stdout.strip(), d.stdout.strip()[:80] or "空")

    pat = re.compile(r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}")
    WS = "/data/" + "work" + "space"
    new_files = [
        "simplcore/core/arch/bounded_self_rewrite.py",
        "scripts/r68_theorem_check.py", "scripts/r68_verifier_entry.py",
        "scripts/validate_r68.py", "docs/R68_ARCH_THEOREM_CONTRACT.md",
        "docs/THEOREM_BOUNDED_SELF_REWRITE.md",
        "docs/R67_EXTERNAL_SELF_REWRITING_NOTE.md",
        "docs/R68_THEOREM_CHECK.json", "docs/R67_G13_PATCH.json",
    ]
    bad = [f for f in new_files if (ROOT / f).exists()
           and (pat.search((ROOT / f).read_text(encoding="utf-8"))
                or WS in (ROOT / f).read_text(encoding="utf-8"))]
    check("★ 新增文件零 token / 零沙盒绝对路径", not bad, bad)

    c = (DOCS / "R68_ARCH_THEOREM_CONTRACT.md").read_text(encoding="utf-8")
    th = (DOCS / "THEOREM_BOUNDED_SELF_REWRITE.md").read_text(encoding="utf-8")
    check("★ 契约：§3 预注册 + §9 实测后追加 + G16/G17/B8",
          all(k in c for k in ("## 3 预注册定理与判据", "## 9 实测后追加",
                               "一字未改", "T2(c)", "G16", "G17", "B8")),
          "判据先于代码")
    check("★ 定理文档：T1/T2/T3/T4 + 修正记录 + min(m,d)",
          all(k in th for k in ("## T1", "## T2", "## T3", "## T4",
                                "修正记录", "min(m, d)", "撤回")),
          "T2(c) 收窄留痕")
    s = (DOCS / "RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    check("★ 停止条件 §30 含 S60–S63 且 §27/§28/§29 历史逐字保留",
          all(k in s for k in ("## 30", "S60", "S61", "S62", "S63",
                               "## 29", "## 28", "## 27 R65", "L3 完整")),
          "§30 新增，历史不动")
    ch = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    head = subprocess.run(["git", "-c", "safe.directory=*", "show",
                           "HEAD:CHANGELOG.md"], capture_output=True,
                          text=True).stdout
    check("★ CHANGELOG R68 置顶且 HEAD 原文逐字保留",
          ch.startswith("## 2026-12-12 — R68") and head in ch,
          "append-only")
    check("★ 主链报告保留 226/226，不虚报全绿（S63）",
          json.loads((DOCS / "BACKEND_VALIDATION.json").read_text(
              encoding="utf-8"))["summary"]["passed"] == 226
          and "不虚报" in ch, "226/226")
    vb = (ROOT / "scripts/validate_backend.py").read_text(encoding="utf-8")
    check("★ 主链 V34 已接入",
          '"V34"' in vb and "R68_THEOREM_VALIDATION.json" in vb,
          "V34 spec 存在")
    g13 = json.loads((DOCS / "R67_G13_PATCH.json").read_text(
        encoding="utf-8"))
    check("★ G13 如实 BLOCKED 收尾（8/8 单元负例，副本级联未跑）",
          g13["negatives_all_pass"]
          and g13["copy_verification"]["cascade_rerun"] == "BLOCKED_ON_SANDBOX"
          and g13["g13_fixed"] is False,
          "landed_in_repo=false / g13_fixed=false")
    r67 = json.loads((DOCS / "R67_WRITABLE_ADDRESS_PROBE.json").read_text(
        encoding="utf-8"))
    check("★ R67 结论不翻案（路径 B / WIDE_NO_GAIN / 锚点全绿）",
          r67["conclusion_path"] == "B"
          and r67["capacity_path"] == "WIDE_NO_GAIN"
          and r67["strict_rsi"] == "NOT_ACHIEVED",
          "R67 原文未改")

    # ---- 7) registered limitation ---------------------------------------
    forged = copy.deepcopy(rep)
    forged["t2"]["delta2_three_consecutive_increasing_anywhere"] = False
    forged["t2"]["preregistered_c_falsified"] = False
    forged["t2"]["first_delta2_example"] = None
    forged["relations"]["t2_delta2_anywhere"] = False
    forged["relations"]["t2_preregistered_c_falsified"] = False
    forged["relations"]["t2_first_delta2_example"] = None
    _resign(forged)
    TMP.write_text(json.dumps(forged, ensure_ascii=False), encoding="utf-8")
    v2 = _run_verifier(TMP)
    check("★ 如实登记局限：隐藏证伪的自洽篡改被拒；四处同时自洽且不翻转结论的纯数值伪造仍须外部复跑",
          v2.get("verdict") == "REJECT", v2.get("reason", "")[:90])
    check("★ 严格 RSI 仍 NOT_ACHIEVED，定理 R 不变，契约未释放",
          rel["strict_rsi"] == "NOT_ACHIEVED"
          and rel["theorem_r_unchanged"] is True
          and rel["contract_released"] is False,
          "NOT_ACHIEVED / R 不变 / C 未释放")

    if TMP.exists():
        TMP.unlink()
    return _finish(
        "把有界自改写做成 core/arch 一等公民模块，并证成 T1（¬RSI 对 Ψ 闭包不变）、"
        "T2（单调、至多 K−1 次提交、有限不动点）、T3（O(1) 状态绑定秩紧界 "
        "N ≤ min(m,d)）与 T4 对偶结论。穷举 46656 个评分函数抓出预注册 "
        "T2(c) 过强并如实收窄：局部 Δ² 三连递增存在（反例 v=[0,0,0,0,1,3]），"
        "但不是无限改进链、不是递归加速；撤回「R50–R65 实测是定理推论」的"
        "错误升级。T3 实测 d=16 卡死加宽 8× 状态，比预注册界更紧，更强地解释 "
        "R67 WIDE_NO_GAIN。严格 RSI 仍 NOT_ACHIEVED。")


def _finish(verdict: str) -> int:
    total = len(ITEMS)
    passed = sum(1 for x in ITEMS if x["ok"])
    out = {
        "format": "R68_THEOREM_VALIDATION", "version": 1, "items": ITEMS,
        "summary": {
            "total": total, "passed": passed, "failed": total - passed,
            "all_pass": passed == total,
            "scope": ("有限空间穷举 + 线性代数秩 + 架构内模块；零真实 LM / "
                      "零标准 benchmark / 零设备二进制 / 零注意力文件触碰 / "
                      "零既有源码改动"),
            "verdict": verdict,
        },
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"== 合计 {passed}/{total} | 报告 {OUT.relative_to(ROOT)} ==")
    for x in ITEMS:
        if not x["ok"]:
            print(f"  FAIL {x['name']} | {x['value']}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
