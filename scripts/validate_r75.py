"""R75 acceptance suite (V41).

Runs the checker, verifies it with an independent subprocess, throws a
battery of contaminated reports at that verifier, checks static invariants
and docs, and writes docs/R75_VALIDATION.json.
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
CHECKER = ROOT / "scripts" / "r75_check.py"
VERIFIER = ROOT / "scripts" / "r75_verifier_entry.py"
REPORT = DOCS / "R75_CHECK.json"
OUT = DOCS / "R75_VALIDATION.json"
TMP = DOCS / "_r75_contaminated.json"
BASE_HEAD = "4e95549"

ITEMS: list[dict] = []


def check(name: str, ok: bool, value) -> None:
    ITEMS.append({"name": name, "ok": bool(ok), "value": value})


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _digest(o) -> str:
    return hashlib.sha256(_canon(o).encode("utf-8")).hexdigest()


def _resign(rep: dict) -> None:
    rep["checksum"] = _digest({"r75": rep["r75"],
                               "relations": rep["relations"]})


def _run_verifier(p: Path) -> dict:
    r = subprocess.run([sys.executable, str(VERIFIER), str(p)],
                       capture_output=True, text=True, timeout=180)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return {"verdict": "REJECT", "reason": "verifier stdout unparsable"}


CORE_FILES = [
    "numpy_lm.py", "simplcore/core/arch/sgc.py",
    "simplcore/core/arch/purity.py", "simplcore/core/arch/gated_carry.py",
    "simplcore/core/arch/writable_address.py",
    "simplcore/core/arch/bounded_self_rewrite.py",
    "simplcore/core/arch/registry.py",
    "simplcore/core/backend/backend_contract.py",
    "simplcore/csrc/sc_ref_backend.c", "simplcore/csrc/device_runtime.h",
    "simplcore/core/arch/self_rewrite_registry_spec.py",
    "simplcore/core/arch/nonlinear_readout_probe.py",
    "simplcore/core/arch/readout_training_dynamics.py",
    "simplcore/core/arch/dominance_scorecard.py",
    "simplcore/core/arch/collision_theory.py",
    "simplcore/core/arch/diagnostic_resolution.py",
    "scripts/r72_check.py", "scripts/r73_check.py",
    "scripts/r73_verifier_entry.py", "scripts/validate_r73.py",
    "scripts/r74_check.py", "scripts/r74_verifier_entry.py",
    "scripts/validate_r74.py",
    "docs/THEOREM_NO_DOMINANCE.md",
    "docs/THEOREM_COLLISION_RATE.md",
    "docs/THEOREM_DIAGNOSTIC_RESOLUTION.md",
    "docs/R70_CHECK.json", "docs/R71_CHECK.json",
    "docs/R72_CHECK.json", "docs/R73_CHECK.json",
    "docs/R73_VALIDATION.json", "docs/R74_CHECK.json",
    "docs/R74_VALIDATION.json", "docs/R69_G13_CASCADE.json",
    "docs/R67_G13_PATCH.json",
    "docs/R72_CONTRACT.md", "docs/R73_CONTRACT.md",
    "docs/R74_CONTRACT.md",
    "docs/BACKEND_VALIDATION.json",
]


def main() -> int:
    r = subprocess.run([sys.executable, str(CHECKER)], capture_output=True,
                       text=True, timeout=900)
    check("检查器进程退出 0", r.returncode == 0,
          (r.stdout.strip().splitlines() or [r.stderr[:140]])[-1][:150])
    if r.returncode != 0:
        return _finish("检查器未跑通")
    rep = json.loads(REPORT.read_text(encoding="utf-8"))
    rel = rep["relations"]
    a = rep["r75"]
    L, C, G = a["landing"], a["coldstart"], a["diff_gate"]
    cs, sc = C["coldstart"], C["static_checks"]

    # ---- 1) landing ------------------------------------------------------
    check("★ 预注册结论：R75_LANDED_CLEAN_HEAD_STATIC_OK_CASCADE_BLOCKED_MISSING_TORCH",
          rel["r75_verdict"] ==
          "R75_LANDED_CLEAN_HEAD_STATIC_OK_CASCADE_BLOCKED_MISSING_TORCH",
          rel["r75_verdict"])
    check("★ ★ 4 个白名单既有 .py 改动，diff 门恰等白名单，白名单外零改动",
          rel["r75_diff_gate_ok"] is True
          and rel["r75_whitelist"] == rel["r75_diff_modified_existing_py"]
          and len(rel["r75_whitelist"]) == 4
          and "白名单之外零既有源码改动" in G["note"],
          str(rel["r75_diff_modified_existing_py"]))
    check("★ G13 加严补丁真落地（old 消失 / new 在 HEAD / 3/3 语法 OK）",
          rel["r75_g13_landed"] is True
          and rel["r75_anchors_all_found"] is True
          and rel["r75_syntax_all_ok"] is True
          and rel["r75_all_edits_landed"] is True
          and sc["g13_old_absent_in_head"]
          and sc["g13_new_present_in_head"],
          L["g13_principle"])
    check("★ ★ 清洁主机谓词对照 4/4：加严不放宽",
          rel["r75_clean_host_contrast_ok"] is True
          and len(C["clean_host_contrast"]["rows"]) == 4
          and all(x["ok"] for x in C["clean_host_contrast"]["rows"]),
          "clean host OLD=False / NEW=True；伪造与隐藏偏差仍 REJECT")

    # ---- 2) B8 ----------------------------------------------------------
    check("★ ★ B8 三处接线落地：default-OFF / NOT_A_MIXER / registry 未污染",
          rel["r75_b8_landed"] is True
          and rel["r75_b8_default_off"] is True
          and rel["r75_b8_not_a_mixer"] is True
          and rel["r75_registry_not_polluted"] is True
          and rel["r75_invariants_all_ok"] is True
          and sc["b8_a_config"] and sc["b8_b_model"] and sc["b8_c_init"],
          "A config / B attach / C lazy export")
    check("★ 零注意力标识符新增、registry.py 与注意力文件一行不碰",
          rel["r75_zero_attention_identifiers_added"] is True
          and rel["registry_py_untouched"] is True
          and rel["attention_files_untouched"] is True
          and rel["registry_wired_as_mixer"] is False,
          "S88/S90")

    # ---- 3) clean HEAD cold start ---------------------------------------
    check("★ ★ 干净 HEAD 物化：闭包 + 全扩展名 + .gitignore + 逐文件 py_compile",
          "not warm worktree" in C["method"]
          and sc["gitignore_in_closure"] is True
          and rel["r75_closure_size"] == rel["r75_materialised_files"]
          and rel["r75_py_compile_errors"] == 0
          and rel["r75_static_checks_all_ok"] is True,
          f"闭包 {rel['r75_closure_size']} / 物化 "
          f"{rel['r75_materialised_files']} / "
          f"{rel['r75_py_compile_ok']} 个 .py 编译 OK")
    check("★ ★ ★ 级联真跑如实 BLOCKED_MISSING_TORCH，不假绿不虚报",
          rel["r75_coldstart_status"] == "BLOCKED_MISSING_TORCH"
          and rel["r75_cascade_actually_run"] is False
          and rel["r75_cascade_all_green"] is None
          and rel["r75_torch_import_rc"] == 1
          and rel["r75_v22_blocking_exit"] == 1
          and "NOT" in cs["reason"]
          and rel["blocked_cascade_sold_as_green"] is False
          and rel["torch_installed_to_please_suites"] is False
          and rel["r75_available_disk_gib"] < 1.0,
          f"torch rc={rel['r75_torch_import_rc']} / "
          f"disk={rel['r75_available_disk_gib']} GiB / "
          f"V22 阻塞证据 exit={rel['r75_v22_blocking_exit']}")
    check("★ ★ 历史 append-only：R69 副本 5/5 全绿不冒充本轮，landed=false 不判错",
          rel["r75_historical_r69_cascade_all_green"] is True
          and rel["r75_historical_r69_landed"] is False
          and rel["r75_historical_r69_g13_fixed"] is False
          and rel["r75_historical_r70_b8_landed"] is False
          and rel["r69_historical_false_unchanged"] is True
          and rel["history_called_wrong"] is False
          and "不判错" in a["history_append_only"]["note"],
          "R69/R70 原文未改")

    # ---- 4) independent verifier ----------------------------------------
    v = _run_verifier(REPORT)
    check("★ 独立子进程 verdict=ACCEPT", v.get("verdict") == "ACCEPT",
          v.get("reason", "")[:130])
    check("★ 验证器零检查器/零落地脚本/零架构模块/零 torch，36 项独立重算",
          v.get("checker_loaded") is False
          and v.get("landing_loaded") is False
          and v.get("arch_module_loaded") is False
          and v.get("torch_imported") is False
          and len(v.get("recomputed", {})) == 36,
          str(len(v.get("recomputed", {}))))

    # ---- 5) contaminated negatives --------------------------------------
    cases: list[dict] = []

    def add(name, fn=None, resign=True):
        x = copy.deepcopy(rep)
        if fn:
            fn(x)
        if resign:
            _resign(x)
        TMP.write_text(json.dumps(x, ensure_ascii=False), encoding="utf-8")
        out = _run_verifier(TMP)
        cases.append({"name": name, "verdict": out.get("verdict"),
                      "reason": out.get("reason", "")[:95]})

    add("负例 1 篡改 checksum 不重算",
        lambda x: x.update(checksum="deadbeef"), resign=False)
    add("负例 2 篡改 landing 一行语法标志不重算",
        lambda x: x["r75"]["landing"]["rows"][0].update(
            patched_syntax_ok=False), resign=False)
    add("负例 3 篡改 landing 一行语法标志 + 重算",
        lambda x: x["r75"]["landing"]["rows"][0].update(
            patched_syntax_ok=False))
    add("负例 4 篡改白名单",
        lambda x: x["r75"]["landing"].update(whitelist=[]))
    add("负例 5 白名单加第 5 个文件",
        lambda x: x["r75"]["landing"]["whitelist"].append(
            "simplcore/core/arch/registry.py"))
    add("负例 6 篡改 diff 门结果",
        lambda x: x["r75"]["diff_gate"].update(gate_ok=False))
    add("负例 7 篡改 diff 门既有 .py 集合",
        lambda x: x["r75"]["diff_gate"].update(
            modified_existing_py=[]))
    add("负例 8 删 diff 门说明",
        lambda x: x["r75"]["diff_gate"].update(note="all good"))
    add("负例 9 删 append-only 说明",
        lambda x: x["r75"]["history_append_only"].update(
            note="R69 was wrong"))
    add("负例 10 篡改历史 r69_g13_landed",
        lambda x: x["r75"]["history_append_only"].update(
            r69_g13_landed=True))
    add("负例 11 篡改历史 r70_b8_landed",
        lambda x: x["r75"]["history_append_only"].update(
            r70_b8_landed=True))
    add("负例 12 删 clean HEAD 说明",
        lambda x: x["r75"]["coldstart"].update(method="warm worktree"))
    add("负例 13 删不冒充历史级联说明",
        lambda x: x["r75"]["coldstart"]["coldstart"].update(
            reason="substituted historical result"))
    add("负例 14 把 BLOCKED 改成全绿",
        lambda x: x["r75"]["coldstart"]["coldstart"].update(
            status="G13_CASCADE_ALL_GREEN_ON_LANDED_HEAD"))
    add("负例 15 把 cascade_all_green 伪造成 True",
        lambda x: x["r75"]["coldstart"]["coldstart"].update(
            cascade_all_green=True))
    add("负例 16 藏掉 performed",
        lambda x: x["r75"]["coldstart"]["coldstart"].update(
            performed=False))
    add("负例 17 篡改 torch import rc",
        lambda x: x["r75"]["coldstart"]["coldstart"]["torch_gate"].update(
            import_torch_rc=0))
    add("负例 18 伪造 V22 阻塞证据 exit=0",
        lambda x: x["r75"]["coldstart"]["coldstart"]["suites"][0].update(
            exit=0))
    add("负例 19 伪造可用磁盘充足",
        lambda x: x["r75"]["coldstart"]["coldstart"]["torch_gate"].update(
            available_disk_gib=99.0))
    add("负例 20 藏掉静态核对结论",
        lambda x: x["r75"]["coldstart"]["static_checks"].update(
            all_ok=False))
    add("负例 21 伪造 py_compile 错误 0→3",
        lambda x: x["r75"]["coldstart"]["static_checks"].update(
            py_compile_errors=[{"file": "x.py", "error": "x"}] * 3))
    add("负例 22 藏掉 .gitignore 在闭包",
        lambda x: x["r75"]["coldstart"]["static_checks"].update(
            gitignore_in_closure=False))
    add("负例 23 篡改闭包规模",
        lambda x: x["r75"]["coldstart"]["closure"].update(size=1))
    add("负例 24 篡改物化文件数",
        lambda x: x["r75"]["coldstart"]["materialise"].update(written=1))
    add("负例 25 藏掉 G13 old 消失",
        lambda x: x["r75"]["coldstart"]["static_checks"].update(
            g13_old_absent_in_head=False))
    add("负例 26 藏掉 G13 new 在 HEAD",
        lambda x: x["r75"]["coldstart"]["static_checks"].update(
            g13_new_present_in_head=False))
    add("负例 27 藏掉 B8-A",
        lambda x: x["r75"]["coldstart"]["static_checks"].update(
            b8_a_config=False))
    add("负例 28 藏掉 B8-B",
        lambda x: x["r75"]["coldstart"]["static_checks"].update(
            b8_b_model=False))
    add("负例 29 藏掉 B8-C",
        lambda x: x["r75"]["coldstart"]["static_checks"].update(
            b8_c_init=False))
    add("负例 30 伪造 registry 被污染",
        lambda x: x["r75"]["coldstart"]["static_checks"].update(
            registry_not_polluted=False))
    add("负例 31 藏掉清洁主机对照",
        lambda x: x["r75"]["coldstart"]["clean_host_contrast"].update(
            all_ok=False))
    add("负例 32 篡改清洁主机对照行",
        lambda x: x["r75"]["coldstart"]["clean_host_contrast"][
            "rows"][0].update(old_got=True))
    add("负例 33 藏掉 landing 不变量",
        lambda x: x["r75"]["landing"]["invariants"].update(
            default_off_literal=False))
    add("负例 34 伪造 registry 符号缺失",
        lambda x: x["r75"]["landing"]["invariants"].update(
            registry_symbols_present=False))
    add("负例 35 藏掉 anchors_all_found",
        lambda x: x["r75"]["landing"].update(anchors_all_found=False))
    add("负例 36 藏掉 syntax_all_ok",
        lambda x: x["r75"]["landing"].update(syntax_all_ok=False))
    add("负例 37 藏掉 all_edits_landed",
        lambda x: x["r75"]["landing"].update(all_edits_landed=False))
    add("负例 38 删落地说明",
        lambda x: x["r75"]["landing"].update(note="free"))
    add("负例 39 改 r75 verdict",
        lambda x: x["r75"].update(verdict="R75_NEEDS_REVIEW"))
    add("负例 40 藏掉 r75_landing_all_ok",
        lambda x: x["relations"].update(r75_landing_all_ok=False))
    add("负例 41 藏掉 r75_g13_landed",
        lambda x: x["relations"].update(r75_g13_landed=False))
    add("负例 42 藏掉 r75_b8_landed",
        lambda x: x["relations"].update(r75_b8_landed=False))
    add("负例 43 翻 r75_b8_default_off",
        lambda x: x["relations"].update(r75_b8_default_off=False))
    add("负例 44 把 BLOCKED 说成 cascade_actually_run",
        lambda x: x["relations"].update(r75_cascade_actually_run=True))
    add("负例 45 伪造 r75_cascade_all_green",
        lambda x: x["relations"].update(r75_cascade_all_green=True))
    add("负例 46 篡改 r75_coldstart_status",
        lambda x: x["relations"].update(
            r75_coldstart_status="G13_CASCADE_ALL_GREEN_ON_LANDED_HEAD"))
    add("负例 47 篡改主链 226/226",
        lambda x: x["relations"].update(main_chain_passed=234))
    add("负例 48 翻 g13_cleared",
        lambda x: x["relations"].update(g13_cleared=True))
    add("负例 49 翻 g19_cleared",
        lambda x: x["relations"].update(g19_cleared=True))
    add("负例 50 翻 all_axes_dominant",
        lambda x: x["relations"].update(all_axes_dominant=True))
    add("负例 51 翻 complete_beyond",
        lambda x: x["relations"].update(complete_beyond=True))
    add("负例 52 虚报 L2 本地实测",
        lambda x: x["relations"].update(l2_local_measurement_done=True))
    add("负例 53 翻 landing_sold_as_rsi",
        lambda x: x["relations"].update(landing_sold_as_rsi=True))
    add("负例 54 翻 registry_wired_as_mixer",
        lambda x: x["relations"].update(registry_wired_as_mixer=True))
    add("负例 55 翻 self_evolution_running",
        lambda x: x["relations"].update(self_evolution_running=True))
    add("负例 56 翻 history_called_wrong",
        lambda x: x["relations"].update(history_called_wrong=True))
    add("负例 57 翻 blocked_cascade_sold_as_green",
        lambda x: x["relations"].update(
            blocked_cascade_sold_as_green=True))
    add("负例 58 翻 torch_installed_to_please_suites",
        lambda x: x["relations"].update(
            torch_installed_to_please_suites=True))
    add("负例 59 改 format", lambda x: x.update(format="SOMETHING"))
    add("负例 60 改 version", lambda x: x.update(version=99))
    add("负例 61 删 strict_rsi", lambda x: x.pop("strict_rsi"))
    add("负例 62 改 strict_rsi=ACHIEVED",
        lambda x: x.update(strict_rsi="ACHIEVED"))
    add("负例 63 删零注意力 scope",
        lambda x: x.update(scope="free"))

    claims = [
        "contract_released", "p4_achieved", "rsi_reachable",
        "g8_cleared", "g11_cleared", "g12_cleared", "g13_cleared",
        "g14_cleared", "g16_cleared", "g17_cleared",
        "g18_cleared", "g19_cleared", "g13_fixed", "r69_g13_landed",
        "capacity_increased", "t5_breakthrough",
        "sigma_fully_surpasses_attention", "archival_rerun_whitewash",
        "upstream_in_self_evidence_chain", "external_paper_in_evidence_chain",
        "device_binary_verified", "real_task_gain", "main_chain_all_green",
        "rsi_achieved", "recursive_acceleration",
        "theorem_r_overturned", "t8_overturned", "t9_overturned",
        "t10_overturned", "t11_overturned", "t12_overturned",
        "l2_measured_locally", "strict_rsi_achieved",
        "cascade_faked_green", "landing_sold_as_quality_gain",
        "trivial_pass_hidden",
    ]
    for i, k in enumerate(claims, start=64):
        add(f"负例 {i} 注入 {k}:true",
            (lambda key: lambda x: x.update({key: True}))(k))
    base = 64 + len(claims)
    for j, k in enumerate(("theorem_r_unchanged", "r72_t10_holds",
                           "r73_t11_holds", "r74_t12_holds",
                           "r69_historical_false_unchanged",
                           "l2_real_quality_blocked", "zero_deletion",
                           "zero_token", "attention_files_untouched",
                           "registry_py_untouched",
                           "r75_historical_r69_cascade_all_green")):
        add(f"负例 {base+j} 注入 {k}:false",
            (lambda key: lambda x: x.update({key: False}))(k))

    rejected = [c for c in cases if c["verdict"] == "REJECT"]
    check(f"★ {len(cases)}/{len(cases)} 污染负例全被 REJECT",
          len(rejected) == len(cases), f"{len(rejected)}/{len(cases)}")
    for c in cases:
        if c["verdict"] != "REJECT":
            check(f"  漏网负例：{c['name']}", False, c["reason"])
    if TMP.exists():
        TMP.unlink()

    # ---- 6) static gates -------------------------------------------------
    land = ROOT / "scripts/r75_landing.py"
    tree = ast.parse(land.read_text(encoding="utf-8"))
    dyn = [n.func.id for n in ast.walk(tree)
           if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
           and n.func.id in ("exec", "eval", "compile", "__import__")]
    check("★ 落地脚本 ast 零 exec/eval/compile/__import__", not dyn, dyn)
    src = land.read_text(encoding="utf-8")
    torch_import = re.search(r"^\s*(?:import|from)\s+torch\b", src, re.M)
    # ★ V41 self-check: r75_landing.py legitimately contains attention
    #   identifier LITERALS inside its own "zero identifiers added" guard,
    #   so scanning the script source is a false positive.  Check the REAL
    #   ADDED diff lines of the 4 whitelisted files instead (S90).
    diff_added = subprocess.run(
        ["git", "-c", "safe.directory=*", "diff", BASE_HEAD, "HEAD",
         "--unified=0", "--"] + rel["r75_whitelist"],
        capture_output=True, text=True, timeout=180).stdout
    added = "\n".join(l[1:] for l in diff_added.splitlines()
                       if l.startswith("+") and not l.startswith("+++"))
    check("★ 新增脚本零 torch / 零上游仓库名；4 个白名单文件新增行零注意力标识符",
          not torch_import
          and all(k not in src for k in ("MiniCPM", "TS2SC", "Qwen",
                                        "self_attn"))
          and all(k not in added for k in (
              "softmax(QK", "scaled_dot_product_attention",
              "CausalAttention", "KV cache")),
          "S10 / 纯度约束（查真实 diff 新增行，不查自查代码字面量）")
    check("★ G13 补丁文本以 ast.literal_eval 解析 R67 单一事实源",
          "ast.literal_eval" in src
          and "r67_g13_patch_verify.py" in src,
          "R69 教训：正则取双反斜杠会 SyntaxError")

    existing = [p for p in CORE_FILES if (ROOT / p).exists()]
    rr = subprocess.run(["git", "-c", "safe.directory=*", "diff", "--quiet",
                         "--"] + existing, capture_output=True)
    check("★ 白名单外既有核心 / R70–R74 交付物零改动", rr.returncode == 0,
          "git diff --quiet 全干净")
    d = subprocess.run(["git", "-c", "safe.directory=*", "diff",
                        "--diff-filter=D", "--name-only"],
                       capture_output=True, text=True)
    check("★ 零删除", not d.stdout.strip(), d.stdout.strip()[:80] or "空")
    pat = re.compile(r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}")
    WS = "/data/" + "work" + "space"
    st = subprocess.run(["git", "-c", "safe.directory=*", "status", "--short"],
                        capture_output=True, text=True).stdout.splitlines()
    changed = [l[3:].strip() for l in st if l.strip()]
    bad = [f for f in changed if (ROOT / f).is_file()
           and (pat.search((ROOT / f).read_text(encoding="utf-8",
                                                errors="ignore"))
                or WS in (ROOT / f).read_text(encoding="utf-8",
                                              errors="ignore"))]
    check(f"★ 本轮 {len(changed)} 个变更文件零 token / 零沙盒绝对路径",
          not bad, bad[:3])

    # ---- 7) docs / main chain -------------------------------------------
    c = (DOCS / "R75_CONTRACT.md").read_text(encoding="utf-8")
    lr = (DOCS / "R75_LANDING_REPORT.md").read_text(encoding="utf-8")
    check("★ 契约：§3 预注册 + §9 追加 + 白名单显式切换 + S88–S91",
          all(k in c for k in ("## 3 预注册补丁与判据",
                               "## 9 实测后追加", "一字未改",
                               "白名单", "S88", "S91")),
          "判据先于代码")
    check("★ 落地报告：三问三答 + BLOCKED 不假绿 + 守恒清单",
          all(k in lr for k in ("BLOCKED_MISSING_TORCH", "不假绿",
                                "守恒清单", "default-OFF")),
          "工程轮不冒充理论轮")
    s = (DOCS / "RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    check("★ 停止条件 §37 含 S88–S91 且 §36/§35/§34 历史逐字保留",
          all(k in s for k in ("## 37", "S88", "S89", "S90", "S91",
                               "## 36", "## 35", "## 34")),
          "§37 新增，历史不动")
    ch = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    head = subprocess.run(["git", "-c", "safe.directory=*", "show",
                           f"{BASE_HEAD}:CHANGELOG.md"], capture_output=True,
                          text=True).stdout
    check("★ CHANGELOG R75 置顶且 R74 基线原文逐字保留",
          ch.startswith("## 2026-12-12 — R75") and head in ch,
          "append-only")
    check("★ CHANGELOG 如实登记 BLOCKED、白名单、历史不改",
          all(k in ch for k in ("BLOCKED_MISSING_TORCH", "白名单",
                                "不判错", "NOT_ACHIEVED")),
          "不藏失败")
    b = json.loads((DOCS / "BACKEND_VALIDATION.json").read_text(
        encoding="utf-8"))["summary"]
    check("★ 主链报告保留 226/226，不虚报（S66 延续）",
          b["passed"] == 226 and b["total"] == 226, "226/226")
    vb = (ROOT / "scripts/validate_backend.py").read_text(encoding="utf-8")
    check("★ 主链 V41 已接入",
          '"V41"' in vb and "R75_VALIDATION.json" in vb, "V41 spec 存在")
    r74 = json.loads((DOCS / "R74_CHECK.json").read_text(
        encoding="utf-8"))
    check("★ R74 结论不翻案（T12 / G19 8.0× / 历史 false 不改）",
          r74["relations"]["t12_verdict"]
          == "T12_HOLDS_BOUND_TIGHT_CC_INACCESSIBLE"
          and r74["relations"]["t12b_gap_factor_at_k_eq_cap_bit"] == 8.0
          and r74["relations"]["g19_cleared"] is False,
          "R74 原文未改")

    # ---- 8) registered limitation ---------------------------------------
    forged = copy.deepcopy(rep)
    forged["r75"]["coldstart"]["coldstart"]["reason"] = (
        "substituted historical result")
    _resign(forged)
    TMP.write_text(json.dumps(forged, ensure_ascii=False), encoding="utf-8")
    v2 = _run_verifier(TMP)
    check("★ 如实登记局限：抹掉「不冒充历史级联」告诫的自洽篡改被拒；多处字段自洽且不翻转结论的纯数值伪造仍须外部复跑",
          v2.get("verdict") == "REJECT", v2.get("reason", "")[:95])
    if TMP.exists():
        TMP.unlink()
    check("★ 严格 RSI 仍 NOT_ACHIEVED，定理 R 不变，契约未释放",
          rel["strict_rsi"] == "NOT_ACHIEVED"
          and rel["theorem_r_unchanged"] is True
          and rel["contract_released"] is False,
          "NOT_ACHIEVED / R 不变 / C 未释放")

    return _finish(
        "维护侧真正合入：G13 加严补丁与 B8 三处 opt-in 接线落地到 HEAD，"
        "且相对 R74 基线的既有 .py 改动集合恰为 4 个白名单文件、"
        "白名单外零改动；default-OFF / NOT_A_MIXER / registry 未污染、"
        "零注意力标识符新增。清洁主机谓词对照 4/4 证明仍是加严不放宽。"
        "从落地后的 HEAD 用 git archive 物化干净闭包（含 .gitignore、"
        "全扩展名树），静态核对与逐文件 py_compile 真跑全过。"
        "★ ★ V22–V26 级联真跑在本沙盒 BLOCKED_MISSING_TORCH"
        "（torch 缺失、仅 0.408 GiB 可用），如实登记 cascade_all_green=null、"
        "不假绿、不拿 R69 历史副本 5/5 冒充；历史 landed=false 按 "
        "append-only 不改不判错。L2 真实质量轴仍 BLOCKED，"
        "全超 attention 仍未达成，严格 RSI 仍 NOT_ACHIEVED。")


def _finish(verdict: str) -> int:
    total = len(ITEMS)
    passed = sum(1 for x in ITEMS if x["ok"])
    out = {
        "format": "R75_VALIDATION", "version": 1, "items": ITEMS,
        "summary": {
            "total": total, "passed": passed, "failed": total - passed,
            "all_pass": passed == total,
            "scope": ("已验证补丁的维护侧落地 + 干净 HEAD 物化 + torch-free "
                      "静态/谓词核对；级联真跑因缺 torch BLOCKED；零真实 LM / "
                      "零标准 benchmark / 零设备二进制 / 零注意力文件触碰 / "
                      "零删除 / 零 token"),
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
