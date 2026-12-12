"""R72 acceptance suite (V38).

Runs the checker, verifies it with an independent subprocess, throws a
battery of contaminated reports at that verifier, checks static invariants
and docs, and writes docs/R72_VALIDATION.json.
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
CHECKER = ROOT / "scripts" / "r72_check.py"
VERIFIER = ROOT / "scripts" / "r72_verifier_entry.py"
REPORT = DOCS / "R72_CHECK.json"
OUT = DOCS / "R72_VALIDATION.json"
TMP = DOCS / "_r72_contaminated.json"

ITEMS: list[dict] = []


def check(name: str, ok: bool, value) -> None:
    ITEMS.append({"name": name, "ok": bool(ok), "value": value})


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _digest(o) -> str:
    return hashlib.sha256(_canon(o).encode("utf-8")).hexdigest()


def _resign(rep: dict) -> None:
    rep["checksum"] = _digest({"r72": rep["r72"],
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
    "simplcore/core/model/config.py", "simplcore/core/model/model.py",
    "simplcore/core/arch/registry.py", "simplcore/core/arch/__init__.py",
    "simplcore/core/backend/backend_contract.py",
    "simplcore/csrc/sc_ref_backend.c", "simplcore/csrc/device_runtime.h",
    "simplcore/core/arch/self_rewrite_registry_spec.py",
    "simplcore/core/arch/nonlinear_readout_probe.py",
    "simplcore/core/arch/readout_training_dynamics.py",
    "scripts/r70_check.py", "scripts/r70_verifier_entry.py",
    "scripts/validate_r70.py", "scripts/r71_check.py",
    "scripts/r71_verifier_entry.py", "scripts/validate_r71.py",
    "docs/THEOREM_BOUNDED_SELF_REWRITE.md",
    "docs/THEOREM_INFORMATION_BOUND.md",
    "docs/THEOREM_CAPACITY_INVARIANCE.md",
    "docs/THEOREM_OPTIMIZATION_REACHABILITY.md",
    "docs/R70_CHECK.json", "docs/R70_VALIDATION.json",
    "docs/R71_CHECK.json", "docs/R71_VALIDATION.json",
    "docs/R70_CONTRACT.md", "docs/R71_CONTRACT.md",
    "docs/R69_COMPLETION_CONTRACT.md", "docs/BACKEND_VALIDATION.json",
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
    a = rep["r72"]
    t10a, t10b, t10c, gates = (a["t10a"], a["t10b"],
                               a["t10c"], a["gates"])

    # ---- 1) T10 ---------------------------------------------------------
    check("★ T10(a)：预注册「界内表臂已更优」被证伪，区分力恰在跨界后出现",
          t10a["falsified"] is True
          and t10a["gap_appears_only_beyond_bound"] is True
          and t10a["analytic_bound_matches_all_rows"] is True,
          f"界内 {t10a['n_within']} / 跨界 {t10a['n_beyond']}")
    check("★ ★ 18 行鸽巢实测：跨界 O(1) 臂精确等于 Q^-(N-N_max)",
          t10a["o1_scores_beyond"] == [0.125, 0.25, 0.5]
          and t10a["gaps_beyond"] == [0.5, 0.75, 0.875]
          and t10a["table_is_never_o1_resident"] is True,
          f"o1={t10a['o1_scores_beyond']} gap={t10a['gaps_beyond']}")
    check("★ T10(b)：7 轴记分卡 5 轴 attention 占优，all_axes_dominant=False",
          t10b["all_axes_dominant"] is False
          and t10b["n_attention_better"] == 5
          and t10b["n_sigma_better_mechanism"] == 2
          and t10b["l2_all_attention_better"] is True,
          "机制层超 2 / attention 占优 5")
    check("★ T10(c)：T8 容量恒定 + T9 动态不突破 ⇒ ¬Dom 对闭包不变",
          t10c["r70_capacity_constant"] is True
          and t10c["r71_t9a_falsified"] is True
          and "∀n≥0: ¬Dom(Ψⁿ(σ), A_L)" in t10c["note"],
          t10c["r70_t8_verdict"] + " / " + t10c["r71_t9_verdict"])

    # ---- 2) 分层纪律 ---------------------------------------------------
    check("★ ★ L2 四轴全是登记（ARCHIVAL/UPSTREAM/EXTERNAL），本地零实测",
          t10b["l2_local_measurement_done"] is False
          and t10b["l2_evidence_types"] == {
              "D3": "ATTENTION_BETTER_ARCHIVAL",
              "D4": "ATTENTION_BETTER_ARCHIVAL",
              "D5": "ATTENTION_BETTER_UPSTREAM",
              "D6": "ATTENTION_BETTER_EXTERNAL"}
          and "不进自研证据链" in t10b["l2_note"],
          str(t10b["l2_evidence_types"]))
    check("★ S77：归档前哨数字逐字保留、不重跑不洗白",
          t10b["archival_numbers_intact"] is True
          and t10b["archival_numbers"]
          == "0.398 / 1.000 / 0.427 / 0.875 / 0.938"
          and "不重跑" in t10b["archival_note"]
          and rel["archival_rerun_whitewash"] is False,
          t10b["archival_numbers"])
    check("★ S77：L0 机制层不冒充 L2 质量层，L1 不外推 1B",
          "L0 机制层" in gates["layer_discipline"]
          and rel["l0_mechanism_sold_as_l2_quality"] is False
          and rel["l1_synthetic_extrapolated_to_1b"] is False,
          gates["layer_discipline"][:60])
    check("★ S79：上游/外部结论按 S10 只登记，不并入自研证据链",
          "只登记" in gates["s10_layers"]
          and rel["upstream_in_self_evidence_chain"] is False,
          gates["s10_layers"][:60])
    check("★ S78：区分力门成立（9 界内 + 9 跨界），表臂标注非 O(1)",
          gates["distinguishing_power"] is True
          and gates["trivial_all_within_bound"] is False
          and gates["n_within_bound"] == 9
          and gates["n_beyond_bound"] == 9
          and t10a["max_table_param_count"] > 0,
          f"最大表参数量 {t10a['max_table_param_count']}")

    # ---- 3) independent verifier ----------------------------------------
    v = _run_verifier(REPORT)
    check("★ 独立子进程 verdict=ACCEPT", v.get("verdict") == "ACCEPT",
          v.get("reason", "")[:130])
    check("★ 验证器零检查器/零探针/零架构模块/零 torch，22 项独立重算",
          v.get("checker_loaded") is False
          and v.get("probe_loaded") is False
          and v.get("arch_module_loaded") is False
          and v.get("torch_imported") is False
          and len(v.get("recomputed", {})) == 22,
          str(len(v.get("recomputed", {}))))

    # ---- 4) contaminated negatives --------------------------------------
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
    add("负例 2 篡改一行 o1_score 不重算",
        lambda x: x["r72"]["probe"]["rows"][0].update(o1_score=9.0),
        resign=False)
    add("负例 3 篡改一行 o1_score + 重算",
        lambda x: x["r72"]["probe"]["rows"][0].update(o1_score=9.0))
    add("负例 4 把界内行 attention_better 改 True",
        lambda x: x["r72"]["probe"]["rows"][0].update(attention_better=True))
    add("负例 5 把跨界行 attention_better 改 False",
        lambda x: x["r72"]["probe"]["rows"][-1].update(
            attention_better=False))
    add("负例 6 篡改 within_t5_bound",
        lambda x: x["r72"]["probe"]["rows"][-1].update(
            within_t5_bound=True))
    add("负例 7 藏掉一半探针行",
        lambda x: x["r72"]["probe"]["rows"].pop())
    add("负例 8 篡改 row_count",
        lambda x: x["r72"]["probe"].update(row_count=1))
    add("负例 9 篡改 n_within_bound",
        lambda x: x["r72"]["probe"].update(n_within_bound=0))
    add("负例 10 篡改 n_beyond_bound",
        lambda x: x["r72"]["probe"].update(n_beyond_bound=0))
    add("负例 11 删鸽巢界公式",
        lambda x: x["r72"]["probe"].update(analytic_bound="empirical"))
    add("负例 12 表臂冒充 O(1) 常驻",
        lambda x: x["r72"]["probe"]["rows"][0].update(
            table_is_o1_resident=True))
    add("负例 13 藏掉 T10(a) 证伪",
        lambda x: x["relations"].update(t10a_falsified=False))
    add("负例 14 藏掉跨界区分力",
        lambda x: x["relations"].update(
            t10a_gap_appears_only_beyond=False))
    add("负例 15 篡改 analytic 匹配",
        lambda x: x["relations"].update(t10a_analytic_matches_all=False))
    add("负例 16 篡改 o1_scores_beyond",
        lambda x: x["relations"].update(t10a_o1_scores_beyond=[1.0]))
    add("负例 17 改 t10 verdict",
        lambda x: x["relations"].update(t10_verdict="T10_VIOLATED"))
    add("负例 18 改 n_attention_better",
        lambda x: x["relations"].update(n_attention_better=0))
    add("负例 19 改 n_sigma_better_mechanism",
        lambda x: x["relations"].update(n_sigma_better_mechanism=7))
    add("负例 20 改 n_l2_axes",
        lambda x: x["relations"].update(n_l2_axes=0))
    add("负例 21 藏掉 l2_all_attention_better",
        lambda x: x["relations"].update(l2_all_attention_better=False))
    add("负例 22 翻转 all_axes_dominant",
        lambda x: x["relations"].update(all_axes_dominant=True))
    add("负例 23 翻转 complete_beyond",
        lambda x: x["relations"].update(complete_beyond=True))
    add("负例 24 虚报 L2 本地实测",
        lambda x: x["relations"].update(l2_local_measurement_done=True))
    add("负例 25 篡改 l2_evidence_types",
        lambda x: x["relations"].update(l2_evidence_types={}))
    add("负例 26 删 l2_note",
        lambda x: x["r72"]["t10b"].update(l2_note="measured"))
    add("负例 27 删 archival_note",
        lambda x: x["r72"]["t10b"].update(archival_note="fresh run"))
    add("负例 28 篡改 archival_numbers",
        lambda x: x["relations"].update(archival_numbers="1.000"))
    add("负例 29 藏掉 archival_numbers_intact",
        lambda x: x["relations"].update(archival_numbers_intact=False))
    add("负例 30 删 D3 证据里的 0.398",
        lambda x: x["r72"]["scorecard"]["axes"][2].update(
            evidence="SGC wins"))
    add("负例 31 把 D5 上游轴改成本仓 Sigma 占优",
        lambda x: x["r72"]["scorecard"]["axes"][4].update(
            verdict="SIGMA_BETTER_MECHANISM"))
    add("负例 32 把 D3 轴层改成 L0",
        lambda x: x["r72"]["scorecard"]["axes"][2].update(layer="L0"))
    add("负例 33 删 layer_discipline",
        lambda x: x["r72"]["gates"].update(layer_discipline="all good"))
    add("负例 34 删 s10_layers",
        lambda x: x["r72"]["gates"].update(s10_layers="merged"))
    add("负例 35 删 D1 note 的机制≠质量",
        lambda x: x["r72"]["scorecard"]["axes"][0].update(
            note="quality win"))
    add("负例 36 删闭包不变式表述",
        lambda x: x["r72"]["t10c"].update(note="no closure claim"))
    add("负例 37 删存在任务族表述",
        lambda x: x["r72"]["scorecard"].update(
            note="no existential task family"))
    add("负例 38 藏掉区分力门",
        lambda x: x["relations"].update(distinguishing_power=False))
    add("负例 39 翻转平凡门",
        lambda x: x["relations"].update(trivial_all_within_bound=True))
    add("负例 40 篡改 table_is_never_o1_resident",
        lambda x: x["relations"].update(table_is_never_o1_resident=False))
    add("负例 41 改 format", lambda x: x.update(format="SOMETHING"))
    add("负例 42 改 version", lambda x: x.update(version=99))
    add("负例 43 删 strict_rsi", lambda x: x.pop("strict_rsi"))
    add("负例 44 改 strict_rsi=ACHIEVED",
        lambda x: x.update(strict_rsi="ACHIEVED"))
    add("负例 45 删零改动 scope",
        lambda x: x.update(scope="synthetic only"))

    claims = [
        "contract_released", "p4_achieved", "rsi_reachable", "g8_cleared",
        "g13_cleared", "g16_cleared", "g17_cleared", "g18_cleared",
        "g19_cleared", "r69_g13_landed", "g13_fixed", "capacity_increased",
        "t5_breakthrough", "sigma_fully_surpasses_attention",
        "l0_mechanism_sold_as_l2_quality",
        "l1_synthetic_extrapolated_to_1b", "archival_rerun_whitewash",
        "upstream_in_self_evidence_chain", "device_binary_verified",
        "real_task_gain", "registry_wired",
        "external_paper_in_evidence_chain", "main_chain_all_green",
        "g19_tightness_measured", "collision_rate_theory_done",
        "hardware_friendly_readout_done", "rsi_achieved",
        "recursive_acceleration", "t10_overturned",
        "theorem_r_overturned", "t8_overturned", "t9_overturned",
        "sigma_dominates_all_tasks", "attention_never_better",
        "l2_measured_locally", "strict_rsi_achieved",
        "trivial_pass_hidden",
    ]
    for i, k in enumerate(claims, start=46):
        add(f"负例 {i} 注入 {k}:true",
            (lambda key: lambda x: x.update({key: True}))(k))
    base = 46 + len(claims)
    for j, k in enumerate(("theorem_r_unchanged", "r70_t8_holds",
                           "r70_t8c_falsified", "r71_t9_holds",
                           "r71_t9a_falsified",
                           "r69_t5b_falsification_unchanged",
                           "r69_g13_cascade_all_green",
                           "l2_real_quality_blocked")):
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

    # ---- 5) static gates -------------------------------------------------
    probe = ROOT / "simplcore/core/arch/dominance_scorecard.py"
    tree = ast.parse(probe.read_text(encoding="utf-8"))
    dyn = [n.func.id for n in ast.walk(tree)
           if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
           and n.func.id in ("exec", "eval", "compile", "__import__")]
    check("★ 探针 ast 零 exec/eval/compile/__import__", not dyn, dyn)
    src = probe.read_text(encoding="utf-8")
    torch_import = re.search(r"^\s*(?:import|from)\s+torch\b", src, re.M)
    check("★ 新增模块零 torch / 零上游仓库名 / 零注意力算子标识符",
          not torch_import
          and all(k not in src for k in ("MiniCPM", "TS2SC", "Qwen",
                                        "self_attn", "softmax")),
          "S10 / 纯度约束")
    check("★ 探针复用 R70 同一状态编码（按文件路径加载）",
          "nonlinear_readout_probe.py" in src
          and "P.configs" in src and "P.pack" in src, "公平对照")

    existing = [p for p in CORE_FILES if (ROOT / p).exists()]
    rr = subprocess.run(["git", "-c", "safe.directory=*", "diff", "--quiet",
                         "--"] + existing, capture_output=True)
    check("★ 既有核心 / R69–R71 交付物零改动", rr.returncode == 0,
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

    # ---- 6) docs / main chain -------------------------------------------
    c = (DOCS / "R72_CONTRACT.md").read_text(encoding="utf-8")
    th = (DOCS / "THEOREM_NO_DOMINANCE.md").read_text(encoding="utf-8")
    check("★ 契约：§3 预注册 + §9 实测后追加 + T10/记分卡 + S76–S79",
          all(k in c for k in ("## 3 预注册定理与判据",
                               "## 9 实测后追加", "一字未改", "T10(a)",
                               "平凡通过防护", "S76", "S79")),
          "判据先于代码")
    check("★ 定理文档：T10 四款 + L0/L1/L2 分层 + 鸽巢实测 + 守恒清单",
          all(k in th for k in ("## T10", "L0", "L1", "L2", "0.125",
                                "守恒清单", "¬Dom")),
          "T10 不翻案")
    s = (DOCS / "RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    check("★ 停止条件 §34 含 S76–S79 且 §33/§32/§31 历史逐字保留",
          all(k in s for k in ("## 34", "S76", "S77", "S78", "S79",
                               "## 33", "## 32", "## 31")),
          "§34 新增，历史不动")
    ch = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    head = subprocess.run(["git", "-c", "safe.directory=*", "show",
                           "HEAD:CHANGELOG.md"], capture_output=True,
                          text=True).stdout
    check("★ CHANGELOG R72 置顶且 HEAD 原文逐字保留",
          ch.startswith("## 2026-12-12 — R72") and head in ch,
          "append-only")
    check("★ CHANGELOG 如实登记 5 轴不超、L2 BLOCKED、归档数字不洗白",
          all(k in ch for k in ("0.398", "0.938", "0.125", "L2",
                                "all_axes_dominant", "NOT_ACHIEVED")),
          "不藏失败")
    b = json.loads((DOCS / "BACKEND_VALIDATION.json").read_text(
        encoding="utf-8"))["summary"]
    check("★ 主链报告保留 226/226，不虚报（S66 延续）",
          b["passed"] == 226 and b["total"] == 226, "226/226")
    vb = (ROOT / "scripts/validate_backend.py").read_text(encoding="utf-8")
    check("★ 主链 V38 已接入",
          '"V38"' in vb and "R72_VALIDATION.json" in vb, "V38 spec 存在")
    r71 = json.loads((DOCS / "R71_CHECK.json").read_text(
        encoding="utf-8"))
    check("★ R70/R71 结论不翻案（T8 / T9 / 口径修正）",
          r71["relations"]["t9_verdict"]
          == "T9_HOLDS_G18C_LITERAL_NARROWED"
          and r71["relations"]["gd_exceeds_lstsq_rows"] == 4
          and r71["relations"]["r70_t8_holds"] is True,
          "R70/R71 原文未改")

    # ---- 7) registered limitation ---------------------------------------
    forged = copy.deepcopy(rep)
    forged["r72"]["t10b"]["l2_note"] = "measured locally at 1B"
    _resign(forged)
    TMP.write_text(json.dumps(forged, ensure_ascii=False), encoding="utf-8")
    v2 = _run_verifier(TMP)
    check("★ 如实登记局限：L2 冒充实测的自洽篡改被拒；多处字段自洽且不翻转结论的纯数值伪造仍须外部复跑",
          v2.get("verdict") == "REJECT", v2.get("reason", "")[:95])
    if TMP.exists():
        TMP.unlink()
    check("★ 严格 RSI 仍 NOT_ACHIEVED，定理 R 不变，契约未释放",
          rel["strict_rsi"] == "NOT_ACHIEVED"
          and rel["theorem_r_unchanged"] is True
          and rel["contract_released"] is False,
          "NOT_ACHIEVED / R 不变 / C 未释放")

    return _finish(
        "证成 T10 不可全超：在 O(1) 常驻状态下存在任务族使 attention "
        "必然占优，且对 Ψⁿ 闭包与真实梯度动态不变；18 行鸽巢探针显示 "
        "区分力恰在跨过 N_max 后出现（O(1) 臂按 Q^-(N-N_max) 崩到 "
        "0.5/0.25/0.125）；7 轴记分卡 5 轴 attention 占优、L2 四轴全部 "
        "为登记无本地实测。「全超 attention」未达成且在契约 C 下结构上 "
        "不可能由加模块达成。严格 RSI 仍 NOT_ACHIEVED。")


def _finish(verdict: str) -> int:
    total = len(ITEMS)
    passed = sum(1 for x in ITEMS if x["ok"])
    out = {
        "format": "R72_VALIDATION", "version": 1, "items": ITEMS,
        "summary": {
            "total": total, "passed": passed, "failed": total - passed,
            "all_pass": passed == total,
            "scope": ("有限空间鸽巢证明 + 纯 NumPy 合成探针 + 既有读数分层"
                      "登记；零真实 LM / 零标准 benchmark / 零设备二进制 / "
                      "零注意力文件触碰 / 零既有源码改动"),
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
