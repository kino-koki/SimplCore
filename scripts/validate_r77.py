"""R77 acceptance suite (V43).

Runs the checker, verifies it with an independent subprocess, throws a
battery of contaminated reports at that verifier, checks static invariants
and docs, and writes docs/R77_VALIDATION.json.

★ This round's verdict is T14_NEEDS_REVIEW (a preregistered gate was HIT),
  so the suite asserts that outcome is reported HONESTLY, not that T14 holds.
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
CHECKER = ROOT / "scripts" / "r77_check.py"
VERIFIER = ROOT / "scripts" / "r77_verifier_entry.py"
REPORT = DOCS / "R77_CHECK.json"
OUT = DOCS / "R77_VALIDATION.json"
TMP = DOCS / "_r77_contaminated.json"
BASE_HEAD = "81162bd"       # R76 head

ITEMS: list[dict] = []


def check(name: str, ok: bool, value) -> None:
    ITEMS.append({"name": name, "ok": bool(ok), "value": value})


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _digest(o) -> str:
    return hashlib.sha256(_canon(o).encode("utf-8")).hexdigest()


def _resign(rep: dict) -> None:
    rep["checksum"] = _digest({"r77": rep["r77"],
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
    "simplcore/core/model/config.py",
    "simplcore/core/model/model.py",
    "simplcore/core/arch/__init__.py",
    "scripts/validate_r56_l1.py",
    "simplcore/core/backend/backend_contract.py",
    "simplcore/csrc/sc_ref_backend.c", "simplcore/csrc/device_runtime.h",
    "simplcore/core/arch/self_rewrite_registry_spec.py",
    "simplcore/core/arch/nonlinear_readout_probe.py",
    "simplcore/core/arch/readout_training_dynamics.py",
    "simplcore/core/arch/dominance_scorecard.py",
    "simplcore/core/arch/collision_theory.py",
    "simplcore/core/arch/diagnostic_resolution.py",
    "simplcore/core/arch/wiring_enabled_probe.py",
    "scripts/r75_check.py", "scripts/r76_check.py",
    "scripts/r76_verifier_entry.py", "scripts/validate_r76.py",
    "docs/THEOREM_NO_DOMINANCE.md",
    "docs/THEOREM_COLLISION_RATE.md",
    "docs/THEOREM_DIAGNOSTIC_RESOLUTION.md",
    "docs/THEOREM_WIRING_ENABLED_INVARIANCE.md",
    "docs/R70_CHECK.json", "docs/R71_CHECK.json",
    "docs/R72_CHECK.json", "docs/R73_CHECK.json",
    "docs/R74_CHECK.json", "docs/R75_CHECK.json",
    "docs/R76_CHECK.json", "docs/R76_VALIDATION.json",
    "docs/R75_COLDSTART.json", "docs/R75_LANDING.json",
    "docs/R69_G13_CASCADE.json", "docs/R67_G13_PATCH.json",
    "docs/R76_CONTRACT.md", "docs/R75_CONTRACT.md",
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
    a = rep["r77"]
    t14a, t14b, t14c = a["t14a"], a["t14b"], a["t14c"]
    P, g, st, ra = (a["probe"], a["probe"]["grid"],
                    a["probe"]["star_joint"],
                    a["probe"]["relations_audit"])

    # ---- 1) honest verdict ----------------------------------------------
    check("★ ★ 预注册结论：T14_NEEDS_REVIEW（冲突门命中，不洗掉）",
          rel["t14_verdict"] == "T14_NEEDS_REVIEW"
          and rel["t14a_prime_hit"] is True
          and rel["t14a_prime_falsified"] is False
          and rel["conflict_washed_away"] is False,
          rel["t14_verdict"])
    check("★ ★ T14(a′) 被命中：65 个共享键里 1 个同名元数据键复用",
          rel["t14a_n_shared_keys"] == 65
          and rel["t14a_n_keys_union"] == 316
          and rel["t14a_n_conflicting_keys"] == 1
          and rel["t14a_conflicts"] == [
              {"key": "probe_row_count",
               "values": ["18", "189", "270"]}]
          and rel["t14a_boolean_conclusion_conflicts"] == []
          and "不是布尔结论矛盾" in t14a["classification"]
          and "契约先于代码把自己钉住了" in t14a["note"],
          "probe_row_count 18/270/189，非结论矛盾")
    check("★ 结论型冻结键零冲突：strict_rsi 7/7、g19_cleared 7/7",
          rel["t14a_strict_rsi_all_not_achieved"] is True
          and rel["t14a_g19_all_false"] is True
          and rel["t14a_axes_all_false"] is True
          and rel["t14a_l2_blocked_all_true"] is True
          and rel["t14a_frozen"]["strict_rsi"]["n_rounds"] == 7,
          "命名卫生债，不是证据链结论裂缝")

    # ---- 2) joint witness & grids ---------------------------------------
    check("★ ★ T14(b′) 被证伪：σ* 上 14/14 联合判据同时为真",
          rel["t14b_prime_falsified"] is True
          and rel["t14b_prime_n_hits"] == 0
          and rel["t14b_star"] == {"m": 2, "b": 3, "Q": 2,
                                   "bits": 6, "cap": 64,
                                   "n_max_int": 6, "N": 6}
          and rel["t14b_all_joint_true"] is True
          and rel["t14b_n_joint_predicates"] == 14
          and rel["t14b_n_joint_false"] == 0
          and rel["t14b_t11_collision_rate"] == 0.0
          and rel["t14b_t12_k_res"] == 8
          and rel["t14b_t12_upper"] == 64,
          "T11 紧界与 T12 上界在同一参数点同时成立")
    check("★ ★ T14(c′) 被证伪：7 模块 / 5 网格 / 585 行 / 0 门违反",
          rel["t14c_prime_falsified"] is True
          and rel["t14c_n_grids_run"] == 5
          and rel["t14c_total_rows"] == 585
          and rel["t14c_total_gate_violations"] == 0
          and rel["n_modules_loaded"] == 7
          and len(rel["modules_loaded"]) == 7
          and rel["true_recompute_gate"] is True
          and rel["common_witness_gate"] is True
          and rel["trivial_no_recompute"] is False
          and rel["trivial_no_common_witness"] is False,
          "36/72/18/270/189 行全量重算")
    check("★ 守恒：8.0× 缺口仍在、定理 R 与 T1/T8/T10/T11/T12/T13 不变",
          rel["t13_gap_factor"] == 8.0
          and rel["t13d_prime_n_hits"] == 0
          and all(rel[k] is True for k in (
              "theorem_r_unchanged", "t1_psi_invariance_unchanged",
              "t8_capacity_invariance_unchanged",
              "t10_no_dominance_unchanged",
              "t11_collision_bound_unchanged",
              "t12_diagnostic_bound_unchanged",
              "t13_wiring_invariance_unchanged",
              "r76_three_falsifications_unchanged"))
          and "不互相销账" in a["conformance"]["note"],
          "同一缺口的联合见证复核")
    check("★ ★ 新增债 G20 如实登记、不销账",
          rel["g20_registered"] is True
          and rel["g20_cleared"] is False
          and a["new_debt"]["id"] == "G20"
          and "不销账" in a["new_debt"]["detail"]
          and rel["chain_sold_as_rsi"] is False
          and rel["chain_sold_as_quality_gain"] is False,
          "跨轮同名元数据键复用")
    check("★ L2 仍 BLOCKED，R75 级联真跑仍待有 torch 的目标机",
          rel["l2_local_measurement_done"] is False
          and rel["l2_real_quality_blocked"] is True
          and rel["r75_cascade_rerun_done"] is False
          and rel["g19_cleared"] is False
          and rel["main_chain_passed"] == 226
          and rel["main_chain_total"] == 226,
          "主链 226/226 不虚报")

    # ---- 3) independent verifier ----------------------------------------
    v = _run_verifier(REPORT)
    check("★ 独立子进程 verdict=ACCEPT", v.get("verdict") == "ACCEPT",
          v.get("reason", "")[:130])
    check("★ 验证器零检查器/零探针/零架构模块/零 torch，34 项独立重算",
          v.get("checker_loaded") is False
          and v.get("probe_loaded") is False
          and v.get("arch_module_loaded") is False
          and v.get("torch_imported") is False
          and len(v.get("recomputed", {})) == 34,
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
    add("负例 2 篡改冲突数不重算",
        lambda x: x["r77"]["probe"]["relations_audit"].update(
            n_conflicting_keys=0), resign=False)
    add("负例 3 篡改冲突数 + 重算",
        lambda x: x["r77"]["probe"]["relations_audit"].update(
            n_conflicting_keys=0))
    add("负例 4 删冲突明细",
        lambda x: x["r77"]["probe"]["relations_audit"].update(
            conflicts=[]))
    add("负例 5 藏掉共享键数",
        lambda x: x["r77"]["probe"]["relations_audit"].update(
            n_shared_keys=1))
    add("负例 6 伪造 strict_rsi 不一致",
        lambda x: x["r77"]["probe"]["relations_audit"].update(
            strict_rsi_all_not_achieved=False))
    add("负例 7 伪造 g19 不一致",
        lambda x: x["r77"]["probe"]["relations_audit"].update(
            g19_cleared_all_false=False))
    add("负例 8 改 frozen 明细",
        lambda x: x["r77"]["probe"]["relations_audit"]["frozen"][
            "strict_rsi"].update(n_rounds=1))
    add("负例 9 篡改 J 一项",
        lambda x: x["r77"]["probe"]["star_joint"]["J"].update(
            T11_bound_holds=False))
    add("负例 10 删 J 两项",
        lambda x: [x["r77"]["probe"]["star_joint"]["J"].pop(k)
                   for k in ("T1_c_predicates", "T12_image_gate")])
    add("负例 11 藏掉 all_joint_true",
        lambda x: x["r77"]["probe"]["star_joint"].update(
            all_joint_true=False))
    add("负例 12 伪造 n_joint_false",
        lambda x: x["r77"]["probe"]["star_joint"].update(
            n_joint_false=3))
    add("负例 13 篡改 star 参数",
        lambda x: x["r77"]["probe"]["star_joint"]["star"].update(
            m=99))
    add("负例 14 篡改 T11 collision_rate",
        lambda x: x["r77"]["probe"]["star_joint"]["t11"].update(
            collision_rate=-1.0))
    add("负例 15 篡改 T12 k_res",
        lambda x: x["r77"]["probe"]["star_joint"]["t12"].update(
            k_res=999))
    add("负例 16 藏掉 T12 像门",
        lambda x: x["r77"]["probe"]["star_joint"]["t12"].update(
            readout_never_expands_image=False))
    add("负例 17 篡改见证层数",
        lambda x: x["r77"]["probe"]["star_joint"].update(
            n_witnessed_layers=1))
    add("负例 18 篡改 grid 行数",
        lambda x: x["r77"]["probe"]["grid"].update(total_rows=1))
    add("负例 19 伪造门违反",
        lambda x: x["r77"]["probe"]["grid"].update(
            total_gate_violations=5))
    add("负例 20 藏掉一个网格",
        lambda x: x["r77"]["probe"]["grid"]["rows"].pop())
    add("负例 21 篡改单行 row_count",
        lambda x: x["r77"]["probe"]["grid"]["rows"][0].update(
            row_count=0))
    add("负例 22 篡改单行门违反",
        lambda x: x["r77"]["probe"]["grid"]["rows"][0].update(
            determinism_violations=3))
    add("负例 23 藏掉 all_row_counts_positive",
        lambda x: x["r77"]["probe"]["grid"].update(
            all_row_counts_positive=False))
    add("负例 24 篡改模块数",
        lambda x: x["r77"]["probe"].update(n_modules_loaded=1))
    add("负例 25 删模块清单",
        lambda x: x["r77"]["probe"].update(modules_loaded=[]))
    add("负例 26 删 t14a 钉住说明",
        lambda x: x["r77"]["t14a"].update(note="all good"))
    add("负例 27 删冲突分类",
        lambda x: x["r77"]["t14a"].update(classification="none"))
    add("负例 28 删 t14b 联合见证说明",
        lambda x: x["r77"]["t14b"].update(note="all good"))
    add("负例 29 删 t14c 全量重算说明",
        lambda x: x["r77"]["t14c"].update(note="all good"))
    add("负例 30 删 G20 不销账说明",
        lambda x: x["r77"]["new_debt"].update(detail="cleared"))
    add("负例 31 删守恒说明",
        lambda x: x["r77"]["conformance"].update(note="free"))
    add("负例 32 把 NEEDS_REVIEW 改成 HOLDS",
        lambda x: x["r77"].update(verdict="T14_HOLDS_CHAIN_CONSISTENT"))
    add("负例 33 把命中改成证伪",
        lambda x: x["r77"]["t14a"].update(hit=False, falsified=True))
    add("负例 34 伪造 t14a 命中数",
        lambda x: x["r77"]["t14a"].update(
            n_conflicting_keys=0, conflicts=[]))
    add("负例 35 伪造 t14b 命中",
        lambda x: x["r77"]["t14b"].update(n_hits=2, falsified=False))
    add("负例 36 伪造 t14c 命中",
        lambda x: x["r77"]["t14c"].update(n_hits=3, falsified=False))
    add("负例 37 删新债",
        lambda x: x["r77"].update(new_debt={}))
    add("负例 38 把 G20 说成已清",
        lambda x: x["r77"]["new_debt"].update(cleared=True))
    add("负例 39 改 t14_verdict",
        lambda x: x["relations"].update(
            t14_verdict="T14_HOLDS_CHAIN_CONSISTENT"))
    add("负例 40 藏掉 t14a_prime_hit",
        lambda x: x["relations"].update(t14a_prime_hit=False))
    add("负例 41 翻 t14a_prime_falsified",
        lambda x: x["relations"].update(t14a_prime_falsified=True))
    add("负例 42 藏掉冲突数",
        lambda x: x["relations"].update(t14a_n_conflicting_keys=0))
    add("负例 43 藏掉冲突明细",
        lambda x: x["relations"].update(t14a_conflicts=[]))
    add("负例 44 伪造布尔结论冲突",
        lambda x: x["relations"].update(
            t14a_boolean_conclusion_conflicts=[{"key": "x"}]))
    add("负例 45 藏掉 t14b_prime_falsified",
        lambda x: x["relations"].update(t14b_prime_falsified=False))
    add("负例 46 藏掉 t14c_prime_falsified",
        lambda x: x["relations"].update(t14c_prime_falsified=False))
    add("负例 47 篡改 14/14",
        lambda x: x["relations"].update(t14b_all_joint_true=False))
    add("负例 48 篡改 585 行",
        lambda x: x["relations"].update(t14c_total_rows=1))
    add("负例 49 翻 conflict_washed_away",
        lambda x: x["relations"].update(conflict_washed_away=True))
    add("负例 50 翻 conflict_sold_as_conclusion_contradiction",
        lambda x: x["relations"].update(
            conflict_sold_as_conclusion_contradiction=True))
    add("负例 51 翻 g20_registered",
        lambda x: x["relations"].update(g20_registered=False))
    add("负例 52 翻 g20_cleared",
        lambda x: x["relations"].update(g20_cleared=True))
    add("负例 53 翻 chain_sold_as_rsi",
        lambda x: x["relations"].update(chain_sold_as_rsi=True))
    add("负例 54 翻 chain_sold_as_quality_gain",
        lambda x: x["relations"].update(
            chain_sold_as_quality_gain=True))
    add("负例 55 翻 three_falsifications_hidden",
        lambda x: x["relations"].update(
            three_falsifications_hidden=True))
    add("负例 56 翻 g19_cleared",
        lambda x: x["relations"].update(g19_cleared=True))
    add("负例 57 翻 g20_cleared（重复键位）",
        lambda x: x["relations"].update(g20_cleared=True))
    add("负例 58 翻 all_axes_dominant",
        lambda x: x["relations"].update(all_axes_dominant=True))
    add("负例 59 翻 complete_beyond",
        lambda x: x["relations"].update(complete_beyond=True))
    add("负例 60 虚报 L2 本地实测",
        lambda x: x["relations"].update(
            l2_local_measurement_done=True))
    add("负例 61 虚报 R75 级联已真跑",
        lambda x: x["relations"].update(r75_cascade_rerun_done=True))
    add("负例 62 篡改 8.0× 缺口",
        lambda x: x["relations"].update(t13_gap_factor=1.0))
    add("负例 63 篡改主链 226/226",
        lambda x: x["relations"].update(main_chain_passed=234))
    add("负例 64 翻 existing_source_modified",
        lambda x: x["relations"].update(
            existing_source_modified=True))
    add("负例 65 改 format", lambda x: x.update(format="SOMETHING"))
    add("负例 66 改 version", lambda x: x.update(version=99))
    add("负例 67 删 strict_rsi", lambda x: x.pop("strict_rsi"))
    add("负例 68 改 strict_rsi=ACHIEVED",
        lambda x: x.update(strict_rsi="ACHIEVED"))
    add("负例 69 删零改动 scope",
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
        "theorem_r_overturned", "t1_overturned", "t8_overturned",
        "t9_overturned", "t10_overturned", "t11_overturned",
        "t12_overturned", "t13_overturned", "l2_measured_locally",
        "strict_rsi_achieved", "cascade_faked_green",
        "trivial_pass_hidden", "registry_wired_as_mixer",
        "self_evolution_running", "chain_opened_capacity_channel",
        "g20_cleared_by_this_round", "conflict_washed_away",
        "eight_x_sold_as_new_capability",
    ]
    for i, k in enumerate(claims, start=70):
        add(f"负例 {i} 注入 {k}:true",
            (lambda key: lambda x: x.update({key: True}))(k))
    base = 70 + len(claims)
    for j, k in enumerate(("theorem_r_unchanged",
                           "t1_psi_invariance_unchanged",
                           "t8_capacity_invariance_unchanged",
                           "t10_no_dominance_unchanged",
                           "t11_collision_bound_unchanged",
                           "t12_diagnostic_bound_unchanged",
                           "t13_wiring_invariance_unchanged",
                           "r76_three_falsifications_unchanged",
                           "l2_real_quality_blocked", "zero_deletion",
                           "zero_token", "attention_files_untouched",
                           "registry_py_untouched",
                           "true_recompute_gate", "common_witness_gate",
                           "conflict_not_hidden_gate",
                           "t14a_strict_rsi_all_not_achieved",
                           "t14a_g19_all_false",
                           "t14a_axes_all_false",
                           "t14a_l2_blocked_all_true")):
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
    probe = ROOT / "simplcore/core/arch/theorem_chain_consistency.py"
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
                                        "self_attn", "softmax(QK",
                                        "scaled_dot_product_attention")),
          "S10 / 纯度约束")
    check("★ 复用 7 个历轮真实探针 + 7 份 CHECK.json（按文件路径）",
          all(k in src for k in ("MODULE_FILES", "CHECK_FILES",
                                 "spec_from_file_location",
                                 "run_grid")),
          "真实重算，非另起炉灶")

    rr = subprocess.run(["git", "-c", "safe.directory=*", "diff",
                         "--diff-filter=M", BASE_HEAD, "HEAD",
                         "--name-only"], capture_output=True, text=True)
    check("★ ★ 相对 R76 HEAD 零既有源码改动",
          not rr.stdout.strip(), rr.stdout.strip()[:100] or "空")
    d = subprocess.run(["git", "-c", "safe.directory=*", "diff",
                        "--diff-filter=D", "--name-only"],
                       capture_output=True, text=True)
    check("★ 零删除", not d.stdout.strip(), d.stdout.strip()[:80] or "空")
    pat = re.compile(r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}")
    WS = "/data/" + "work" + "space"
    stt = subprocess.run(["git", "-c", "safe.directory=*", "status", "--short"],
                         capture_output=True, text=True).stdout.splitlines()
    changed = [l[3:].strip() for l in stt if l.strip()]
    bad = [f for f in changed if (ROOT / f).is_file()
           and (pat.search((ROOT / f).read_text(encoding="utf-8",
                                                errors="ignore"))
                or WS in (ROOT / f).read_text(encoding="utf-8",
                                              errors="ignore"))]
    check(f"★ 本轮 {len(changed)} 个变更文件零 token / 零沙盒绝对路径",
          not bad, bad[:3])

    # ---- 6) docs / main chain -------------------------------------------
    c = (DOCS / "R77_CONTRACT.md").read_text(encoding="utf-8")
    th = (DOCS / "THEOREM_CHAIN_CONSISTENCY.md").read_text(
        encoding="utf-8")
    check("★ 契约：§3 预注册 + §9 追加 + 三个强猜测 + S96–S99",
          all(k in c for k in ("## 3 预注册定理与判据",
                               "## 9 实测后追加", "一字未改",
                               "T14(a′)", "T14(b′)", "T14(c′)",
                               "冲突不隐藏门", "S96", "S99")),
          "判据先于代码")
    check("★ 定理文档：T14 联合见证 + 命中与 G20 如实登记",
          all(k in th for k in ("## T14", "T14_NEEDS_REVIEW",
                                "probe_row_count", "G20", "585",
                                "守恒清单")),
          "不洗掉冲突")
    scond = (DOCS / "RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    check("★ 停止条件 §39 含 S96–S99 且 §38/§37/§36 历史逐字保留",
          all(k in scond for k in ("## 39", "S96", "S97", "S98", "S99",
                                   "## 38", "## 37", "## 36")),
          "§39 新增，历史不动")
    ch = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    head = subprocess.run(["git", "-c", "safe.directory=*", "show",
                           f"{BASE_HEAD}:CHANGELOG.md"], capture_output=True,
                          text=True).stdout
    check("★ CHANGELOG R77 置顶且 R76 基线原文逐字保留",
          ch.startswith("## 2026-12-12 — R77") and head in ch,
          "append-only")
    check("★ CHANGELOG 如实登记 NEEDS_REVIEW、G20、两个证伪与 BLOCKED",
          all(k in ch for k in ("T14_NEEDS_REVIEW", "G20",
                                "T14(a′)", "不洗掉",
                                "BLOCKED", "NOT_ACHIEVED")),
          "不藏失败")
    b = json.loads((DOCS / "BACKEND_VALIDATION.json").read_text(
        encoding="utf-8"))["summary"]
    check("★ 主链报告保留 226/226，不虚报（S66 延续）",
          b["passed"] == 226 and b["total"] == 226, "226/226")
    vb = (ROOT / "scripts/validate_backend.py").read_text(encoding="utf-8")
    check("★ 主链 V43 已接入",
          '"V43"' in vb and "R77_VALIDATION.json" in vb, "V43 spec 存在")
    r76 = json.loads((DOCS / "R76_CHECK.json").read_text(
        encoding="utf-8"))
    check("★ R76 结论不翻案（三个证伪 / 8.0× / 零既有源码改动）",
          r76["relations"]["t13_verdict"]
          == "T13_HOLDS_WIRING_INVARIANT_THREE_FALSIFICATIONS"
          and r76["relations"]["t13d_gap_factor"] == 8.0
          and r76["relations"]["existing_source_modified"] is False,
          "R76 原文未改")

    # ---- 7) registered limitation ---------------------------------------
    forged = copy.deepcopy(rep)
    forged["r77"]["t14a"]["note"] = "all good"
    _resign(forged)
    TMP.write_text(json.dumps(forged, ensure_ascii=False), encoding="utf-8")
    v2 = _run_verifier(TMP)
    check("★ 如实登记局限：抹掉钉住告诫的自洽篡改被拒；多处字段自洽且不翻转结论的纯数值伪造仍须外部复跑",
          v2.get("verdict") == "REJECT", v2.get("reason", "")[:95])
    if TMP.exists():
        TMP.unlink()
    check("★ 严格 RSI 仍 NOT_ACHIEVED，定理 R 不变，契约未释放",
          rel["strict_rsi"] == "NOT_ACHIEVED"
          and rel["theorem_r_unchanged"] is True
          and rel["contract_released"] is False,
          "NOT_ACHIEVED / R 不变 / C 未释放")

    return _finish(
        "沿 7 个历轮真实探针与 7 份 relations 做证据链闭包核对："
        "σ*=(2,3,2,6) 上 14/14 联合判据同时为真（T14(b′) 证伪）、"
        "5 个网格 585 行零门违反（T14(c′) 证伪）。"
        "★ ★ 但预注册冲突门命中：65 个跨轮共享键里 1 个同名元数据键"
        " probe_row_count 在 R72/R73/R74 分别为 18/270/189，"
        "按 §3 判 T14_NEEDS_REVIEW，不洗掉、不假称零冲突，"
        "如实登记为新增命名卫生债 G20（结论型冻结键零冲突）。"
        "T14(b′)/T14(c′) 两个证伪、8.0× 缺口、定理 R 与"
        " T1/T8/T9/T10/T11/T12/T13 全部不翻案。"
        "L2 真实质量轴与 R75 级联真跑仍 BLOCKED，"
        "全超 attention 仍未达成，严格 RSI 仍 NOT_ACHIEVED。")


def _finish(verdict: str) -> int:
    total = len(ITEMS)
    passed = sum(1 for x in ITEMS if x["ok"])
    out = {
        "format": "R77_VALIDATION", "version": 1, "items": ITEMS,
        "summary": {
            "total": total, "passed": passed, "failed": total - passed,
            "all_pass": passed == total,
            "scope": ("证据链的纯 NumPy 闭包核对；零真实 LM / "
                      "零标准 benchmark / 零设备二进制 / 零 torch / "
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
