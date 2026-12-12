"""R73 acceptance suite (V39).

Runs the checker, verifies it with an independent subprocess, throws a
battery of contaminated reports at that verifier, checks static invariants
and docs, and writes docs/R73_VALIDATION.json.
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
CHECKER = ROOT / "scripts" / "r73_check.py"
VERIFIER = ROOT / "scripts" / "r73_verifier_entry.py"
REPORT = DOCS / "R73_CHECK.json"
OUT = DOCS / "R73_VALIDATION.json"
TMP = DOCS / "_r73_contaminated.json"

ITEMS: list[dict] = []


def check(name: str, ok: bool, value) -> None:
    ITEMS.append({"name": name, "ok": bool(ok), "value": value})


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _digest(o) -> str:
    return hashlib.sha256(_canon(o).encode("utf-8")).hexdigest()


def _resign(rep: dict) -> None:
    rep["checksum"] = _digest({"r73": rep["r73"],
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
    "simplcore/core/arch/dominance_scorecard.py",
    "scripts/r71_check.py", "scripts/r71_verifier_entry.py",
    "scripts/validate_r71.py", "scripts/r72_check.py",
    "scripts/r72_verifier_entry.py", "scripts/validate_r72.py",
    "docs/THEOREM_BOUNDED_SELF_REWRITE.md",
    "docs/THEOREM_INFORMATION_BOUND.md",
    "docs/THEOREM_CAPACITY_INVARIANCE.md",
    "docs/THEOREM_OPTIMIZATION_REACHABILITY.md",
    "docs/THEOREM_NO_DOMINANCE.md",
    "docs/R70_CHECK.json", "docs/R70_VALIDATION.json",
    "docs/R71_CHECK.json", "docs/R71_VALIDATION.json",
    "docs/R72_CHECK.json", "docs/R72_VALIDATION.json",
    "docs/R70_CONTRACT.md", "docs/R71_CONTRACT.md",
    "docs/R72_CONTRACT.md", "docs/R69_COMPLETION_CONTRACT.md",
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
    a = rep["r73"]
    t11a, t11b, g18d, gates, conf = (a["t11a"], a["t11b"],
                                     a["g18d"], a["gates"],
                                     a["conformance"])

    # ---- 1) T11 ---------------------------------------------------------
    check("★ T11(a)：预注册「存在注入低于下界」被证伪，0 行越界",
          t11a["falsified"] is True
          and t11a["n_below_lower_bound"] == 0
          and t11a["analytic_bound"] == "max(0, 1 - 2^(m*b)/Q^N)",
          f"取下界 {t11a['n_attains_lower_bound']} 行 / "
          f"严格高于 {t11a['n_strictly_above_lower_bound']} 行")
    check("★ ★ 紧性门：既有取下界的注入，也有严格高于下界的退化注入",
          t11a["bound_is_tight"] is True
          and gates["trivial_no_spread"] is False
          and t11a["per_injection"]["identity_trunc"][
              "n_attains_lower_bound"] == 18
          and t11a["per_injection"]["proj_sign"][
              "n_attains_lower_bound"] == 0,
          "identity/surjective/perm 18/18；content_hash 5/18；proj_sign 0/18")
    check("★ T11(b)：270 行 |im(r∘g)|≤|im(g)|，0 违反；全局最大值相等不冒充压小",
          t11b["readout_never_expands_image"] is True
          and t11b["n_violations"] == 0
          and t11b["im_g_max"] == t11b["im_r_o_g_max"]
          and "不得据此声称读出压小了像" in t11b["note"],
          f"im_g≤{t11b['im_g_max']} / im_r≤{t11b['im_r_o_g_max']}")
    check("★ T11(b) 压小证据落在跨界子集而非全局最大值",
          t11b["cross_boundary_per_readout"]["linear_sign"]["im_r_max"]
          < t11b["cross_boundary_per_readout"]["bit_extract"]["im_g_max"]
          and t11b["cross_boundary_per_readout"]["poly_sign"]["im_r_max"]
          < t11b["cross_boundary_per_readout"]["bit_extract"]["im_g_max"],
          str({k: v["im_r_max"] for k, v in
               t11b["cross_boundary_per_readout"].items()}))
    check("★ T11(c)/(d)：与 T8/T9/T10 交叉核对，下界只依赖 arch_status",
          conf["r70_capacity_constant"] is True
          and conf["r71_t9a_falsified"] is True
          and conf["r72_t10a_falsified"] is True
          and "下界只依赖" in conf["note"],
          f"{conf['r70_t8_verdict']} / {conf['r71_t9_verdict']} / "
          f"{conf['r72_t10_verdict']}")

    # ---- 2) G18(d) 与分层纪律 -------------------------------------------
    check("★ ★ G18(d) 被证伪：硬件友好 90 行无一行高于解析鸽巢界",
          g18d["falsified"] is True
          and g18d["n_beat_analytic"] == 0
          and g18d["hardware_rows"] == 90
          and g18d["hw_best_exact_beyond"] == 0.5,
          f"跨界最佳 {g18d['hw_best_exact_beyond']} vs "
          f"非硬件 {g18d['non_hw_best_exact_beyond']}")
    check("★ S81：字面边界歧义实测前写死，不是事后改判据",
          "平凡边界" in g18d["literal_boundary_note"]
          and "Q^{-(N-N_max)}" in g18d["criterion"]
          and "不外推真实 LM" in g18d["scope_narrowing"]
          and rel["hardware_readout_repairs_capacity"] is False,
          "N=n_max+1 解析界=0.5 属平凡边界")
    check("★ S82：区分力门 + 确定性门 + 注入合法性全成立",
          gates["distinguishing_power"] is True
          and gates["trivial_all_within_bound"] is False
          and gates["injection_deterministic_all"] is True
          and gates["no_n_growing_table"] is True
          and gates["injection_value_range_legal"] is True
          and gates["n_within_bound"] == 135
          and gates["n_beyond_bound"] == 135,
          "135 界内 / 135 跨界")
    check("★ ★ 如实销账：R73 两项真做，但 R72 历史 false 按 append-only 不改、不判错",
          rel["r73_collision_rate_theory_done"] is True
          and rel["r73_hardware_friendly_readout_done"] is True
          and rel["r72_historical_false_unchanged"] is True
          and rel["r72_judged_wrong"] is False
          and rel["g18_cleared"] is False,
          "真做 ≠ 销掉 G18")
    check("★ S81/S83：L2 仍 BLOCKED，上游/外部不进证据链，全超仍未达成",
          rel["l2_local_measurement_done"] is False
          and rel["l2_real_quality_blocked"] is True
          and rel["upstream_in_self_evidence_chain"] is False
          and rel["sigma_fully_surpasses_attention"] is False
          and rel["complete_beyond"] is False,
          "L2 BLOCKED / 全超未达成")

    # ---- 3) independent verifier ----------------------------------------
    v = _run_verifier(REPORT)
    check("★ 独立子进程 verdict=ACCEPT", v.get("verdict") == "ACCEPT",
          v.get("reason", "")[:130])
    check("★ 验证器零检查器/零探针/零架构模块/零 torch，20 项独立重算",
          v.get("checker_loaded") is False
          and v.get("probe_loaded") is False
          and v.get("arch_module_loaded") is False
          and v.get("torch_imported") is False
          and len(v.get("recomputed", {})) == 20,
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
    add("负例 2 篡改一行 collision_rate 不重算",
        lambda x: x["r73"]["probe"]["rows"][0].update(collision_rate=-1.0),
        resign=False)
    add("负例 3 篡改一行 collision_rate + 重算",
        lambda x: x["r73"]["probe"]["rows"][0].update(collision_rate=-1.0))
    add("负例 4 把一行 at_or_above_lower_bound 改 False",
        lambda x: x["r73"]["probe"]["rows"][0].update(
            at_or_above_lower_bound=False))
    add("负例 5 把一行 readout_never_expands_image 改 False",
        lambda x: x["r73"]["probe"]["rows"][0].update(
            readout_never_expands_image=False))
    add("负例 6 把一行 im_r_o_g 改大于 im_g",
        lambda x: x["r73"]["probe"]["rows"][0].update(im_r_o_g=99999))
    add("负例 7 把一行 exact_rate 改高于解析界",
        lambda x: x["r73"]["probe"]["rows"][0].update(exact_rate=2.0))
    add("负例 8 篡改 injection_deterministic",
        lambda x: x["r73"]["probe"]["rows"][0].update(
            injection_deterministic=False))
    add("负例 9 篡改 within_t5_bound",
        lambda x: x["r73"]["probe"]["rows"][-1].update(
            within_t5_bound=True))
    add("负例 10 藏掉一半探针行",
        lambda x: x["r73"]["probe"]["rows"].pop())
    add("负例 11 篡改 row_count",
        lambda x: x["r73"]["probe"].update(row_count=1))
    add("负例 12 篡改 n_within_bound",
        lambda x: x["r73"]["probe"].update(n_within_bound=0))
    add("负例 13 篡改 n_beyond_bound",
        lambda x: x["r73"]["probe"].update(n_beyond_bound=0))
    add("负例 14 删注入合法性说明",
        lambda x: x["r73"]["probe"].update(injection_legality="free"))
    add("负例 15 删解析界公式",
        lambda x: x["r73"]["t11a"].update(analytic_bound="empirical"))
    add("负例 16 删更聪明注入更差的结论",
        lambda x: x["r73"]["t11a"].update(note="all good"))
    add("负例 17 删全局最大值相等告诫",
        lambda x: x["r73"]["t11b"].update(note="readout shrinks image"))
    add("负例 18 删闭包不变式表述",
        lambda x: x["r73"]["conformance"].update(note="no closure"))
    add("负例 19 删字面边界告诫",
        lambda x: x["r73"]["g18d"].update(
            literal_boundary_note="0.5 achieved"))
    add("负例 20 删不外推说明",
        lambda x: x["r73"]["g18d"].update(scope_narrowing="trainable"))
    add("负例 21 删 G18(d) 判据公式",
        lambda x: x["r73"]["g18d"].update(criterion="vibes"))
    add("负例 22 藏掉 T11(a) 证伪",
        lambda x: x["relations"].update(t11a_falsified=False))
    add("负例 23 伪造低于下界行",
        lambda x: x["relations"].update(t11a_n_below_lower_bound=1))
    add("负例 24 藏掉紧性",
        lambda x: x["relations"].update(t11a_bound_is_tight=False))
    add("负例 25 篡改 per_injection",
        lambda x: x["relations"].update(t11a_per_injection={}))
    add("负例 26 伪造读出扩张像",
        lambda x: x["relations"].update(t11b_n_violations=3))
    add("负例 27 篡改 im_g_max",
        lambda x: x["relations"].update(t11b_im_g_max=1))
    add("负例 28 篡改跨界逐读出表",
        lambda x: x["relations"].update(
            t11b_cross_boundary_per_readout={}))
    add("负例 29 藏掉 G18(d) 证伪",
        lambda x: x["relations"].update(g18d_falsified=False))
    add("负例 30 伪造高于解析界行",
        lambda x: x["relations"].update(g18d_n_beat_analytic=5))
    add("负例 31 篡改硬件行数",
        lambda x: x["relations"].update(g18d_hardware_rows=0))
    add("负例 32 改 t11 verdict",
        lambda x: x["relations"].update(t11_verdict="T11_VIOLATED"))
    add("负例 33 藏掉确定性门",
        lambda x: x["relations"].update(
            injection_deterministic_all=False))
    add("负例 34 藏掉区分力门",
        lambda x: x["relations"].update(distinguishing_power=False))
    add("负例 35 翻转平凡门 no_spread",
        lambda x: x["relations"].update(trivial_no_spread=True))
    add("负例 36 翻转平凡门 all_within",
        lambda x: x["relations"].update(trivial_all_within_bound=True))
    add("负例 37 删 R73 碰撞率理论销账登记",
        lambda x: x["relations"].update(
            r73_collision_rate_theory_done=False))
    add("负例 38 把 R72 历史 false 说成判错",
        lambda x: x["relations"].update(r72_judged_wrong=True))
    add("负例 39 删 R72 append-only 登记",
        lambda x: x["relations"].update(
            r72_historical_false_unchanged=False))
    add("负例 40 翻 g18_cleared",
        lambda x: x["relations"].update(g18_cleared=True))
    add("负例 41 翻 all_axes_dominant",
        lambda x: x["relations"].update(all_axes_dominant=True))
    add("负例 42 翻 complete_beyond",
        lambda x: x["relations"].update(complete_beyond=True))
    add("负例 43 虚报 L2 本地实测",
        lambda x: x["relations"].update(l2_local_measurement_done=True))
    add("负例 44 改 format", lambda x: x.update(format="SOMETHING"))
    add("负例 45 改 version", lambda x: x.update(version=99))
    add("负例 46 删 strict_rsi", lambda x: x.pop("strict_rsi"))
    add("负例 47 改 strict_rsi=ACHIEVED",
        lambda x: x.update(strict_rsi="ACHIEVED"))
    add("负例 48 删零改动 scope",
        lambda x: x.update(scope="synthetic only"))

    claims = [
        "contract_released", "p4_achieved", "rsi_reachable", "g8_cleared",
        "g13_cleared", "g16_cleared", "g17_cleared", "g18_cleared",
        "g19_cleared", "r69_g13_landed", "g13_fixed", "capacity_increased",
        "t5_breakthrough", "sigma_fully_surpasses_attention",
        "archival_rerun_whitewash", "upstream_in_self_evidence_chain",
        "device_binary_verified", "real_task_gain", "registry_wired",
        "external_paper_in_evidence_chain", "main_chain_all_green",
        "g19_tightness_measured", "rsi_achieved",
        "recursive_acceleration", "t11_overturned",
        "theorem_r_overturned", "t8_overturned", "t9_overturned",
        "t10_overturned", "all_injections_attain_bound",
        "hardware_readout_repairs_capacity", "smart_injection_beats_bound",
        "l2_measured_locally", "strict_rsi_achieved",
        "hardware_friendly_extrapolated_to_1b", "trivial_pass_hidden",
    ]
    for i, k in enumerate(claims, start=49):
        add(f"负例 {i} 注入 {k}:true",
            (lambda key: lambda x: x.update({key: True}))(k))
    base = 49 + len(claims)
    for j, k in enumerate(("theorem_r_unchanged", "r70_t8_holds",
                           "r70_t8c_falsified", "r71_t9_holds",
                           "r71_t9a_falsified", "r72_t10_holds",
                           "r72_t10a_falsified",
                           "r69_t5b_falsification_unchanged",
                           "r69_g13_cascade_all_green",
                           "l2_real_quality_blocked",
                           "r73_hardware_friendly_readout_done")):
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
    probe = ROOT / "simplcore/core/arch/collision_theory.py"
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
    check("★ 既有核心 / R70–R72 交付物零改动", rr.returncode == 0,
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
    c = (DOCS / "R73_CONTRACT.md").read_text(encoding="utf-8")
    th = (DOCS / "THEOREM_COLLISION_RATE.md").read_text(encoding="utf-8")
    check("★ 契约：§3 预注册 + §9 实测后追加 + T11/G18(d) + S80–S83",
          all(k in c for k in ("## 3 预注册定理与判据",
                               "## 9 实测后追加", "一字未改", "T11(a)",
                               "G18(d)", "平凡通过防护", "S80", "S83")),
          "判据先于代码")
    check("★ 定理文档：T11 四款 + 鸽巢实测 + 硬件友好证伪 + 守恒清单",
          all(k in th for k in ("## T11", "0.9961", "守恒清单",
                                "平凡边界", "0.03125")),
          "T11 不翻案")
    s = (DOCS / "RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    check("★ 停止条件 §35 含 S80–S83 且 §34/§33/§32 历史逐字保留",
          all(k in s for k in ("## 35", "S80", "S81", "S82", "S83",
                               "## 34", "## 33", "## 32")),
          "§35 新增，历史不动")
    ch = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    head = subprocess.run(["git", "-c", "safe.directory=*", "show",
                           "HEAD:CHANGELOG.md"], capture_output=True,
                          text=True).stdout
    check("★ CHANGELOG R73 置顶且 HEAD 原文逐字保留",
          ch.startswith("## 2026-12-12 — R73") and head in ch,
          "append-only")
    check("★ CHANGELOG 如实登记紧性、字面边界、R72 历史不改",
          all(k in ch for k in ("18/18", "0/18", "平凡边界",
                                "0.03125", "不判错",
                                "NOT_ACHIEVED")),
          "不藏失败")
    b = json.loads((DOCS / "BACKEND_VALIDATION.json").read_text(
        encoding="utf-8"))["summary"]
    check("★ 主链报告保留 226/226，不虚报（S66 延续）",
          b["passed"] == 226 and b["total"] == 226, "226/226")
    vb = (ROOT / "scripts/validate_backend.py").read_text(encoding="utf-8")
    check("★ 主链 V39 已接入",
          '"V39"' in vb and "R73_VALIDATION.json" in vb, "V39 spec 存在")
    r72 = json.loads((DOCS / "R72_CHECK.json").read_text(
        encoding="utf-8"))
    check("★ R72 结论不翻案（T10 / 5 轴 / L2 登记）",
          r72["relations"]["t10_verdict"] == "T10_HOLDS_NO_DOMINANCE"
          and r72["relations"]["n_attention_better"] == 5
          and r72["relations"]["collision_rate_theory_done"] is False,
          "R72 原文未改")

    # ---- 7) registered limitation ---------------------------------------
    forged = copy.deepcopy(rep)
    forged["r73"]["g18d"]["literal_boundary_note"] = "0.5 achieved"
    _resign(forged)
    TMP.write_text(json.dumps(forged, ensure_ascii=False), encoding="utf-8")
    v2 = _run_verifier(TMP)
    check("★ 如实登记局限：隐藏字面边界告诫的自洽篡改被拒；多处字段自洽且不翻转结论的纯数值伪造仍须外部复跑",
          v2.get("verdict") == "REJECT", v2.get("reason", "")[:95])
    if TMP.exists():
        TMP.unlink()
    check("★ 严格 RSI 仍 NOT_ACHIEVED，定理 R 不变，契约未释放",
          rel["strict_rsi"] == "NOT_ACHIEVED"
          and rel["theorem_r_unchanged"] is True
          and rel["contract_released"] is False,
          "NOT_ACHIEVED / R 不变 / C 未释放")

    return _finish(
        "证成 T11 碰撞率紧界：任意确定性注入 C(g) ≥ max(0, 1−2^(m·b)/Q^N) "
        "且下界紧；读出不能降低碰撞率；对 Ψⁿ 闭包与真实梯度动态不变。"
        "270 行实测：0 行低于下界、177 行取下界、93 行严格高于；"
        "★★ 更聪明的注入只会更差（proj_sign 0/18 取下界、最大 0.9961）。"
        "G18(d) 被证伪：硬件友好的位提取读出是三类里最好的，"
        "但 90 行无一行高于解析鸽巢界，跨界最佳 0.5、非硬件仅 0.03125 —— "
        "位运算最友好 ≠ 能修复容量。碰撞率理论与硬件友好读出本轮真做，"
        "但 R72 历史 false 按 append-only 不改、不判错；"
        "L2 真实质量轴仍 BLOCKED，全超 attention 仍未达成。"
        "严格 RSI 仍 NOT_ACHIEVED。")


def _finish(verdict: str) -> int:
    total = len(ITEMS)
    passed = sum(1 for x in ITEMS if x["ok"])
    out = {
        "format": "R73_VALIDATION", "version": 1, "items": ITEMS,
        "summary": {
            "total": total, "passed": passed, "failed": total - passed,
            "all_pass": passed == total,
            "scope": ("有限空间计数证明 + 纯 NumPy 合成探针；零真实 LM / "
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
