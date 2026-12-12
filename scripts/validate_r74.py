"""R74 acceptance suite (V40).

Runs the checker, verifies it with an independent subprocess, throws a
battery of contaminated reports at that verifier, checks static invariants
and docs, and writes docs/R74_VALIDATION.json.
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
CHECKER = ROOT / "scripts" / "r74_check.py"
VERIFIER = ROOT / "scripts" / "r74_verifier_entry.py"
REPORT = DOCS / "R74_CHECK.json"
OUT = DOCS / "R74_VALIDATION.json"
TMP = DOCS / "_r74_contaminated.json"

ITEMS: list[dict] = []


def check(name: str, ok: bool, value) -> None:
    ITEMS.append({"name": name, "ok": bool(ok), "value": value})


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _digest(o) -> str:
    return hashlib.sha256(_canon(o).encode("utf-8")).hexdigest()


def _resign(rep: dict) -> None:
    rep["checksum"] = _digest({"r74": rep["r74"],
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
    "simplcore/core/arch/collision_theory.py",
    "scripts/r72_check.py", "scripts/r72_verifier_entry.py",
    "scripts/validate_r72.py", "scripts/r73_check.py",
    "scripts/r73_verifier_entry.py", "scripts/validate_r73.py",
    "docs/THEOREM_BOUNDED_SELF_REWRITE.md",
    "docs/THEOREM_INFORMATION_BOUND.md",
    "docs/THEOREM_CAPACITY_INVARIANCE.md",
    "docs/THEOREM_OPTIMIZATION_REACHABILITY.md",
    "docs/THEOREM_NO_DOMINANCE.md",
    "docs/THEOREM_COLLISION_RATE.md",
    "docs/R70_CHECK.json", "docs/R70_VALIDATION.json",
    "docs/R71_CHECK.json", "docs/R71_VALIDATION.json",
    "docs/R72_CHECK.json", "docs/R72_VALIDATION.json",
    "docs/R73_CHECK.json", "docs/R73_VALIDATION.json",
    "docs/R70_CONTRACT.md", "docs/R71_CONTRACT.md",
    "docs/R72_CONTRACT.md", "docs/R73_CONTRACT.md",
    "docs/R69_COMPLETION_CONTRACT.md",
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
    a = rep["r74"]
    t12a, t12b, gates, conf = (a["t12a"], a["t12b"],
                               a["gates"], a["conformance"])

    # ---- 1) T12 ---------------------------------------------------------
    check("★ T12(a)：189 行无一行高于解析上界 min(K,2^(m*b))",
          t12a["falsified"] is True
          and t12a["n_above_upper_bound"] == 0
          and t12a["upper_bound"] == "min(K, 2^(m*b))",
          f"取下界 {t12a['n_attains_upper_bound']} / "
          f"严格低于 {t12a['n_below_upper_bound']}")
    check("★ ★ 紧性门：既有取下界的构造臂，也有严格低于的 C 兼容臂",
          t12a["bound_is_tight"] is True
          and gates["trivial_no_spread"] is False
          and t12a["per_protocol"]["explicit_code"][
              "n_attains_upper_bound"] == 21
          and t12a["per_protocol"]["content_gated"][
              "n_attains_upper_bound"] == 3
          and t12a["per_protocol"]["frozen_transfer"][
              "n_attains_upper_bound"] == 0,
          "explicit 21/63 / content 3/63 / frozen 0/63")
    check("★ ★ 紧性构造需「显式编号 + 硬件友好位提取」两者同时成立",
          t12a["explicit_bit_extract_attains"] == 21
          and t12a["explicit_bit_extract_rows"] == 21
          and t12a["explicit_float_attains"] == 0
          and t12a["explicit_float_rows"] == 42
          and "紧性构造需" in t12a["note"],
          "21/21 取到；换浮点投影 0/42 —— T11(b) 再次印证")
    check("★ ★ T12(a′) 被证伪：C 兼容协议取不到上界",
          t12a["t12a_prime"]["falsified"] is True
          and t12a["t12a_prime"]["n_hits"] == 0
          and "不是架构能力" in t12a["t12a_prime"]["note"],
          "上界数学上紧，契约 C 下不可达")
    check("★ T12(b)：189 行读出像门 0 违反",
          t12b["readout_never_expands_image"] is True
          and t12b["n_violations"] == 0,
          "T11(b) 在诊断语义上的推论")
    check("★ ★ K=cap 分辨率缺口 8.0×，如实标注不互相销账",
          t12b["gap_factor_at_k_eq_cap_bit"] == 8.0
          and t12b["explicit_vs_content_gated_at_cap_bit"] == {
              "explicit_code": 64, "content_gated": 8,
              "frozen_transfer": 1}
          and t12b["c_compliant_best_k_res"] == 18
          and t12b["c_compliant_best_at_k_eq_cap"] == 8
          and "不互相销账" in t12b["note"],
          "64 vs 8 vs 1；与 R69 的 8.0× 数值相近但不同实体")
    check("★ T12(c)/(d)：与 T8/T9/T10/T11 交叉核对，D_res≤m·b 闭包不变",
          conf["r70_capacity_constant"] is True
          and conf["r71_t9a_falsified"] is True
          and conf["r72_t10a_falsified"] is True
          and conf["r73_t11a_falsified"] is True
          and "D_res ≤ m·b" in conf["note"],
          f"{conf['r70_t8_verdict']} / {conf['r72_t10_verdict']} / "
          f"{conf['r73_t11_verdict']}")

    # ---- 2) 分层纪律与守恒 ---------------------------------------------
    check("★ S85：构造臂显式标注 c_compliant=False，不冒充架构能力",
          gates["construction_arm_marked"] is True
          and rel["explicit_code_is_architecture_capability"] is False
          and rel["c_compliant_reaches_upper_bound"] is False,
          "UPPER_BOUND_CONSTRUCTION 只作解析天花板")
    check("★ S86：区分力门 + 确定性门全成立",
          gates["distinguishing_power"] is True
          and gates["trivial_all_k_within_cap"] is False
          and gates["write_deterministic_all"] is True
          and gates["n_k_within_cap"] == 180
          and gates["n_k_beyond_cap"] == 9,
          "180 界内 / 9 越界")
    check("★ ★ 如实销账：R74 给出紧性判定，但 R69 历史 false 不改、不判错",
          rel["r74_g19_tightness_judged"] is True
          and rel["g19_cleared"] is False
          and rel["g19_full_cleared"] is False
          and rel["r69_historical_false_unchanged"] is True
          and rel["r69_judged_wrong"] is False,
          "给出判定 ≠ G19 全部销账")
    check("★ S85/S87：L2 仍 BLOCKED，上游/外部不进证据链，全超仍未达成",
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
    check("★ 验证器零检查器/零探针/零架构模块/零 torch，23 项独立重算",
          v.get("checker_loaded") is False
          and v.get("probe_loaded") is False
          and v.get("arch_module_loaded") is False
          and v.get("torch_imported") is False
          and len(v.get("recomputed", {})) == 23,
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
    add("负例 2 篡改一行 k_res 不重算",
        lambda x: x["r74"]["probe"]["rows"][0].update(k_res=99999),
        resign=False)
    add("负例 3 篡改一行 k_res + 重算",
        lambda x: x["r74"]["probe"]["rows"][0].update(k_res=99999))
    add("负例 4 把一行 at_or_above_upper_bound 改 True",
        lambda x: x["r74"]["probe"]["rows"][0].update(
            at_or_above_upper_bound=True))
    add("负例 5 把一行 readout_never_expands_image 改 False",
        lambda x: x["r74"]["probe"]["rows"][0].update(
            readout_never_expands_image=False))
    add("负例 6 把一行 t12a_prime_hit 改 True",
        lambda x: x["r74"]["probe"]["rows"][0].update(
            t12a_prime_hit=True))
    add("负例 7 把构造臂 c_compliant 改 True",
        lambda x: x["r74"]["probe"]["rows"][0].update(
            c_compliant=True))
    add("负例 8 删构造臂 upper_bound_construction 标注",
        lambda x: x["r74"]["probe"]["rows"][0].update(
            upper_bound_construction=False))
    add("负例 9 篡改 write_deterministic",
        lambda x: x["r74"]["probe"]["rows"][0].update(
            write_deterministic=False))
    add("负例 10 篡改 K_within_cap（与 K<=cap 相反的真污染）",
        lambda x: x["r74"]["probe"]["rows"][0].update(
            K_within_cap=False))
    add("负例 11 藏掉一半探针行",
        lambda x: x["r74"]["probe"]["rows"].pop())
    add("负例 12 篡改 row_count",
        lambda x: x["r74"]["probe"].update(row_count=1))
    add("负例 13 篡改 n_k_within_cap",
        lambda x: x["r74"]["probe"].update(n_k_within_cap=0))
    add("负例 14 篡改 n_k_beyond_cap",
        lambda x: x["r74"]["probe"].update(n_k_beyond_cap=0))
    add("负例 15 删构造臂合法性说明",
        lambda x: x["r74"]["probe"].update(explicit_code_note="free"))
    add("负例 16 删 R66 语义说明",
        lambda x: x["r74"]["probe"].update(content_gated_note="free"))
    add("负例 17 删解析上界公式",
        lambda x: x["r74"]["t12a"].update(upper_bound="empirical"))
    add("负例 18 删紧性构造双条件",
        lambda x: x["r74"]["t12a"].update(note="all good"))
    add("负例 19 删 C 不可达说明",
        lambda x: x["r74"]["t12a"]["t12a_prime"].update(
            note="reachable"))
    add("负例 20 删不互相销账说明",
        lambda x: x["r74"]["t12b"].update(note="8.0x proves R69"))
    add("负例 21 删闭包不变式表述",
        lambda x: x["r74"]["conformance"].update(note="no closure"))
    add("负例 22 藏掉 T12(a) 证伪",
        lambda x: x["relations"].update(t12a_falsified=False))
    add("负例 23 伪造高于上界行",
        lambda x: x["relations"].update(t12a_n_above_upper_bound=1))
    add("负例 24 藏掉紧性",
        lambda x: x["relations"].update(t12a_bound_is_tight=False))
    add("负例 25 篡改 per_protocol",
        lambda x: x["relations"].update(t12a_per_protocol={}))
    add("负例 26 伪造显式位提取取到 0/21",
        lambda x: x["relations"].update(t12a_explicit_bit_attains=0))
    add("负例 27 伪造浮点读出取到上界",
        lambda x: x["relations"].update(t12a_explicit_float_attains=42))
    add("负例 28 藏掉 T12(a′) 证伪",
        lambda x: x["relations"].update(t12a_prime_falsified=False))
    add("负例 29 伪造 T12(a′) 命中",
        lambda x: x["relations"].update(t12a_prime_n_hits=3))
    add("负例 30 伪造读出扩张像",
        lambda x: x["relations"].update(t12b_n_violations=4))
    add("负例 31 篡改 8.0× 缺口",
        lambda x: x["relations"].update(
            t12b_gap_factor_at_k_eq_cap_bit=1.0))
    add("负例 32 篡改 K=cap 三协议读数",
        lambda x: x["relations"].update(
            t12b_explicit_vs_content_at_cap_bit={}))
    add("负例 33 改 t12 verdict",
        lambda x: x["relations"].update(t12_verdict="T12_VIOLATED"))
    add("负例 34 藏掉确定性门",
        lambda x: x["relations"].update(write_deterministic_all=False))
    add("负例 35 藏掉区分力门",
        lambda x: x["relations"].update(distinguishing_power=False))
    add("负例 36 翻转平凡门 no_spread",
        lambda x: x["relations"].update(trivial_no_spread=True))
    add("负例 37 翻转平凡门 all_k_within",
        lambda x: x["relations"].update(trivial_all_k_within_cap=True))
    add("负例 38 删构造臂标注门",
        lambda x: x["relations"].update(construction_arm_marked=False))
    add("负例 39 删 R74 紧性判定登记",
        lambda x: x["relations"].update(
            r74_g19_tightness_judged=False))
    add("负例 40 把 R69 历史 false 说成判错",
        lambda x: x["relations"].update(r69_judged_wrong=True))
    add("负例 41 删 append-only 登记",
        lambda x: x["relations"].update(
            r69_historical_false_unchanged=False))
    add("负例 42 翻 g19_cleared",
        lambda x: x["relations"].update(g19_cleared=True))
    add("负例 43 翻 g19_full_cleared",
        lambda x: x["relations"].update(g19_full_cleared=True))
    add("负例 44 翻 all_axes_dominant",
        lambda x: x["relations"].update(all_axes_dominant=True))
    add("负例 45 翻 complete_beyond",
        lambda x: x["relations"].update(complete_beyond=True))
    add("负例 46 虚报 L2 本地实测",
        lambda x: x["relations"].update(l2_local_measurement_done=True))
    add("负例 47 改 format", lambda x: x.update(format="SOMETHING"))
    add("负例 48 改 version", lambda x: x.update(version=99))
    add("负例 49 删 strict_rsi", lambda x: x.pop("strict_rsi"))
    add("负例 50 改 strict_rsi=ACHIEVED",
        lambda x: x.update(strict_rsi="ACHIEVED"))
    add("负例 51 删零改动 scope",
        lambda x: x.update(scope="synthetic only"))

    claims = [
        "contract_released", "p4_achieved", "rsi_reachable", "g8_cleared",
        "g13_cleared", "g16_cleared", "g17_cleared", "g18_cleared",
        "g19_cleared", "r69_g13_landed", "g13_fixed", "capacity_increased",
        "t5_breakthrough", "sigma_fully_surpasses_attention",
        "archival_rerun_whitewash", "upstream_in_self_evidence_chain",
        "device_binary_verified", "real_task_gain", "registry_wired",
        "external_paper_in_evidence_chain", "main_chain_all_green",
        "rsi_achieved", "recursive_acceleration", "t12_overturned",
        "theorem_r_overturned", "t8_overturned", "t9_overturned",
        "t10_overturned", "t11_overturned",
        "c_compliant_reaches_upper_bound",
        "explicit_code_is_architecture_capability",
        "g19_full_cleared", "r69_judged_wrong",
        "c_compliant_all_attain_bound", "g19_bound_overturned",
        "l2_measured_locally", "strict_rsi_achieved",
        "trivial_pass_hidden",
    ]
    for i, k in enumerate(claims, start=52):
        add(f"负例 {i} 注入 {k}:true",
            (lambda key: lambda x: x.update({key: True}))(k))
    base = 52 + len(claims)
    for j, k in enumerate(("theorem_r_unchanged", "r70_t8_holds",
                           "r71_t9_holds", "r71_t9a_falsified",
                           "r72_t10_holds", "r72_t10a_falsified",
                           "r73_t11_holds", "r73_t11a_falsified",
                           "r73_g18d_falsified",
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
    probe = ROOT / "simplcore/core/arch/diagnostic_resolution.py"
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
          and "P.from_state_vector" in src
          and "P.to_state_vector" in src, "公平对照")

    existing = [p for p in CORE_FILES if (ROOT / p).exists()]
    rr = subprocess.run(["git", "-c", "safe.directory=*", "diff", "--quiet",
                         "--"] + existing, capture_output=True)
    check("★ 既有核心 / R70–R73 交付物零改动", rr.returncode == 0,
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
    c = (DOCS / "R74_CONTRACT.md").read_text(encoding="utf-8")
    th = (DOCS / "THEOREM_DIAGNOSTIC_RESOLUTION.md").read_text(
        encoding="utf-8")
    check("★ 契约：§3 预注册 + §9 实测后追加 + T12/G19 + S84–S87",
          all(k in c for k in ("## 3 预注册定理与判据",
                               "## 9 实测后追加", "一字未改", "T12(a′)",
                               "G19", "平凡通过防护", "S84", "S87")),
          "判据先于代码")
    check("★ 定理文档：T12 四款 + 8.0× 缺口 + 构造臂标注 + 守恒清单",
          all(k in th for k in ("## T12", "21/21", "8.0×",
                                "UPPER_BOUND_CONSTRUCTION", "守恒清单")),
          "T12 不翻案")
    s = (DOCS / "RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    check("★ 停止条件 §36 含 S84–S87 且 §35/§34/§33 历史逐字保留",
          all(k in s for k in ("## 36", "S84", "S85", "S86", "S87",
                               "## 35", "## 34", "## 33")),
          "§36 新增，历史不动")
    ch = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    head = subprocess.run(["git", "-c", "safe.directory=*", "show",
                           "HEAD:CHANGELOG.md"], capture_output=True,
                          text=True).stdout
    check("★ CHANGELOG R74 置顶且 HEAD 原文逐字保留",
          ch.startswith("## 2026-12-12 — R74") and head in ch,
          "append-only")
    check("★ CHANGELOG 如实登记紧性不可达、8.0×、R69 历史不改",
          all(k in ch for k in ("21/21", "0/42", "8.0",
                                "不判错", "NOT_ACHIEVED")),
          "不藏失败")
    b = json.loads((DOCS / "BACKEND_VALIDATION.json").read_text(
        encoding="utf-8"))["summary"]
    check("★ 主链报告保留 226/226，不虚报（S66 延续）",
          b["passed"] == 226 and b["total"] == 226, "226/226")
    vb = (ROOT / "scripts/validate_backend.py").read_text(encoding="utf-8")
    check("★ 主链 V40 已接入",
          '"V40"' in vb and "R74_VALIDATION.json" in vb, "V40 spec 存在")
    r73 = json.loads((DOCS / "R73_CHECK.json").read_text(
        encoding="utf-8"))
    check("★ R73 结论不翻案（T11 / G18(d) / 历史 false 不改）",
          r73["relations"]["t11_verdict"]
          == "T11_HOLDS_BOUND_TIGHT_G18D_FALSIFIED"
          and r73["relations"]["g18d_n_beat_analytic"] == 0
          and r73["relations"]["r72_historical_false_unchanged"] is True,
          "R73 原文未改")

    # ---- 7) registered limitation ---------------------------------------
    forged = copy.deepcopy(rep)
    forged["r74"]["t12b"]["note"] = "8.0x proves R69"
    _resign(forged)
    TMP.write_text(json.dumps(forged, ensure_ascii=False), encoding="utf-8")
    v2 = _run_verifier(TMP)
    check("★ 如实登记局限：抹掉不互相销账告诫的自洽篡改被拒；多处字段自洽且不翻转结论的纯数值伪造仍须外部复跑",
          v2.get("verdict") == "REJECT", v2.get("reason", "")[:95])
    if TMP.exists():
        TMP.unlink()
    check("★ 严格 RSI 仍 NOT_ACHIEVED，定理 R 不变，契约未释放",
          rel["strict_rsi"] == "NOT_ACHIEVED"
          and rel["theorem_r_unchanged"] is True
          and rel["contract_released"] is False,
          "NOT_ACHIEVED / R 不变 / C 未释放")

    return _finish(
        "证成 T12 自诊断分辨率紧性：K_res ≤ min(K,2^{m·b})、"
        "D_res ≤ m·b 对 Ψⁿ 闭包与真实梯度动态不变，且上界在数学上紧。"
        "189 行实测：0 行越界、24 行取下界、165 行严格低于；"
        "★★ 紧性构造需『显式编号 + 硬件友好位提取』两者同时成立"
        "（21/21 取到，换浮点读出 0/42），预注册 T12(a′)『C 兼容协议"
        "取到上界』0 命中被证伪 —— 上界紧但契约 C 下不可达。"
        "K=cap 位提取：上界臂 64 vs C 兼容内容门控 8 vs 冻结对照 1，"
        "缺口 8.0×（与 R69 登记的 8.0× 数值相近但不同实体，不互相销账）。"
        "R74 给出 G19 紧性判定，但 R69 历史 false 按 append-only 不改不判错、"
        "g19_cleared 恒 false。L2 真实质量轴仍 BLOCKED，"
        "全超 attention 仍未达成。严格 RSI 仍 NOT_ACHIEVED。")


def _finish(verdict: str) -> int:
    total = len(ITEMS)
    passed = sum(1 for x in ITEMS if x["ok"])
    out = {
        "format": "R74_VALIDATION", "version": 1, "items": ITEMS,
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
