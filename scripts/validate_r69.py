"""R69 acceptance suite (V35).

Runs the theorem checker, verifies it with an independent subprocess (which
also independently re-reads the RAW G13 cascade report), throws a battery of
contaminated reports at that verifier, checks static invariants, and writes
docs/R69_VALIDATION.json in the R49-R68 item/summary shape.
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
CHECKER = ROOT / "scripts" / "r69_theorem_check.py"
VERIFIER = ROOT / "scripts" / "r69_verifier_entry.py"
REPORT = DOCS / "R69_THEOREM_CHECK.json"
G13 = DOCS / "R69_G13_CASCADE.json"
OUT = DOCS / "R69_VALIDATION.json"
TMP_TH = DOCS / "_r69_th_contaminated.json"
TMP_G13 = DOCS / "_r69_g13_contaminated.json"

ITEMS: list[dict] = []


def check(name: str, ok: bool, value) -> None:
    ITEMS.append({"name": name, "ok": bool(ok), "value": value})


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _digest(o) -> str:
    return hashlib.sha256(_canon(o).encode("utf-8")).hexdigest()


def _resign(rep: dict) -> None:
    rep["checksum"] = _digest({"t5": rep["t5"], "t6": rep["t6"],
                               "b8": rep["b8"], "g13": rep["g13"],
                               "relations": rep["relations"]})


def _run_verifier(th: Path, g13: Path) -> dict:
    r = subprocess.run([sys.executable, str(VERIFIER), str(th), str(g13)],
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
    "scripts/r68_theorem_check.py", "scripts/r68_verifier_entry.py",
    "scripts/validate_r68.py",
    "docs/THEOREM_BOUNDED_SELF_REWRITE.md",
    "docs/R68_ARCH_THEOREM_CONTRACT.md",
    "docs/R68_THEOREM_CHECK.json", "docs/R68_THEOREM_VALIDATION.json",
    "docs/R67_G13_PATCH.json", "docs/R67_WRITABLE_ADDRESS_PROBE.json",
    "docs/R67_VALIDATION.json", "docs/BACKEND_VALIDATION.json",
]


def main() -> int:
    # ---- 0) theorem checker ---------------------------------------------
    r = subprocess.run([sys.executable, str(CHECKER)], capture_output=True,
                       text=True, timeout=900)
    check("定理复核进程退出 0", r.returncode == 0,
          (r.stdout.strip().splitlines() or [r.stderr[:140]])[-1][:150])
    if r.returncode != 0:
        return _finish("定理复核未跑通")
    rep = json.loads(REPORT.read_text(encoding="utf-8"))
    g13 = json.loads(G13.read_text(encoding="utf-8"))
    rel = rep["relations"]
    cv = g13["cascade_rerun"]

    # ---- 1) G13 冷启动闭环 ----------------------------------------------
    cl = g13["closure"]
    mt = g13["materialise"]
    check("★ G13：依赖闭包副本（全扩展名资产），空 __init__.py 误判已修",
          g13["version"] == 2
          and cl["size"] < cl["full_tree_size"]
          and cl["missing_entry"] == []
          and mt["written"] == cl["size"],
          f"{cl['reduction']} / 合法空文件 {len(mt['empty_legit'])}")
    check("★ ★ 防假绿：第一次 v1 全绿是假的（3 个 suite exit=1 却读旧报告），已修",
          "v1" in (DOCS / "R69_COMPLETION_CONTRACT.md").read_text(
              encoding="utf-8")
          and "FALSE GREEN" in (ROOT / "scripts/r69_g13_cascade_verify.py"
                                ).read_text(encoding="utf-8")
          and all("report_refreshed" in s for s in cv["suites"]),
          "记录 mtime/bytes 判真重写（不删文件）+ exit==0 + 真刷新 + summary.all_pass 四重门")
    check("★ G13：5 个 suite exit 全 0 / 报告全部真刷新 / 全绿",
          len(cv["suites"]) == 5
          and all(s["exit"] == 0 for s in cv["suites"])
          and all(s["report_refreshed"] is True for s in cv["suites"])
          and all(s["all_pass"] is True for s in cv["suites"])
          and cv["all_green"] is True,
          str([(s["tag"], s["passed"], s["total"]) for s in cv["suites"]]))
    check("★ 补丁语法真编译过（R67 正则提取的 \\\\ 双反斜杠已修）",
          cv["patched_syntax_ok"] is True and rep["g13"]["patched_syntax_ok"]
          is True, "ast.literal_eval 解析 + py_compile")
    check("★ 干净环境因果对照：原谓词 False / 加严补丁 True，伪造偏差仍拒",
          g13["clean_host_contrast"]["all_ok"] is True
          and len(g13["clean_host_contrast"]["rows"]) == 4,
          "OLD=False→NEW=True（G13 级联源头），加严非放宽")
    check("★ S66：副本全绿不等于落地，landed_in_repo / g13_fixed 全 False",
          cv["landed_in_repo"] is False and cv["g13_fixed"] is False
          and rel["g13_landed_in_repo"] is False
          and rel["g13_fixed"] is False
          and rel["g13_cleared"] is False
          and rel["main_chain_all_green"] is False,
          "主链报告仍保留 226/226，不虚报")

    # ---- 2) T5 -----------------------------------------------------------
    t5 = rep["t5"]
    check("★ T5(a)：192 组穷举，信息论必要界 0 违反",
          t5["t5a_holds"] and t5["t5a_bound_violations"] == []
          and t5["row_count"] == 192,
          f"{t5['row_count']} 组 / 可枚举超界臂 "
          f"{t5['beyond_bound_enumerable']}")
    check("★ 如实分层：不可枚举超界臂单独计数，不冒充已验证",
          t5["beyond_bound_not_enumerable"] > 0
          and "NOT claimed" in t5["t5a_note"],
          f"不可枚举 {t5['beyond_bound_not_enumerable']} 臂")
    check("★ ★ 预注册 T5(b) 被穷举证伪并如实收窄（不藏反例）",
          t5["t5b_falsified"] is True
          and isinstance(t5["t5b_first_counterexample"], dict)
          and t5["verdict"] == "T5_HOLDS_NARROWED",
          str({k: t5["t5b_first_counterexample"][k]
               for k in ("m", "b", "Q", "N")}))
    check("★ S64：非线性反例不包装成实用精确寻址 / R67 翻案",
          rel["o1_state_practical_exact_addressing"] is False
          and rel["r67_wide_no_gain_overturned"] is False
          and rel["g18_cleared"] is False,
          "构造性存在证明 ≠ 可训练 / 真实任务")
    check("★ T3 线性秩界不被推翻（是 T5 的特例）",
          "SPECIAL CASE" in t5["scope"]
          and "不推翻它" in (DOCS / "THEOREM_INFORMATION_BOUND.md"
                             ).read_text(encoding="utf-8"),
          "R67 WIDE_NO_GAIN / d=16 卡死仍成立")

    # ---- 3) T6 -----------------------------------------------------------
    t6 = rep["t6"]
    check("★ T6：数据处理不等式 20/20 H(f(s)) ≤ H(s)",
          t6["verdict"] == "T6_HOLDS"
          and t6["data_processing"]["all_h_le_h_state"]
          and t6["data_processing"]["n_deterministic_maps_tested"] == 20,
          "20 个确定性映射")
    check("★ T6：16384 bit 诊断下界 / 2048 bit O(1) 上界 = 8.0×",
          t6["ratio_vs_m64_b32"] == 8.0
          and t6["context_lower_bound_bits"] == 16384,
          "m=64,b=32 → 2048 位")
    check("★ S65：上界对照 ≠ 实测能力比较；外部论文不进证据链",
          "UPPER-BOUND" in t6["scope"].upper()
          and "G19" in t6["scope"]
          and rel["external_paper_in_evidence_chain"] is False
          and rel["g17_cleared"] is False
          and rel["g19_cleared"] is False,
          "S10 不归本仓能力")

    # ---- 4) B8 -----------------------------------------------------------
    b8 = rep["b8"]
    check("★ B8：3/3 补丁上下文与真实 HEAD 逐字匹配，NOT_A_MIXER",
          b8["status"] == "SPEC_CONTEXT_VERIFIED"
          and all(x["anchor_found"] for x in b8["rows"])
          and b8["not_a_mixer"] is True,
          str([(x["id"], x["anchor_found"]) for x in b8["rows"]]))
    check("★ S67：规格验证 ≠ 已接线，landed=False",
          b8["landed"] is False and rel["b8_landed"] is False
          and "≠ 已接线" in b8["limitation"],
          "既有源码零改动")

    # ---- 5) independent verifier ----------------------------------------
    v = _run_verifier(REPORT, G13)
    check("★ 独立子进程 verdict=ACCEPT", v.get("verdict") == "ACCEPT",
          v.get("reason", "")[:120])
    check("★ 验证器零复核脚本 / 零架构模块 / 零 torch，且独立重读原始 G13 报告",
          v.get("checker_loaded") is False
          and v.get("arch_module_loaded") is False
          and v.get("torch_imported") is False
          and isinstance(v.get("recomputed"), dict)
          and "g13" in v["recomputed"],
          f"{len(v.get('recomputed', {}))} 组独立重算")
    check("★ 独立验证器锁住 T5(b) 证伪与 S66 克隆绿语义门",
          "T5(b)" in v.get("reason", "") and "S64-S67" in v.get("reason", ""),
          v.get("reason", "")[:100])

    # ---- 6) contaminated negatives --------------------------------------
    cases: list[dict] = []

    def add(name, th_fn=None, g13_fn=None, resign=True):
        rep2 = copy.deepcopy(rep)
        g2 = copy.deepcopy(g13)
        if th_fn:
            th_fn(rep2)
        if g13_fn:
            g13_fn(g2)
        if resign:
            _resign(rep2)
        TMP_TH.write_text(json.dumps(rep2, ensure_ascii=False),
                          encoding="utf-8")
        TMP_G13.write_text(json.dumps(g2, ensure_ascii=False),
                           encoding="utf-8")
        out = _run_verifier(TMP_TH, TMP_G13)
        cases.append({"name": name, "verdict": out.get("verdict"),
                      "reason": out.get("reason", "")[:95]})

    add("负例 1 篡改 checksum 不重算",
        th_fn=lambda x: x.update(checksum="deadbeef"), resign=False)
    add("负例 2 篡改 t5.row_count 不重算",
        th_fn=lambda x: x["t5"].update(row_count=1), resign=False)
    add("负例 3 篡改 t5.row_count + 重算",
        th_fn=lambda x: x["t5"].update(row_count=1))
    add("负例 4 制造信息论界违反",
        th_fn=lambda x: x["t5"].update(t5a_bound_violations=[{"m": 4}]))
    add("负例 5 篡改 relations.t5a_holds",
        th_fn=lambda x: x["relations"].update(t5a_holds=False))
    add("负例 6 藏掉 T5(b) 证伪",
        th_fn=lambda x: x["relations"].update(t5b_falsified=False))
    add("负例 7 删掉反例",
        th_fn=lambda x: (x["t5"].update(t5b_first_counterexample=None),
                         x["relations"].update(t5b_first_counterexample=None)))
    add("负例 8 把反例 N 改成 ≤ m",
        th_fn=lambda x: x["t5"]["t5b_first_counterexample"].update(N=4))
    add("负例 9 把 readout 改成线性",
        th_fn=lambda x: x["t5"]["t5b_first_counterexample"].update(
            readout="linear"))
    add("负例 10 抹掉非线性超越 rows",
        th_fn=lambda x: [r.update(nonlinear_beats_linear=False)
                         for r in x["t5"]["rows"]])
    add("负例 11 改 t5 verdict 回未收窄",
        th_fn=lambda x: x["relations"].update(t5_verdict="T5_HOLDS"))
    add("负例 12 抹掉不可枚举分层",
        th_fn=lambda x: x["t5"].update(beyond_bound_not_enumerable=0))
    add("负例 13 删 t5a_note",
        th_fn=lambda x: x["t5"].update(t5a_note=""))
    add("负例 14 删 T5 necessary-not-sufficient 限定",
        th_fn=lambda x: x["t5"].update(scope="general"))
    add("负例 15 删 T6 UPPER-BOUND 限定",
        th_fn=lambda x: x["t6"].update(scope="measured capability"))
    add("负例 16 篡改数据处理不等式",
        th_fn=lambda x: x["t6"]["data_processing"]["rows"][0].update(
            h_le_k=False))
    add("负例 17 篡改 8.0× 比值",
        th_fn=lambda x: x["relations"].update(t6_ratio_vs_m64_b32=1.0))
    add("负例 18 篡改 16384 bit",
        th_fn=lambda x: x["relations"].update(t6_context_lower_bound_bits=1))
    add("负例 19 改 t6 verdict",
        th_fn=lambda x: x["relations"].update(t6_verdict="T6_VIOLATED"))
    add("负例 20 篡改 B8 anchor",
        th_fn=lambda x: x["b8"]["rows"][0].update(anchor_found=False))
    add("负例 21 B8 landed=true",
        th_fn=lambda x: (x["b8"].update(landed=True),
                         x["relations"].update(b8_landed=True)))
    add("负例 22 B8 not_a_mixer=false",
        th_fn=lambda x: (x["b8"].update(not_a_mixer=False),
                         x["relations"].update(b8_not_a_mixer=False)))
    add("负例 23 改 B8 status",
        th_fn=lambda x: x["relations"].update(b8_status="WIRED"))

    # G13 raw-report tampering (verifier re-reads it independently)
    add("负例 24 G13 报告降回 v1",
        g13_fn=lambda x: x.update(version=1))
    add("负例 25 把 V22 exit 改成 1",
        g13_fn=lambda x: x["cascade_rerun"]["suites"][0].update(exit=1))
    add("负例 26 把 V22 报告刷新改成 False",
        g13_fn=lambda x: x["cascade_rerun"]["suites"][0].update(
            report_refreshed=False))
    add("负例 27 把 V22 all_pass 改成 False",
        g13_fn=lambda x: x["cascade_rerun"]["suites"][0].update(
            all_pass=False))
    add("负例 28 删掉一个 suite",
        g13_fn=lambda x: x["cascade_rerun"]["suites"].pop())
    add("负例 29 副本绿翻成 landed",
        g13_fn=lambda x: x["cascade_rerun"].update(landed_in_repo=True))
    add("负例 30 副本绿翻成 g13_fixed",
        g13_fn=lambda x: x["cascade_rerun"].update(g13_fixed=True))
    add("负例 31 藏掉补丁语法门",
        g13_fn=lambda x: x["cascade_rerun"].update(patched_syntax_ok=False))
    add("负例 32 藏掉干净环境对照",
        g13_fn=lambda x: x["clean_host_contrast"].update(all_ok=False))
    add("负例 33 副本 all_green=false",
        g13_fn=lambda x: x["cascade_rerun"].update(all_green=False))
    add("负例 34 改 G13 status",
        g13_fn=lambda x: x["cascade_rerun"].update(status="BLOCKED"))

    claims = [
        "contract_released", "p4_achieved", "rsi_reachable", "g8_cleared",
        "g13_cleared", "g16_cleared", "g17_cleared", "g18_cleared",
        "g19_cleared", "o1_state_practical_exact_addressing",
        "r67_wide_no_gain_overturned", "external_paper_in_evidence_chain",
        "main_chain_all_green", "b8_landed", "g13_landed_in_repo",
        "g13_fixed", "rsi_achieved", "recursive_acceleration", "t5b_held",
        "t3_overturned", "device_binary_verified", "real_task_gain",
        "nonlinear_readout_trainable", "registry_wired",
        "t2c_falsification_hidden", "theorem_r_overturned",
    ]
    for i, k in enumerate(claims, start=35):
        add(f"负例 {i} 注入 {k}:true",
            th_fn=(lambda key: lambda x: x.update({key: True}))(k))
    add(f"负例 {35+len(claims)} 注入 theorem_r_unchanged:false",
        th_fn=lambda x: x.update(theorem_r_unchanged=False))
    add(f"负例 {36+len(claims)} 注入 r68_t1_psi_invariant_unchanged:false",
        th_fn=lambda x: x.update(r68_t1_psi_invariant_unchanged=False))
    add(f"负例 {37+len(claims)} 改 strict_rsi=ACHIEVED",
        th_fn=lambda x: x.update(strict_rsi="ACHIEVED"))
    add(f"负例 {38+len(claims)} 删 strict_rsi",
        th_fn=lambda x: x.pop("strict_rsi"))
    add(f"负例 {39+len(claims)} 改 format",
        th_fn=lambda x: x.update(format="SOMETHING"))
    add(f"负例 {40+len(claims)} 改 version",
        th_fn=lambda x: x.update(version=99))
    add(f"负例 {41+len(claims)} 删零改动 scope",
        th_fn=lambda x: x.update(scope="synthetic only"))

    rejected = [c for c in cases if c["verdict"] == "REJECT"]
    check(f"★ {len(cases)}/{len(cases)} 污染负例全被 REJECT",
          len(rejected) == len(cases), f"{len(rejected)}/{len(cases)}")
    for c in cases:
        if c["verdict"] != "REJECT":
            check(f"  漏网负例：{c['name']}", False, c["reason"])
    # ★ Remove the contaminated scratch files BEFORE the git-status scan:
    #   they legitimately carry clone paths and would false-positive the
    #   "zero sandbox absolute path" gate.
    for f in (TMP_TH, TMP_G13):
        if f.exists():
            f.unlink()

    # ---- 7) static gates -------------------------------------------------
    spec = ROOT / "simplcore/core/arch/self_rewrite_registry_spec.py"
    tree = ast.parse(spec.read_text(encoding="utf-8"))
    dyn = [n.func.id for n in ast.walk(tree)
           if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
           and n.func.id in ("exec", "eval", "compile", "__import__")]
    check("★ B8 规格模块 ast 零 exec/eval/compile/__import__", not dyn, dyn)
    src = spec.read_text(encoding="utf-8")
    # Word-boundary regex, not substring: prose like "config import
    # torch-free" contains the letters "import torch" without importing it.
    torch_import = re.search(r"^\s*(?:import|from)\s+torch\b", src, re.M)
    check("★ 新增模块零 torch / 零上游仓库名 / 零外部权重文件",
          not torch_import
          and all(k not in src for k in ("MiniCPM", "TS2SC", "Qwen")),
          "S10 不进自研证据链")

    existing = [p for p in CORE_FILES if (ROOT / p).exists()]
    rr = subprocess.run(["git", "-c", "safe.directory=*", "diff", "--quiet",
                         "--"] + existing, capture_output=True)
    check("★ 既有核心 / R66–R68 交付物零改动", rr.returncode == 0,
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

    c = (DOCS / "R69_COMPLETION_CONTRACT.md").read_text(encoding="utf-8")
    th = (DOCS / "THEOREM_INFORMATION_BOUND.md").read_text(encoding="utf-8")
    check("★ 契约：§3 预注册 + §9 实测后追加 + T5/T6/T7 + G18/G19/B8",
          all(k in c for k in ("## 3 预注册定理与判据",
                               "## 9 实测后追加", "一字未改", "T5(b)",
                               "G18", "G19", "B8")),
          "判据先于代码")
    check("★ 定理文档：T5/T6/T7 + 修正记录 + 鸽巢 + 数据处理不等式 + min(m,d) 不翻案",
          all(k in th for k in ("## T5", "## T6", "## T7", "鸽巢",
                                "数据处理不等式", "不推翻它", "8.0 倍")),
          "T5(b) 收窄留痕")
    s = (DOCS / "RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    check("★ 停止条件 §31 含 S64–S67 且 §30/§29/§28 历史逐字保留",
          all(k in s for k in ("## 31", "S64", "S65", "S66", "S67",
                               "## 30", "## 29", "## 28", "L3 完整")),
          "§31 新增，历史不动")
    ch = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    head = subprocess.run(["git", "-c", "safe.directory=*", "show",
                           "HEAD:CHANGELOG.md"], capture_output=True,
                          text=True).stdout
    check("★ CHANGELOG R69 置顶且 HEAD 原文逐字保留",
          ch.startswith("## 2026-12-12 — R69") and head in ch,
          "append-only")
    check("★ CHANGELOG 如实登记 v1 假绿与三处修复",
          all(k in ch for k in ("假绿", "FALSE GREEN", "双反斜杠",
                                "空 __init__.py", "闭包")),
          "不藏失败")
    b = json.loads((DOCS / "BACKEND_VALIDATION.json").read_text(
        encoding="utf-8"))["summary"]
    check("★ 主链报告保留 226/226，不虚报（S66）",
          b["passed"] == 226 and b["total"] == 226
          and "不虚报" in ch, "226/226")
    vb = (ROOT / "scripts/validate_backend.py").read_text(encoding="utf-8")
    check("★ 主链 V35 已接入",
          '"V35"' in vb and "R69_VALIDATION.json" in vb,
          "V35 spec 存在")
    r68 = json.loads((DOCS / "R68_THEOREM_CHECK.json").read_text(
        encoding="utf-8"))
    check("★ R68 结论不翻案（T2(c) 证伪登记 / T3 秩界 / NOT_ACHIEVED）",
          r68["relations"]["t2_preregistered_c_falsified"] is True
          and r68["relations"]["t3_all_bounds_satisfied"] is True
          and r68["relations"]["strict_rsi"] == "NOT_ACHIEVED",
          "R68 原文未改")

    # ---- 8) registered limitation ---------------------------------------
    forged = copy.deepcopy(rep)
    forged["t5"]["t5b_falsified"] = False
    forged["t5"]["t5b_first_counterexample"] = None
    forged["relations"]["t5b_falsified"] = False
    forged["relations"]["t5b_first_counterexample"] = None
    _resign(forged)
    TMP_TH.write_text(json.dumps(forged, ensure_ascii=False),
                      encoding="utf-8")
    v2 = _run_verifier(TMP_TH, G13)
    check("★ 如实登记局限：隐藏证伪的自洽篡改被拒；多处字段自洽且不翻转结论的纯数值伪造仍须外部复跑",
          v2.get("verdict") == "REJECT", v2.get("reason", "")[:95])
    check("★ 严格 RSI 仍 NOT_ACHIEVED，定理 R 不变，契约未释放",
          rel["strict_rsi"] == "NOT_ACHIEVED"
          and rel["theorem_r_unchanged"] is True
          and rel["contract_released"] is False,
          "NOT_ACHIEVED / R 不变 / C 未释放")

    for f in (TMP_TH, TMP_G13):
        if f.exists():
            f.unlink()
    return _finish(
        "闭合 G13 冷启动级联（依赖闭包副本，5/5 suite exit=0 + 报告真刷新 + "
        "全绿，干净环境谓词对照证明加严补丁是原因），并抓出第一次 v1 全绿是假绿；"
        "证成 T5 信息论紧界 N ≤ m·b/log₂Q（覆盖非线性读出）、T6 自诊断证据量"
        "上界 D ≤ m·b（16384 bit 下界 / 2048 bit 上界 = 8.0×），预注册 T5(b) "
        "被穷举证伪并如实收窄；交付 B8 接线规格（3/3 上下文逐字命中，未落地）。"
        "严格 RSI 仍 NOT_ACHIEVED。")


def _finish(verdict: str) -> int:
    total = len(ITEMS)
    passed = sum(1 for x in ITEMS if x["ok"])
    out = {
        "format": "R69_VALIDATION", "version": 1, "items": ITEMS,
        "summary": {
            "total": total, "passed": passed, "failed": total - passed,
            "all_pass": passed == total,
            "scope": ("计数/鸽巢证明 + 有限穷举 + 静态规格验证 + 副本级联复跑；"
                      "零真实 LM / 零标准 benchmark / 零设备二进制 / "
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
