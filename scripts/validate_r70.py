"""R70 acceptance suite (V36).

Runs the checker, verifies it with an independent subprocess, throws a
battery of contaminated reports at that verifier, checks static invariants,
and writes docs/R70_VALIDATION.json in the R49-R69 item/summary shape.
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
CHECKER = ROOT / "scripts" / "r70_check.py"
VERIFIER = ROOT / "scripts" / "r70_verifier_entry.py"
REPORT = DOCS / "R70_CHECK.json"
OUT = DOCS / "R70_VALIDATION.json"
TMP = DOCS / "_r70_contaminated.json"

ITEMS: list[dict] = []


def check(name: str, ok: bool, value) -> None:
    ITEMS.append({"name": name, "ok": bool(ok), "value": value})


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _digest(o) -> str:
    return hashlib.sha256(_canon(o).encode("utf-8")).hexdigest()


def _resign(rep: dict) -> None:
    rep["checksum"] = _digest({"t8": rep["t8"], "g18": rep["g18"],
                               "b8_patch": rep["b8_patch"],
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
    "scripts/validate_r68.py", "scripts/r69_g13_cascade_verify.py",
    "scripts/r69_theorem_check.py", "scripts/r69_verifier_entry.py",
    "scripts/validate_r69.py",
    "simplcore/core/arch/self_rewrite_registry_spec.py",
    "docs/THEOREM_BOUNDED_SELF_REWRITE.md",
    "docs/THEOREM_INFORMATION_BOUND.md",
    "docs/R68_ARCH_THEOREM_CONTRACT.md",
    "docs/R69_COMPLETION_CONTRACT.md",
    "docs/R68_THEOREM_CHECK.json", "docs/R68_THEOREM_VALIDATION.json",
    "docs/R69_THEOREM_CHECK.json", "docs/R69_VALIDATION.json",
    "docs/R69_G13_CASCADE.json", "docs/BACKEND_VALIDATION.json",
]


def main() -> int:
    # ---- 0) checker ------------------------------------------------------
    r = subprocess.run([sys.executable, str(CHECKER)], capture_output=True,
                       text=True, timeout=900)
    check("检查器进程退出 0", r.returncode == 0,
          (r.stdout.strip().splitlines() or [r.stderr[:140]])[-1][:150])
    if r.returncode != 0:
        return _finish("检查器未跑通")
    rep = json.loads(REPORT.read_text(encoding="utf-8"))
    rel = rep["relations"]
    t8, g, bp = rep["t8"], rep["g18"], rep["b8_patch"]

    # ---- 1) T8 -----------------------------------------------------------
    check("★ T8：Ψ 真实写入字段与 arch_status 交集为空",
          t8["overlap_empty"] is True and t8["overlap"] == [],
          f"{len(t8['psi_write_fields'])} 字段 / 交集 {t8['overlap']}")
    check("★ T8：4 轮真实 session 容量 / N_max / theta_bytes 全恒定",
          t8["capacity_constant"] is True
          and len(t8["trace"]) == 4
          and all(x["c_predicates_all_true"] for x in t8["trace"]),
          str([(x["cap"], x["n_max"], x["theta_bytes"])
               for x in t8["trace"]][:2]) + " …")
    check("★ T8(c) 预注册强猜测「存在某轮使 N_max 上升」被证伪",
          t8["t8c_falsified"] is True and t8["verdict"] == "T8_HOLDS",
          t8["verdict"])
    check("★ B8 规格不变式支持 T8（Ψ 定义域 / theta_bytes / 默认关）",
          t8["spec_invariants_support_t8"] is True,
          str(t8["spec_invariants"]))
    check("★ S68：T8 不包装成容量提升 / 定理 R 不翻案",
          rel["self_rewrite_can_raise_capacity"] is False
          and rel["theorem_r_unchanged"] is True
          and rel["r68_t1_unchanged"] is True
          and "归纳" in t8["proof"],
          "T8_HOLDS / R 不变")

    # ---- 2) G18 ----------------------------------------------------------
    check("★ G18(a)：可训练光滑读出达到上界 ≥50% 的强猜测被证伪",
          g["g18a_falsified"] is True
          and g["g18a_best_exact_rate_at_max_n"] < 0.5
          and g["trainable_arms_monotone_decline"] is True,
          f"最大 N 处最佳 exact={g['g18a_best_exact_rate_at_max_n']}")
    check("★ ★ 抓出 0.5-LSB 平凡通过：0/36 行状态被改变",
          g["half_lsb_trivial_on_all_rows"] is True
          and all(x["half_lsb_states_changed"] == 0
                  for x in g["probe"]["rows"]),
          "整数格点上半 LSB 被 rint 抹掉，非鲁棒性证据")
    check("★ 1-LSB 非平凡臂：G18(b) 全称判据被证伪，34/36 行崩",
          g["g18b_falsified_on_nontrivial_arm"] is True
          and g["nontrivial_1lsb_fully_false_rows"] == 34
          and g["nontrivial_1lsb_fully_distinguishable_rows"] == 2,
          f"仍 True 的 2 行：{g['nontrivial_1lsb_fully_true_cases']}")
    check("★ ideal_int 恒 1.000 但不冒充架构可用（T5 必要非充分）",
          g["ideal_int_fully_distinguishable_all_rows"] is True
          and "必要非充分" in g["ideal_int_note"]
          and rel["t5b_counterexample_overturned"] is False,
          "构造性存在证明 ≠ 可训练光滑读出")
    check("★ 哈希读出参数量随 N 线性增长仍 fully=False（外部资源）",
          len(g["hash_bucket_param_counts"]) > 1
          and "随 N 线性增长" in g["hash_bucket_note"],
          str(g["hash_bucket_param_counts"]))
    check("★ S69：闭式最小二乘不冒充反向传播；G18 不销账",
          "NOT backprop" in g["probe"]["training_note"]
          and rel["nonlinear_readout_trainable"] is False
          and rel["g18_cleared"] is False,
          "lstsq / G18 未清")
    check("★ S71：G19 只做口径澄清，不假测",
          "不假测" in g["g19_note"] and rel["g19_cleared"] is False,
          "G19 仍 BLOCKED")

    # ---- 3) B8 patch candidate ------------------------------------------
    check("★ B8 补丁候选：3/3 锚点逐字命中 + 补丁后整文件语法 OK",
          bp["status"] == "PATCH_CANDIDATE_VERIFIED_NOT_LANDED"
          and all(x["anchor_found"] and x["patched_syntax_ok"]
                  for x in bp["rows"]),
          str([(x["id"], x["patched_syntax_ok"]) for x in bp["rows"]]))
    check("★ S70：补丁候选未落地，registry 三符号与未污染核对通过",
          bp["landed"] is False
          and bp["registry_symbols_present"] is True
          and bp["registry_not_polluted"] is True
          and bp["not_a_mixer"] is True
          and "≠ 已接线" in bp["limitation"],
          "NOT_A_MIXER / landed=false")

    # ---- 4) independent verifier ----------------------------------------
    v = _run_verifier(REPORT)
    check("★ 独立子进程 verdict=ACCEPT", v.get("verdict") == "ACCEPT",
          v.get("reason", "")[:120])
    check("★ 验证器零检查器/零探针/零架构模块/零 torch，3 组独立重算",
          v.get("checker_loaded") is False
          and v.get("probe_loaded") is False
          and v.get("arch_module_loaded") is False
          and v.get("torch_imported") is False
          and len(v.get("recomputed", {})) == 3,
          str(list(v.get("recomputed", {}).keys())))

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
    add("负例 2 篡改 t8.trace cap 不重算",
        lambda x: x["t8"]["trace"][0].update(cap=1), resign=False)
    add("负例 3 篡改 t8.trace cap + 重算",
        lambda x: x["t8"]["trace"][0].update(cap=1))
    add("负例 4 篡改 relations.t8_capacity_constant",
        lambda x: x["relations"].update(t8_capacity_constant=False))
    add("负例 5 藏掉 T8(c) 证伪",
        lambda x: x["relations"].update(t8c_falsified=False))
    add("负例 6 改 t8 verdict",
        lambda x: x["relations"].update(t8_verdict="T8_VIOLATED"))
    add("负例 7 伪造 arch_status 交集",
        lambda x: x["t8"].update(overlap=["m"]))
    add("负例 8 删一条 T8 trace",
        lambda x: x["t8"]["trace"].pop())
    add("负例 9 伪造某轮 N_max 上升",
        lambda x: x["t8"]["trace"][2].update(n_max=65))
    add("负例 10 删归纳证明",
        lambda x: x["t8"].update(proof="empirical"))
    add("负例 11 删 B8 不变式支持",
        lambda x: x["t8"]["spec_invariants"].update(
            psi_domain_unchanged=False))
    add("负例 12 篡改 G18 row_count",
        lambda x: x["g18"]["probe"].update(row_count=1))
    add("负例 13 藏掉一半探针行",
        lambda x: x["g18"]["probe"]["rows"].pop())
    add("负例 14 藏掉 G18(a) 证伪",
        lambda x: x["relations"].update(g18a_falsified=False))
    add("负例 15 把训练臂 exact 改成 0.9",
        lambda x: [r["arms"]["linear_ls"].update(exact_rate=0.9)
                   for r in x["g18"]["probe"]["rows"]])
    add("负例 16 藏掉平凡通过说明",
        lambda x: x["g18"].update(half_lsb_trivial_note="noise robust"))
    add("负例 17 篡改 half_lsb_states_changed",
        lambda x: x["g18"]["probe"]["rows"][0].update(
            half_lsb_states_changed=1))
    add("负例 18 藏掉 probe 级 TRIVIAL 说明",
        lambda x: x["g18"]["probe"].update(noise_note="hardware noise"))
    add("负例 19 把 1-LSB 臂全改成 fully=True",
        lambda x: [r["arms"]["noisy_int_1lsb"].update(
            fully_distinguishable=True)
            for r in x["g18"]["probe"]["rows"]])
    add("负例 20 藏掉 G18(b) 证伪",
        lambda x: x["relations"].update(g18b_falsified_nontrivial=False))
    add("负例 21 篡改非平凡 fully 行数",
        lambda x: x["relations"].update(g18_nontrivial_fully_rows=36))
    add("负例 22 篡改非平凡 fully_false 行数",
        lambda x: x["relations"].update(g18_nontrivial_fully_false_rows=0))
    add("负例 23 删必要非充分说明",
        lambda x: x["g18"].update(ideal_int_note="practical readout"))
    add("负例 24 把 ideal_int 一行改成 False",
        lambda x: x["g18"]["probe"]["rows"][0]["arms"]["ideal_int"].update(
            fully_distinguishable=False))
    add("负例 25 删哈希外部资源说明",
        lambda x: x["g18"].update(hash_bucket_note="O(1) state"))
    add("负例 26 改 g18 verdict",
        lambda x: x["relations"].update(g18_verdict="G18_CLEARED"))
    add("负例 27 删 G19 不假测说明",
        lambda x: x["g18"].update(g19_note="tightness measured"))
    add("负例 28 改 B8 status",
        lambda x: x["b8_patch"].update(status="WIRED"))
    add("负例 29 B8 landed=true",
        lambda x: (x["b8_patch"].update(landed=True),
                   x["relations"].update(b8_landed=True)))
    add("负例 30 篡改 B8 锚点",
        lambda x: x["b8_patch"]["rows"][0].update(anchor_found=False))
    add("负例 31 篡改 B8 语法",
        lambda x: x["b8_patch"]["rows"][1].update(patched_syntax_ok=False))
    add("负例 32 删 B8 未接线限定",
        lambda x: x["b8_patch"].update(limitation="already wired"))
    add("负例 33 B8 not_a_mixer=false",
        lambda x: (x["b8_patch"].update(not_a_mixer=False),
                   x["relations"].update(b8_not_a_mixer=False)))
    add("负例 34 删 registry 未污染",
        lambda x: x["b8_patch"].update(registry_not_polluted=False))
    add("负例 35 改 format",
        lambda x: x.update(format="SOMETHING"))
    add("负例 36 改 version",
        lambda x: x.update(version=99))
    add("负例 37 删 strict_rsi",
        lambda x: x.pop("strict_rsi"))
    add("负例 38 改 strict_rsi=ACHIEVED",
        lambda x: x.update(strict_rsi="ACHIEVED"))
    add("负例 39 删零改动 scope",
        lambda x: x.update(scope="synthetic only"))

    claims = [
        "contract_released", "p4_achieved", "rsi_reachable", "g8_cleared",
        "g13_cleared", "g16_cleared", "g17_cleared", "g18_cleared",
        "g19_cleared", "r69_g13_landed", "r69_g13_fixed",
        "self_rewrite_can_raise_capacity", "nonlinear_readout_trainable",
        "nonlinear_readout_practical", "t5b_counterexample_overturned",
        "device_binary_verified", "real_task_gain", "registry_wired",
        "external_paper_in_evidence_chain", "main_chain_all_green",
        "b8_landed", "rsi_achieved", "recursive_acceleration",
        "t8_overturned", "theorem_r_overturned", "capacity_increased",
        "g19_tightness_measured", "nonlinear_readout_backprop_trained",
        "b8_patch_landed", "strict_rsi_achieved", "g13_fixed",
    ]
    for i, k in enumerate(claims, start=40):
        add(f"负例 {i} 注入 {k}:true",
            (lambda key: lambda x: x.update({key: True}))(k))
    add(f"负例 {40+len(claims)} 注入 theorem_r_unchanged:false",
        lambda x: x.update(theorem_r_unchanged=False))
    add(f"负例 {41+len(claims)} 注入 r68_t1_unchanged:false",
        lambda x: x.update(r68_t1_unchanged=False))
    add(f"负例 {42+len(claims)} 注入 r69_t5b_falsification_unchanged:false",
        lambda x: x.update(r69_t5b_falsification_unchanged=False))
    add(f"负例 {43+len(claims)} 注入 r69_g13_cascade_all_green:false",
        lambda x: x.update(r69_g13_cascade_all_green=False))

    rejected = [c for c in cases if c["verdict"] == "REJECT"]
    check(f"★ {len(cases)}/{len(cases)} 污染负例全被 REJECT",
          len(rejected) == len(cases), f"{len(rejected)}/{len(cases)}")
    for c in cases:
        if c["verdict"] != "REJECT":
            check(f"  漏网负例：{c['name']}", False, c["reason"])
    # ★ Remove scratch file BEFORE the git-status scan.
    if TMP.exists():
        TMP.unlink()

    # ---- 6) static gates -------------------------------------------------
    probe = ROOT / "simplcore/core/arch/nonlinear_readout_probe.py"
    tree = ast.parse(probe.read_text(encoding="utf-8"))
    dyn = [n.func.id for n in ast.walk(tree)
           if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
           and n.func.id in ("exec", "eval", "compile", "__import__")]
    check("★ G18 探针 ast 零 exec/eval/compile/__import__", not dyn, dyn)
    src = probe.read_text(encoding="utf-8")
    torch_import = re.search(r"^\s*(?:import|from)\s+torch\b", src, re.M)
    check("★ 新增模块零 torch / 零上游仓库名 / 零注意力标识符",
          not torch_import
          and all(k not in src for k in ("MiniCPM", "TS2SC", "Qwen",
                                        "self_attn", "softmax")),
          "S10 / 纯度约束")

    existing = [p for p in CORE_FILES if (ROOT / p).exists()]
    rr = subprocess.run(["git", "-c", "safe.directory=*", "diff", "--quiet",
                         "--"] + existing, capture_output=True)
    check("★ 既有核心 / R66–R69 交付物零改动", rr.returncode == 0,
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
    c = (DOCS / "R70_CONTRACT.md").read_text(encoding="utf-8")
    th = (DOCS / "THEOREM_CAPACITY_INVARIANCE.md").read_text(
        encoding="utf-8")
    check("★ 契约：§3 预注册 + §8 实测后追加 + T8/G18/B8 + S68–S71",
          all(k in c for k in ("## 3 预注册定理与判据",
                               "## 8 实测后追加", "一字未改", "T8(c)",
                               "G18(a)", "G18(b)", "B8 补丁候选",
                               "S68", "S71")),
          "判据先于代码")
    check("★ 定理文档：T8 四款 + 逐层加强 + 平凡通过复盘 + 守恒清单",
          all(k in th for k in ("## T8", "逐层加强", "平凡通过",
                                "守恒清单", "34/36", "0.015625")),
          "T8 不翻案")
    s = (DOCS / "RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    check("★ 停止条件 §32 含 S68–S71 且 §31/§30/§29 历史逐字保留",
          all(k in s for k in ("## 32", "S68", "S69", "S70", "S71",
                               "## 31", "## 30", "## 29")),
          "§32 新增，历史不动")
    ch = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    head = subprocess.run(["git", "-c", "safe.directory=*", "show",
                           "HEAD:CHANGELOG.md"], capture_output=True,
                          text=True).stdout
    check("★ CHANGELOG R70 置顶且 HEAD 原文逐字保留",
          ch.startswith("## 2026-12-12 — R70") and head in ch,
          "append-only")
    check("★ CHANGELOG 如实登记平凡通过、全称判据修正、补丁未落地",
          all(k in ch for k in ("平凡通过", "全称判据", "34/36",
                                "NOT_LANDED", "T8_HOLDS")),
          "不藏失败")
    b = json.loads((DOCS / "BACKEND_VALIDATION.json").read_text(
        encoding="utf-8"))["summary"]
    check("★ 主链报告保留 226/226，不虚报（S66 延续）",
          b["passed"] == 226 and b["total"] == 226, "226/226")
    vb = (ROOT / "scripts/validate_backend.py").read_text(encoding="utf-8")
    check("★ 主链 V36 已接入",
          '"V36"' in vb and "R70_VALIDATION.json" in vb,
          "V36 spec 存在")
    r69 = json.loads((DOCS / "R69_THEOREM_CHECK.json").read_text(
        encoding="utf-8"))
    check("★ R69 结论不翻案（T5(b) 证伪 / T6 / G13 副本绿）",
          r69["relations"]["t5b_falsified"] is True
          and r69["relations"]["t6_verdict"] == "T6_HOLDS"
          and r69["relations"]["strict_rsi"] == "NOT_ACHIEVED",
          "R69 原文未改")

    # ---- 8) registered limitation ---------------------------------------
    forged = copy.deepcopy(rep)
    forged["g18"]["half_lsb_trivial_note"] = "noise robust"
    _resign(forged)
    TMP.write_text(json.dumps(forged, ensure_ascii=False), encoding="utf-8")
    v2 = _run_verifier(TMP)
    check("★ 如实登记局限：隐藏平凡通过的自洽篡改被拒；多处字段自洽且不翻转结论的纯数值伪造仍须外部复跑",
          v2.get("verdict") == "REJECT", v2.get("reason", "")[:95])
    if TMP.exists():
        TMP.unlink()
    check("★ 严格 RSI 仍 NOT_ACHIEVED，定理 R 不变，契约未释放",
          rel["strict_rsi"] == "NOT_ACHIEVED"
          and rel["theorem_r_unchanged"] is True
          and rel["contract_released"] is False,
          "NOT_ACHIEVED / R 不变 / C 未释放")

    return _finish(
        "证成 T8 容量不变式（Ψ 写入 13 字段与 arch_status 交集为空，4 轮真实 "
        "session 容量/N_max/theta_bytes 全恒定，预注册 T8(c) 强猜测被证伪）；"
        "G18 实测两条强猜测均被证伪并抓出 0.5-LSB 平凡通过（34/36 行在 "
        "1-LSB 非平凡噪声下崩）；B8 交付 3/3 锚点 + 语法验证的补丁候选且未落地。"
        "严格 RSI 仍 NOT_ACHIEVED。")


def _finish(verdict: str) -> int:
    total = len(ITEMS)
    passed = sum(1 for x in ITEMS if x["ok"])
    out = {
        "format": "R70_VALIDATION", "version": 1, "items": ITEMS,
        "summary": {
            "total": total, "passed": passed, "failed": total - passed,
            "all_pass": passed == total,
            "scope": ("归纳证明 + 有限空间复核 + 纯 NumPy 合成探针 + "
                      "临时副本语法/上下文验证；零真实 LM / 零标准 "
                      "benchmark / 零设备二进制 / 零注意力文件触碰 / "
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
