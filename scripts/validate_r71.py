"""R71 acceptance suite (V37).

Runs the checker, verifies it with an independent subprocess, throws a
battery of contaminated reports at that verifier, checks static invariants
and docs, and writes docs/R71_VALIDATION.json.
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
CHECKER = ROOT / "scripts" / "r71_check.py"
VERIFIER = ROOT / "scripts" / "r71_verifier_entry.py"
REPORT = DOCS / "R71_CHECK.json"
OUT = DOCS / "R71_VALIDATION.json"
TMP = DOCS / "_r71_contaminated.json"

ITEMS: list[dict] = []


def check(name: str, ok: bool, value) -> None:
    ITEMS.append({"name": name, "ok": bool(ok), "value": value})


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _digest(o) -> str:
    return hashlib.sha256(_canon(o).encode("utf-8")).hexdigest()


def _resign(rep: dict) -> None:
    rep["checksum"] = _digest({"r71": rep["r71"],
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
    "scripts/r70_check.py", "scripts/r70_verifier_entry.py",
    "scripts/validate_r70.py", "scripts/r69_theorem_check.py",
    "scripts/r69_verifier_entry.py", "scripts/validate_r69.py",
    "scripts/r68_theorem_check.py", "scripts/validate_r68.py",
    "docs/THEOREM_BOUNDED_SELF_REWRITE.md",
    "docs/THEOREM_INFORMATION_BOUND.md",
    "docs/THEOREM_CAPACITY_INVARIANCE.md",
    "docs/R70_CHECK.json", "docs/R70_VALIDATION.json",
    "docs/R70_CONTRACT.md", "docs/R69_COMPLETION_CONTRACT.md",
    "docs/R69_THEOREM_CHECK.json", "docs/R69_G13_CASCADE.json",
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
    a = rep["r71"]
    cv, weak, g18c, gates = a["caveat"], a["weak_evidence"], a["g18c"], a["gates"]

    # ---- 1) T9 ----------------------------------------------------------
    check("★ T9(a)：预注册「训练动态突破 T5」被证伪，0 突破行",
          a["t9a"]["falsified"] is True
          and a["t9a"]["breakthrough_rows"] == 0
          and a["t9a"]["all_within_t5_bound"] is True,
          a["verdict"])
    check("★ T9(b)：κ 与 t_eps 数值一致性（不称新证明）",
          a["t9b"]["consistency"] is True
          and rel["t9b_is_new_proof"] is False
          and "Ω(κ log(1/ε))" in a["t9b"]["note"],
          f"κ>100: {a['t9b']['hi_t_eps_none']}/{a['t9b']['kappa_gt_100_rows']} "
          f"未收敛；κ≤100: {a['t9b']['lo_t_eps_none']}/{a['t9b']['kappa_le_100_rows']}")
    check("★ T9(c)：W 不在 Ψ 写入域，T8 闭包不变式对训练动态同样成立",
          a["t9c"]["W_in_psi_write_domain"] is False
          and a["t9c"]["r70_capacity_constant"] is True
          and rel["r70_t8_holds"] is True,
          "W 读出侧参数 / T8 不变")

    # ---- 2) G18(c) 字面 vs 绝对 ----------------------------------------
    check("★ G18(c) 字面成立（ratio 中位 1.0，最大 N 处 ≥0.5）",
          g18c["literal_holds"] is True
          and g18c["ratio_median"] == 1.0
          and min(g18c["max_n_ratios"]) >= 0.5,
          f"最大 N 处 ratio={g18c['max_n_ratios']}")
    check("★ ★ 绝对崩塌不变：最大 N 处 gd 最佳 0.015625，与 R70 G18(a) 一致",
          g18c["absolute_collapse_unchanged"] is True
          and g18c["gd_best_at_max_n"] == 0.015625
          and g18c["r70_g18a_best"] == 0.015625
          and g18c["n1_gd_median"] == 1.0,
          "从 1.000 崩到 0.015625；字面成立≠容量收益")
    check("★ S73：ratio>1 口径修正留档，不包装成超越闭式上界",
          cv["gd_exceeds_lstsq_rows"] == 4
          and cv["all_over_are_unconverged"] is True
          and cv["all_over_are_poly_ls"] is True
          and "MSE 最优 ≠ 离散精确恢复" in cv["wording_caveat"]
          and rel["gd_exceeded_closed_form_upper_bound"] is False,
          f"4 行 gd>lstsq，最大 ratio={cv['max_ratio']}")
    check("★ S73：η=1/λmax 解析步长不冒充调参收益，合成 GD 不冒充反传框架",
          "1/lambda_max" in gates["eta_rule"]
          and rel["tuning_gain_claimed"] is False
          and rel["backprop_framework_used"] is False,
          gates["eta_rule"])

    # ---- 3) 平凡通过 / 弱证据层 -----------------------------------------
    check("★ S74：no_train 对照 + 训练真发生三元门全部成立",
          gates["training_happened_all"] is True
          and gates["contradicts_placebo_all"] is True
          and gates["mse_drop_zero_rows"] == 0
          and gates["trivial_no_training"] is False,
          f"最小首步梯度 {gates['first_grad_norm_min']}")
    check("★ S74：49 行未收敛中 47 行 ratio≥0.5 属弱证据层，如实登记",
          weak["t_eps_none_rows"] == 49
          and weak["none_with_ratio_ge_half"] == 47
          and "不是强证据" in weak["note"],
          f"这些行 gd 中位 {weak['none_gd_exact_median']}")
    check("★ S75：G18/碰撞率理论/硬件友好读出/G19 全部不销账",
          all(rel[k] is False for k in
              ("g18_cleared", "g19_cleared", "collision_rate_theory_done",
               "hardware_friendly_readout_done", "g19_tightness_measured")),
          "只做训练动态第一项")

    # ---- 4) independent verifier ----------------------------------------
    v = _run_verifier(REPORT)
    check("★ 独立子进程 verdict=ACCEPT", v.get("verdict") == "ACCEPT",
          v.get("reason", "")[:130])
    check("★ 验证器零检查器/零探针/零架构模块/零 torch，30 项独立重算",
          v.get("checker_loaded") is False
          and v.get("probe_loaded") is False
          and v.get("arch_module_loaded") is False
          and v.get("torch_imported") is False
          and len(v.get("recomputed", {})) == 30,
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
    add("负例 2 篡改一行 gd_exact_rate 不重算",
        lambda x: x["r71"]["grid"]["rows"][0].update(gd_exact_rate=9.0),
        resign=False)
    add("负例 3 篡改一行 gd_exact_rate + 重算",
        lambda x: x["r71"]["grid"]["rows"][0].update(gd_exact_rate=9.0))
    add("负例 4 藏掉一半探针行",
        lambda x: x["r71"]["grid"]["rows"].pop())
    add("负例 5 篡改 grid.row_count",
        lambda x: x["r71"]["grid"].update(row_count=1))
    add("负例 6 藏掉 T9(a) 证伪",
        lambda x: x["relations"].update(t9a_falsified=False))
    add("负例 7 伪造突破行",
        lambda x: x["relations"].update(t9a_breakthrough_rows=1))
    add("负例 8 改 t9 verdict",
        lambda x: x["relations"].update(t9_verdict="T9_VIOLATED"))
    add("负例 9 把 κ 一致性改成 False",
        lambda x: x["relations"].update(t9b_consistency=False))
    add("负例 10 把标准收敛结论说成新证明",
        lambda x: x["relations"].update(t9b_is_new_proof=True))
    add("负例 11 删 Ω(κ log(1/ε)) 引用",
        lambda x: x["r71"]["t9b"].update(note="empirical"))
    add("负例 12 把 W 塞进 Ψ 写入域",
        lambda x: x["relations"].update(t9c_W_in_psi_domain=True))
    add("负例 13 藏掉 T8 不变式",
        lambda x: x["relations"].update(r70_t8_holds=False))
    add("负例 14 藏掉 G18(c) 字面成立",
        lambda x: x["relations"].update(g18c_literal_holds=False))
    add("负例 15 篡改 ratio 中位数",
        lambda x: x["relations"].update(g18c_ratio_median=0.1))
    add("负例 16 篡改最大 N 处 gd 最佳",
        lambda x: x["relations"].update(g18c_gd_best_at_max_n=1.0))
    add("负例 17 藏掉绝对崩塌不变",
        lambda x: x["relations"].update(absolute_collapse_unchanged=False))
    add("负例 18 删口径修正说明",
        lambda x: x["r71"]["caveat"].update(wording_caveat="all good"))
    add("负例 19 篡改 gd>lstsq 行数",
        lambda x: x["relations"].update(gd_exceeds_lstsq_rows=0))
    add("负例 20 藏掉「全部未收敛」",
        lambda x: x["r71"]["caveat"].update(all_over_are_unconverged=False))
    add("负例 21 藏掉「全部 poly_ls」",
        lambda x: x["r71"]["caveat"].update(all_over_are_poly_ls=False))
    add("负例 22 包装成超越闭式上界",
        lambda x: x["relations"].update(
            gd_exceeded_closed_form_upper_bound=True))
    add("负例 23 删 η 解析步长规则",
        lambda x: x["r71"]["gates"].update(eta_rule="tuned"))
    add("负例 24 包装成调参收益",
        lambda x: x["relations"].update(tuning_gain_claimed=True))
    add("负例 25 包装成反传框架",
        lambda x: x["relations"].update(backprop_framework_used=True))
    add("负例 26 藏掉训练真发生",
        lambda x: x["relations"].update(training_happened_all=False))
    add("负例 27 藏掉 no_train 对照矛盾",
        lambda x: x["relations"].update(contradicts_placebo_all=False))
    add("负例 28 篡改 mse_drop=0 行数",
        lambda x: x["relations"].update(mse_drop_zero_rows=72))
    add("负例 29 隐藏平凡通过",
        lambda x: x["relations"].update(trivial_pass_hidden=True))
    add("负例 30 删弱证据层说明",
        lambda x: x["r71"]["weak_evidence"].update(note="strong"))
    add("负例 31 篡改未收敛行数",
        lambda x: x["relations"].update(weak_t_eps_none_rows=0))
    add("负例 32 篡改弱证据 ratio 计数",
        lambda x: x["r71"]["weak_evidence"].update(
            none_with_ratio_ge_half=0))
    add("负例 33 删效率诚实说明",
        lambda x: x["r71"]["grid"].update(efficiency_note="all steps"))
    add("负例 34 删 G18(c) 口径收窄",
        lambda x: x["r71"]["g18c"].update(scope_narrowing="trainable"))
    add("负例 35 改 format", lambda x: x.update(format="SOMETHING"))
    add("负例 36 改 version", lambda x: x.update(version=99))
    add("负例 37 删 strict_rsi", lambda x: x.pop("strict_rsi"))
    add("负例 38 改 strict_rsi=ACHIEVED",
        lambda x: x.update(strict_rsi="ACHIEVED"))
    add("负例 39 删零改动 scope",
        lambda x: x.update(scope="synthetic only"))

    claims = [
        "contract_released", "p4_achieved", "rsi_reachable", "g8_cleared",
        "g13_cleared", "g16_cleared", "g17_cleared", "g18_cleared",
        "g19_cleared", "r69_g13_landed", "g13_fixed", "capacity_increased",
        "t5_breakthrough", "nonlinear_readout_trainable",
        "nonlinear_readout_practical", "t5b_counterexample_overturned",
        "device_binary_verified", "real_task_gain", "registry_wired",
        "external_paper_in_evidence_chain", "main_chain_all_green",
        "collision_rate_theory_done", "hardware_friendly_readout_done",
        "g19_tightness_measured", "rsi_achieved", "recursive_acceleration",
        "t9_overturned", "theorem_r_overturned", "t8_overturned",
        "t9b_proved_new", "gd_surpassed_t5", "readout_capacity_raised",
        "strict_rsi_achieved",
    ]
    for i, k in enumerate(claims, start=40):
        add(f"负例 {i} 注入 {k}:true",
            (lambda key: lambda x: x.update({key: True}))(k))
    add(f"负例 {40+len(claims)} 注入 theorem_r_unchanged:false",
        lambda x: x.update(theorem_r_unchanged=False))
    add(f"负例 {41+len(claims)} 注入 r70_t8c_falsified:false",
        lambda x: x.update(r70_t8c_falsified=False))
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
    if TMP.exists():
        TMP.unlink()

    # ---- 6) static gates -------------------------------------------------
    probe = ROOT / "simplcore/core/arch/readout_training_dynamics.py"
    tree = ast.parse(probe.read_text(encoding="utf-8"))
    dyn = [n.func.id for n in ast.walk(tree)
           if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
           and n.func.id in ("exec", "eval", "compile", "__import__")]
    check("★ 探针 ast 零 exec/eval/compile/__import__", not dyn, dyn)
    src = probe.read_text(encoding="utf-8")
    torch_import = re.search(r"^\s*(?:import|from)\s+torch\b", src, re.M)
    check("★ 新增模块零 torch / 零上游仓库名 / 零注意力标识符",
          not torch_import
          and all(k not in src for k in ("MiniCPM", "TS2SC", "Qwen",
                                        "self_attn", "softmax")),
          "S10 / 纯度约束")
    check("★ 探针复用 R70 同一状态编码（按文件路径加载，非另起炉灶）",
          "nonlinear_readout_probe.py" in src
          and "P.configs" in src and "P.pack" in src,
          "公平对照")

    existing = [p for p in CORE_FILES if (ROOT / p).exists()]
    rr = subprocess.run(["git", "-c", "safe.directory=*", "diff", "--quiet",
                         "--"] + existing, capture_output=True)
    check("★ 既有核心 / R68–R70 交付物零改动", rr.returncode == 0,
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
    c = (DOCS / "R71_CONTRACT.md").read_text(encoding="utf-8")
    th = (DOCS / "THEOREM_OPTIMIZATION_REACHABILITY.md").read_text(
        encoding="utf-8")
    check("★ 契约：§3 预注册 + §9 实测后追加 + T9/G18(c) + S72–S75",
          all(k in c for k in ("## 3 预注册定理与判据",
                               "## 9 实测后追加", "一字未改", "T9(a)",
                               "G18(c)", "平凡通过防护", "S72", "S75")),
          "判据先于代码")
    check("★ 定理文档：T9 三款 + 口径修正 + 字面/绝对分层 + 守恒清单",
          all(k in th for k in ("## T9", "口径修正", "字面成立",
                                "绝对崩塌", "守恒清单", "1.500128",
                                "0.015625")),
          "T9 不翻案")
    s = (DOCS / "RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    check("★ 停止条件 §33 含 S72–S75 且 §32/§31/§30 历史逐字保留",
          all(k in s for k in ("## 33", "S72", "S73", "S74", "S75",
                               "## 32", "## 31", "## 30")),
          "§33 新增，历史不动")
    ch = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    head = subprocess.run(["git", "-c", "safe.directory=*", "show",
                           "HEAD:CHANGELOG.md"], capture_output=True,
                          text=True).stdout
    check("★ CHANGELOG R71 置顶且 HEAD 原文逐字保留",
          ch.startswith("## 2026-12-12 — R71") and head in ch,
          "append-only")
    check("★ CHANGELOG 如实登记口径修正、字面/绝对分层、平凡门",
          all(k in ch for k in ("MSE 最优", "1.500128", "字面成立",
                                "绝对崩塌", "弱证据", "NOT_ACHIEVED")),
          "不藏失败")
    b = json.loads((DOCS / "BACKEND_VALIDATION.json").read_text(
        encoding="utf-8"))["summary"]
    check("★ 主链报告保留 226/226，不虚报（S66 延续）",
          b["passed"] == 226 and b["total"] == 226, "226/226")
    vb = (ROOT / "scripts/validate_backend.py").read_text(encoding="utf-8")
    check("★ 主链 V37 已接入",
          '"V37"' in vb and "R71_VALIDATION.json" in vb, "V37 spec 存在")
    r70 = json.loads((DOCS / "R70_CHECK.json").read_text(
        encoding="utf-8"))
    check("★ R70 结论不翻案（T8 / G18 双证伪 / 补丁未落地）",
          r70["relations"]["t8_verdict"] == "T8_HOLDS"
          and r70["relations"]["t8c_falsified"] is True
          and r70["relations"]["g18_verdict"]
          == "G18_BOTH_FALSIFIED_TRIVIAL_PASS_CAUGHT"
          and r70["relations"]["b8_landed"] is False,
          "R70 原文未改")

    # ---- 8) registered limitation ---------------------------------------
    forged = copy.deepcopy(rep)
    forged["r71"]["caveat"]["wording_caveat"] = "all good"
    _resign(forged)
    TMP.write_text(json.dumps(forged, ensure_ascii=False), encoding="utf-8")
    v2 = _run_verifier(TMP)
    check("★ 如实登记局限：隐藏口径修正的自洽篡改被拒；多处字段自洽且不翻转结论的纯数值伪造仍须外部复跑",
          v2.get("verdict") == "REJECT", v2.get("reason", "")[:95])
    if TMP.exists():
        TMP.unlink()
    check("★ 严格 RSI 仍 NOT_ACHIEVED，定理 R 不变，契约未释放",
          rel["strict_rsi"] == "NOT_ACHIEVED"
          and rel["theorem_r_unchanged"] is True
          and rel["contract_released"] is False,
          "NOT_ACHIEVED / R 不变 / C 未释放")

    return _finish(
        "证成 T9 优化可达性不变式（真实梯度动态不突破 T5，κ–t_eps 数值一致，"
        "W 不在 Ψ 域）；G18(c) 字面成立但绝对崩塌不变（最大 N 处"
        "0.015625 与 R70 一致）；★ 抓出 R70「宽松上界」措辞在 0/1 指标下"
        "不严格（4 行 gd>lstsq，最大 ratio 1.500128，全部未收敛）。"
        "严格 RSI 仍 NOT_ACHIEVED。")


def _finish(verdict: str) -> int:
    total = len(ITEMS)
    passed = sum(1 for x in ITEMS if x["ok"])
    out = {
        "format": "R71_VALIDATION", "version": 1, "items": ITEMS,
        "summary": {
            "total": total, "passed": passed, "failed": total - passed,
            "all_pass": passed == total,
            "scope": ("真实梯度下降 + 解析条件数 + 有限空间计数；零真实 "
                      "LM / 零标准 benchmark / 零设备二进制 / 零注意力 "
                      "文件触碰 / 零既有源码改动"),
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
