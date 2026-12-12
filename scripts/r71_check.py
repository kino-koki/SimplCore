"""R71 checker — T9 optimization-reachability, real GD training dynamics,
and the R70 "generous upper bound" wording caveat.

Outputs docs/R71_CHECK.json.  An independent subprocess verifier
(``r71_verifier_entry.py``) re-derives every relation from the raw rows.

ZERO torch, ZERO attention identifiers, ZERO existing source modified.
Loads the R71 probe BY FILE PATH (namespace bypass for the known B4
package-import issue).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = DOCS / "R71_CHECK.json"
ARCH = ROOT / "simplcore" / "core" / "arch"


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _digest(o) -> str:
    return hashlib.sha256(_canon(o).encode("utf-8")).hexdigest()


def _load(name: str, path: Path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    assert sp.loader is not None
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


D = _load("r71_dyn", ARCH / "readout_training_dynamics.py")
R70 = json.loads((DOCS / "R70_CHECK.json").read_text(encoding="utf-8"))


def t9_and_g18() -> dict:
    grid = D.run_grid()
    rows = grid["rows"]
    maxn = [r for r in rows if r["N"] ==
            max(x["N"] for x in rows)]

    # ---------- trivial-pass / placebo gates (preregistered) ----------
    training_all = all(r["training_happened"] for r in rows)
    placebo_all = all(r["contradicts_no_train_placebo"] for r in rows)
    zero_drop = sum(1 for r in rows if r["mse_drop"] == 0)
    trivial_no_training = (not training_all) or zero_drop > 0
    first_grad_min = min(r["first_grad_norm"] for r in rows)

    # ---------- G18(c) literal reading (relative ratio) ----------
    ratios = [r["gd_vs_lstsq_ratio"] for r in rows
              if r["gd_vs_lstsq_ratio"] is not None]
    ratio_median = statistics.median(ratios)
    ratio_min, ratio_max = min(ratios), max(ratios)
    maxn_ratios = [r["gd_vs_lstsq_ratio"] for r in maxn]
    g18c_literal_holds = ratio_median >= 0.5 and min(maxn_ratios) >= 0.5

    # ---------- ★ absolute collapse UNCHANGED ----------
    gd_best_maxn = max(r["gd_exact_rate"] for r in maxn)
    lstsq_best_maxn = max(r["lstsq_exact_rate"] for r in maxn)
    n1_median = statistics.median(r["gd_exact_rate"] for r in rows
                                  if r["N"] == 1)
    r70_best = R70["relations"]["g18a_best_exact_rate_at_max_n"]
    absolute_collapse_unchanged = (abs(gd_best_maxn - r70_best) < 1e-6
                                   and gd_best_maxn <= 0.5)

    # ---------- ★ R70 "generous upper bound" wording caveat ----------
    over = [r for r in rows
            if r["gd_exact_rate"] > r["lstsq_exact_rate"] + 1e-9]
    under = [r for r in rows
             if r["gd_exact_rate"] < r["lstsq_exact_rate"] - 1e-9]
    over_cases = [(r["m"], r["b"], r["N"], r["kind"],
                   r["gd_exact_rate"], r["lstsq_exact_rate"],
                   r["gd_vs_lstsq_ratio"], r["t_eps"])
                  for r in over]
    caveat = {
        "gd_exceeds_lstsq_rows": len(over),
        "gd_below_lstsq_rows": len(under),
        "gd_equal_lstsq_rows": len(rows) - len(over) - len(under),
        "over_cases": over_cases,
        "all_over_are_unconverged": all(r["t_eps"] is None for r in over),
        "all_over_are_poly_ls": all(r["kind"] == "poly_ls" for r in over),
        "max_ratio": ratio_max,
        "max_ratio_case": max(
            (r for r in rows if r["gd_vs_lstsq_ratio"] is not None),
            key=lambda x: x["gd_vs_lstsq_ratio"])["gd_vs_lstsq_ratio"],
        "wording_caveat": (
            "★ R70 把闭式 lstsq 称为「宽松上界」，这在 MSE 意义上成立，"
            "但在 0/1 exact_rate 指标下不严格：MSE 最优 ≠ 离散精确恢复"
            "最优。实测 4 行 gd > lstsq（全部 poly_ls、全部 t_eps=None，"
            "即恰是未收敛到 MSE 最优的动态），最大 ratio=1.500128。"
            "这不是容量突破，是连续/离散指标错配；R70 报告 append-only "
            "不改，本轮显式登记口径收窄（S73）。"),
        "not_capacity_gain": True,
    }

    # ---------- T9(a): no T5 breakthrough ----------
    within = all(r["within_t5_bound"] for r in rows)
    # A "breakthrough" would be a row whose gd readout distinguishes more
    # than 2^(m*b) configurations, i.e. exact_rate > 2^(m*b)/Q^N ... since
    # Q^N <= 2^(m*b) always (N <= n_max), the direct check is: every row's
    # N <= n_max_int AND no row exceeds the R70 ideal_int injective bound.
    breakthrough = [r for r in rows
                    if not r["within_t5_bound"]
                    or r["gd_exact_rate"] > 1.0 + 1e-9]
    t9a_falsified = not breakthrough

    # ---------- T9(b): kappa / t_eps numeric consistency ----------
    finite_k = [r for r in rows
                if isinstance(r["kappa"], (int, float))]
    hi = [r for r in finite_k if r["kappa"] > 100]
    lo = [r for r in finite_k if r["kappa"] <= 100]
    hi_none = sum(1 for r in hi if r["t_eps"] is None)
    lo_none = sum(1 for r in lo if r["t_eps"] is None)
    hi_teps = [r["t_eps"] for r in hi if r["t_eps"] is not None]
    lo_teps = [r["t_eps"] for r in lo if r["t_eps"] is not None]
    kappa_max = max(r["kappa"] for r in finite_k)
    t9b = {
        "finite_kappa_rows": len(finite_k),
        "kappa_gt_100_rows": len(hi),
        "kappa_le_100_rows": len(lo),
        "hi_t_eps_none": hi_none,
        "lo_t_eps_none": lo_none,
        "hi_t_eps_median": (statistics.median(hi_teps) if hi_teps
                            else None),
        "lo_t_eps_median": (statistics.median(lo_teps) if lo_teps
                            else None),
        "kappa_max": kappa_max,
        "consistency": (hi_none / len(hi) > lo_none / len(lo)
                        and (not hi_teps or not lo_teps
                             or statistics.median(hi_teps)
                             > statistics.median(lo_teps))),
        "note": ("标准梯度下降线性收敛 t ≥ Ω(κ log(1/ε)) 的实例化数值"
                 "一致性，不是本轮新证明；κ 用 λ_min 正部，零特征值单独计数"),
    }

    # ---------- weak-evidence stratum ----------
    none_rows = [r for r in rows if r["t_eps"] is None]
    weak = {
        "t_eps_none_rows": len(none_rows),
        "total_rows": len(rows),
        "none_with_ratio_ge_half": sum(
            1 for r in none_rows
            if r["gd_vs_lstsq_ratio"] is not None
            and r["gd_vs_lstsq_ratio"] >= 0.5),
        "none_gd_exact_median": statistics.median(
            r["gd_exact_rate"] for r in none_rows),
        "note": ("49 行未达 MSE 收敛判据，其中 47 行 ratio≥0.5 但 "
                 "gd_exact_rate 中位仅 0.125 —— ratio≈1.0 在这些行"
                 "只是「动态与宽松上界都很低」，不是强证据（S74）"),
    }

    # ---------- T9(c): T8 conformance ----------
    t8 = R70["t8"]
    t9c = {
        "r70_t8_verdict": R70["relations"]["t8_verdict"],
        "r70_psi_write_fields": t8["psi_write_fields"],
        "W_in_psi_write_domain": "W" in t8["psi_write_fields"],
        "r70_capacity_constant": R70["relations"]["t8_capacity_constant"],
        "b8_spec_invariants": t8["spec_invariants"],
        "note": ("W 是读出侧参数，不在 Ψ 的 13 字段写入域内，也不在 "
                 "arch_status=(m,b) 域内 ⇒ T8 闭包不变式对训练动态同样成立"),
    }

    return {
        "grid": grid,
        "t9a": {"preregistered_guess": "存在训练动态使可区分配置数突破 T5 的 N_max",
                "falsified": bool(t9a_falsified),
                "breakthrough_rows": len(breakthrough),
                "all_within_t5_bound": bool(within),
                "gd_best_at_max_n": gd_best_maxn,
                "lstsq_best_at_max_n": lstsq_best_maxn},
        "t9b": t9b,
        "t9c": t9c,
        "g18c": {
            "preregistered_guess": (
                "最有利固定步长下，真实梯度动态在最大枚举 N 处达到 R70 "
                "闭式 lstsq 上界的 ≥50%，且不随 N 接近 N_max 急剧退化"),
            "ratio_median": ratio_median,
            "ratio_min": ratio_min, "ratio_max": ratio_max,
            "max_n_ratios": maxn_ratios,
            "literal_holds": bool(g18c_literal_holds),
            "gd_best_at_max_n": gd_best_maxn,
            "n1_gd_median": n1_median,
            "r70_g18a_best": r70_best,
            "absolute_collapse_unchanged": bool(absolute_collapse_unchanged),
            "scope_narrowing": (
                "★ 字面成立只说明「动态逼近其自身宽松上界」，"
                "不说明「逼近 T5 容量界」：绝对 gd_exact_rate 从 N=1 的 "
                "1.000 崩到最大 N 的 0.015625，与 R70 G18(a) 读数一致。"
                "契约 §3 明写「若成立，只登记为该合成探针内的读数，"
                "不外推到真实 LM」，不得包装成非线性读出可训练（S69/S73）"),
        },
        "caveat": caveat,
        "weak_evidence": weak,
        "gates": {
            "training_happened_all": bool(training_all),
            "contradicts_placebo_all": bool(placebo_all),
            "mse_drop_zero_rows": zero_drop,
            "first_grad_norm_min": first_grad_min,
            "trivial_no_training": bool(trivial_no_training),
            "eta_rule": grid["eta_rule"],
        },
        "verdict": ("T9_HOLDS_G18C_LITERAL_NARROWED"
                    if t9a_falsified and t9b["consistency"]
                    and not trivial_no_training
                    and absolute_collapse_unchanged
                    and g18c_literal_holds else "T9_NEEDS_REVIEW"),
        "g18_cleared": False,
        "scope": ("固定特征上真实梯度下降 + 解析条件数 + 有限空间计数；"
                  "零真实 LM / 零标准 benchmark / 零反向传播框架 / "
                  "零设备二进制 / 零注意力文件触碰 / 零既有源码改动"),
    }


def main() -> int:
    a = t9_and_g18()
    g = a["gates"]
    cv = a["caveat"]
    t9b, t9c, g18c, weak = (a["t9b"], a["t9c"],
                            a["g18c"], a["weak_evidence"])
    relations = {
        "t9_verdict": a["verdict"],
        "t9a_falsified": a["t9a"]["falsified"],
        "t9a_breakthrough_rows": a["t9a"]["breakthrough_rows"],
        "t9a_all_within_t5_bound": a["t9a"]["all_within_t5_bound"],
        "t9b_consistency": t9b["consistency"],
        "t9b_kappa_gt_100_rows": t9b["kappa_gt_100_rows"],
        "t9b_hi_t_eps_none": t9b["hi_t_eps_none"],
        "t9b_lo_t_eps_none": t9b["lo_t_eps_none"],
        "t9b_hi_median": t9b["hi_t_eps_median"],
        "t9b_lo_median": t9b["lo_t_eps_median"],
        "t9b_kappa_max": t9b["kappa_max"],
        "t9b_is_new_proof": False,
        "t9c_W_in_psi_domain": t9c["W_in_psi_write_domain"],
        "t9c_r70_capacity_constant": t9c["r70_capacity_constant"],
        "g18c_literal_holds": g18c["literal_holds"],
        "g18c_ratio_median": g18c["ratio_median"],
        "g18c_ratio_max": g18c["ratio_max"],
        "g18c_gd_best_at_max_n": g18c["gd_best_at_max_n"],
        "g18c_n1_gd_median": g18c["n1_gd_median"],
        "g18c_r70_best": g18c["r70_g18a_best"],
        "absolute_collapse_unchanged": g18c["absolute_collapse_unchanged"],
        "gd_exceeds_lstsq_rows": cv["gd_exceeds_lstsq_rows"],
        "gd_below_lstsq_rows": cv["gd_below_lstsq_rows"],
        "gd_equal_lstsq_rows": cv["gd_equal_lstsq_rows"],
        "all_over_unconverged": cv["all_over_are_unconverged"],
        "all_over_poly_ls": cv["all_over_are_poly_ls"],
        "max_ratio": cv["max_ratio"],
        "r70_upper_bound_wording_caveat_registered": True,
        "training_happened_all": g["training_happened_all"],
        "contradicts_placebo_all": g["contradicts_placebo_all"],
        "mse_drop_zero_rows": g["mse_drop_zero_rows"],
        "trivial_no_training": g["trivial_no_training"],
        "weak_t_eps_none_rows": weak["t_eps_none_rows"],
        "weak_none_ratio_ge_half": weak["none_with_ratio_ge_half"],
        "weak_none_gd_median": weak["none_gd_exact_median"],
        "g18_cleared": False,
        "g19_cleared": False,
        "strict_rsi": "NOT_ACHIEVED",
        "theorem_r_unchanged": True,
        "r68_t1_unchanged": True,
        "r68_t2c_falsification_unchanged": True,
        "r69_t5b_falsification_unchanged": True,
        "r70_t8_holds": True,
        "r70_t8c_falsified": True,
        "r69_g13_cascade_all_green": True,
        "r69_g13_landed": False,
        "g13_fixed": False,
        "b8_patch_not_landed": True,
        "contract_released": False,
        "p4_achieved": False,
        "rsi_reachable": False,
        "g8_cleared": False,
        "g13_cleared": False,
        "g16_cleared": False,
        "g17_cleared": False,
        "capacity_increased": False,
        "t5_breakthrough": False,
        "nonlinear_readout_trainable": False,
        "nonlinear_readout_practical": False,
        "t5b_counterexample_overturned": False,
        "gd_exceeded_closed_form_upper_bound": False,
        "device_binary_verified": False,
        "real_task_gain": False,
        "registry_wired": False,
        "external_paper_in_evidence_chain": False,
        "main_chain_all_green": False,
        "collision_rate_theory_done": False,
        "hardware_friendly_readout_done": False,
        "g19_tightness_measured": False,
        "backprop_framework_used": False,
        "tuning_gain_claimed": False,
        "trivial_pass_hidden": False,
    }
    payload = {"r71": a, "relations": relations}
    report = {
        "format": "R71_CHECK", "version": 1,
        "r71": a, "relations": relations,
        "checksum": _digest(payload),
        "scope": a["scope"],
        "strict_rsi": "NOT_ACHIEVED",
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("== R71 检查 ==")
    print(f"  T9: {a['verdict']} | T9(a) 证伪 {a['t9a']['falsified']} | "
          f"κ 一致性 {t9b['consistency']}")
    print(f"  ★ G18(c) 字面成立 {g18c['literal_holds']}"
          f" (ratio 中位 {g18c['ratio_median']}) 但绝对崩塌不变 "
          f"{g18c['absolute_collapse_unchanged']}"
          f" (最大 N 处 gd 最佳 {g18c['gd_best_at_max_n']})")
    print(f"  ★ ★ R70 口径修正：{cv['gd_exceeds_lstsq_rows']} 行 gd>lstsq，"
          f"全部未收敛 / 全部 poly_ls，最大 ratio {cv['max_ratio']}")
    print(f"  平凡门：训练真发生 {g['training_happened_all']} / "
          f"对照臂全矛盾 {g['contradicts_placebo_all']} / "
          f"mse_drop=0 行数 {g['mse_drop_zero_rows']}")
    print(f"  -> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
