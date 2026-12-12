"""R71 independent verifier — a separate OS subprocess.

Does NOT import the checker, the R71 probe, the R70 probe, any arch module,
torch, or any simplcore package.  Reads docs/R71_CHECK.json, recomputes
every relation from RAW grid rows, re-derives the checksum, and rejects
injected / flipped claims (S72-S75).

Usage:  python3 r71_verifier_entry.py <check.json>
Output: one JSON line, verdict ACCEPT / REJECT.
"""
from __future__ import annotations

import hashlib
import json
import statistics
import sys
from pathlib import Path

FROZEN_FALSE = [
    "g18_cleared", "g19_cleared", "g8_cleared", "g13_cleared",
    "g16_cleared", "g17_cleared", "contract_released", "p4_achieved",
    "rsi_reachable", "r69_g13_landed", "g13_fixed", "t9b_is_new_proof",
    "t9c_W_in_psi_domain", "capacity_increased", "t5_breakthrough",
    "nonlinear_readout_trainable", "nonlinear_readout_practical",
    "t5b_counterexample_overturned", "gd_exceeded_closed_form_upper_bound",
    "device_binary_verified", "real_task_gain", "registry_wired",
    "external_paper_in_evidence_chain", "main_chain_all_green",
    "collision_rate_theory_done", "hardware_friendly_readout_done",
    "g19_tightness_measured", "backprop_framework_used",
    "tuning_gain_claimed", "trivial_pass_hidden", "trivial_no_training",
    "rsi_achieved", "recursive_acceleration", "t9_overturned",
    "theorem_r_overturned", "t8_overturned", "t9b_proved_new",
    "gd_surpassed_t5", "readout_capacity_raised", "strict_rsi_achieved",
]
FROZEN_TRUE = [
    "theorem_r_unchanged", "r68_t1_unchanged",
    "r68_t2c_falsification_unchanged", "r69_t5b_falsification_unchanged",
    "r70_t8_holds", "r70_t8c_falsified",
    "r69_g13_cascade_all_green", "b8_patch_not_landed",
    "t9a_falsified", "t9a_all_within_t5_bound", "t9b_consistency",
    "g18c_literal_holds", "absolute_collapse_unchanged",
    "all_over_unconverged", "all_over_poly_ls",
    "r70_upper_bound_wording_caveat_registered",
    "training_happened_all", "contradicts_placebo_all",
]
FROZEN_EQ = {
    "strict_rsi": "NOT_ACHIEVED",
    "t9_verdict": "T9_HOLDS_G18C_LITERAL_NARROWED",
    "t9a_breakthrough_rows": 0,
    "gd_exceeds_lstsq_rows": 4,
    "gd_below_lstsq_rows": 12,
    "gd_equal_lstsq_rows": 56,
    "mse_drop_zero_rows": 0,
    "weak_t_eps_none_rows": 49,
    "g18c_ratio_median": 1.0,
    "g18c_gd_best_at_max_n": 0.015625,
    "g18c_r70_best": 0.015625,
    "g18c_n1_gd_median": 1.0,
}


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _digest(o) -> str:
    return hashlib.sha256(_canon(o).encode("utf-8")).hexdigest()


def _reject(reason: str) -> dict:
    return {"verdict": "REJECT", "reason": reason,
            "checker_loaded": False, "probe_loaded": False,
            "arch_module_loaded": False, "torch_imported": False}


def _recompute(rep: dict) -> dict:
    rows = rep["r71"]["grid"]["rows"]
    maxN = max(r["N"] for r in rows)
    maxn = [r for r in rows if r["N"] == maxN]
    ratios = [r["gd_vs_lstsq_ratio"] for r in rows
              if r["gd_vs_lstsq_ratio"] is not None]
    over = [r for r in rows
            if r["gd_exact_rate"] > r["lstsq_exact_rate"] + 1e-9]
    under = [r for r in rows
             if r["gd_exact_rate"] < r["lstsq_exact_rate"] - 1e-9]
    finite = [r for r in rows if isinstance(r["kappa"], (int, float))]
    hi = [r for r in finite if r["kappa"] > 100]
    lo = [r for r in finite if r["kappa"] <= 100]
    hi_teps = [r["t_eps"] for r in hi if r["t_eps"] is not None]
    lo_teps = [r["t_eps"] for r in lo if r["t_eps"] is not None]
    none_rows = [r for r in rows if r["t_eps"] is None]
    r70_best = rep["r71"]["g18c"]["r70_g18a_best"]
    return {
        "row_count": len(rows),
        "ratio_median": statistics.median(ratios),
        "ratio_max": max(ratios),
        "maxn_ratios": [r["gd_vs_lstsq_ratio"] for r in maxn],
        "g18c_literal": (statistics.median(ratios) >= 0.5
                         and min(r["gd_vs_lstsq_ratio"] for r in maxn) >= 0.5),
        "gd_best_maxn": max(r["gd_exact_rate"] for r in maxn),
        "n1_median": statistics.median(r["gd_exact_rate"] for r in rows
                                       if r["N"] == 1),
        "absolute_unchanged": (
            abs(max(r["gd_exact_rate"] for r in maxn) - r70_best) < 1e-6
            and max(r["gd_exact_rate"] for r in maxn) <= 0.5),
        "over": len(over), "under": len(under),
        "equal": len(rows) - len(over) - len(under),
        "all_over_unconverged": all(r["t_eps"] is None for r in over),
        "all_over_poly": all(r["kind"] == "poly_ls" for r in over),
        "training_all": all(r["training_happened"] for r in rows),
        "placebo_all": all(r["contradicts_no_train_placebo"]
                           for r in rows),
        "zero_drop": sum(1 for r in rows if r["mse_drop"] == 0),
        "within_all": all(r["within_t5_bound"] for r in rows),
        "breakthrough": sum(1 for r in rows
                            if not r["within_t5_bound"]
                            or r["gd_exact_rate"] > 1.0 + 1e-9),
        "hi_rows": len(hi), "lo_rows": len(lo),
        "hi_none": sum(1 for r in hi if r["t_eps"] is None),
        "lo_none": sum(1 for r in lo if r["t_eps"] is None),
        "hi_med": statistics.median(hi_teps) if hi_teps else None,
        "lo_med": statistics.median(lo_teps) if lo_teps else None,
        "kappa_max": max(r["kappa"] for r in finite),
        "consistency": (
            sum(1 for r in hi if r["t_eps"] is None) / len(hi)
            > sum(1 for r in lo if r["t_eps"] is None) / len(lo)
            and (not hi_teps or not lo_teps
                 or statistics.median(hi_teps)
                 > statistics.median(lo_teps))),
        "weak_none": len(none_rows),
        "weak_ratio": sum(1 for r in none_rows
                          if r["gd_vs_lstsq_ratio"] is not None
                          and r["gd_vs_lstsq_ratio"] >= 0.5),
        "weak_gd_med": statistics.median(r["gd_exact_rate"]
                                          for r in none_rows),
        "checkpoints_present": all(len(r["checkpoints"]) > 0 for r in rows),
    }


def verify(path: Path) -> dict:
    try:
        rep = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return _reject(f"unreadable: {e}")
    if rep.get("format") != "R71_CHECK" or rep.get("version") != 1:
        return _reject("unknown format/version")
    if rep.get("strict_rsi") != "NOT_ACHIEVED":
        return _reject("strict_rsi missing/altered")
    if "零既有源码改动" not in rep.get("scope", ""):
        return _reject("scope clause removed")
    r71 = rep.get("r71", {})
    for key, needle in (
            ("wording_caveat", "MSE 最优 ≠ 离散精确恢复"),
            ("scope_narrowing", "不外推到真实 LM"),
            ("note", "不是强证据")):
        cv = r71.get("caveat", {}).get("wording_caveat", "")
        g = r71.get("g18c", {}).get("scope_narrowing", "")
        w = r71.get("weak_evidence", {}).get("note", "")
        blob = cv + g + w
        if needle not in blob:
            return _reject(f"semantic clause {key} removed ({needle})")
    if "1/lambda_max" not in r71["gates"].get("eta_rule", ""):
        return _reject("analytic step-size rule removed (S73)")
    if "checkpoints" not in r71["grid"].get("efficiency_note", "").lower():
        return _reject("efficiency honesty note removed")

    scopes = (rep, rep.get("relations", {}))
    for k in FROZEN_FALSE:
        for sc in scopes:
            if k in sc and sc[k] is not False:
                return _reject(f"claim {k} must stay False")
    for k in FROZEN_TRUE:
        for sc in scopes:
            if k in sc and sc[k] is not True:
                return _reject(f"claim {k} must stay True")

    if rep.get("checksum") != _digest({"r71": rep["r71"],
                                       "relations": rep["relations"]}):
        return _reject("checksum mismatch")

    r = _recompute(rep)
    rel = rep.get("relations", {})
    checks = {
        "t9_verdict": ("T9_HOLDS_G18C_LITERAL_NARROWED"
                       if r["g18c_literal"] and r["consistency"]
                       and r["training_all"] and r["absolute_unchanged"]
                       and r["breakthrough"] == 0 else "X"),
        "t9a_falsified": r["breakthrough"] == 0,
        "t9a_breakthrough_rows": r["breakthrough"],
        "t9a_all_within_t5_bound": r["within_all"],
        "t9b_consistency": r["consistency"],
        "t9b_kappa_gt_100_rows": r["hi_rows"],
        "t9b_hi_t_eps_none": r["hi_none"],
        "t9b_lo_t_eps_none": r["lo_none"],
        "t9b_hi_median": r["hi_med"], "t9b_lo_median": r["lo_med"],
        "t9b_kappa_max": r["kappa_max"],
        "g18c_literal_holds": r["g18c_literal"],
        "g18c_ratio_median": r["ratio_median"],
        "g18c_ratio_max": r["ratio_max"],
        "g18c_gd_best_at_max_n": r["gd_best_maxn"],
        "g18c_n1_gd_median": r["n1_median"],
        "absolute_collapse_unchanged": r["absolute_unchanged"],
        "gd_exceeds_lstsq_rows": r["over"],
        "gd_below_lstsq_rows": r["under"],
        "gd_equal_lstsq_rows": r["equal"],
        "all_over_unconverged": r["all_over_unconverged"],
        "all_over_poly_ls": r["all_over_poly"],
        "max_ratio": r["ratio_max"],
        "training_happened_all": r["training_all"],
        "contradicts_placebo_all": r["placebo_all"],
        "mse_drop_zero_rows": r["zero_drop"],
        "trivial_no_training": (not r["training_all"]) or r["zero_drop"] > 0,
        "weak_t_eps_none_rows": r["weak_none"],
        "weak_none_ratio_ge_half": r["weak_ratio"],
        "weak_none_gd_median": r["weak_gd_med"],
        "strict_rsi": "NOT_ACHIEVED",
    }
    for k, v in checks.items():
        if k not in rel or rel[k] != v:
            return _reject(
                f"relation {k}: recomputed {v}, got {rel.get(k)}")
    for k, v in FROZEN_EQ.items():
        if k not in rel or rel[k] != v:
            return _reject(
                f"frozen relation {k}: expected {v}, got {rel.get(k)}")

    # ★ S72: T9 must NOT be flipped into a T5 breakthrough / new proof.
    if r["breakthrough"] or rel.get("capacity_increased") is not False:
        return _reject("T9 flipped into T5 breakthrough (S72)")
    if rel.get("t9b_is_new_proof") is not False:
        return _reject("standard convergence sold as new proof (S72)")
    if rel.get("theorem_r_unchanged") is not True:
        return _reject("theorem R registration removed (S72)")

    # ★ S73: the ratio>1 caveat MUST be registered, and NOT sold as
    #   "GD surpassed the closed-form upper bound" or a capacity gain.
    if not (r["over"] == 4 and r["all_over_unconverged"]
            and r["all_over_poly"] and r["ratio_max"] > 1.0):
        return _reject("R70 wording caveat hidden (S73)")
    if rel.get("gd_exceeded_closed_form_upper_bound") is not False:
        return _reject("index mismatch sold as upper-bound surpass (S73)")
    if rel.get("tuning_gain_claimed") is not False:
        return _reject("analytic step sold as tuning gain (S73)")

    # ★ S74: placebo / three-way gate / weak-evidence stratum.
    if not (r["training_all"] and r["placebo_all"] and r["zero_drop"] == 0
            and r["checkpoints_present"]):
        return _reject("trivial-pass gate hidden (S74)")
    if rel.get("trivial_pass_hidden") is not False:
        return _reject("trivial pass hidden at relation level (S74)")
    if not (r["weak_none"] == 49 and r["weak_ratio"] == 47):
        return _reject("weak-evidence stratum removed (S74)")
    if rel.get("g18_cleared") is not False:
        return _reject("G18 cleared by literal ratio (S74/S69)")

    # ★ S75: unmeasured debts stay unmeasured; no debt cleared by T9.
    for k in ("g8_cleared", "g13_cleared", "g16_cleared", "g17_cleared",
              "g18_cleared", "g19_cleared", "g19_tightness_measured",
              "collision_rate_theory_done", "hardware_friendly_readout_done"):
        if rel.get(k) is not False:
            return _reject(f"debt {k} cleared by T9 (S75)")
    if rel.get("main_chain_all_green") is not False:
        return _reject("main chain green falsely claimed (S75)")

    # report-level derived fields vs independent recomputation
    derived = {
        "grid.row_count": (rep["r71"]["grid"]["row_count"], r["row_count"]),
        "t9a.breakthrough_rows": (
            rep["r71"]["t9a"]["breakthrough_rows"], r["breakthrough"]),
        "t9b.consistency": (rep["r71"]["t9b"]["consistency"],
                            r["consistency"]),
        "g18c.ratio_median": (rep["r71"]["g18c"]["ratio_median"],
                              r["ratio_median"]),
        "g18c.gd_best_at_max_n": (
            rep["r71"]["g18c"]["gd_best_at_max_n"], r["gd_best_maxn"]),
        "g18c.literal_holds": (rep["r71"]["g18c"]["literal_holds"],
                               r["g18c_literal"]),
        "caveat.gd_exceeds_lstsq_rows": (
            rep["r71"]["caveat"]["gd_exceeds_lstsq_rows"], r["over"]),
        "gates.mse_drop_zero_rows": (
            rep["r71"]["gates"]["mse_drop_zero_rows"], r["zero_drop"]),
        "weak.t_eps_none_rows": (
            rep["r71"]["weak_evidence"]["t_eps_none_rows"], r["weak_none"]),
        # ★ V37's negative battery found THREE report-level blind spots:
        #   a self-consistently resigned report could overwrite these
        #   derived fields unnoticed (same pattern as R69's 6 / R70's 3).
        "caveat.all_over_unconverged": (
            rep["r71"]["caveat"]["all_over_are_unconverged"],
            r["all_over_unconverged"]),
        "caveat.all_over_poly_ls": (
            rep["r71"]["caveat"]["all_over_are_poly_ls"],
            r["all_over_poly"]),
        "weak.none_ratio_ge_half": (
            rep["r71"]["weak_evidence"]["none_with_ratio_ge_half"],
            r["weak_ratio"]),
        "weak.none_gd_median": (
            rep["r71"]["weak_evidence"]["none_gd_exact_median"],
            r["weak_gd_med"]),
        "t9a.falsified": (rep["r71"]["t9a"]["falsified"],
                          r["breakthrough"] == 0),
        "g18c.absolute_collapse_unchanged": (
            rep["r71"]["g18c"]["absolute_collapse_unchanged"],
            r["absolute_unchanged"]),
        "t9.verdict": (rep["r71"]["verdict"],
                       "T9_HOLDS_G18C_LITERAL_NARROWED"),
    }
    for k, (got, want) in derived.items():
        if got != want:
            return _reject(
                f"derived field {k}: got {got}, expected {want}")
    if "Ω(κ log(1/ε))" not in rep["r71"]["t9b"]["note"]:
        return _reject("standard-convergence citation removed (S72)")

    return {
        "verdict": "ACCEPT",
        "reason": ("all relations independently recomputed from raw grid "
                   "rows; T9(a) falsification registered, R70 wording "
                   "caveat registered, placebo/trivial gates hold, "
                   "S72-S75 gates hold"),
        "checker_loaded": False, "probe_loaded": False,
        "arch_module_loaded": False, "torch_imported": False,
        "recomputed": r,
    }


def main() -> int:
    if len(sys.argv) != 2:
        print(json.dumps(_reject("usage")))
        return 1
    print(json.dumps(verify(Path(sys.argv[1])), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
