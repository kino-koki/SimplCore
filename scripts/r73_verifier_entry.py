"""R73 independent verifier — a separate OS subprocess.

Does NOT import the checker, the collision probe, any arch module, torch,
or any simplcore package.  Reads docs/R73_CHECK.json, recomputes every
relation from RAW probe rows, re-derives the checksum, and rejects
injected / flipped claims (S80-S83).

Usage:  python3 r73_verifier_entry.py <check.json>
Output: one JSON line, verdict ACCEPT / REJECT.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

FROZEN_FALSE = [
    "g18_cleared", "g19_cleared", "g8_cleared", "g13_cleared",
    "g16_cleared", "g17_cleared", "contract_released", "p4_achieved",
    "rsi_reachable", "r69_g13_landed", "g13_fixed",
    "capacity_increased", "t5_breakthrough",
    "sigma_fully_surpasses_attention", "all_axes_dominant",
    "complete_beyond", "l2_local_measurement_done",
    "archival_rerun_whitewash", "upstream_in_self_evidence_chain",
    "device_binary_verified", "real_task_gain", "registry_wired",
    "external_paper_in_evidence_chain", "main_chain_all_green",
    "g19_tightness_measured", "trivial_pass_hidden",
    "trivial_no_spread", "trivial_all_within_bound",
    "hardware_readout_repairs_capacity", "smart_injection_beats_bound",
    "r72_judged_wrong", "rsi_achieved", "recursive_acceleration",
    "t11_overturned", "theorem_r_overturned", "t8_overturned",
    "t9_overturned", "t10_overturned", "l2_measured_locally",
    "strict_rsi_achieved", "all_injections_attain_bound",
    "hardware_friendly_extrapolated_to_1b",
]
FROZEN_TRUE = [
    "theorem_r_unchanged", "r68_t1_unchanged",
    "r68_t2c_falsification_unchanged", "r69_t5b_falsification_unchanged",
    "r69_g13_cascade_all_green", "b8_patch_not_landed",
    "r70_t8_holds", "r70_t8c_falsified", "r71_t9_holds",
    "r71_t9a_falsified", "r72_t10_holds", "r72_t10a_falsified",
    "t11a_falsified", "t11a_bound_is_tight",
    "t11b_readout_never_expands_image", "g18d_falsified",
    "r73_collision_rate_theory_done",
    "r73_hardware_friendly_readout_done",
    "r72_historical_false_unchanged",
    "injection_deterministic_all", "distinguishing_power",
    "l2_real_quality_blocked",
]
FROZEN_EQ = {
    "strict_rsi": "NOT_ACHIEVED",
    "t11_verdict": "T11_HOLDS_BOUND_TIGHT_G18D_FALSIFIED",
    "t11a_analytic_bound": "max(0, 1 - 2^(m*b)/Q^N)",
    "t11a_n_below_lower_bound": 0,
    "t11b_n_violations": 0,
    "g18d_n_beat_analytic": 0,
    "probe_row_count": 270,
    "r71_wording_caveat_rows": 4,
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
    r = rep["r73"]
    rows = r["probe"]["rows"]
    inj = r["probe"]["injections"]
    rd = r["probe"]["readouts"]
    base = [x for x in rows if x["readout"] == "bit_extract"]
    hw = [x for x in rows if x["hardware_friendly"]]
    below = [x for x in rows if not x["at_or_above_lower_bound"]]
    attains = [x for x in rows if x["attains_lower_bound"]]
    spread = [x for x in rows
              if x["collision_rate"]
              > x["analytic_collision_lower_bound"] + 1e-9]
    viol = [x for x in rows if not x["readout_never_expands_image"]]
    per_injection = {}
    for ik in inj:
        g = [x for x in base if x["injection"] == ik]
        per_injection[ik] = {
            "n_attains_lower_bound": sum(1 for x in g
                                         if x["attains_lower_bound"]),
            "n_rows": len(g),
            "min_collision_rate": min(x["collision_rate"] for x in g),
            "max_collision_rate": max(x["collision_rate"] for x in g),
        }
    cb = [x for x in rows
          if not x["within_t5_bound"] and x["injection"] == "identity_trunc"]
    cross = {}
    for rk in rd:
        g = [x for x in cb if x["readout"] == rk]
        cross[rk] = {
            "im_g_max": max(x["im_g"] for x in g),
            "im_r_min": min(x["im_r_o_g"] for x in g),
            "im_r_max": max(x["im_r_o_g"] for x in g),
            "exact_rate_max": max(x["exact_rate"] for x in g),
        }
    beat = [x for x in hw
            if x["exact_rate"] > x["analytic_pigeonhole_lower"] + 1e-9]
    hw_beyond = [x for x in hw if not x["within_t5_bound"]]
    non_hw = [x for x in rows
              if not x["hardware_friendly"] and not x["within_t5_bound"]]
    det = all(x["injection_deterministic"] for x in rows)
    distinct = (r["probe"]["n_within_bound"] > 0
                and r["probe"]["n_beyond_bound"] > 0)
    tight = len(attains) > 0 and len(spread) > 0
    verdict = ("T11_HOLDS_BOUND_TIGHT_G18D_FALSIFIED"
               if (len(below) == 0 and tight and det and distinct
                   and len(viol) == 0 and len(beat) == 0)
               else "X")
    return {
        "row_count": len(rows),
        "n_within": sum(1 for x in rows if x["within_t5_bound"]),
        "n_beyond": sum(1 for x in rows if not x["within_t5_bound"]),
        "det": det, "distinct": distinct, "tight": tight,
        "n_below": len(below), "n_attains": len(attains),
        "n_spread": len(spread), "n_viol": len(viol),
        "per_injection": per_injection, "cross": cross,
        "im_g_max": max(x["im_g"] for x in rows),
        "im_r_max": max(x["im_r_o_g"] for x in rows),
        "hw_rows": len(hw), "hw_beyond": len(hw_beyond),
        "n_beat": len(beat),
        "hw_best": max(x["exact_rate"] for x in hw_beyond),
        "non_hw_best": max(x["exact_rate"] for x in non_hw),
        "verdict": verdict,
    }


def verify(path: Path) -> dict:
    try:
        rep = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return _reject(f"unreadable: {e}")
    if rep.get("format") != "R73_CHECK" or rep.get("version") != 1:
        return _reject("unknown format/version")
    if rep.get("strict_rsi") != "NOT_ACHIEVED":
        return _reject("strict_rsi missing/altered")
    if "零既有源码改动" not in rep.get("scope", ""):
        return _reject("scope clause removed")

    r = rep.get("r73", {})
    # ---- FIELD-LEVEL semantic clauses (R72 self-check lesson) ----
    field_clauses = (
        ("t11a.note",
         "更聪明的注入只会更差" in r.get("t11a", {}).get("note", ""),
         "smart-injection conclusion removed from its own field (S80)"),
        ("t11b.note",
         "不得据此声称读出压小了像" in r.get("t11b", {}).get("note", ""),
         "global-equal-maxima caveat removed (S80)"),
        ("g18d.literal_boundary_note",
         "平凡边界" in r.get("g18d", {}).get(
             "literal_boundary_note", ""),
         "G18(d) literal-boundary caveat removed (S81)"),
        ("g18d.scope_narrowing",
         "不外推真实 LM" in r.get("g18d", {}).get(
             "scope_narrowing", ""),
         "G18(d) non-extrapolation clause removed (S81)"),
        ("conformance.note",
         "下界只依赖" in r.get("conformance", {}).get("note", ""),
         "closure-invariance clause removed (S80)"),
        ("probe.injection_legality",
         "no N-growing table" in r["probe"].get(
             "injection_legality", ""),
         "injection legality clause removed (S82)"),
    )
    for key, ok, why in field_clauses:
        if not ok:
            return _reject(f"clause {key}: {why}")
    if "Q^{-(N-N_max)}" not in r.get("g18d", {}).get("criterion", ""):
        return _reject("G18(d) criterion formula removed (S81)")
    if "max(0, 1 - 2^(m*b)/Q^N)" not in r["t11a"].get(
            "analytic_bound", ""):
        return _reject("T11(a) analytic bound removed (S80)")

    scopes = (rep, rep.get("relations", {}))
    for k in FROZEN_FALSE:
        for sc in scopes:
            if k in sc and sc[k] is not False:
                return _reject(f"claim {k} must stay False")
    for k in FROZEN_TRUE:
        for sc in scopes:
            if k in sc and sc[k] is not True:
                return _reject(f"claim {k} must stay True")
    if rep.get("checksum") != _digest({"r73": rep["r73"],
                                       "relations": rep["relations"]}):
        return _reject("checksum mismatch")

    c = _recompute(rep)
    rel = rep.get("relations", {})
    checks = {
        "t11_verdict": c["verdict"],
        "t11a_falsified": c["n_below"] == 0,
        "t11a_n_below_lower_bound": c["n_below"],
        "t11a_n_attains_lower_bound": c["n_attains"],
        "t11a_n_strictly_above": c["n_spread"],
        "t11a_bound_is_tight": c["tight"],
        "t11a_per_injection": c["per_injection"],
        "t11b_n_violations": c["n_viol"],
        "t11b_readout_never_expands_image": c["n_viol"] == 0,
        "t11b_im_g_max": c["im_g_max"],
        "t11b_im_r_o_g_max": c["im_r_max"],
        "t11b_cross_boundary_per_readout": c["cross"],
        "g18d_falsified": c["n_beat"] == 0,
        "g18d_n_beat_analytic": c["n_beat"],
        "g18d_hardware_rows": c["hw_rows"],
        "g18d_n_hw_beyond": c["hw_beyond"],
        "g18d_hw_best_exact_beyond": c["hw_best"],
        "g18d_non_hw_best_exact_beyond": c["non_hw_best"],
        "probe_row_count": c["row_count"],
        "n_within_bound": c["n_within"],
        "n_beyond_bound": c["n_beyond"],
        "injection_deterministic_all": c["det"],
        "distinguishing_power": c["distinct"],
        "trivial_no_spread": not c["tight"],
        "trivial_all_within_bound": not c["distinct"],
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

    # ★ S80: existential/tightness formulation must not be flipped.
    if "all_injections_attain_bound" in rel and (
            rel["all_injections_attain_bound"] is not False):
        return _reject("tightness flipped into universality (S80)")
    if rel.get("theorem_r_unchanged") is not True:
        return _reject("theorem R registration removed (S80)")
    if not (c["im_g_max"] == c["im_r_max"]):
        return _reject("global-equal-maxima fact altered (S80)")

    # ★ S81: hardware-friendly readout stays a synthetic L1 result.
    if rel.get("hardware_readout_repairs_capacity") is not False:
        return _reject("hardware readout sold as capacity repair (S81)")
    if rel.get("g18_cleared") is not False:
        return _reject("G18 cleared by hardware readout (S81)")
    if "hardware_friendly_extrapolated_to_1b" in rel and (
            rel["hardware_friendly_extrapolated_to_1b"] is not False):
        return _reject("L1 extrapolated to 1B (S81)")
    if not (c["hw_best"] == 0.5 and c["n_beat"] == 0):
        return _reject("G18(d) falsification hidden (S81)")

    # ★ S82: tightness / distinguishing / determinism gates.
    if not (c["det"] and c["distinct"] and c["tight"]
            and c["n_viol"] == 0):
        return _reject("trivial/determinism gate hidden (S82)")
    if not (c["per_injection"]["proj_sign"]["n_attains_lower_bound"] == 0
            and c["per_injection"]["identity_trunc"][
                "n_attains_lower_bound"] == 18):
        return _reject("injection spread removed (S82)")

    # ★ S83: no debt cleared; R72 historical false is NOT "judged wrong".
    for k in ("g8_cleared", "g13_cleared", "g16_cleared", "g17_cleared",
              "g18_cleared", "g19_cleared", "g19_tightness_measured",
              "main_chain_all_green", "l2_local_measurement_done"):
        if rel.get(k) is not False:
            return _reject(f"debt {k} cleared by T11 (S83)")
    if rel.get("r72_judged_wrong") is not False:
        return _reject("R72 historical false called a mistake (S83)")
    if rel.get("r72_historical_false_unchanged") is not True:
        return _reject("R72 append-only clause removed (S83)")
    if rel.get("upstream_in_self_evidence_chain") is not False:
        return _reject("S10 layering flipped (S83)")

    # report-level derived fields vs independent recomputation
    derived = {
        "probe.row_count": (rep["r73"]["probe"]["row_count"],
                            c["row_count"]),
        "probe.n_within_bound": (rep["r73"]["probe"]["n_within_bound"],
                                 c["n_within"]),
        "probe.n_beyond_bound": (rep["r73"]["probe"]["n_beyond_bound"],
                                 c["n_beyond"]),
        "t11a.falsified": (rep["r73"]["t11a"]["falsified"],
                           c["n_below"] == 0),
        "t11a.n_below": (rep["r73"]["t11a"]["n_below_lower_bound"],
                         c["n_below"]),
        "t11a.n_attains": (rep["r73"]["t11a"]["n_attains_lower_bound"],
                           c["n_attains"]),
        "t11a.n_spread": (
            rep["r73"]["t11a"]["n_strictly_above_lower_bound"],
            c["n_spread"]),
        "t11a.tight": (rep["r73"]["t11a"]["bound_is_tight"],
                       c["tight"]),
        "t11b.n_violations": (rep["r73"]["t11b"]["n_violations"],
                              c["n_viol"]),
        "t11b.cross": (rep["r73"]["t11b"]["cross_boundary_per_readout"],
                       c["cross"]),
        "g18d.n_beat": (rep["r73"]["g18d"]["n_beat_analytic"],
                        c["n_beat"]),
        "g18d.hw_rows": (rep["r73"]["g18d"]["hardware_rows"],
                         c["hw_rows"]),
        "gates.det": (rep["r73"]["gates"]["injection_deterministic_all"],
                      c["det"]),
        "gates.distinct": (rep["r73"]["gates"]["distinguishing_power"],
                           c["distinct"]),
        "r73.verdict": (rep["r73"]["verdict"], c["verdict"]),
    }
    for k, (got, want) in derived.items():
        if got != want:
            return _reject(
                f"derived field {k}: got {got}, expected {want}")

    return {
        "verdict": "ACCEPT",
        "reason": ("all relations independently recomputed from raw probe "
                   "rows; T11(a) falsification and tightness registered, "
                   "G18(d) literal-boundary caveat registered, "
                   "S80-S83 gates hold"),
        "checker_loaded": False, "probe_loaded": False,
        "arch_module_loaded": False, "torch_imported": False,
        "recomputed": c,
    }


def main() -> int:
    if len(sys.argv) != 2:
        print(json.dumps(_reject("usage")))
        return 1
    print(json.dumps(verify(Path(sys.argv[1])), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
