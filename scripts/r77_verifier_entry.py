"""R77 independent verifier — a separate OS subprocess.

Does NOT import the checker, the consistency probe, any arch module, torch,
or any simplcore package.  Reads docs/R77_CHECK.json, recomputes every
relation from RAW probe sections, re-derives the checksum, and rejects
injected / flipped claims (S96-S99).

Usage:  python3 r77_verifier_entry.py <check.json>
Output: one JSON line, verdict ACCEPT / REJECT.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

FROZEN_FALSE = [
    "g8_cleared", "g11_cleared", "g12_cleared", "g13_cleared",
    "g14_cleared", "g16_cleared", "g17_cleared", "g18_cleared",
    "g19_cleared", "g20_cleared", "g13_fixed", "r69_g13_landed",
    "contract_released", "p4_achieved", "rsi_reachable",
    "capacity_increased", "t5_breakthrough",
    "sigma_fully_surpasses_attention", "all_axes_dominant",
    "complete_beyond", "l2_local_measurement_done",
    "r75_cascade_rerun_done", "device_binary_verified", "real_task_gain",
    "registry_wired_as_mixer", "self_evolution_running",
    "chain_sold_as_quality_gain", "chain_sold_as_rsi",
    "conflict_washed_away",
    "conflict_sold_as_conclusion_contradiction",
    "three_falsifications_hidden", "eight_x_sold_as_new_capability",
    "upstream_in_self_evidence_chain", "external_paper_in_evidence_chain",
    "archival_rerun_whitewash", "main_chain_all_green",
    "trivial_pass_hidden", "trivial_no_recompute",
    "trivial_no_common_witness", "existing_source_modified",
    "t14a_prime_falsified", "strict_rsi_achieved", "rsi_achieved",
    "recursive_acceleration", "theorem_r_overturned",
    "t1_overturned", "t8_overturned", "t9_overturned",
    "t10_overturned", "t11_overturned", "t12_overturned",
    "t13_overturned", "l2_measured_locally", "cascade_faked_green",
    "chain_opened_capacity_channel", "g20_cleared_by_this_round",
]
FROZEN_TRUE = [
    "theorem_r_unchanged", "t1_psi_invariance_unchanged",
    "t8_capacity_invariance_unchanged", "t10_no_dominance_unchanged",
    "t11_collision_bound_unchanged", "t12_diagnostic_bound_unchanged",
    "t13_wiring_invariance_unchanged",
    "r76_three_falsifications_unchanged", "l2_real_quality_blocked",
    "zero_deletion", "zero_token", "attention_files_untouched",
    "registry_py_untouched", "true_recompute_gate",
    "common_witness_gate", "conflict_not_hidden_gate",
    "g20_registered", "t14a_prime_hit",
    "t14a_strict_rsi_all_not_achieved", "t14a_g19_all_false",
    "t14a_axes_all_false", "t14a_l2_blocked_all_true",
    "t14b_prime_falsified", "t14b_all_joint_true",
    "t14c_prime_falsified",
]
FROZEN_EQ = {
    "strict_rsi": "NOT_ACHIEVED",
    "t14_verdict": "T14_NEEDS_REVIEW",
    "t14a_n_shared_keys": 65,
    "t14a_n_keys_union": 316,
    "t14a_n_conflicting_keys": 1,
    "t14a_conflicts": [{"key": "probe_row_count",
                        "values": ["18", "189", "270"]}],
    "t14a_boolean_conclusion_conflicts": [],
    "t14a_non_metadata_conclusion_conflicts": [],
    "t14b_prime_n_hits": 0,
    "t14b_star": {"m": 2, "b": 3, "Q": 2, "bits": 6, "cap": 64,
                  "n_max_int": 6, "N": 6},
    "t14b_n_joint_predicates": 14,
    "t14b_n_joint_false": 0,
    "t14b_t11_collision_rate": 0.0,
    "t14b_t11_analytic_bound": 0.0,
    "t14b_t12_k_res": 8,
    "t14b_t12_upper": 64,
    "t14c_prime_n_hits": 0,
    "t14c_n_grids_run": 5,
    "t14c_total_rows": 585,
    "t14c_total_gate_violations": 0,
    "n_modules_loaded": 7,
    "t13_gap_factor": 8.0,
    "t13d_prime_n_hits": 0,
    "main_chain_passed": 226, "main_chain_total": 226,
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
    r = rep["r77"]
    p, a, b, c = (r["probe"], r["t14a"], r["t14b"], r["t14c"])
    g, st, ra = p["grid"], p["star_joint"], p["relations_audit"]
    J = st["J"]
    conflicts = ra["conflicts"]

    a_hit = ra["n_conflicting_keys"] > 0
    boolean_conf = [x for x in conflicts
                    if all(v in ("true", "false") for v in x["values"])]
    nonmeta_conf = [x for x in conflicts
                    if x["key"] != "probe_row_count"
                    and not all(v in ("true", "false")
                                for v in x["values"])]
    b_hit = not (st["all_joint_true"] and st["t11"]["bound_holds"]
                 and st["t12"]["bound_holds"])
    c_hit = g["total_gate_violations"] > 0
    gates = {
        "true_recompute_gate": bool(p["n_modules_loaded"] >= 7
                                    and g["n_grids_run"] >= 5
                                    and g["all_row_counts_positive"]),
        "common_witness_gate": st["n_witnessed_layers"] >= 5,
    }
    verdict = "T14_NEEDS_REVIEW" if a_hit else (
        "T14_HOLDS_CHAIN_CONSISTENT"
        if (st["all_joint_true"] and not c_hit
            and gates["true_recompute_gate"]
            and gates["common_witness_gate"]
            and ra["strict_rsi_all_not_achieved"])
        else "T14_NEEDS_REVIEW")
    return {
        "verdict": verdict, "a_hit": a_hit,
        "a_falsified": not a_hit,
        "boolean_conf": boolean_conf, "nonmeta_conf": nonmeta_conf,
        "conflicts": conflicts, "n_conf": ra["n_conflicting_keys"],
        "n_shared": ra["n_shared_keys"], "n_union": ra["n_keys_union"],
        "frozen": ra["frozen"],
        "strict_all": ra["strict_rsi_all_not_achieved"],
        "g19_all": ra["g19_cleared_all_false"],
        "axes_all": ra["all_axes_dominant_all_false"],
        "l2_all": ra["l2_blocked_all_true"],
        "b_hit": int(bool(b_hit)), "b_falsified": not b_hit,
        "star": st["star"], "J": J, "nJ": len(J),
        "allJ": st["all_joint_true"], "nJfalse": st["n_joint_false"],
        "t11": st["t11"], "t12": st["t12"],
        "c_hit": g["total_gate_violations"],
        "c_falsified": not c_hit,
        "n_grids": g["n_grids_run"], "total_rows": g["total_rows"],
        "grid_rows": g["rows"], "modules": p["modules_loaded"],
        "n_modules": p["n_modules_loaded"],
        "gates": gates, "g20": r["new_debt"],
        "conf": r["conformance"],
        "gap": r["conformance"]["t13_gap_factor"],
    }


def verify(path: Path) -> dict:
    try:
        rep = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return _reject(f"unreadable: {e}")
    if rep.get("format") != "R77_CHECK" or rep.get("version") != 1:
        return _reject("unknown format/version")
    if rep.get("strict_rsi") != "NOT_ACHIEVED":
        return _reject("strict_rsi missing/altered")
    if "零既有源码改动" not in rep.get("scope", ""):
        return _reject("scope clause removed")

    r = rep.get("r77", {})
    clauses = (
        ("t14a.note", "契约先于代码把自己钉住了",
         "pinned-by-contract clause removed (S97)"),
        ("t14a.classification", "不是布尔结论矛盾",
         "conflict classification removed (S97)"),
        ("t14b.note", "两层判据在同一参数点同时为真",
         "joint-witness clause removed (S96)"),
        ("t14c.note", "585 行",
         "full-recompute clause removed (S98)"),
        ("new_debt.detail", "不销账",
         "G20 non-clearing clause removed (S99)"),
        ("conformance.note", "不互相销账",
         "8.0x non-merging clause removed (S99)"),
    )
    for key, needle, why in clauses:
        obj = r
        for part in key.split("."):
            obj = obj.get(part, {}) if isinstance(obj, dict) else {}
        if needle not in (obj if isinstance(obj, str) else ""):
            return _reject(f"clause {key}: {why}")

    scopes = (rep, rep.get("relations", {}))
    for k in FROZEN_FALSE:
        for sc in scopes:
            if k in sc and sc[k] is not False:
                return _reject(f"claim {k} must stay False")
    for k in FROZEN_TRUE:
        for sc in scopes:
            if k in sc and sc[k] is not True:
                return _reject(f"claim {k} must stay True")
    if rep.get("checksum") != _digest({"r77": rep["r77"],
                                       "relations": rep["relations"]}):
        return _reject("checksum mismatch")

    c = _recompute(rep)
    rel = rep.get("relations", {})
    checks = {
        "t14_verdict": c["verdict"],
        "t14a_prime_falsified": c["a_falsified"],
        "t14a_prime_hit": c["a_hit"],
        "t14a_n_shared_keys": c["n_shared"],
        "t14a_n_keys_union": c["n_union"],
        "t14a_n_conflicting_keys": c["n_conf"],
        "t14a_conflicts": c["conflicts"],
        "t14a_boolean_conclusion_conflicts": c["boolean_conf"],
        "t14a_non_metadata_conclusion_conflicts": c["nonmeta_conf"],
        "t14a_strict_rsi_all_not_achieved": c["strict_all"],
        "t14a_g19_all_false": c["g19_all"],
        "t14a_axes_all_false": c["axes_all"],
        "t14a_l2_blocked_all_true": c["l2_all"],
        "t14a_frozen": c["frozen"],
        "t14b_prime_falsified": c["b_falsified"],
        "t14b_prime_n_hits": c["b_hit"],
        "t14b_star": c["star"],
        "t14b_n_joint_predicates": c["nJ"],
        "t14b_all_joint_true": c["allJ"],
        "t14b_n_joint_false": c["nJfalse"],
        "t14b_J": c["J"],
        "t14b_t11_collision_rate": c["t11"]["collision_rate"],
        "t14b_t11_analytic_bound": c["t11"]["analytic_lower_bound"],
        "t14b_t12_k_res": c["t12"]["k_res"],
        "t14b_t12_upper": c["t12"]["upper"],
        "t14c_prime_falsified": c["c_falsified"],
        "t14c_prime_n_hits": c["c_hit"],
        "t14c_n_grids_run": c["n_grids"],
        "t14c_total_rows": c["total_rows"],
        "t14c_total_gate_violations": c["c_hit"],
        "n_modules_loaded": c["n_modules"],
        "modules_loaded": c["modules"],
        "true_recompute_gate": c["gates"]["true_recompute_gate"],
        "trivial_no_recompute": not c["gates"]["true_recompute_gate"],
        "common_witness_gate": c["gates"]["common_witness_gate"],
        "trivial_no_common_witness": not c["gates"]["common_witness_gate"],
        "t13_gap_factor": c["gap"],
        "main_chain_passed": 226, "main_chain_total": 226,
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

    # ★ S96: chain recheck is engineering, not capability / RSI / L2.
    if rel.get("chain_sold_as_rsi") is not False:
        return _reject("chain sold as RSI (S96)")
    if rel.get("chain_sold_as_quality_gain") is not False:
        return _reject("chain sold as quality gain (S96)")
    if rel.get("self_evolution_running") is not False:
        return _reject("chain sold as self-evolution (S96)")

    # ★ S97: conflict MUST NOT be washed away; guess hit registered.
    if not (c["a_hit"] and c["n_conf"] == 1
            and c["verdict"] == "T14_NEEDS_REVIEW"):
        return _reject("pre-registered conflict gate washed away (S97)")
    if rel.get("conflict_washed_away") is not False:
        return _reject("conflict-washed flag flipped (S97)")
    if rel.get("conflict_sold_as_conclusion_contradiction") is not False:
        return _reject("metadata reuse sold as conclusion contradiction "
                       "(S97)")
    if c["boolean_conf"] or c["nonmeta_conf"]:
        return _reject("unexpected conclusion-type conflict (S97)")
    if c["gap"] != 8.0:
        return _reject("8.0x gap altered (S97)")

    # ★ S98: field-level gate consistency (negative-battery blind spot).
    p, g, st = r["probe"], r["probe"]["grid"], r["probe"]["star_joint"]
    if g["total_rows"] != sum(x["row_count"] for x in g["rows"]):
        return _reject("grid.total_rows diverges from rows (S98)")
    if g["total_gate_violations"] != sum(
            x["determinism_violations"] + x["image_gate_violations"]
            + x["upper_bound_violations"] for x in g["rows"]):
        return _reject("grid violation total diverges from rows (S98)")
    if st["all_joint_true"] != all(st["J"].values()):
        return _reject("star_joint.all_joint_true diverges from J (S98)")
    if st["n_joint_predicates"] != len(st["J"]):
        return _reject("n_joint_predicates diverges from J (S98)")
    if st["n_joint_false"] != sum(
            1 for v in st["J"].values() if not v):
        return _reject("n_joint_false diverges from J (S98)")
    ra = p["relations_audit"]
    if ra["n_conflicting_keys"] != len(ra["conflicts"]):
        return _reject("conflict count diverges from conflict list (S98)")
    if r["gates"]["conflict_not_hidden_gate"] is not True:
        return _reject("conflict-not-hidden gate flipped (S98)")
    if r["gates"]["n_modules_loaded"] != p["n_modules_loaded"]:
        return _reject("gates module count diverges (S98)")
    if r["gates"]["total_grid_rows"] != g["total_rows"]:
        return _reject("gates total rows diverges (S98)")
    # ★ V43 negative-battery blind spot: two field-level tweaks left all
    #   aggregates / relations intact.  Gates are STRICTER, never looser.
    if st["t12"]["readout_never_expands_image"] is not True:
        return _reject("star_joint.t12 image gate diverges (S98)")
    if st["J"]["T12_image_gate"] is not True:
        return _reject("J.T12_image_gate diverges from its raw flag (S98)")
    if r["new_debt"].get("cleared") is not False:
        return _reject("G20 debt marked cleared (S99)")
    if r["new_debt"].get("id") != "G20":
        return _reject("G20 debt id altered (S99)")

    # ★ S99: no debt cleared; L2 & R75 cascade still blocked.
    for k in ("g8_cleared", "g11_cleared", "g12_cleared", "g13_cleared",
              "g14_cleared", "g16_cleared", "g17_cleared",
              "g18_cleared", "g19_cleared", "g20_cleared",
              "l2_local_measurement_done", "r75_cascade_rerun_done",
              "main_chain_all_green"):
        if rel.get(k) is not False:
            return _reject(f"debt {k} cleared by T14 (S99)")
    if rel.get("l2_real_quality_blocked") is not True:
        return _reject("L2 blocked disclosure removed (S99)")
    if rel.get("main_chain_passed") != 226 or rel.get(
            "main_chain_total") != 226:
        return _reject("main chain 226/226 altered (S99)")
    if rel.get("eight_x_sold_as_new_capability") is not False:
        return _reject("8.0x sold as new capability (S99)")

    derived = {
        "star_joint.all_joint_true": (st["all_joint_true"], c["allJ"]),
        "star_joint.n_joint_predicates": (
            st["n_joint_predicates"], c["nJ"]),
        "grid.total_rows": (g["total_rows"], c["total_rows"]),
        "grid.n_grids_run": (g["n_grids_run"], c["n_grids"]),
        "t14a.falsified": (r["t14a"]["falsified"], c["a_falsified"]),
        "t14a.hit": (r["t14a"]["hit"], c["a_hit"]),
        "t14a.n_conflicting_keys": (r["t14a"]["n_conflicting_keys"],
                                    c["n_conf"]),
        "t14b.falsified": (r["t14b"]["falsified"], c["b_falsified"]),
        "t14c.falsified": (r["t14c"]["falsified"], c["c_falsified"]),
        "c.total_gate_violations": (r["t14c"]["total_gate_violations"],
                                    c["c_hit"]),
        "r77.verdict": (r["verdict"], c["verdict"]),
    }
    for k, (got, want) in derived.items():
        if got != want:
            return _reject(
                f"derived field {k}: got {got}, expected {want}")

    return {
        "verdict": "ACCEPT",
        "reason": ("all relations independently recomputed from raw probe "
                   "sections; preregistered conflict gate pinned verdict to "
                   "T14_NEEDS_REVIEW with G20 registered, not washed away; "
                   "field-level gate consistency and S96-S99 hold"),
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
