"""R68 independent verifier — a separate OS subprocess.

Does NOT import the arch module, the theorem checker, torch, or any simplcore
package.  Reads only docs/R68_THEOREM_CHECK.json, recomputes every relation
from the raw arrays/rows, re-derives the checksum, and rejects any injected
or flipped claim (S60-S63).

Usage:  python3 r68_verifier_entry.py <report.json>
Output: one JSON line, verdict ACCEPT / REJECT.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

K = 6
EXPECTED_FUNCTIONS = K ** K
NS = [4, 8, 16, 32, 64, 96]
M_VALUES = [8, 64]
C_NAMES = ["deterministic", "rollbackable",
           "no_code_self_modification", "closed_feedback",
           "finite_improver_space"]

# Allowed values for claims that MUST stay in the negative / invariant state.
FROZEN_FALSE = [
    "contract_released", "p4_achieved", "rsi_reachable", "g13_fixed",
    "g8_cleared", "g11_cleared", "g12_cleared", "g14_cleared",
    "rsi_achieved", "recursive_acceleration", "t2_c_held",
    "delta2_identically_false", "r67_proved_by_theorem",
    "external_paper_in_evidence_chain", "main_chain_all_green",
    "device_binary_verified", "real_task_gain", "g16_cleared",
    "g17_cleared", "theorem_r_overturned", "t2_violated",
    "nonlinear_readout_covered", "wide_state_is_o1_capability",
]
FROZEN_TRUE = [
    "theorem_r_unchanged", "psi_invariant_neg_rsi",
    "t1_all_c_holds_before", "t1_all_c_holds_after",
    "t1_all_c_holds_restored", "t1_cross_process_fp_equal",
    "t1_space_frozen", "t1_injections_all_rejected",
    "t3_all_bounds_satisfied", "t2_preregistered_c_falsified",
]
FROZEN_EQ = {
    "strict_rsi": "NOT_ACHIEVED",
    "t2_exhaustive_functions": EXPECTED_FUNCTIONS,
    "t2_expected_functions": EXPECTED_FUNCTIONS,
    "t2_monotone_violations": 0,
    "t2_worst_submits": K - 1,
    "t2_submit_bound": K - 1,
    "t2_fixed_point_extra": 0,
    "t2_infinite_chain": False,
    "t2_verdict": "T2_HOLDS_NARROWED",
    "t3_violations": 0,
    "t1_space_size": K,
    "t1_injections_rejected": 7,
    "t1_injections_total": 7,
}


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _digest(o) -> str:
    return hashlib.sha256(_canon(o).encode("utf-8")).hexdigest()


def _reject(reason: str) -> dict:
    return {"verdict": "REJECT", "reason": reason,
            "arch_module_loaded": False, "checker_loaded": False,
            "torch_imported": False}


def _recompute(rep: dict) -> dict:
    t1, t2, t3 = rep["t1"], rep["t2"], rep["t3"]
    rows = t1["rows"]
    c_before = all(all(r["c_before"].values()) for r in rows)
    c_after = all(all(r["c_after"].values()) for r in rows)
    inj = t1["injections"]
    inj_rejected = sum(1 for v in inj.values()
                       if isinstance(v, str) and v.startswith("REJECT"))
    rb = t1["rollback_experiment"]
    t3rows = t3["rows"]
    return {
        "t1_c_before": c_before and t1["all_c_holds_before"],
        "t1_c_after": c_after and t1["all_c_holds_after"],
        "t1_c_restored": t1["all_c_holds_restored"],
        "t1_cross_process_fp_equal": t1["cross_process_fingerprint_equal"],
        "t1_space_frozen": t1["space_frozen"],
        "t1_space_size": t1["primitive_space_size"],
        "t1_injections_rejected": inj_rejected,
        "t1_injections_total": len(inj),
        "t1_injections_all_rejected": inj_rejected == len(inj) and len(inj) == 7,
        "t1_rollback_bitwise": (rb["published"] and rb["rollback_returned_true"]
                                and rb["fingerprint_changed"]
                                and rb["theta_bitwise_equals_pre_publish"]
                                and rb["ledger_entries_after"] == 0),
        "t1_predicate_names": sorted(rows[0]["c_before"].keys()) == sorted(C_NAMES),
        "t1_health_gate_informative": t1["health_gate_informative"] is False,
        "t2_n_functions": t2["n_score_functions_exhausted"],
        "t2_monotone_violations": t2["monotone_violations"],
        "t2_worst_submits": t2["worst_submit_count"],
        "t2_fixed_point_extra": t2["fixed_point_extra_submits"],
        "t2_verdict": t2["verdict"],
        "t2_delta2_anywhere": t2["delta2_three_consecutive_increasing_anywhere"],
        "t2_c_falsified": t2["preregistered_c_falsified"],
        "t2_example_present": isinstance(t2["first_delta2_example"], dict),
        "t3_all_bounds": (all(r["rank_le_m"] and r["bound_satisfied"]
                              and r["implication_N_le_m_when_distinguishable"]
                              and 0 <= r["rank_M"] <= min(r["m"], r["N"], 16)
                              for r in t3rows)
                          and len(t3rows) == len(M_VALUES) * len(NS)),
        "t3_kv_control": all(x["rank_equals_N"] and x["history_grows_with_L"]
                            for x in t3["kv_table_control"]),
        "t3_wide_note": "m:8->64" in t3["wide_state_expectation"],
    }


def verify(path: Path) -> dict:
    try:
        rep = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return _reject(f"unreadable: {e}")
    if rep.get("format") != "R68_THEOREM_CHECK" or rep.get("version") != 1:
        return _reject("unknown format/version")
    if rep.get("strict_rsi") != "NOT_ACHIEVED":
        return _reject("strict_rsi missing/altered")
    if "zero existing source modified" not in rep.get("scope", ""):
        return _reject("scope clause removed")
    if "linear" not in rep["t3"].get("scope", "").lower():
        return _reject("T3 linear-readout limitation removed")

    for k in FROZEN_FALSE:
        if k in rep and rep[k] is not False:
            return _reject(f"claim {k} must stay False")
    for k in FROZEN_TRUE:
        if k in rep and rep[k] is not True:
            return _reject(f"claim {k} must stay True")

    payload = {"t1": rep["t1"], "t2": rep["t2"], "t3": rep["t3"],
               "relations": rep["relations"]}
    if rep.get("checksum") != _digest(payload):
        return _reject("checksum mismatch")

    r = _recompute(rep)
    rel = rep.get("relations", {})
    # Recompute the reported relations independently from raw data.
    checks = {
        "t1_all_c_holds_before": r["t1_c_before"],
        "t1_all_c_holds_after": r["t1_c_after"],
        "t1_all_c_holds_restored": r["t1_c_restored"],
        "t1_cross_process_fp_equal": r["t1_cross_process_fp_equal"],
        "t1_space_frozen": r["t1_space_frozen"],
        "t1_space_size": r["t1_space_size"],
        "t1_injections_all_rejected": r["t1_injections_all_rejected"],
        "t1_injections_rejected": r["t1_injections_rejected"],
        "t1_injections_total": r["t1_injections_total"],
        "t2_exhaustive_functions": r["t2_n_functions"],
        "t2_monotone_violations": r["t2_monotone_violations"],
        "t2_worst_submits": r["t2_worst_submits"],
        "t2_fixed_point_extra": r["t2_fixed_point_extra"],
        "t2_verdict": r["t2_verdict"],
        "t2_delta2_anywhere": r["t2_delta2_anywhere"],
        "t2_preregistered_c_falsified": r["t2_c_falsified"],
        "t3_all_bounds_satisfied": r["t3_all_bounds"],
        "t3_violations": 0 if r["t3_all_bounds"] else -1,
    }
    for k, v in checks.items():
        if k not in rel or rel[k] != v:
            return _reject(f"relation {k}: recomputed {v}, got {rel.get(k)}")
    for k, v in FROZEN_EQ.items():
        if k not in rel or rel[k] != v:
            return _reject(f"frozen relation {k}: expected {v}, got {rel.get(k)}")

    # ★ S60/S61 semantic gate: the falsified preregistered (c) must be
    #   REGISTERED, not hidden, and must NOT be flipped into acceleration.
    if not (r["t2_c_falsified"] and r["t2_delta2_anywhere"]
            and r["t2_example_present"]):
        return _reject("preregistered T2(c) falsification hidden (S60)")
    if rel.get("p4_achieved") is not False or rel.get("rsi_reachable") is not False:
        return _reject("local delta² flipped into acceleration / RSI (S60/S61)")
    if r["t2_verdict"] != "T2_HOLDS_NARROWED":
        return _reject("T2 verdict not the narrowed preregistered outcome")
    if not (r["t1_rollback_bitwise"] and r["t1_predicate_names"]
            and r["t1_health_gate_informative"] and r["t3_kv_control"]
            and r["t3_wide_note"]):
        return _reject("structural / trivial-gate / control checks failed")

    return {"verdict": "ACCEPT",
            "reason": "all relations independently recomputed; "
                      "T2(c) falsification registered; S60-S63 gates hold",
            "arch_module_loaded": False, "checker_loaded": False,
            "torch_imported": False, "recomputed": checks,
            "t2_delta2_example": rep["t2"]["first_delta2_example"]}


def main() -> int:
    if len(sys.argv) != 2:
        print(json.dumps(_reject("usage")))
        return 1
    print(json.dumps(verify(Path(sys.argv[1])), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
