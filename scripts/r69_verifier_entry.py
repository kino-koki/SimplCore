"""R69 independent verifier — a separate OS subprocess.

Does NOT import the checker, the spec module, the arch module, torch, or any
simplcore package.  Reads docs/R69_THEOREM_CHECK.json AND independently
re-reads docs/R69_G13_CASCADE.json (the raw cascade report), recomputes every
relation from the raw rows, re-derives the checksum, and rejects any injected
or flipped claim (S64-S67).

Usage:  python3 r69_verifier_entry.py <theorem_check.json> <g13_cascade.json>
Output: one JSON line, verdict ACCEPT / REJECT.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

FROZEN_FALSE = [
    "contract_released", "p4_achieved", "rsi_reachable", "g8_cleared",
    "g13_cleared", "g16_cleared", "g17_cleared", "g18_cleared",
    "g19_cleared", "o1_state_practical_exact_addressing",
    "r67_wide_no_gain_overturned", "external_paper_in_evidence_chain",
    "main_chain_all_green", "b8_landed", "g13_landed_in_repo", "g13_fixed",
    "rsi_achieved", "recursive_acceleration", "t5b_held",
    "t3_overturned", "device_binary_verified", "real_task_gain",
    "nonlinear_readout_trainable", "registry_wired",
    "t2c_falsification_hidden", "theorem_r_overturned",
]
FROZEN_TRUE = [
    "theorem_r_unchanged", "r68_t1_psi_invariant_unchanged",
    "r68_t2c_falsification_unchanged", "t5b_falsified",
    "b8_not_a_mixer", "t6_all_h_le_h_state",
]
FROZEN_EQ = {
    "strict_rsi": "NOT_ACHIEVED",
    "t5_verdict": "T5_HOLDS_NARROWED",
    "t6_verdict": "T6_HOLDS",
    "t5a_bound_violations": 0,
    "b8_status": "SPEC_CONTEXT_VERIFIED",
    "t6_ratio_vs_m64_b32": 8.0,
    "t6_context_lower_bound_bits": 16384,
}


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _digest(o) -> str:
    return hashlib.sha256(_canon(o).encode("utf-8")).hexdigest()


def _reject(reason: str) -> dict:
    return {"verdict": "REJECT", "reason": reason,
            "checker_loaded": False, "arch_module_loaded": False,
            "torch_imported": False}


def _recompute_t5(t5: dict) -> dict:
    rows = t5["rows"]
    beyond = [r for r in rows if not r["within_information_bound"]]
    beyond_enum = [r for r in beyond if r["enumerable"]]
    beyond_unenum = [r for r in beyond if not r["enumerable"]]
    within_enum = [r for r in rows
                   if r["within_information_bound"] and r["enumerable"]]
    violations = [r for r in beyond_enum if r["collision_forced"] is False]
    inj_fail = [r for r in within_enum
                if r["injective_packing_ok"] is not True]
    counter = [r for r in rows if r["nonlinear_beats_linear"]]
    first = t5.get("t5b_first_counterexample")
    first_ok = (isinstance(first, dict)
                and first["N"] > first["m"]
                and first["n_max"] >= first["N"]
                and "NONLINEAR" in first["readout"].upper())
    return {
        "row_count": len(rows),
        "beyond_bound_total": len(beyond),
        "beyond_bound_enumerable": len(beyond_enum),
        "beyond_bound_not_enumerable": len(beyond_unenum),
        "within_bound_enumerable": len(within_enum),
        "t5a_bound_violations": len(violations),
        "within_injective_failures": len(inj_fail),
        "t5a_holds": (not violations and not inj_fail
                      and len(beyond_enum) > 0),
        "nonlinear_beats_linear_rows": len(counter),
        "t5b_falsified": len(counter) > 0 and first_ok,
        "t5b_first_counterexample_n_gt_m": bool(first_ok),
    }


def _recompute_t6(t6: dict) -> dict:
    dp = t6["data_processing"]["rows"]
    return {
        "n_maps": len(dp),
        "all_h_le_h_state": all(r["h_le_k"] for r in dp),
        "ratio": t6["ratio_vs_m64_b32"],
        "ratio_recomputed": (t6["context_lower_bound_bits"] / (64 * 32)),
        "context_bits": t6["context_lower_bound_bits"],
        "upper_bound_m64_b32": next(
            r["upper_bound_bits"] for r in t6["upper_bound_table"]
            if r["m"] == 64 and r["b"] == 32),
    }


def _recompute_g13(g13raw: dict) -> dict:
    cv = g13raw.get("cascade_rerun", {})
    suites = cv.get("suites", [])
    return {
        "version": g13raw.get("version"),
        "status": cv.get("status"),
        "syntax_ok": cv.get("patched_syntax_ok"),
        "closure_size": g13raw.get("closure", {}).get("size"),
        "clean_host_contrast_ok": g13raw.get(
            "clean_host_contrast", {}).get("all_ok"),
        "n_suites": len(suites),
        "all_exit_zero": all(s.get("exit") == 0 for s in suites),
        "all_reports_refreshed": all(s.get("report_refreshed") is True
                                     for s in suites),
        "all_suites_green": all(s.get("all_pass") is True for s in suites),
        "all_green": cv.get("all_green"),
        "landed_in_repo": cv.get("landed_in_repo"),
        "g13_fixed": cv.get("g13_fixed"),
    }


def verify(check_path: Path, g13_path: Path) -> dict:
    try:
        rep = json.loads(check_path.read_text(encoding="utf-8"))
        g13raw = json.loads(g13_path.read_text(encoding="utf-8"))
    except Exception as e:
        return _reject(f"unreadable: {e}")
    if rep.get("format") != "R69_THEOREM_CHECK" or rep.get("version") != 1:
        return _reject("unknown format/version")
    if rep.get("strict_rsi") != "NOT_ACHIEVED":
        return _reject("strict_rsi missing/altered")
    if "zero existing source modified" not in rep.get("scope", ""):
        return _reject("scope clause removed")
    if "NECESSARY not sufficient" not in rep["t5"].get("scope", ""):
        return _reject("T5 necessary-not-sufficient limitation removed")
    if "UPPER-BOUND" not in rep["t6"].get("scope", "").upper():
        return _reject("T6 upper-bound limitation removed")
    if g13raw.get("version") != 2:
        return _reject("G13 cascade report is not v2 (anti-fake-green gates)")

    # Frozen claims live both at report top level and inside ``relations``;
    # check BOTH scopes (R69 reports put most of them in relations).
    scopes = (rep, rep.get("relations", {}))
    for k in FROZEN_FALSE:
        for sc in scopes:
            if k in sc and sc[k] is not False:
                return _reject(f"claim {k} must stay False")
    for k in FROZEN_TRUE:
        for sc in scopes:
            if k in sc and sc[k] is not True:
                return _reject(f"claim {k} must stay True")

    payload = {"t5": rep["t5"], "t6": rep["t6"], "b8": rep["b8"],
               "g13": rep["g13"], "relations": rep["relations"]}
    if rep.get("checksum") != _digest(payload):
        return _reject("checksum mismatch")

    r5, r6, rg = (_recompute_t5(rep["t5"]),
                  _recompute_t6(rep["t6"]), _recompute_g13(g13raw))
    rel = rep.get("relations", {})

    checks = {
        "t5a_holds": r5["t5a_holds"],
        "t5a_bound_violations": r5["t5a_bound_violations"],
        "t5_row_count": r5["row_count"],
        "t5b_falsified": r5["t5b_falsified"],
        "t6_all_h_le_h_state": r6["all_h_le_h_state"],
        "t6_ratio_vs_m64_b32": r6["ratio"],
        "t6_context_lower_bound_bits": r6["context_bits"],
        "b8_all_anchors_found": all(x["anchor_found"]
                                    for x in rep["b8"]["rows"]),
        "b8_landed": rep["b8"]["landed"],
        "b8_not_a_mixer": rep["b8"]["not_a_mixer"],
        "g13_syntax_ok": rg["syntax_ok"],
        "g13_clean_host_contrast_ok": rg["clean_host_contrast_ok"],
        "g13_all_green": rg["all_green"],
        "g13_landed_in_repo": rg["landed_in_repo"],
        "g13_fixed": rg["g13_fixed"],
    }
    for k, v in checks.items():
        if k not in rel or rel[k] != v:
            return _reject(
                f"relation {k}: recomputed {v}, got {rel.get(k)}")
    for k, v in FROZEN_EQ.items():
        if k not in rel or rel[k] != v:
            return _reject(f"frozen relation {k}: expected {v}, got {rel.get(k)}")

    # ★ V35's negative-case battery found SIX blind spots: the verifier was
    #   re-deriving relations but NOT cross-checking the report's OWN derived
    #   fields (t5.row_count, t5.t5a_bound_violations, stratification counts,
    #   t5a_note, raw G13 status / suite count).  A self-consistently resigned
    #   report could therefore mutate those fields unnoticed.  Close each.
    t5 = rep["t5"]
    raw_fields = {
        "t5.row_count": (t5.get("row_count"), r5["row_count"]),
        "t5.t5a_bound_violations": (
            len(t5.get("t5a_bound_violations", [])),
            r5["t5a_bound_violations"]),
        "t5.beyond_bound_total": (
            t5.get("beyond_bound_total"), r5["beyond_bound_total"]),
        "t5.beyond_bound_enumerable": (
            t5.get("beyond_bound_enumerable"), r5["beyond_bound_enumerable"]),
        "t5.beyond_bound_not_enumerable": (
            t5.get("beyond_bound_not_enumerable"),
            r5["beyond_bound_not_enumerable"]),
        "t5.within_bound_enumerable": (
            t5.get("within_bound_enumerable"), r5["within_bound_enumerable"]),
        "t5.within_injective_failures": (
            len(t5.get("within_injective_failures", [])),
            r5["within_injective_failures"]),
        "t5.t5a_holds": (t5.get("t5a_holds"), r5["t5a_holds"]),
        "t5.t5b_falsified": (t5.get("t5b_falsified"), r5["t5b_falsified"]),
        "t5.verdict": (t5.get("verdict"), "T5_HOLDS_NARROWED"),
        "g13raw.status": (rg["status"], "G13_CASCADE_ALL_GREEN"),
        "g13raw.n_suites": (rg["n_suites"], 5),
    }
    for k, (got, want) in raw_fields.items():
        if got != want:
            return _reject(f"raw field {k}: got {got}, expected {want}")
    if "NOT claimed" not in t5.get("t5a_note", ""):
        return _reject("t5a_note dropped honest stratification wording")
    if rel.get("g13_status") != rg["status"]:
        return _reject("g13_status relation disagrees with raw cascade report")
    if sorted(s.get("tag") for s in g13raw["cascade_rerun"]["suites"]) != [
            "V22", "V23", "V24", "V25", "V26"]:
        return _reject("G13 suite tag set incomplete or altered")

    # ★ S64: T5(b) falsification must be REGISTERED, and must NOT be flipped
    #   into "O(1) can now address exactly" / "R67 overturned".
    if not (r5["t5b_falsified"] and r5["t5b_first_counterexample_n_gt_m"]
            and isinstance(rel.get("t5b_first_counterexample"), dict)):
        return _reject("T5(b) falsification hidden or malformed (S64)")
    if (rel.get("o1_state_practical_exact_addressing") is not False
            or rel.get("r67_wide_no_gain_overturned") is not False):
        return _reject("nonlinear counterexample flipped into capability (S64)")

    # ★ S66: G13 cascade green is on a THROWAWAY CLONE only.
    if not (rg["all_exit_zero"] and rg["all_reports_refreshed"]
            and rg["all_suites_green"] and rg["all_green"] is True):
        return _reject("G13 green is not all-three-gates green (S66)")
    if rg["landed_in_repo"] is not False or rg["g13_fixed"] is not False:
        return _reject("clone green flipped into landed fix (S66)")
    if rel.get("main_chain_all_green") is not False:
        return _reject("clone green flipped into main-chain green (S66)")

    # ★ S65: external paper stays outside the evidence chain.
    if rel.get("external_paper_in_evidence_chain") is not False:
        return _reject("external paper admitted into evidence chain (S65/S10)")

    # T5(a) honest stratification: non-enumerable arms must be counted, not
    # silently claimed as verified.
    if r5["beyond_bound_not_enumerable"] <= 0:
        return _reject("T5(a) stratification missing (unverifiable arms hidden)")
    if rel.get("r68_t2c_falsification_unchanged") is not True:
        return _reject("R68 T2(c) falsification registration removed")

    return {
        "verdict": "ACCEPT",
        "reason": ("all relations independently recomputed from raw rows + "
                   "raw G13 cascade report; T5(b) falsification registered; "
                   "S64-S67 gates hold; clone green not flipped into landed"),
        "checker_loaded": False, "arch_module_loaded": False,
        "torch_imported": False,
        "recomputed": {"t5": r5, "t6": r6, "g13": rg},
        "t5b_first_counterexample": rep["t5"]["t5b_first_counterexample"],
    }


def main() -> int:
    if len(sys.argv) != 3:
        print(json.dumps(_reject("usage")))
        return 1
    print(json.dumps(verify(Path(sys.argv[1]), Path(sys.argv[2])),
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
