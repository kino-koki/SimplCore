"""R70 independent verifier — a separate OS subprocess.

Does NOT import the checker, the probe, the arch module, the registry spec,
torch, or any simplcore package.  Reads docs/R70_CHECK.json, recomputes every
relation from RAW rows / raw T8 trace / raw B8 rows, re-derives the checksum,
and rejects injected or flipped claims (S68-S71).

Usage:  python3 r70_verifier_entry.py <check.json>
Output: one JSON line, verdict ACCEPT / REJECT.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

FROZEN_FALSE = [
    "g18_cleared", "g19_cleared", "g8_cleared", "g13_cleared",
    "g16_cleared", "g17_cleared", "contract_released", "p4_achieved",
    "rsi_reachable", "r69_g13_landed", "r69_g13_fixed",
    "self_rewrite_can_raise_capacity", "nonlinear_readout_trainable",
    "nonlinear_readout_practical", "t5b_counterexample_overturned",
    "device_binary_verified", "real_task_gain", "registry_wired",
    "external_paper_in_evidence_chain", "main_chain_all_green",
    "b8_landed", "rsi_achieved", "recursive_acceleration",
    "t8_overturned", "theorem_r_overturned", "capacity_increased",
    "g19_tightness_measured", "nonlinear_readout_backprop_trained",
    "b8_patch_landed", "strict_rsi_achieved", "g13_fixed",
]
FROZEN_TRUE = [
    "theorem_r_unchanged", "r68_t1_unchanged",
    "r68_t2c_falsification_unchanged", "r69_t5b_falsification_unchanged",
    "r69_g13_cascade_all_green", "b8_not_a_mixer",
    "b8_registry_not_polluted", "t8_overlap_empty",
    "t8_capacity_constant", "t8_all_c_true", "t8c_falsified",
    "t8_spec_invariants_support", "g18_half_lsb_trivial_all_rows",
    "g18_ideal_all_rows", "g18a_falsified",
    "g18b_falsified_nontrivial", "b8_anchors_all_found",
    "b8_syntax_all_ok",
]
FROZEN_EQ = {
    "strict_rsi": "NOT_ACHIEVED",
    "t8_verdict": "T8_HOLDS",
    "t8_overlap": [],
    "t8_rounds": 4,
    "g18_verdict": "G18_BOTH_FALSIFIED_TRIVIAL_PASS_CAUGHT",
    "g18_row_count": 36,
    "g18_nontrivial_fully_rows": 2,
    "g18_nontrivial_fully_false_rows": 34,
    "b8_status": "PATCH_CANDIDATE_VERIFIED_NOT_LANDED",
    "b8_landed": False,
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


def _recompute_t8(t8: dict) -> dict:
    fields = set(t8["psi_write_fields"])
    overlap = sorted(fields & set(t8["arch_status_fields"]))
    tr = t8["trace"]
    constant = (len({(x["m"], x["b"]) for x in tr}) == 1
                and len({x["cap"] for x in tr}) == 1
                and len({x["n_max"] for x in tr}) == 1
                and len({x["theta_bytes"] for x in tr}) == 1)
    return {
        "n_write_fields": len(fields), "overlap": overlap,
        "overlap_empty": not overlap,
        "capacity_constant": bool(constant),
        "rounds": len(tr),
        "all_c_true": all(x["c_predicates_all_true"] for x in tr),
        "n_max_increased": any(tr[i]["n_max"] > tr[0]["n_max"]
                               for i in range(1, len(tr))),
        "cap": tr[0]["cap"], "n_max": tr[0]["n_max"],
        "spec_support": (t8["spec_invariants"]["psi_domain_unchanged"] is True
                         and t8["spec_invariants"][
                             "theta_bytes_independent_of_L"] is True
                         and t8["spec_invariants"]["default_off"] is True),
    }


def _recompute_g18(g: dict) -> dict:
    rows = g["probe"]["rows"]
    train = ("linear_ls", "poly_ls")
    max_rows = []
    for key in ((4, 4), (4, 8), (8, 4), (8, 8)):
        rr = [r for r in rows if (r["m"], r["b"]) == key]
        max_rows.append(rr[-1])
    best = max(max(r["arms"][a]["exact_rate"] for a in train)
               for r in max_rows)
    decline = all(
        all(r2["arms"][a]["exact_rate"] <= r1["arms"][a]["exact_rate"] + 1e-9
            for r1, r2 in zip(
                [x for x in rows if (x["m"], x["b"]) == key],
                [x for x in rows if (x["m"], x["b"]) == key][1:]))
        for key in ((4, 4), (4, 8), (8, 4), (8, 8)) for a in train)
    nontriv = [r["arms"]["noisy_int_1lsb"]["fully_distinguishable"]
               for r in rows]
    trivial = all(r["half_lsb_is_trivial"] for r in rows)
    ideal = all(r["arms"]["ideal_int"]["fully_distinguishable"] is True
                for r in rows)
    return {
        "row_count": len(rows), "best_train_at_max": round(best, 6),
        "g18a_falsified": best < 0.5, "monotone_decline": bool(decline),
        "half_lsb_trivial_all": bool(trivial),
        "half_lsb_changed_rows": sum(1 for r in rows
                                     if r["half_lsb_states_changed"] > 0),
        "nontriv_true": sum(1 for x in nontriv if x is True),
        "nontriv_false": sum(1 for x in nontriv if x is False),
        "g18b_falsified": not all(x is True for x in nontriv),
        "ideal_all": bool(ideal),
        "hash_params": sorted({r["arms"]["hash_bucket"]["param_count"]
                               for r in rows}),
        "arms": g["probe"]["arms"],
    }


def _recompute_b8(c: dict) -> dict:
    return {
        "status": c["status"], "landed": c["landed"],
        "anchors": all(r["anchor_found"] for r in c["rows"]),
        "syntax": all(r["patched_syntax_ok"] for r in c["rows"]),
        "n_rows": len(c["rows"]),
        "not_a_mixer": c["not_a_mixer"],
        "registry_not_polluted": c["registry_not_polluted"],
        "symbols": c["registry_symbols_present"],
    }


def verify(path: Path) -> dict:
    try:
        rep = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return _reject(f"unreadable: {e}")
    if rep.get("format") != "R70_CHECK" or rep.get("version") != 1:
        return _reject("unknown format/version")
    if rep.get("strict_rsi") != "NOT_ACHIEVED":
        return _reject("strict_rsi missing/altered")
    if "零既有源码改动" not in rep.get("scope", ""):
        return _reject("scope clause removed")
    if "必要非充分" not in rep["g18"].get("ideal_int_note", ""):
        return _reject("T5 necessary-not-sufficient limitation removed")
    if "平凡通过" not in rep["g18"].get("half_lsb_trivial_note", ""):
        return _reject("trivial-pass finding hidden (S69)")
    if "不假测" not in rep["g18"].get("g19_note", ""):
        return _reject("G19 clarification flipped into measurement (S71)")
    if "≠ 已接线" not in rep["b8_patch"].get("limitation", ""):
        return _reject("B8 patch limitation removed (S70)")

    scopes = (rep, rep.get("relations", {}))
    for k in FROZEN_FALSE:
        for sc in scopes:
            if k in sc and sc[k] is not False:
                return _reject(f"claim {k} must stay False")
    for k in FROZEN_TRUE:
        for sc in scopes:
            if k in sc and sc[k] is not True:
                return _reject(f"claim {k} must stay True")

    payload = {"t8": rep["t8"], "g18": rep["g18"],
               "b8_patch": rep["b8_patch"], "relations": rep["relations"]}
    if rep.get("checksum") != _digest(payload):
        return _reject("checksum mismatch")

    r8, rg, rb = (_recompute_t8(rep["t8"]),
                  _recompute_g18(rep["g18"]),
                  _recompute_b8(rep["b8_patch"]))
    rel = rep.get("relations", {})
    checks = {
        "t8_verdict": "T8_HOLDS" if (r8["overlap_empty"]
                                     and r8["capacity_constant"]
                                     and not r8["n_max_increased"]) else "X",
        "t8_overlap_empty": r8["overlap_empty"],
        "t8_overlap": r8["overlap"],
        "t8_capacity_constant": r8["capacity_constant"],
        "t8_rounds": r8["rounds"],
        "t8_all_c_true": r8["all_c_true"],
        "t8c_falsified": not r8["n_max_increased"],
        "t8_spec_invariants_support": r8["spec_support"],
        "g18_row_count": rg["row_count"],
        "g18_verdict": ("G18_BOTH_FALSIFIED_TRIVIAL_PASS_CAUGHT"
                        if rg["g18a_falsified"] and rg["g18b_falsified"]
                        and rg["half_lsb_trivial_all"] else "X"),
        "g18a_falsified": rg["g18a_falsified"],
        "g18a_best_exact_rate_at_max_n": rg["best_train_at_max"],
        "g18_trainable_monotone_decline": rg["monotone_decline"],
        "g18b_falsified_nontrivial": rg["g18b_falsified"],
        "g18_half_lsb_trivial_all_rows": rg["half_lsb_trivial_all"],
        "g18_nontrivial_fully_rows": rg["nontriv_true"],
        "g18_nontrivial_fully_false_rows": rg["nontriv_false"],
        "g18_ideal_all_rows": rg["ideal_all"],
        "g18_cleared": False, "g19_cleared": False,
        "b8_status": rb["status"], "b8_landed": rb["landed"],
        "b8_anchors_all_found": rb["anchors"],
        "b8_syntax_all_ok": rb["syntax"],
        "b8_not_a_mixer": rb["not_a_mixer"],
        "b8_registry_not_polluted": rb["registry_not_polluted"],
        "strict_rsi": "NOT_ACHIEVED",
    }
    for k, v in checks.items():
        if k not in rel or rel[k] != v:
            return _reject(
                f"relation {k}: recomputed {v}, got {rel.get(k)}")
    for k, v in FROZEN_EQ.items():
        if k not in rel or rel[k] != v:
            return _reject(f"frozen relation {k}: expected {v}, got {rel.get(k)}")

    # ★ S68: T8 must NOT be flipped into "self-rewrite raises capacity".
    if r8["n_max_increased"] or rel.get(
            "self_rewrite_can_raise_capacity") is not False:
        return _reject("T8 flipped into capacity gain (S68)")
    if rel.get("theorem_r_unchanged") is not True:
        return _reject("theorem R registration removed (S68)")

    # ★ S69: the trivial pass MUST be registered, and the trainable arms'
    #   collapse must not be flipped into "nonlinear readout trainable".
    if not (rg["half_lsb_trivial_all"] and rg["half_lsb_changed_rows"] == 0
            and rg["g18b_falsified"] and rg["nontriv_false"] == 34):
        return _reject("G18 trivial pass / falsification hidden (S69)")
    if rel.get("nonlinear_readout_trainable") is not False:
        return _reject("least-squares collapse flipped into trainability (S69)")
    if rel.get("t5b_counterexample_overturned") is not False:
        return _reject("T5(b) counterexample flipped (S69/S64)")

    # ★ S70: patch candidate stays NOT landed.
    if rb["landed"] is not False or rel.get("registry_wired") is not False:
        return _reject("patch candidate flipped into landed wiring (S70)")

    # ★ S71: G19 remains unmeasured; no debt cleared by T8.
    for k in ("g8_cleared", "g13_cleared", "g16_cleared", "g17_cleared",
              "g18_cleared", "g19_cleared"):
        if rel.get(k) is not False:
            return _reject(f"debt {k} cleared by T8 (S71)")
    if rel.get("g19_cleared") is not False:
        return _reject("G19 clarification flipped into tightness result (S71)")

    # report-level derived fields must agree with independent recomputation
    # ★ V36's negative battery found THREE more blind spots: a
    #   self-consistently resigned report could overwrite t8.overlap,
    #   t8.proof, and g18.hash_bucket_note unnoticed.  Cross-check every
    #   report-level derived field against independent recomputation or
    #   an explicit semantic clause (same discipline as R69's 6 blind spots).
    derived = {
        "t8.psi_write_fields_count": (len(rep["t8"]["psi_write_fields"]),
                                      r8["n_write_fields"]),
        "t8.overlap": (rep["t8"]["overlap"], r8["overlap"]),
        "t8.overlap_empty": (rep["t8"]["overlap_empty"],
                             r8["overlap_empty"]),
        "t8.capacity_constant": (rep["t8"]["capacity_constant"],
                                 r8["capacity_constant"]),
        "t8.t8c_falsified": (rep["t8"]["t8c_falsified"],
                             not r8["n_max_increased"]),
        "t8.verdict": (rep["t8"]["verdict"], "T8_HOLDS"),
        "g18.probe.row_count": (rep["g18"]["probe"]["row_count"],
                                rg["row_count"]),
        "g18.g18a_falsified": (rep["g18"]["g18a_falsified"],
                               rg["g18a_falsified"]),
        "g18.g18a_best": (rep["g18"]["g18a_best_exact_rate_at_max_n"],
                          rg["best_train_at_max"]),
        "g18.nontriv_rows": (
            rep["g18"]["nontrivial_1lsb_fully_distinguishable_rows"],
            rg["nontriv_true"]),
        "g18.nontriv_false_rows": (
            rep["g18"]["nontrivial_1lsb_fully_false_rows"],
            rg["nontriv_false"]),
        "g18.verdict": (rep["g18"]["verdict"],
                        "G18_BOTH_FALSIFIED_TRIVIAL_PASS_CAUGHT"),
        "b8.status": (rep["b8_patch"]["status"], rb["status"]),
    }
    for k, (got, want) in derived.items():
        if got != want:
            return _reject(f"derived field {k}: got {got}, expected {want}")
    clauses = {
        "t8.proof": ("归纳" in rep["t8"]["proof"],
                     "induction proof removed (S68)"),
        "g18.hash_bucket_note": (
            "随 N 线性增长" in rep["g18"]["hash_bucket_note"],
            "hash external-resource note removed (S69)"),
        "g18.probe.noise_note": (
            "TRIVIAL" in rep["g18"]["probe"]["noise_note"].upper(),
            "probe-level trivial-pass note removed"),
        "g18.g18b_note": (
            "34/36" in rep["g18"]["nontrivial_1lsb_note"],
            "nontrivial stratification note removed (S69)"),
        "b8.verification": (
            "不写回真实仓库" in rep["b8_patch"]["verification"],
            "NOT-landed verification clause removed (S70)"),
    }
    for k, (ok, why) in clauses.items():
        if not ok:
            return _reject(f"clause {k}: {why}")

    return {
        "verdict": "ACCEPT",
        "reason": ("all relations independently recomputed from raw rows / "
                   "raw T8 trace / raw B8 patch rows; T8(c) falsification "
                   "registered, G18 trivial pass caught, S68-S71 gates hold"),
        "checker_loaded": False, "probe_loaded": False,
        "arch_module_loaded": False, "torch_imported": False,
        "recomputed": {"t8": r8, "g18": rg, "b8": rb},
    }


def main() -> int:
    if len(sys.argv) != 2:
        print(json.dumps(_reject("usage")))
        return 1
    print(json.dumps(verify(Path(sys.argv[1])), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
