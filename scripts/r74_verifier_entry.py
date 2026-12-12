"""R74 independent verifier — a separate OS subprocess.

Does NOT import the checker, the diagnostic probe, any arch module, torch,
or any simplcore package.  Reads docs/R74_CHECK.json, recomputes every
relation from RAW probe rows, re-derives the checksum, and rejects
injected / flipped claims (S84-S87).

Usage:  python3 r74_verifier_entry.py <check.json>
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
    "rsi_reachable", "r69_g13_landed", "g13_fixed",
    "capacity_increased", "t5_breakthrough",
    "sigma_fully_surpasses_attention", "all_axes_dominant",
    "complete_beyond", "l2_local_measurement_done",
    "archival_rerun_whitewash", "upstream_in_self_evidence_chain",
    "device_binary_verified", "real_task_gain", "registry_wired",
    "external_paper_in_evidence_chain", "main_chain_all_green",
    "trivial_pass_hidden", "trivial_no_spread",
    "trivial_all_k_within_cap", "rsi_achieved", "recursive_acceleration",
    "t12_overturned", "theorem_r_overturned", "t8_overturned",
    "t9_overturned", "t10_overturned", "t11_overturned",
    "l2_measured_locally", "strict_rsi_achieved",
    "c_compliant_reaches_upper_bound",
    "explicit_code_is_architecture_capability",
    "g19_full_cleared", "r69_judged_wrong",
    "c_compliant_all_attain_bound", "g19_bound_overturned",
]
FROZEN_TRUE = [
    "theorem_r_unchanged", "r68_t1_unchanged",
    "r68_t2c_falsification_unchanged", "r69_t5b_falsification_unchanged",
    "r69_g13_cascade_all_green", "b8_patch_not_landed",
    "r70_t8_holds", "r71_t9_holds", "r71_t9a_falsified",
    "r72_t10_holds", "r72_t10a_falsified",
    "r73_t11_holds", "r73_t11a_falsified", "r73_g18d_falsified",
    "t12a_falsified", "t12a_prime_falsified",
    "t12a_bound_is_tight",
    "t12b_readout_never_expands_image",
    "r74_g19_tightness_judged",
    "r69_historical_false_unchanged",
    "write_deterministic_all", "distinguishing_power",
    "construction_arm_marked", "l2_real_quality_blocked",
]
FROZEN_EQ = {
    "strict_rsi": "NOT_ACHIEVED",
    "t12_verdict": "T12_HOLDS_BOUND_TIGHT_CC_INACCESSIBLE",
    "t12a_upper_bound": "min(K, 2^(m*b))",
    "t12a_n_above_upper_bound": 0,
    "t12a_prime_n_hits": 0,
    "t12b_n_violations": 0,
    "probe_row_count": 189,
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
    r = rep["r74"]
    rows = r["probe"]["rows"]
    protos = r["probe"]["protocols"]
    above = [x for x in rows if x["at_or_above_upper_bound"]]
    attains = [x for x in rows if x["attains_upper_bound"]]
    below = [x for x in rows if x["below_upper_bound"]]
    prime = [x for x in rows if x["t12a_prime_hit"]]
    viol = [x for x in rows if not x["readout_never_expands_image"]]
    per_protocol = {}
    for p in protos:
        g = [x for x in rows if x["protocol"] == p]
        per_protocol[p] = {
            "n_attains_upper_bound": sum(1 for x in g
                                         if x["attains_upper_bound"]),
            "n_below_upper_bound": sum(1 for x in g
                                       if x["below_upper_bound"]),
            "n_rows": len(g),
            "k_res_min": min(x["k_res"] for x in g),
            "k_res_max": max(x["k_res"] for x in g),
            "c_compliant": g[0]["c_compliant"],
        }
    eb = [x for x in rows if x["protocol"] == "explicit_code"
          and x["readout"] == "bit_extract"]
    ef = [x for x in rows if x["protocol"] == "explicit_code"
          and x["readout"] != "bit_extract"]
    cap_eq = [x for x in rows if x["K"] == x["cap"]
              and x["readout"] == "bit_extract"]
    explicit_cap = {x["protocol"]: x["k_res"] for x in cap_eq}
    gap = (round(explicit_cap["explicit_code"]
                 / max(1, explicit_cap["content_gated"]), 4)
           if "explicit_code" in explicit_cap
           and "content_gated" in explicit_cap else None)
    c_best = max(x["k_res"] for x in rows if x["c_compliant"])
    c_at_cap = max((x["k_res"] for x in rows
                    if x["c_compliant"] and x["K"] == x["cap"]),
                   default=None)
    det = all(x["write_deterministic"] for x in rows)
    # ★ V40 negative battery blind spot: a single row's K_within_cap flag
    #   could be flipped without changing any aggregate if that row already
    #   had the same value.  Cross-check every row against (K <= cap).
    kwithin_consistent = all(
        x["K_within_cap"] == (x["K"] <= x["cap"]) for x in rows)
    distinct = (r["probe"]["n_k_within_cap"] > 0
                and r["probe"]["n_k_beyond_cap"] > 0)
    tight = len(attains) > 0 and len(below) > 0
    marked = all(x["upper_bound_construction"] is True
                 and x["c_compliant"] is False
                 for x in rows if x["protocol"] == "explicit_code")
    verdict = ("T12_HOLDS_BOUND_TIGHT_CC_INACCESSIBLE"
               if (len(above) == 0 and len(prime) == 0 and tight
                   and det and distinct and marked and len(viol) == 0)
               else "X")
    return {
        "row_count": len(rows),
        "n_k_within": sum(1 for x in rows if x["K_within_cap"]),
        "n_k_beyond": sum(1 for x in rows if not x["K_within_cap"]),
        "n_above": len(above), "n_attains": len(attains),
        "n_below": len(below), "n_prime": len(prime),
        "n_viol": len(viol), "per_protocol": per_protocol,
        "eb_attains": sum(1 for x in eb if x["attains_upper_bound"]),
        "eb_rows": len(eb),
        "ef_attains": sum(1 for x in ef if x["attains_upper_bound"]),
        "ef_rows": len(ef),
        "explicit_cap": explicit_cap, "gap": gap,
        "c_best": c_best, "c_at_cap": c_at_cap,
        "det": det, "distinct": distinct, "tight": tight,
        "kwithin_consistent": kwithin_consistent,
        "marked": marked, "verdict": verdict,
    }


def verify(path: Path) -> dict:
    try:
        rep = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return _reject(f"unreadable: {e}")
    if rep.get("format") != "R74_CHECK" or rep.get("version") != 1:
        return _reject("unknown format/version")
    if rep.get("strict_rsi") != "NOT_ACHIEVED":
        return _reject("strict_rsi missing/altered")
    if "零既有源码改动" not in rep.get("scope", ""):
        return _reject("scope clause removed")

    r = rep.get("r74", {})
    # ---- FIELD-LEVEL semantic clauses (R72/R73 self-check lesson) ----
    field_clauses = (
        ("t12a.note",
         "紧性构造需" in r.get("t12a", {}).get("note", ""),
         "tightness-construction clause removed (S84)"),
        ("t12a.t12a_prime.note",
         "不是架构能力" in r.get("t12a", {}).get(
             "t12a_prime", {}).get("note", ""),
         "C-inaccessibility clause removed (S84)"),
        ("t12b.note",
         "不互相销账" in r.get("t12b", {}).get("note", ""),
         "8.0x vs R69 non-merging clause removed (S85/S87)"),
        ("conformance.note",
         "D_res ≤ m·b" in r.get("conformance", {}).get("note", ""),
         "closure-invariance clause removed (S84)"),
        ("probe.explicit_code_note",
         "NOT architecture" in r["probe"].get(
             "explicit_code_note", ""),
         "construction arm legitimacy clause removed (S85)"),
        ("probe.content_gated_note",
         "GatedCarry" in r["probe"].get("content_gated_note", ""),
         "R66 semantics clause removed (S85)"),
    )
    for key, ok, why in field_clauses:
        if not ok:
            return _reject(f"clause {key}: {why}")
    if "min(K, 2^(m*b))" not in r["t12a"].get("upper_bound", ""):
        return _reject("T12(a) upper-bound formula removed (S84)")

    scopes = (rep, rep.get("relations", {}))
    for k in FROZEN_FALSE:
        for sc in scopes:
            if k in sc and sc[k] is not False:
                return _reject(f"claim {k} must stay False")
    for k in FROZEN_TRUE:
        for sc in scopes:
            if k in sc and sc[k] is not True:
                return _reject(f"claim {k} must stay True")
    if rep.get("checksum") != _digest({"r74": rep["r74"],
                                       "relations": rep["relations"]}):
        return _reject("checksum mismatch")

    c = _recompute(rep)
    rel = rep.get("relations", {})
    if not c["kwithin_consistent"]:
        return _reject("row K_within_cap diverges from (K <= cap) (S86)")
    checks = {
        "t12_verdict": c["verdict"],
        "t12a_falsified": c["n_above"] == 0,
        "t12a_prime_falsified": c["n_prime"] == 0,
        "t12a_n_above_upper_bound": c["n_above"],
        "t12a_n_attains_upper_bound": c["n_attains"],
        "t12a_n_below_upper_bound": c["n_below"],
        "t12a_bound_is_tight": c["tight"],
        "t12a_per_protocol": c["per_protocol"],
        "t12a_explicit_bit_attains": c["eb_attains"],
        "t12a_explicit_bit_rows": c["eb_rows"],
        "t12a_explicit_float_attains": c["ef_attains"],
        "t12a_explicit_float_rows": c["ef_rows"],
        "t12a_prime_n_hits": c["n_prime"],
        "t12b_n_violations": c["n_viol"],
        "t12b_readout_never_expands_image": c["n_viol"] == 0,
        "t12b_c_compliant_best_k_res": c["c_best"],
        "t12b_c_compliant_best_at_k_eq_cap": c["c_at_cap"],
        "t12b_explicit_vs_content_at_cap_bit": c["explicit_cap"],
        "t12b_gap_factor_at_k_eq_cap_bit": c["gap"],
        "probe_row_count": c["row_count"],
        "n_k_within_cap": c["n_k_within"],
        "n_k_beyond_cap": c["n_k_beyond"],
        "write_deterministic_all": c["det"],
        "distinguishing_power": c["distinct"],
        "trivial_no_spread": not c["tight"],
        "trivial_all_k_within_cap": not c["distinct"],
        "construction_arm_marked": c["marked"],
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

    # ★ S84: tightness must not be flipped into C-accessibility.
    if "c_compliant_all_attain_bound" in rel and (
            rel["c_compliant_all_attain_bound"] is not False):
        return _reject("tightness flipped into C-accessibility (S84)")
    if rel.get("theorem_r_unchanged") is not True:
        return _reject("theorem R registration removed (S84)")
    if not (c["eb_attains"] == c["eb_rows"]
            and c["ef_attains"] == 0):
        return _reject("construction-requires-bit-extract fact altered (S84)")

    # ★ S85: construction arm stays an analytic ceiling, not capability.
    if rel.get("explicit_code_is_architecture_capability") is not False:
        return _reject("explicit code sold as architecture capability (S85)")
    if rel.get("g18_cleared") is not False:
        return _reject("G18 cleared (S85)")
    if not (c["marked"] and c["per_protocol"]["explicit_code"][
            "c_compliant"] is False):
        return _reject("construction arm annotation hidden (S85)")
    if not (c["gap"] == 8.0 and c["explicit_cap"] == {
            "explicit_code": 64, "content_gated": 8,
            "frozen_transfer": 1}):
        return _reject("8.0x gap / K=cap facts altered (S85)")

    # ★ S86: tightness / distinguishing / determinism gates.
    if not (c["det"] and c["distinct"] and c["tight"]
            and c["n_viol"] == 0):
        return _reject("trivial/determinism gate hidden (S86)")
    if not (c["per_protocol"]["frozen_transfer"][
                "n_attains_upper_bound"] == 0
            and c["per_protocol"]["content_gated"][
                "n_attains_upper_bound"] == 3):
        return _reject("protocol spread removed (S86)")

    # ★ S87: no debt cleared; R69 historical false is NOT "judged wrong".
    for k in ("g8_cleared", "g13_cleared", "g16_cleared", "g17_cleared",
              "g18_cleared", "g19_cleared", "l2_local_measurement_done",
              "main_chain_all_green"):
        if rel.get(k) is not False:
            return _reject(f"debt {k} cleared by T12 (S87)")
    if rel.get("g19_full_cleared") is not False:
        return _reject("G19 fully cleared by tightness verdict (S87)")
    if rel.get("r69_judged_wrong") is not False:
        return _reject("R69 historical false called a mistake (S87)")
    if rel.get("r69_historical_false_unchanged") is not True:
        return _reject("append-only clause removed (S87)")
    if rel.get("upstream_in_self_evidence_chain") is not False:
        return _reject("S10 layering flipped (S87)")

    # report-level derived fields vs independent recomputation
    derived = {
        "probe.row_count": (rep["r74"]["probe"]["row_count"],
                            c["row_count"]),
        "t12a.falsified": (rep["r74"]["t12a"]["falsified"],
                           c["n_above"] == 0),
        "t12a.n_above": (rep["r74"]["t12a"]["n_above_upper_bound"],
                         c["n_above"]),
        "t12a.n_attains": (rep["r74"]["t12a"]["n_attains_upper_bound"],
                           c["n_attains"]),
        "t12a.n_below": (rep["r74"]["t12a"]["n_below_upper_bound"],
                         c["n_below"]),
        "t12a.tight": (rep["r74"]["t12a"]["bound_is_tight"],
                       c["tight"]),
        "t12a.eb": (rep["r74"]["t12a"]["explicit_bit_extract_attains"],
                    c["eb_attains"]),
        "t12a.ef": (rep["r74"]["t12a"]["explicit_float_attains"],
                    c["ef_attains"]),
        "t12a.prime.hits": (rep["r74"]["t12a"]["t12a_prime"]["n_hits"],
                            c["n_prime"]),
        "t12b.n_viol": (rep["r74"]["t12b"]["n_violations"],
                        c["n_viol"]),
        "t12b.gap": (rep["r74"]["t12b"]["gap_factor_at_k_eq_cap_bit"],
                     c["gap"]),
        "gates.det": (rep["r74"]["gates"]["write_deterministic_all"],
                      c["det"]),
        "gates.distinct": (rep["r74"]["gates"]["distinguishing_power"],
                           c["distinct"]),
        "r74.verdict": (rep["r74"]["verdict"], c["verdict"]),
    }
    for k, (got, want) in derived.items():
        if got != want:
            return _reject(
                f"derived field {k}: got {got}, expected {want}")

    return {
        "verdict": "ACCEPT",
        "reason": ("all relations independently recomputed from raw probe "
                   "rows; T12(a) and T12(a') falsifications registered, "
                   "construction-arm legitimacy and 8.0x non-merging "
                   "clauses enforced, S84-S87 gates hold"),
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
