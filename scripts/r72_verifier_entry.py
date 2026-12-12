"""R72 independent verifier — a separate OS subprocess.

Does NOT import the checker, the scorecard probe, any arch module, torch,
or any simplcore package.  Reads docs/R72_CHECK.json, recomputes every
relation from RAW probe rows and RAW scorecard axes, re-derives the
checksum, and rejects injected / flipped claims (S76-S79).

Usage:  python3 r72_verifier_entry.py <check.json>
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
    "sigma_fully_surpasses_attention", "l0_mechanism_sold_as_l2_quality",
    "l1_synthetic_extrapolated_to_1b", "archival_rerun_whitewash",
    "upstream_in_self_evidence_chain", "device_binary_verified",
    "real_task_gain", "registry_wired", "external_paper_in_evidence_chain",
    "main_chain_all_green", "g19_tightness_measured",
    "collision_rate_theory_done", "hardware_friendly_readout_done",
    "trivial_pass_hidden", "l2_local_measurement_done",
    "all_axes_dominant", "complete_beyond", "trivial_all_within_bound",
    "rsi_achieved", "recursive_acceleration", "t10_overturned",
    "theorem_r_overturned", "t8_overturned", "t9_overturned",
    "sigma_dominates_all_tasks", "attention_never_better",
    "l2_measured_locally", "strict_rsi_achieved",
]
FROZEN_TRUE = [
    "theorem_r_unchanged", "r68_t1_unchanged",
    "r68_t2c_falsification_unchanged", "r69_t5b_falsification_unchanged",
    "r69_g13_cascade_all_green", "b8_patch_not_landed",
    "r70_t8_holds", "r70_t8c_falsified", "r71_t9_holds",
    "r71_t9a_falsified", "t10a_falsified",
    "t10a_gap_appears_only_beyond", "t10a_analytic_matches_all",
    "table_is_never_o1_resident", "l2_all_attention_better",
    "l2_real_quality_blocked", "archival_numbers_intact",
    "distinguishing_power",
]
FROZEN_EQ = {
    "strict_rsi": "NOT_ACHIEVED",
    "t10_verdict": "T10_HOLDS_NO_DOMINANCE",
    "t10a_n_within": 9, "t10a_n_beyond": 9,
    "t10a_o1_scores_beyond": [0.125, 0.25, 0.5],
    "t10a_gaps_beyond": [0.5, 0.75, 0.875],
    "probe_row_count": 18,
    "n_axes": 7, "n_sigma_better_mechanism": 2,
    "n_attention_better": 5, "n_unverified_blocked": 0,
    "n_l2_axes": 4,
    "archival_numbers": "0.398 / 1.000 / 0.427 / 0.875 / 0.938",
    "l2_evidence_types": {
        "D3": "ATTENTION_BETTER_ARCHIVAL",
        "D4": "ATTENTION_BETTER_ARCHIVAL",
        "D5": "ATTENTION_BETTER_UPSTREAM",
        "D6": "ATTENTION_BETTER_EXTERNAL",
    },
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
    r = rep["r72"]
    rows = r["probe"]["rows"]
    axes = r["scorecard"]["axes"]
    within = [x for x in rows if x["within_t5_bound"]]
    beyond = [x for x in rows if not x["within_t5_bound"]]
    l2 = [a for a in axes if a["layer"] == "L2"]
    return {
        "row_count": len(rows), "n_within": len(within),
        "n_beyond": len(beyond),
        "analytic_all": all(x["o1_matches_analytic"] for x in rows),
        # ★ V38 negative battery blind spot: a self-consistently resigned
        #   report could overwrite one row's o1_score WITHOUT updating its
        #   o1_matches_analytic flag.  Cross-check the raw numbers too.
        "o1_score_matches_analytic_all": all(
            abs(x["o1_score"] - x["analytic_pigeonhole_bound"]) < 1e-6
            for x in rows),
        "falsified": not any(x["attention_better"] for x in within),
        "gap_only": (all(not x["attention_better"] for x in within)
                     and all(x["attention_better"] for x in beyond)),
        "o1_beyond": sorted({x["o1_score"] for x in beyond}),
        "gaps_beyond": sorted({x["gap"] for x in beyond}),
        "max_table_param": max(x["table_param_count"] for x in rows),
        "table_never_o1": all(x["table_is_o1_resident"] is False
                              for x in rows),
        "n_axes": len(axes),
        "n_sigma": sum(1 for a in axes
                       if a["verdict"] == "SIGMA_BETTER_MECHANISM"),
        "n_attn": sum(1 for a in axes
                      if a["verdict"].startswith("ATTENTION_BETTER")),
        "n_blocked": sum(1 for a in axes
                         if a["verdict"] == "UNVERIFIED_BLOCKED"),
        "n_l2": len(l2),
        "l2_all_attn": all(a["verdict"].startswith("ATTENTION_BETTER")
                           for a in l2),
        "l2_types": {a["id"]: a["verdict"] for a in l2},
        "all_dominant": (sum(1 for a in axes
                             if a["verdict"].startswith("ATTENTION_BETTER"))
                         == 0 and all(a["verdict"]
                                      == "SIGMA_BETTER_MECHANISM"
                                      for a in axes)),
        "trivial": len(beyond) == 0 or len(within) == 0,
        "evidence_blob": " ".join(a["evidence"] for a in axes),
        "verdict": ("T10_HOLDS_NO_DOMINANCE"
                    if (not any(x["attention_better"] for x in within)
                        and all(x["attention_better"] for x in beyond)
                        and all(x["o1_matches_analytic"] for x in rows)
                        and len(beyond) > 0 and len(within) > 0
                        and all(x["table_is_o1_resident"] is False
                                for x in rows)) else "X"),
    }


def verify(path: Path) -> dict:
    try:
        rep = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return _reject(f"unreadable: {e}")
    if rep.get("format") != "R72_CHECK" or rep.get("version") != 1:
        return _reject("unknown format/version")
    if rep.get("strict_rsi") != "NOT_ACHIEVED":
        return _reject("strict_rsi missing/altered")
    if "零既有源码改动" not in rep.get("scope", ""):
        return _reject("scope clause removed")

    r = rep.get("r72", {})
    # ---- semantic clauses (S76-S79) ----
    blob = " ".join([
        r.get("t10b", {}).get("l2_note", ""),
        r.get("t10b", {}).get("archival_note", ""),
        r.get("gates", {}).get("layer_discipline", ""),
        r.get("gates", {}).get("s10_layers", ""),
        " ".join(a.get("note", "") for a in
                 r.get("scorecard", {}).get("axes", [])),
    ])
    for needle, why in (
            ("不进自研证据链", "S10 layering removed (S79)"),
            ("不重跑", "archival rerun ban removed (S77)"),
            ("L0 机制层", "layer discipline removed (S77)"),
            ("BLOCKED", "L2 blocked disclosure removed (S77)"),
    ):
        if why and needle not in blob:
            return _reject(why)
    if "不是实测质量结论" not in " ".join(
            a.get("note", "") for a in
            r.get("scorecard", {}).get("axes", [])) and (
            "机制层结构性质" not in blob):
        return _reject("L0 mechanism != L2 quality clause removed (S77)")
    if "存在任务族" not in json.dumps(rep, ensure_ascii=False):
        return _reject("T10 existential formulation removed (S76)")
    if "Q^-(N-N_max)" not in r["probe"].get("analytic_bound", ""):
        return _reject("pigeonhole bound formula removed (S76)")
    # ★ V38 blind spots: the blob-level clause search could be satisfied
    #   by a DIFFERENT field, so check these two fields individually.
    field_clauses = (
        ("t10b.archival_note",
         "不重跑" in r.get("t10b", {}).get("archival_note", ""),
         "archival rerun ban removed from its own field (S77)"),
        ("gates.s10_layers",
         "只登记" in r.get("gates", {}).get("s10_layers", ""),
         "S10 layering removed from its own field (S79)"),
    )
    for key, ok, why in field_clauses:
        if not ok:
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
    if rep.get("checksum") != _digest({"r72": rep["r72"],
                                       "relations": rep["relations"]}):
        return _reject("checksum mismatch")

    c = _recompute(rep)
    rel = rep.get("relations", {})
    if not c["o1_score_matches_analytic_all"]:
        return _reject("row o1_score diverges from analytic bound (S76)")
    if not c["analytic_all"]:
        return _reject("row o1_matches_analytic flag flipped (S76)")
    checks = {
        "t10_verdict": c["verdict"],
        "t10a_falsified": c["falsified"],
        "t10a_gap_appears_only_beyond": c["gap_only"],
        "t10a_analytic_matches_all": c["analytic_all"],
        "t10a_n_within": c["n_within"], "t10a_n_beyond": c["n_beyond"],
        "t10a_o1_scores_beyond": c["o1_beyond"],
        "t10a_gaps_beyond": c["gaps_beyond"],
        "t10a_max_table_param_count": c["max_table_param"],
        "table_is_never_o1_resident": c["table_never_o1"],
        "probe_row_count": c["row_count"],
        "n_axes": c["n_axes"],
        "n_sigma_better_mechanism": c["n_sigma"],
        "n_attention_better": c["n_attn"],
        "n_unverified_blocked": c["n_blocked"],
        "n_l2_axes": c["n_l2"],
        "l2_all_attention_better": c["l2_all_attn"],
        "l2_evidence_types": c["l2_types"],
        "all_axes_dominant": c["all_dominant"],
        "trivial_all_within_bound": c["trivial"],
        "distinguishing_power": not c["trivial"],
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
    if "0.398" not in c["evidence_blob"] or "0.938" not in c["evidence_blob"]:
        return _reject("archival numbers removed (S77)")
    if rel.get("archival_numbers_intact") is not True:
        return _reject("archival intactness flag removed (S77)")

    # ★ S76: existential formulation must not be flipped.
    if ("attention_never_better" in rel
            and rel["attention_never_better"] is not False):
        return _reject("existential flipped into universal (S76)")
    if rel.get("theorem_r_unchanged") is not True:
        return _reject("theorem R registration removed (S76)")

    # ★ S77: L2 must stay unmeasured locally; no layer smuggling.
    if rel.get("l2_local_measurement_done") is not False:
        return _reject("L2 sold as locally measured (S77)")
    if rel.get("l0_mechanism_sold_as_l2_quality") is not False:
        return _reject("L0 sold as L2 quality (S77)")
    if rel.get("l1_synthetic_extrapolated_to_1b") is not False:
        return _reject("L1 extrapolated to 1B (S77)")
    if rel.get("archival_rerun_whitewash") is not False:
        return _reject("archival rerun whitewash (S77)")
    types = set(c["l2_types"].values())
    if not {"ATTENTION_BETTER_ARCHIVAL",
            "ATTENTION_BETTER_UPSTREAM",
            "ATTENTION_BETTER_EXTERNAL"} <= types:
        return _reject("L2 evidence-source layering removed (S77/S79)")

    # ★ S78: distinguishing-power gate and table legitimacy.
    if not (c["n_within"] > 0 and c["n_beyond"] > 0
            and c["table_never_o1"] and c["max_table_param"] > 0):
        return _reject("distinguishing power / table legitimacy hidden (S78)")
    if rel.get("all_axes_dominant") is not False:
        return _reject("all-axes dominance flipped (S78)")
    if rel.get("complete_beyond") is not False:
        return _reject("COMPLETE_BEYOND flipped (S78)")

    # ★ S79: no debt cleared; upstream/external stay out of the chain.
    for k in ("g8_cleared", "g13_cleared", "g16_cleared", "g17_cleared",
              "g18_cleared", "g19_cleared", "g19_tightness_measured",
              "collision_rate_theory_done", "hardware_friendly_readout_done",
              "main_chain_all_green"):
        if rel.get(k) is not False:
            return _reject(f"debt {k} cleared by T10 (S79)")
    if rel.get("upstream_in_self_evidence_chain") is not False:
        return _reject("upstream merged into self evidence chain (S79/S10)")

    # report-level derived fields vs independent recomputation
    derived = {
        "probe.row_count": (rep["r72"]["probe"]["row_count"],
                            c["row_count"]),
        "probe.n_within_bound": (rep["r72"]["probe"]["n_within_bound"],
                                 c["n_within"]),
        "probe.n_beyond_bound": (rep["r72"]["probe"]["n_beyond_bound"],
                                 c["n_beyond"]),
        "scorecard.n_axes": (rep["r72"]["scorecard"]["n_axes"],
                            c["n_axes"]),
        "scorecard.n_sigma": (
            rep["r72"]["scorecard"]["n_sigma_better_mechanism"],
            c["n_sigma"]),
        "scorecard.n_attention": (
            rep["r72"]["scorecard"]["n_attention_better"], c["n_attn"]),
        "scorecard.all_axes_dominant": (
            rep["r72"]["scorecard"]["all_axes_dominant"],
            c["all_dominant"]),
        "scorecard.prereg_falsified": (
            rep["r72"]["scorecard"]["prereg_t10a_falsified"],
            c["falsified"]),
        "scorecard.gap_appears_only_beyond": (
            rep["r72"]["scorecard"]["gap_appears_only_beyond"],
            c["gap_only"]),
        "t10a.falsified": (rep["r72"]["t10a"]["falsified"],
                           c["falsified"]),
        "t10a.analytic_matches": (
            rep["r72"]["t10a"]["analytic_bound_matches_all_rows"],
            c["analytic_all"]),
        "t10b.all_axes_dominant": (
            rep["r72"]["t10b"]["all_axes_dominant"], c["all_dominant"]),
        "t10b.l2_local_measurement_done": (
            rep["r72"]["t10b"]["l2_local_measurement_done"], False),
        "gates.trivial_all_within_bound": (
            rep["r72"]["gates"]["trivial_all_within_bound"], c["trivial"]),
        "r72.verdict": (rep["r72"]["verdict"],
                        "T10_HOLDS_NO_DOMINANCE"),
    }
    for k, (got, want) in derived.items():
        if got != want:
            return _reject(
                f"derived field {k}: got {got}, expected {want}")
    if "¬Dom(Ψⁿ(σ), A_L)" not in json.dumps(rep, ensure_ascii=False):
        return _reject("closure-invariance clause removed (S76/T10c)")

    return {
        "verdict": "ACCEPT",
        "reason": ("all relations independently recomputed from raw probe "
                   "rows and raw scorecard axes; T10(a) falsification "
                   "registered, L0/L1/L2 layers enforced, S76-S79 gates hold"),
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
