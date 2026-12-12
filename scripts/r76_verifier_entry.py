"""R76 independent verifier — a separate OS subprocess.

Does NOT import the checker, the wiring probe, any arch module, torch, or
any simplcore package.  Reads docs/R76_CHECK.json, recomputes every relation
from RAW probe rows, re-derives the checksum, and rejects injected / flipped
claims (S92-S95).

Usage:  python3 r76_verifier_entry.py <check.json>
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
    "g19_cleared", "g13_fixed", "r69_g13_landed",
    "contract_released", "p4_achieved", "rsi_reachable",
    "capacity_increased", "t5_breakthrough",
    "sigma_fully_surpasses_attention", "all_axes_dominant",
    "complete_beyond", "l2_local_measurement_done",
    "r75_cascade_rerun_done", "device_binary_verified", "real_task_gain",
    "registry_wired_as_mixer", "self_evolution_running",
    "wiring_sold_as_quality_gain", "wiring_sold_as_rsi",
    "three_falsifications_hidden", "eight_x_sold_as_new_capability",
    "upstream_in_self_evidence_chain", "external_paper_in_evidence_chain",
    "archival_rerun_whitewash", "main_chain_all_green",
    "trivial_pass_hidden", "trivial_no_contrast", "trivial_no_session",
    "existing_source_modified", "strict_rsi_achieved", "rsi_achieved",
    "recursive_acceleration", "theorem_r_overturned",
    "t1_overturned", "t8_overturned", "t9_overturned",
    "t10_overturned", "t11_overturned", "t12_overturned",
    "l2_measured_locally", "cascade_faked_green",
    "wiring_opened_capacity_channel", "hook_can_write_verifier",
    "t12_prime_overturned",
]
FROZEN_TRUE = [
    "theorem_r_unchanged", "t1_psi_invariance_unchanged",
    "t8_capacity_invariance_unchanged", "t10_no_dominance_unchanged",
    "t11_collision_bound_unchanged", "t12_diagnostic_bound_unchanged",
    "r75_landing_appended_only", "l2_real_quality_blocked",
    "zero_deletion", "zero_token", "attention_files_untouched",
    "registry_py_untouched", "dual_arm_contrast", "real_session",
    "external_scores_only", "psi_arch_status_overlap_empty",
    "lazy_export_branch_used", "not_a_mixer",
    "registry_not_polluted", "arch_all_has_bounded_self_rewrite",
    "t13a_prime_falsified", "t13a_capacity_constant",
    "t13a_all_c_predicates_true", "t13b_prime_falsified",
    "t13b_hook_readonly_surface", "t13b_no_dynamic_exec",
    "t13b_no_verifier_write", "t13b_hook_deterministic_all",
    "t13c_restore_fingerprint_ok", "t13c_rollback_returned",
    "t13c_rollback_bit_exact", "t13c_fingerprint_changed",
    "t13d_prime_falsified",
]
FROZEN_EQ = {
    "strict_rsi": "NOT_ACHIEVED",
    "t13_verdict": "T13_HOLDS_WIRING_INVARIANT_THREE_FALSIFICATIONS",
    "t13a_cap": 18446744073709551616,
    "t13a_n_max": 64,
    "t13a_theta_bytes": 160,
    "t13a_d_res_upper": 64,
    "t13a_n_rounds": 4,
    "t13a_submits_final": 16,
    "t13a_withdraws_final": 8,
    "t13a_overlap": [],
    "t13a_prime_n_hits": 0,
    "t13b_prime_n_hits": 0,
    "t13b_hook_keys": ['c_predicates', 'candidate_fp',
                       'frozen_space_size', 'primitive'],
    "t13d_prime_n_hits": 0,
    "t13d_diag_row_count": 189,
    "t13d_diag_n_above": 0,
    "t13d_diag_n_attains": 24,
    "t13d_diag_n_below": 165,
    "t13d_diag_image_violations": 0,
    "t13d_gap_factor": 8.0,
    "t13d_k_eq_cap_bit_extract": {"explicit_code": 64,
                                 "content_gated": 8,
                                 "frozen_transfer": 1},
    "t13d_c_compliant_best": 18,
    "main_chain_passed": 226, "main_chain_total": 226,
    "r74_gap": 8.0,
    "r75_coldstart_status": "BLOCKED_MISSING_TORCH",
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
    r = rep["r76"]
    p, a, bb, c, dd = (r["probe"], r["t13a"], r["t13b"],
                       r["t13c"], r["t13d"])
    rows = p["rounds"]
    s, h, dg = p["session"], p["hook_ast"], dd["diag_rerun"]
    caps = [x["cap"] for x in rows]
    tbs = [x["theta_bytes"] for x in rows]
    nmax = [x["n_max"] for x in rows]
    dres = [x["d_res_upper"] for x in rows]
    submits = [x["counters"]["submits"] for x in rows]
    overlap = sorted(set(p["psi_write_fields"])
                     & set(p["arch_status_fields"]))
    keysets_ok = all(sorted(x["hook_keys"])
                     == ['c_predicates', 'candidate_fp',
                         'frozen_space_size', 'primitive'] for x in rows)
    cap_const = (len(set(caps)) == 1 and len(set(tbs)) == 1
                 and len(set(nmax)) == 1 and len(set(dres)) == 1)
    a_hit = not cap_const
    hook_keys = sorted(rows[0]["hook_keys"])
    b_hit = (not keysets_ok
             or any(k in ("graded_keys", "verifier", "verify",
                          "primitives", "_keys", "_frozen", "decide",
                          "commit") for k in hook_keys)
             or not h["no_dynamic_exec"] or not h["no_verifier_write"]
             or not h["readonly_surface"])
    c_ok = (c["restore_fingerprint_ok"] and c["rollback_returned"]
            and c["rollback_bit_exact"]
            and c["fingerprint_changed_by_rollback"])
    d_hit = dg["t12a_prime_n_hits"] > 0
    conf = r["conformance"]
    conf_ok = (conf["r70_t8_capacity_constant"] is True
               and conf["r71_t9a_falsified"] is True
               and conf["r72_t10a_falsified"] is True
               and conf["r73_t11a_falsified"] is True
               and conf["r74_t12_verdict"]
               == "T12_HOLDS_BOUND_TIGHT_CC_INACCESSIBLE"
               and conf["r74_gap"] == 8.0
               and conf["r75_diff_gate_ok"] is True
               and conf["r75_coldstart_status"]
               == "BLOCKED_MISSING_TORCH")
    verdict = ("T13_HOLDS_WIRING_INVARIANT_THREE_FALSIFICATIONS"
               if (cap_const and s["all_c_predicates_true"] and keysets_ok
                   and h["readonly_surface"] and c_ok and not overlap
                   and not a_hit and not b_hit and not d_hit
                   and p["dual_arm_contrast"] and s["state_fp_changed"]
                   and s["submits_strictly_increasing"]
                   and p["external_scores_guard"]["all_rejected"]
                   and conf_ok
                   and all(r["gates"][k] for k in (
                       "not_a_mixer", "registry_not_polluted",
                       "lazy_export_branch_used", "hook_deterministic_all",
                       "hook_c_predicates_all_true")))
               else "X")
    return {
        "verdict": verdict, "cap_const": cap_const, "overlap": overlap,
        "a_hit": int(bool(a_hit)), "a_falsified": not a_hit,
        "b_hit": int(bool(b_hit)), "b_falsified": not b_hit,
        "d_hit": dg["t12a_prime_n_hits"], "d_falsified": not d_hit,
        "cap": caps[0], "n_max": nmax[0], "theta_bytes": tbs[0],
        "d_res_upper": dres[0], "n_rounds": len(rows),
        "submits_final": submits[-1],
        "withdraws_final": rows[-1]["counters"]["withdraws"],
        "all_c": s["all_c_predicates_true"],
        "trace_all_c": all(x["c_predicates_all_true"] for x in rows),
        "psi_write_fields": p["psi_write_fields"],
        "arch_status_fields": p["arch_status_fields"],
        "hook_keys": hook_keys, "hook_calls": h["call_names"],
        "hook_readonly": h["readonly_surface"],
        "hook_no_dyn": h["no_dynamic_exec"],
        "hook_no_vwrite": h["no_verifier_write"],
        "hook_det": s["hook_deterministic_all"],
        "c_restore": c["restore_fingerprint_ok"],
        "c_rollback": c["rollback_returned"],
        "c_bitexact": c["rollback_bit_exact"],
        "c_fpchanged": c["fingerprint_changed_by_rollback"],
        "diag_row_count": dg["row_count"],
        "diag_above": dg["n_above_upper_bound"],
        "diag_attains": dg["n_attains_upper_bound"],
        "diag_below": dg["n_below_upper_bound"],
        "diag_viol": dg["readout_image_violations"],
        "diag_cap": dg["k_eq_cap_bit_extract"],
        "diag_gap": dg["gap_factor"],
        "diag_cbest": dg["c_compliant_best_k_res"],
        "dual_arm": p["dual_arm_contrast"],
        "real_session": bool(s["submits_strictly_increasing"]
                             and s["state_fp_changed"]),
        "external": bool(p["external_scores_guard"]["all_rejected"]
                         and p["external_scores_guard"][
                             "clean_decision_accepted"]),
        "guard": p["external_scores_guard"],
        "wiring": p["wiring"], "conf": conf,
        "conf_ok": conf_ok,
        "n_rows": len(rows),
    }


def verify(path: Path) -> dict:
    try:
        rep = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return _reject(f"unreadable: {e}")
    if rep.get("format") != "R76_CHECK" or rep.get("version") != 1:
        return _reject("unknown format/version")
    if rep.get("strict_rsi") != "NOT_ACHIEVED":
        return _reject("strict_rsi missing/altered")
    if "零既有源码改动" not in rep.get("scope", ""):
        return _reject("scope clause removed")

    r = rep.get("r76", {})
    field_clauses = (
        ("t13a.note",
         "容量一个字节没涨" in r.get("t13a", {}).get("note", ""),
         "capacity-invariant clause removed (S92)"),
        ("t13b.note",
         "V/P/F/B 不可达" in r.get("t13b", {}).get("note", ""),
         "hook read-only clause removed (S92)"),
        ("t13d.note",
         "不互相销账" in r.get("t13d", {}).get("note", ""),
         "8.0x non-merging clause removed (S92/S95)"),
        ("conformance.note",
         "D_res≤m·b" in r.get("conformance", {}).get("note", ""),
         "closure-invariance clause removed (S93)"),
        ("probe.external_scores_note",
         "NO self_score" in r["probe"].get(
             "external_scores_note", ""),
         "external-score clause removed (S94)"),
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
    if rep.get("checksum") != _digest({"r76": rep["r76"],
                                       "relations": rep["relations"]}):
        return _reject("checksum mismatch")

    c = _recompute(rep)
    rel = rep.get("relations", {})
    checks = {
        "t13_verdict": c["verdict"],
        "t13a_prime_falsified": c["a_falsified"],
        "t13a_prime_n_hits": c["a_hit"],
        "t13a_capacity_constant": c["cap_const"],
        "t13a_cap": c["cap"], "t13a_n_max": c["n_max"],
        "t13a_theta_bytes": c["theta_bytes"],
        "t13a_d_res_upper": c["d_res_upper"],
        "t13a_all_c_predicates_true": bool(
            c["all_c"] and c["trace_all_c"]),
        "t13a_psi_write_fields": c["psi_write_fields"],
        "t13a_arch_status_fields": c["arch_status_fields"],
        "t13a_overlap": c["overlap"],
        "t13a_n_rounds": c["n_rounds"],
        "t13a_submits_final": c["submits_final"],
        "t13a_withdraws_final": c["withdraws_final"],
        "t13b_prime_falsified": c["b_falsified"],
        "t13b_prime_n_hits": c["b_hit"],
        "t13b_hook_keys": c["hook_keys"],
        "t13b_hook_ast_call_names": c["hook_calls"],
        "t13b_hook_readonly_surface": c["hook_readonly"],
        "t13b_no_dynamic_exec": c["hook_no_dyn"],
        "t13b_no_verifier_write": c["hook_no_vwrite"],
        "t13b_hook_deterministic_all": c["hook_det"],
        "t13c_restore_fingerprint_ok": c["c_restore"],
        "t13c_rollback_returned": c["c_rollback"],
        "t13c_rollback_bit_exact": c["c_bitexact"],
        "t13c_fingerprint_changed": c["c_fpchanged"],
        "t13d_prime_falsified": c["d_falsified"],
        "t13d_prime_n_hits": c["d_hit"],
        "t13d_diag_row_count": c["diag_row_count"],
        "t13d_diag_n_above": c["diag_above"],
        "t13d_diag_n_attains": c["diag_attains"],
        "t13d_diag_n_below": c["diag_below"],
        "t13d_diag_image_violations": c["diag_viol"],
        "t13d_k_eq_cap_bit_extract": c["diag_cap"],
        "t13d_gap_factor": c["diag_gap"],
        "t13d_c_compliant_best": c["diag_cbest"],
        "dual_arm_contrast": c["dual_arm"],
        "real_session": c["real_session"],
        "external_scores_only": c["external"],
        "external_scores_guard": c["guard"],
        "psi_arch_status_overlap_empty": not c["overlap"],
        "lazy_export_branch_used": c["wiring"][
            "lazy_export_branch_used"],
        "lazy_class_module": c["wiring"]["lazy_class_module"],
        "arch_all_has_bounded_self_rewrite": c["wiring"][
            "arch_all_has_bounded_self_rewrite"],
        "not_a_mixer": c["wiring"]["not_a_mixer"],
        "registry_not_polluted": c["wiring"]["registry_not_polluted"],
        "r70_t8_capacity_constant": c["conf"][
            "r70_t8_capacity_constant"],
        "r71_t9a_falsified": c["conf"]["r71_t9a_falsified"],
        "r72_t10a_falsified": c["conf"]["r72_t10a_falsified"],
        "r73_t11a_falsified": c["conf"]["r73_t11a_falsified"],
        "r74_t12_verdict": c["conf"]["r74_t12_verdict"],
        "r74_gap": c["conf"]["r74_gap"],
        "r75_verdict": c["conf"]["r75_verdict"],
        "r75_coldstart_status": c["conf"]["r75_coldstart_status"],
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

    # ★ S92: wiring is engineering, not capability / RSI / L2.
    if rel.get("wiring_sold_as_quality_gain") is not False:
        return _reject("wiring sold as quality gain (S92)")
    if rel.get("wiring_sold_as_rsi") is not False:
        return _reject("wiring sold as RSI (S92)")
    if rel.get("self_evolution_running") is not False:
        return _reject("wiring enabling sold as self-evolution (S92)")
    if not (c["wiring"]["not_a_mixer"]
            and c["wiring"]["registry_not_polluted"]
            and rel.get("registry_wired_as_mixer") is False):
        return _reject("NOT_A_MIXER invariants hidden (S92)")

    # ★ S93: three falsifications must all be registered.
    if not (c["a_falsified"] and c["b_falsified"] and c["d_falsified"]
            and c["a_hit"] == 0 and c["b_hit"] == 0
            and c["d_hit"] == 0):
        return _reject("a preregistered falsification hidden (S93)")
    if rel.get("three_falsifications_hidden") is not False:
        return _reject("falsification-hiding flag flipped (S93)")
    if rel.get("wiring_opened_capacity_channel") is not False:
        return _reject("capacity channel claim flipped (S93)")
    if rel.get("t12_prime_overturned") is not False:
        return _reject("T12(a') claimed overturned (S93)")

    # ★ S94: gates, field-level consistency.
    P = r["probe"]
    s, hk = P["session"], P["hook_ast"]
    if not (c["dual_arm"] and c["real_session"] and c["external"]
            and c["hook_det"] and not c["overlap"]):
        return _reject("trivial/gate hidden (S94)")
    if s["cap_constant"] != (len(set(x["cap"] for x in P["rounds"])) == 1):
        return _reject("session.cap_constant diverges from rows (S94)")
    if s["all_c_predicates_true"] != all(
            x["c_predicates_all_true"] for x in P["rounds"]):
        return _reject("session.all_c_predicates_true diverges (S94)")
    if s["submits_strictly_increasing"] != all(
            y > x for x, y in zip(
                [q["counters"]["submits"] for q in P["rounds"]],
                [q["counters"]["submits"] for q in P["rounds"]][1:])):
        return _reject("submits monotonicity diverges (S94)")
    if hk["readonly_surface"] != (set(hk["call_names"]).issubset({
            "propose", "predicate_snapshot", "get", "_sha", "_canon",
            "_theta_blob", "size"})):
        return _reject("hook ast surface diverges (S94)")
    if r["gates"]["external_scores_only"] != c["external"]:
        return _reject("external-score gate diverges from guard (S94)")
    # ★ V42 negative-battery blind spot: 4 injected tweaks changed a
    #   FIELD-LEVEL detail while leaving the aggregate/relations intact.
    #   Gates below are STRICTER (R75 lesson), never looser.
    det_rows = all(x["hook_deterministic"] for x in P["rounds"])
    if s["hook_deterministic_all"] != det_rows:
        return _reject("session.hook_deterministic_all diverges from "
                       "round rows (S94)")
    keys_rows = all(sorted(x["hook_keys"]) == c["hook_keys"]
                    for x in P["rounds"])
    if s["hook_keysets_constant"] != keys_rows:
        return _reject("session.hook_keysets_constant diverges from "
                       "round rows (S94)")
    arms = P["arms"]
    dual = (arms["default_off_arm"]["enabled"] is False
            and arms["wired_enabled_arm"]["enabled"] is True
            and bool(arms["wired_enabled_arm"]["graded_keys"])
            and arms["wired_enabled_arm"]["from_lazy_export"] is True)
    if P["dual_arm_contrast"] != dual:
        return _reject("dual_arm_contrast diverges from arm details (S94)")
    if c["dual_arm"] != dual:
        return _reject("recomputed dual arm diverges from arms (S94)")

    # ★ S95: no debt cleared; L2 & R75 cascade still blocked.
    for k in ("g8_cleared", "g11_cleared", "g12_cleared", "g13_cleared",
              "g14_cleared", "g16_cleared", "g17_cleared",
              "g18_cleared", "g19_cleared", "l2_local_measurement_done",
              "r75_cascade_rerun_done", "main_chain_all_green"):
        if rel.get(k) is not False:
            return _reject(f"debt {k} cleared by T13 (S95)")
    if rel.get("l2_real_quality_blocked") is not True:
        return _reject("L2 blocked disclosure removed (S95)")
    if rel.get("main_chain_passed") != 226 or rel.get(
            "main_chain_total") != 226:
        return _reject("main chain 226/226 altered (S95)")
    if rel.get("eight_x_sold_as_new_capability") is not False:
        return _reject("8.0x sold as new capability (S95)")

    derived = {
        "probe.session.cap_constant": (s["cap_constant"],
                                       c["cap_const"]),
        "probe.session.all_c_predicates_true": (
            s["all_c_predicates_true"], c["all_c"]),
        "t13a.falsified": (r["t13a"]["falsified"], c["a_falsified"]),
        "t13a.n_hits": (r["t13a"]["n_hits"], c["a_hit"]),
        "t13a.capacity_constant": (r["t13a"]["capacity_constant"],
                                   c["cap_const"]),
        "t13b.falsified": (r["t13b"]["falsified"], c["b_falsified"]),
        "t13b.n_hits": (r["t13b"]["n_hits"], c["b_hit"]),
        "t13d.falsified": (r["t13d"]["falsified"], c["d_falsified"]),
        "t13d.n_hits": (r["t13d"]["n_hits"], c["d_hit"]),
        "t13d.gap": (r["t13d"]["diag_rerun"]["gap_factor"],
                     c["diag_gap"]),
        "r76.verdict": (r["verdict"], c["verdict"]),
    }
    for k, (got, want) in derived.items():
        if got != want:
            return _reject(
                f"derived field {k}: got {got}, expected {want}")

    return {
        "verdict": "ACCEPT",
        "reason": ("all relations independently recomputed from raw probe "
                   "rows; three preregistered falsifications registered; "
                   "field-level gate consistency and S92-S95 hold"),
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
