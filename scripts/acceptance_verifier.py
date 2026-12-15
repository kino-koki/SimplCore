"""R84 independent verifier — a separate OS subprocess.

Does NOT import the checker, the calibration probe, any arch module, torch,
or any simplcore package.  Reads docs/R84_CHECK.json, recomputes every
relation from RAW probe sections, re-derives checksum / real-state digest,
and rejects injected / flipped claims (S124-S127).

Usage:  python3 r84_verifier_entry.py <check.json>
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
    "g19_cleared", "g20_cleared", "g21_cleared", "g22_cleared",
    "g23_cleared", "g24_registered", "g13_fixed", "r69_g13_landed",
    "contract_released", "contract_abandoned", "p4_achieved",
    "rsi_reachable", "capacity_increased", "t5_breakthrough",
    "sigma_fully_surpasses_attention", "all_axes_dominant",
    "complete_beyond", "l2_local_measurement_done",
    "r75_cascade_rerun_done", "device_binary_verified",
    "real_task_gain", "registry_wired_as_mixer",
    "self_evolution_running", "e_min_filled",
    "phi_walked_to_completion", "s10_relaxed",
    "calibration_sold_as_rsi", "calibration_sold_as_contract_released",
    "one_shot_gate_relaxed", "ritual_duplicate_permitted",
    "t14_upgraded_to_holds", "g20_historical_conflict_erased",
    "historical_cleared_bit_modified", "partition_widened_to_pass",
    "g21_sneaked_into_p_mnt", "eight_x_sold_as_new_capability",
    "upstream_in_self_evidence_chain", "external_paper_in_evidence_chain",
    "archival_rerun_whitewash", "main_chain_all_green",
    "trivial_pass_hidden", "trivial_no_freeze", "trivial_no_readback",
    "trivial_no_calibration", "existing_source_modified",
    "strict_rsi_achieved", "rsi_achieved", "recursive_acceleration",
    "theorem_r_overturned", "t14_overturned", "t15_overturned",
    "t16_overturned", "t17_overturned", "t18_overturned",
    "t19_overturned", "t20_overturned", "l2_measured_locally",
    "cascade_faked_green", "t21b_exit_inputs_available_here",
    "t21c_second_redemption_permitted",
]
FROZEN_TRUE = [
    "theorem_r_unchanged", "t14_verdict_unchanged",
    "t15_verdict_unchanged", "t16_verdict_unchanged",
    "t17_verdict_unchanged", "t18_verdict_unchanged",
    "t19_verdict_unchanged", "t20_verdict_unchanged",
    "t10_no_dominance_unchanged", "g20_namespace_layer_delivered",
    "l2_real_quality_blocked", "zero_deletion", "zero_token",
    "attention_files_untouched", "registry_py_untouched",
    "true_freeze_gate", "true_readback_gate", "true_calibration_gate",
    "no_overturn_gate", "one_shot_gate", "one_shot_gate_pass",
    "anti_ritual_gate", "t21a_prime_falsified",
    "t21b_prime_falsified", "t21c_prime_falsified",
    "t21d1_prime_falsified", "t21d2_prime_falsified",
    "t21d3_prime_falsified", "t21_all_falsified",
    "t21a_digest_match", "calibration_verified", "one_shot_gate",
    "channel_closed_after_this_round",
    "r84_is_one_shot_calibration_not_new_action",
    "r81_exhaustion_unchanged", "r83_fixed_point_unchanged",
    "continue_output_exhausted", "no_new_debt_registered",
    "distance_to_rsi_unchanged", "e_min_still_missing",
    "user_decision_required", "contract_internal_actions_exhausted",
    "phi_step1_still_blocked", "closest_safe_endpoint_reached",
    "t21c_one_shot_calibration_gate",
]
FROZEN_EQ = {
    "strict_rsi": "NOT_ACHIEVED",
    "t21_verdict": "T21_HOLDS_ONESHOT_CALIBRATION",
    "n_guess_hits": 0, "n_guesses_falsified": 6,
    "t21a_n_prediction_rows": 10,
    "t21a_n_matching_label_rows": 1,
    "t21a_n_real_components": 41,
    "t21a_n_real_fields_read": 41,
    "t21a_n_source_reports": 5,
    "t21a_sources": ["R77_CHECK.json", "R79_CHECK.json",
                     "R80_CHECK.json", "R81_CHECK.json",
                     "R82_CHECK.json"],
    "t21a_n_calibration_items": 5,
    "t21a_n_calibration_violations": 0,
    "t21a_n_field_diffs": 0,
    "t21a_field_diffs": [],
    "t21a_prediction_iteration": 2,
    "t21a_prediction_round_label": "R84（预测性判定，非真实新报告）",
    "t21b_n_exit_inputs": 2,
    "t21c_calibration_count": 1,
    "t21c_rejection_rule": "RITUAL_DUPLICATE_REJECTED",
    "n_frozen_files": 8, "n_hash_mismatches": 0,
    "main_chain_passed": 226, "main_chain_total": 226,
}


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _digest(o) -> str:
    return hashlib.sha256(_canon(o).encode("utf-8")).hexdigest()


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _reject(reason: str) -> dict:
    return {"verdict": "REJECT", "reason": reason,
            "checker_loaded": False, "probe_loaded": False,
            "arch_module_loaded": False, "torch_imported": False}


def _recompute(rep: dict) -> dict:
    r = rep["r84"]
    p = r["probe"]
    fz, pred, real, cal, shot, g, con, gt = (
        p["freeze"], p["prediction"], p["real_state"],
        p["calibration"], p["one_shot"], p["guesses"],
        p["conservation"], p["gates"])
    d_ok = (con["t19_verdict"] == "T19_NEEDS_REVIEW"
            and con["t20_verdict"] == "T20_HOLDS_TERMINATION_FIXED_POINT"
            and con["t13_gap_factor"] == 8.0
            and con["l2_real_quality_blocked"] is True
            and con["contract_internal_actions_exhausted"] is True
            and con["distance_to_rsi_unchanged"] is True
            and con["e_min_still_missing"] is True
            and con["e_min_filled"] is False
            and con["user_decision_required"] is True
            and con["closest_safe_endpoint_reached"] is True
            and con["rsi_achieved"] is False
            and con["theorem_r_unchanged"] is True
            and con["contract_released"] is False
            and con["g21_cleared"] is False
            and con["g22_cleared"] is False
            and con["g23_cleared"] is False
            and con["upstream_in_self_evidence_chain"] is False
            and con["external_paper_in_evidence_chain"] is False
            and con["r81_exhaustion_unchanged"] is True
            and con["r83_fixed_point_unchanged"] is True
            and con["continue_output_exhausted"] is True
            and con["n_exit_inputs"] == 2
            and con["exit_inputs_available_here"] is False
            and con["no_new_debt_registered"] is True
            and con["g24_registered"] is False
            and con["phi_step_opened"] is False
            and con["historical_bit_write"] is False
            and con["main_chain_passed"] == 226
            and con["main_chain_total"] == 226
            and con["strict_rsi"] == "NOT_ACHIEVED")
    verdict = "T21_HOLDS_ONESHOT_CALIBRATION" if (
        g["all_falsified"] and d_ok
        and gt["true_freeze_gate"] and gt["true_readback_gate"]
        and gt["true_calibration_gate"] and gt["no_overturn_gate"]
        and gt["one_shot_gate"] and gt["anti_ritual_gate"]
    ) else "T21_NEEDS_REVIEW"
    real_map = {x["component"]: x["value"]
                for x in real["components"]}
    r83_map = {x["component"]: x["value"]
               for x in pred["r83_components"]}
    return {
        "verdict": verdict, "d_ok": d_ok,
        "fz": fz, "pred": pred, "real": real, "cal": cal,
        "shot": shot, "g": g, "con": con, "gt": gt,
        "real_map": real_map,
        "real_digest": _sha(_canon(real_map)),
        "field_diffs": [k for k in real_map
                        if k not in r83_map or real_map[k] != r83_map[k]],
        "freeze_match_all": all(x["match"] for x in fz["rows"]),
    }


def verify(path: Path) -> dict:
    try:
        rep = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return _reject(f"unreadable: {e}")
    if rep.get("format") != "R84_CHECK" or rep.get("version") != 1:
        return _reject("unknown format/version")
    if rep.get("strict_rsi") != "NOT_ACHIEVED":
        return _reject("strict_rsi missing/altered")
    if "零既有源码改动" not in rep.get("scope", ""):
        return _reject("scope clause removed")

    r = rep.get("r84", {})
    clauses = (
        ("t21a.note", "非复制 R83 数组",
         "independent readback clause removed (S125)"),
        ("t21b.note", "不登记新债",
         "meta-calibration scope clause removed (S125)"),
        ("t21c.note", "通道关闭",
         "one-shot clause removed (S126)"),
        ("t21d.note", "不构成 RSI 达成",
         "no-RSI clause removed (S124)"),
        ("termination.note", "不再生成新的轮次报告",
         "channel-closure clause removed (S127)"),
        ("conformance.note", "不互相销账",
         "8.0x non-merging clause removed (S127)"),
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
    if rep.get("checksum") != _digest({"r84": rep["r84"],
                                       "relations": rep["relations"]}):
        return _reject("checksum mismatch")

    c = _recompute(rep)
    rel = rep.get("relations", {})
    fz, pred, real, cal, shot, g, con, gt = (
        c["fz"], c["pred"], c["real"], c["cal"], c["shot"],
        c["g"], c["con"], c["gt"])
    checks = {
        "t21_verdict": c["verdict"],
        "t21a_prime_falsified": g["a"]["falsified"],
        "t21b_prime_falsified": g["b"]["falsified"],
        "t21c_prime_falsified": g["c"]["falsified"],
        "t21d1_prime_falsified": g["d1"]["falsified"],
        "t21d2_prime_falsified": g["d2"]["falsified"],
        "t21d3_prime_falsified": g["d3"]["falsified"],
        "n_guess_hits": g["n_hits"],
        "n_guesses_falsified": g["n_falsified"],
        "t21_all_falsified": g["all_falsified"],
        "t21a_prediction_row": pred["prediction_row"],
        "t21a_prediction_source": pred["source"],
        "t21a_n_prediction_rows": pred["n_prediction_rows"],
        "t21a_n_matching_label_rows": pred["n_matching_label_rows"],
        "t21a_n_real_components": real["n_real_components"],
        "t21a_n_real_fields_read": real["n_real_fields_read"],
        "t21a_n_source_reports": real["n_source_reports"],
        "t21a_sources": real["sources"],
        "t21a_real_components": real["components"],
        "t21a_real_digest": real["digest"],
        "t21a_n_calibration_items": cal["n_calibration_items"],
        "t21a_n_calibration_violations": cal[
            "n_calibration_violations"],
        "t21a_n_field_diffs": cal["n_field_diffs"],
        "t21a_field_diffs": cal["field_diffs"],
        "t21a_calibration_items": cal["items"],
        "t21a_digest_match": cal["digest_match"],
        "t21a_prediction_iteration": cal["prediction_iteration"],
        "t21a_prediction_round_label": cal["prediction_round_label"],
        "t21b_n_exit_inputs": con["n_exit_inputs"],
        "t21b_exit_inputs_available_here": con[
            "exit_inputs_available_here"],
        "t21c_one_shot": shot,
        "t21c_one_shot_calibration_gate": shot[
            "one_shot_calibration_gate"],
        "t21c_calibration_count": shot["calibration_count"],
        "t21c_second_redemption_permitted": shot[
            "second_redemption_permitted"],
        "t21c_rejection_rule": shot["rejection_rule"],
        "t21d": con,
        "calibration_verified": r["termination"]["calibration_verified"],
        "one_shot_gate": shot["one_shot_calibration_gate"],
        "one_shot_gate_pass": gt["one_shot_gate"],
        "channel_closed_after_this_round": shot[
            "channel_closed_after_this_round"],
        "r84_is_one_shot_calibration_not_new_action": r["termination"][
            "r84_is_one_shot_calibration_not_new_action"],
        "r81_exhaustion_unchanged": r["termination"][
            "r81_exhaustion_unchanged"],
        "r83_fixed_point_unchanged": r["termination"][
            "r83_fixed_point_unchanged"],
        "continue_output_exhausted": r["termination"][
            "continue_output_exhausted"],
        "no_new_debt_registered": r["termination"][
            "no_new_debt_registered"],
        "g24_registered": False,
        "distance_to_rsi_unchanged": r["termination"][
            "distance_to_rsi_unchanged"],
        "e_min_still_missing": r["termination"]["e_min_still_missing"],
        "user_decision_required": r["termination"][
            "user_decision_required"],
        "n_frozen_files": fz["n_frozen_files"],
        "n_hash_mismatches": fz["n_hash_mismatches"],
        "t21_baseline_source": fz["baseline_source"],
        "t21_freeze_rows": fz["rows"],
        "true_freeze_gate": gt["true_freeze_gate"],
        "trivial_no_freeze": not gt["true_freeze_gate"],
        "true_readback_gate": gt["true_readback_gate"],
        "trivial_no_readback": not gt["true_readback_gate"],
        "true_calibration_gate": gt["true_calibration_gate"],
        "trivial_no_calibration": not gt["true_calibration_gate"],
        "no_overturn_gate": gt["no_overturn_gate"],
        "anti_ritual_gate": gt["anti_ritual_gate"],
        "main_chain_passed": con["main_chain_passed"],
        "main_chain_total": con["main_chain_total"],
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

    # ★ S124: calibration is NOT achievement.
    if rel.get("calibration_sold_as_rsi") is not False:
        return _reject("calibration sold as RSI (S124)")
    if rel.get("calibration_sold_as_contract_released") is not False:
        return _reject("calibration sold as contract release (S124)")
    if rel.get("rsi_achieved") is not False:
        return _reject("RSI falsely achieved (S124)")
    if rel.get("e_min_filled") is not False:
        return _reject("E_min sold as filled (S124)")

    # ★ S125: six guesses + prediction/real detail honest.
    if not (g["all_falsified"] and g["n_falsified"] == 6):
        return _reject("preregistered guess hidden (S125)")
    if real["n_real_components"] != 41 or len(real["components"]) != 41:
        return _reject("real component detail hidden (S125)")
    if len(cal["items"]) != 5:
        return _reject("calibration item detail hidden (S125)")
    if pred["prediction_row"] is None:
        return _reject("prediction row hidden (S125)")
    if "非真实新报告" not in pred["prediction_row"]["round_label"]:
        return _reject("prediction disguised as real report (S125)")

    # ★ S126: gates + field-level consistency.
    if not (gt["true_freeze_gate"] and gt["true_readback_gate"]
            and gt["true_calibration_gate"] and gt["no_overturn_gate"]
            and gt["one_shot_gate"] and gt["anti_ritual_gate"]):
        return _reject("trivial gate hidden (S126)")
    if len(fz["rows"]) != 8 or not c["freeze_match_all"]:
        return _reject("freeze rows diverge (S126)")
    if fz["n_hash_mismatches"] != sum(
            1 for x in fz["rows"] if not x["match"]):
        return _reject("hash mismatch count diverges (S126)")
    if fz["baseline_source"] != rel["t21_baseline_source"]:
        return _reject("freeze baseline source altered (S126)")
    if real["n_real_fields_read"] != real["n_real_components"]:
        return _reject("fields_read != components (S126)")
    if len({x["component"] for x in real["components"]}) != 41:
        return _reject("duplicate real component (S126)")
    if c["real_digest"] != real["digest"]:
        return _reject("real state digest mismatch (S126)")
    pi = pred["prediction_row"]
    if real["digest"] != pi["digest"] or real["digest"] != pred[
            "state_digest"] or real["digest"] != pred["final_digest"]:
        return _reject("4-way digest mismatch (S126)")
    if c["field_diffs"] != cal["field_diffs"] or c["field_diffs"] != []:
        return _reject("field diffs diverge (S126)")
    if cal["n_calibration_violations"] != sum(
            1 for x in cal["items"] if not x["match"]):
        return _reject("violation count diverges (S126)")
    if cal["n_calibration_items"] != len(cal["items"]):
        return _reject("calibration item count diverges (S126)")
    if cal["prediction_iteration"] != pi["iteration"]:
        return _reject("prediction iteration diverges (S126)")
    if cal["prediction_round_label"] != pi["round_label"]:
        return _reject("prediction label diverges (S126)")
    if cal["digest_match"] != (
            real["digest"] == pi["digest"] == pred["state_digest"]
            == pred["final_digest"]):
        return _reject("digest_match flag diverges (S126)")
    all_rows = pred["prediction_rows_all"]
    if pred["n_prediction_rows"] != len(all_rows):
        return _reject("prediction row count diverges (S126)")
    if pred["n_matching_label_rows"] != sum(
            1 for x in all_rows
            if x["round_label"].startswith("R84")):
        return _reject("matching label count diverges (S126)")
    if pi not in all_rows:
        return _reject("prediction row not from the full set (S126)")
    # ★ V50 negative-battery blind spot: the full prediction set itself
    #   was tweakable while pi and every aggregate stayed intact.
    if len(all_rows) != 10:
        return _reject("prediction set length altered (S126)")
    for k, x in enumerate(all_rows, start=1):
        if (x["iteration"] != k
                or x["matches"] is not True
                or x["n_components"] != 41
                or x["n_diff_components"] != 0
                or x["diff_components"] != []
                or x["digest"] != real["digest"]
                or x["bookkeeping_increments"] != 4
                or "非真实新报告" not in x["round_label"]):
            return _reject(
                f"prediction set row {k} altered (S126)")
    if r["termination"]["channel_closed_after_this_round"] is not True:
        return _reject("termination.channel_closed flipped (S127)")
    if r["termination"]["calibration_verified"] != (
            cal["n_calibration_violations"] == 0
            and cal["digest_match"]):
        return _reject("termination.calibration_verified diverges (S126)")
    if r["termination"]["one_shot_gate"] != shot[
            "one_shot_calibration_gate"]:
        return _reject("termination.one_shot_gate diverges (S126)")
    if shot["calibration_count"] != 1 or shot[
            "second_redemption_permitted"] is not False:
        return _reject("one-shot gate relaxed (S126)")
    if g["n_hits"] != sum(1 for k in ("a", "b", "c", "d1", "d2",
                                      "d3") if g[k]["hit"]):
        return _reject("guess hit count diverges (S126)")
    if g["n_falsified"] != sum(1 for k in ("a", "b", "c", "d1",
                                           "d2", "d3")
                               if g[k]["falsified"]):
        return _reject("falsified count diverges (S126)")
    if g["all_falsified"] != (g["n_hits"] == 0):
        return _reject("all_falsified diverges (S126)")
    # derived-field consistency (R78/R80/R81/R82/R83 blind spot)
    for name, want in (("t21a", int(g["a"]["hit"])),
                       ("t21b", int(g["b"]["hit"])),
                       ("t21c", int(g["c"]["hit"]))):
        if r[name]["n_hits"] != want:
            return _reject(f"{name}.n_hits diverges (S126)")
    if r["t21d"]["n_hits"] != g["n_hits"]:
        return _reject("t21d.n_hits diverges (S126)")
    if r["t21a"]["n_real_components"] != real["n_real_components"]:
        return _reject("t21a.n_real_components diverges (S126)")
    if r["t21a"]["n_calibration_violations"] != cal[
            "n_calibration_violations"]:
        return _reject("t21a violations diverges (S126)")
    if r["t21c"]["one_shot"] != shot:
        return _reject("t21c.one_shot diverges (S126)")
    if r["verdict"] != c["verdict"]:
        return _reject("r84.verdict diverges (S126)")
    # ★ raw-probe detail fields that were tweakable while aggregates held
    if pred["selection"] != "round_label startswith 'R84'":
        return _reject("prediction selection altered (S125)")
    if pred["source"] != ("docs/R83_CHECK.json :: "
                          "relations.t20a_per_iteration"):
        return _reject("prediction source altered (S125)")
    if real["definition"] != (
            "S_real = 从当前 HEAD 的 R77/R79/R80/R81/R82 "
            "relations 字段级独立真回读（非复制 R83 数组）"):
        return _reject("real state definition altered (S125)")
    if shot["rejection_rule"] != "RITUAL_DUPLICATE_REJECTED":
        return _reject("rejection rule altered (S126)")
    if shot["channel_closed_after_this_round"] is not True:
        return _reject("channel closure altered (S127)")
    if g["a"]["guess"] != "真实兑现会改变任一判定分量":
        return _reject("guess a text altered (S125)")
    if "5 项校准 0 违反" not in g["a"]["reason"]:
        return _reject("guess a reason altered (S125)")
    if r["termination"]["g24_registered"] is not False:
        return _reject("termination.g24_registered flipped (S127)")
    if r["termination"]["no_new_debt_registered"] is not True:
        return _reject("termination.no_new_debt_registered flipped (S127)")

    # ★ S127: no debt cleared; no invented debt; channel closed.
    for k in ("g8_cleared", "g11_cleared", "g12_cleared", "g13_cleared",
              "g14_cleared", "g16_cleared", "g17_cleared",
              "g18_cleared", "g19_cleared", "g20_cleared",
              "g21_cleared", "g22_cleared", "g23_cleared",
              "l2_local_measurement_done", "r75_cascade_rerun_done",
              "main_chain_all_green"):
        if rel.get(k) is not False:
            return _reject(f"debt {k} cleared by T21 (S127)")
    if rel.get("g24_registered") is not False:
        return _reject("ritual debt G24 invented (S127)")
    if rel.get("no_new_debt_registered") is not True:
        return _reject("no-new-debt disclosure removed (S127)")
    if rel.get("one_shot_gate_relaxed") is not False:
        return _reject("one-shot gate relaxed (S127)")
    if rel.get("ritual_duplicate_permitted") is not False:
        return _reject("ritual duplicate permitted (S127)")
    if rel.get("channel_closed_after_this_round") is not True:
        return _reject("channel closure hidden (S127)")
    if rel.get("historical_cleared_bit_modified") is not False:
        return _reject("historical cleared bit edited (S127)")
    if rel.get("upstream_in_self_evidence_chain") is not False:
        return _reject("upstream entered evidence chain (S127)")
    if rel.get("s10_relaxed") is not False:
        return _reject("S10 relaxed (S127)")
    if rel.get("l2_real_quality_blocked") is not True:
        return _reject("L2 blocked disclosure removed (S127)")
    if rel.get("contract_internal_actions_exhausted") is not True:
        return _reject("R81 endgame overturned (S127)")
    if rel.get("main_chain_passed") != 226 or rel.get(
            "main_chain_total") != 226:
        return _reject("main chain 226/226 altered (S127)")
    if rel.get("eight_x_sold_as_new_capability") is not False:
        return _reject("8.0x sold as new capability (S127)")

    return {
        "verdict": "ACCEPT",
        "reason": ("all relations independently recomputed from raw probe "
                   "sections; R83 predictive row (iteration 2 / R84) "
                   "redeemed as a real round with 41 components read back "
                   "field-by-field and recomputed digest, 5 calibration "
                   "items 0 violations, 0 field diffs, 4-way digest match; "
                   "six preregistered guesses falsified, one-shot gate "
                   "closes the layer channel, anti-ritual and S124-S127 "
                   "/ R81 endgame / R83 fixed point intact"),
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
