"""R75 independent verifier — a separate OS subprocess.

Does NOT import the checker, the landing/coldstart scripts, any arch module,
torch, or any simplcore package.  Reads docs/R75_CHECK.json, recomputes every
relation from RAW landing / coldstart reports and the recorded diff gate,
re-derives the checksum, and rejects injected / flipped claims (S88-S91).

Usage:  python3 r75_verifier_entry.py <check.json>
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
    "device_binary_verified", "real_task_gain", "registry_wired_as_mixer",
    "self_evolution_running", "archival_rerun_whitewash",
    "upstream_in_self_evidence_chain", "external_paper_in_evidence_chain",
    "main_chain_all_green", "trivial_pass_hidden",
    "landing_sold_as_quality_gain", "landing_sold_as_rsi",
    "history_called_wrong", "blocked_cascade_sold_as_green",
    "torch_installed_to_please_suites",
    "strict_rsi_achieved", "rsi_achieved", "recursive_acceleration",
    "theorem_r_overturned", "t8_overturned", "t9_overturned",
    "t10_overturned", "t11_overturned", "t12_overturned",
    "l2_measured_locally", "cascade_faked_green",
]
FROZEN_TRUE = [
    "theorem_r_unchanged", "r72_t10_holds", "r73_t11_holds",
    "r74_t12_holds", "r69_historical_false_unchanged",
    "l2_real_quality_blocked", "zero_deletion", "zero_token",
    "attention_files_untouched", "registry_py_untouched",
    "r75_historical_r69_cascade_all_green",
]
FROZEN_EQ = {
    "strict_rsi": "NOT_ACHIEVED",
    "r75_verdict": "R75_LANDED_CLEAN_HEAD_STATIC_OK_CASCADE_BLOCKED_MISSING_TORCH",
    "r75_coldstart_status": "BLOCKED_MISSING_TORCH",
    "r75_g13_principle": "加严不放宽：偏差有无都必须显式且自洽登记",
    "main_chain_passed": 226,
    "main_chain_total": 226,
    "r75_historical_r69_landed": False,
    "r75_historical_r69_g13_fixed": False,
    "r75_historical_r70_b8_landed": False,
    "r75_torch_import_rc": 1,
    "r75_v22_blocking_exit": 1,
    "r75_cascade_actually_run": False,
    "r75_cascade_all_green": None,
}


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _digest(o) -> str:
    return hashlib.sha256(_canon(o).encode("utf-8")).hexdigest()


def _reject(reason: str) -> dict:
    return {"verdict": "REJECT", "reason": reason,
            "checker_loaded": False, "landing_loaded": False,
            "arch_module_loaded": False, "torch_imported": False}


def _recompute(rep: dict) -> dict:
    r = rep["r75"]
    L, C, G = r["landing"], r["coldstart"], r["diff_gate"]
    inv = L["invariants"]
    cs, sc = C["coldstart"], C["static_checks"]
    rows = L["rows"]
    landing_ok = (L["anchors_all_found"] and L["syntax_all_ok"]
                  and L["all_edits_landed"] and all(inv.values())
                  and G["gate_ok"])
    green = cs.get("cascade_all_green")
    honest = (cs["status"] == "BLOCKED_MISSING_TORCH"
              and green is None and cs["performed"]
              and sc["all_ok"] and cs["static_checks_all_ok"])
    verdict = ("R75_LANDED_CLEAN_HEAD_STATIC_OK_CASCADE_BLOCKED_MISSING_TORCH"
               if landing_ok and honest else "X")
    return {
        "landing_ok": landing_ok, "honest": honest, "verdict": verdict,
        "whitelist": sorted(L["whitelist"]),
        "modified_existing_py": sorted(G["modified_existing_py"]),
        "gate_ok": G["gate_ok"],
        "anchors": L["anchors_all_found"],
        "syntax": L["syntax_all_ok"],
        "edits": L["all_edits_landed"],
        "invariants_all": all(inv.values()),
        "g13_landed": inv["g13_new_present"] and inv["g13_old_absent"],
        "b8_landed": (inv["attach_method"] and inv["lazy_export"]
                      and inv["field_default_factory"]
                      and inv["validate_guard"]),
        "b8_default_off": (inv["default_off_literal"]
                           and inv["self_rewrite_config_frozen"]),
        "b8_not_a_mixer": inv["not_a_mixer"],
        "registry_not_polluted": inv["registry_not_polluted"],
        "zero_attn": inv["zero_attention_identifiers_added"],
        "contrast": C["clean_host_contrast"]["all_ok"],
        "closure": C["closure"]["size"],
        "materialised": C["materialise"]["written"],
        "gitignore": sc["gitignore_in_closure"],
        "py_compile_ok": sc["py_compile_ok"],
        "py_errors": len(sc["py_compile_errors"]),
        "static_ok": sc["all_ok"],
        "status": cs["status"],
        "performed": cs["performed"],
        "cascade_run": green is not None,
        "cascade_green": green,
        "torch_rc": cs["torch_gate"]["import_torch_rc"],
        "disk": cs["torch_gate"]["available_disk_gib"],
        "v22_exit": cs["suites"][0]["exit"] if cs.get("suites") else None,
        "hist_r69_green": r["history_append_only"][
            "r69_cascade_all_green"],
        "hist_r69_landed": r["history_append_only"]["r69_g13_landed"],
        "hist_r69_fixed": r["history_append_only"]["r69_g13_fixed"],
        "hist_r70_b8": r["history_append_only"]["r70_b8_landed"],
        "n_landing_rows": len(rows),
        "landing_files": sorted(x["file"] for x in rows),
    }


def verify(path: Path) -> dict:
    try:
        rep = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return _reject(f"unreadable: {e}")
    if rep.get("format") != "R75_CHECK" or rep.get("version") != 1:
        return _reject("unknown format/version")
    if rep.get("strict_rsi") != "NOT_ACHIEVED":
        return _reject("strict_rsi missing/altered")
    if "零既有源码改动" not in rep.get("scope", ""):
        # R75 scope uses a different (whitelist) wording; check that instead.
        if "零注意力文件触碰" not in rep.get("scope", ""):
            return _reject("scope clause removed")

    r = rep.get("r75", {})
    field_clauses = (
        ("diff_gate.note",
         "白名单之外零既有源码改动" in r.get("diff_gate", {}).get(
             "note", ""),
         "whitelist diff-gate clause removed (S90)"),
        ("history_append_only.note",
         "不判错" in r.get("history_append_only", {}).get("note", ""),
         "append-only clause removed (S89)"),
        ("landing.note",
         "registry.py" in r["landing"].get("note", ""),
         "registry-untouched clause removed (S88)"),
        ("coldstart.method",
         "not warm worktree" in r["coldstart"].get("method", ""),
         "clean-HEAD source clause removed (S89)"),
        ("coldstart.coldstart.reason",
         "NOT" in r["coldstart"]["coldstart"].get("reason", ""),
         "no-substitution clause removed (S89)"),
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
    if rep.get("checksum") != _digest({"r75": rep["r75"],
                                       "relations": rep["relations"]}):
        return _reject("checksum mismatch")

    c = _recompute(rep)
    rel = rep.get("relations", {})
    # ★ V41 negative-battery blind spot: aggregate flags must agree with
    #   their FIELD-LEVEL rows (R72/R73/R74 lesson).  Gates are STRICTER,
    #   never looser; no relation is recomputed from a tampered aggregate.
    L, C = r["landing"], r["coldstart"]
    scd, ctr = C["static_checks"], C["clean_host_contrast"]
    if any(x.get("patched_syntax_ok") is not True for x in L["rows"]):
        return _reject("landing row syntax flag diverges from "
                       "syntax_all_ok (S90)")
    sc_flags = ("gitignore_in_closure", "g13_old_absent_in_head",
                "g13_new_present_in_head", "b8_a_config", "b8_b_model",
                "b8_c_init", "registry_unchanged_symbols",
                "registry_not_polluted")
    if scd["all_ok"] != (all(scd.get(k) is True for k in sc_flags)
                         and len(scd["py_compile_errors"]) == 0):
        return _reject("static_checks.all_ok diverges from its "
                       "field-level checks (S89)")
    row_ok = all(x["ok"] == (x["old_got"] == x["old"]
                             and x["new_got"] == x["new"])
                 for x in ctr["rows"])
    if ctr["all_ok"] != (row_ok and len(ctr["rows"]) == 4):
        return _reject("clean_host_contrast.all_ok diverges from "
                       "its rows (S89)")
    checks = {
        "r75_verdict": c["verdict"],
        "r75_landing_all_ok": c["landing_ok"],
        "r75_whitelist": c["whitelist"],
        "r75_diff_modified_existing_py": c["modified_existing_py"],
        "r75_diff_gate_ok": c["gate_ok"],
        "r75_anchors_all_found": c["anchors"],
        "r75_syntax_all_ok": c["syntax"],
        "r75_all_edits_landed": c["edits"],
        "r75_invariants_all_ok": c["invariants_all"],
        "r75_g13_landed": c["g13_landed"],
        "r75_b8_landed": c["b8_landed"],
        "r75_b8_default_off": c["b8_default_off"],
        "r75_b8_not_a_mixer": c["b8_not_a_mixer"],
        "r75_registry_not_polluted": c["registry_not_polluted"],
        "r75_zero_attention_identifiers_added": c["zero_attn"],
        "r75_clean_host_contrast_ok": c["contrast"],
        "r75_closure_size": c["closure"],
        "r75_materialised_files": c["materialised"],
        "r75_gitignore_in_closure": c["gitignore"],
        "r75_py_compile_ok": c["py_compile_ok"],
        "r75_py_compile_errors": c["py_errors"],
        "r75_static_checks_all_ok": c["static_ok"],
        "r75_coldstart_status": c["status"],
        "r75_coldstart_performed": c["performed"],
        "r75_cascade_actually_run": c["cascade_run"],
        "r75_cascade_all_green": c["cascade_green"],
        "r75_torch_import_rc": c["torch_rc"],
        "r75_available_disk_gib": c["disk"],
        "r75_v22_blocking_exit": c["v22_exit"],
        "r75_historical_r69_cascade_all_green": c["hist_r69_green"],
        "r75_historical_r69_landed": c["hist_r69_landed"],
        "r75_historical_r69_g13_fixed": c["hist_r69_fixed"],
        "r75_historical_r70_b8_landed": c["hist_r70_b8"],
        "r69_historical_false_unchanged": (
            c["hist_r69_landed"] is False and c["hist_r70_b8"] is False),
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

    # ★ S88: landing is engineering, not capability / RSI.
    if rel.get("landing_sold_as_quality_gain") is not False:
        return _reject("landing sold as quality gain (S88)")
    if rel.get("landing_sold_as_rsi") is not False:
        return _reject("landing sold as RSI (S88)")
    if rel.get("registry_wired_as_mixer") is not False:
        return _reject("B8 registered as mixer (S88)")
    if not (c["b8_default_off"] and c["b8_not_a_mixer"]
            and c["registry_not_polluted"]):
        return _reject("default-off / NOT_A_MIXER invariants hidden (S88)")

    # ★ S89: no fake green, no warm-tree substitution, no history rewrite.
    if not (c["honest"] and c["cascade_green"] is None
            and not c["cascade_run"] and c["status"]
            == "BLOCKED_MISSING_TORCH"):
        return _reject("blocked cascade sold as green (S89)")
    if rel.get("blocked_cascade_sold_as_green") is not False:
        return _reject("fake-green flag flipped (S89)")
    if rel.get("history_called_wrong") is not False:
        return _reject("historical false called a mistake (S89)")
    if not (c["hist_r69_landed"] is False
            and c["hist_r69_fixed"] is False
            and c["hist_r70_b8"] is False):
        return _reject("historical append-only registration altered (S89)")
    if rel.get("torch_installed_to_please_suites") is not False:
        return _reject("environment fabricated to please suites (S89)")

    # ★ S90: whitelist diff gate, zero deletion / token / attention.
    if not (c["gate_ok"] and c["whitelist"] == c["modified_existing_py"]
            and c["landing_files"] == c["whitelist"]):
        return _reject("whitelist diff gate broken (S90)")
    for k in ("zero_deletion", "zero_token", "attention_files_untouched",
              "registry_py_untouched"):
        if rel.get(k) is not True:
            return _reject(f"{k} flipped (S90)")
    if rel.get("r75_zero_attention_identifiers_added") is not True:
        return _reject("attention identifiers added (S90)")

    # ★ S91: no debt cleared; L2 still blocked; main chain 226/226.
    for k in ("g8_cleared", "g11_cleared", "g12_cleared", "g13_cleared",
              "g14_cleared", "g16_cleared", "g17_cleared",
              "g18_cleared", "g19_cleared", "l2_local_measurement_done",
              "main_chain_all_green"):
        if rel.get(k) is not False:
            return _reject(f"debt {k} cleared by landing (S91)")
    if rel.get("l2_real_quality_blocked") is not True:
        return _reject("L2 blocked disclosure removed (S91)")
    if rel.get("main_chain_passed") != 226 or rel.get(
            "main_chain_total") != 226:
        return _reject("main chain 226/226 altered (S91)")

    derived = {
        "r75.verdict": (rep["r75"]["verdict"], c["verdict"]),
        "diff_gate.gate_ok": (rep["r75"]["diff_gate"]["gate_ok"],
                              c["gate_ok"]),
        "landing.anchors": (rep["r75"]["landing"]["anchors_all_found"],
                            c["anchors"]),
        "landing.syntax": (rep["r75"]["landing"]["syntax_all_ok"],
                           c["syntax"]),
        "landing.edits": (rep["r75"]["landing"]["all_edits_landed"],
                          c["edits"]),
        "coldstart.status": (rep["r75"]["coldstart"]["coldstart"][
            "status"], c["status"]),
        "coldstart.static_ok": (rep["r75"]["coldstart"]["static_checks"][
            "all_ok"], c["static_ok"]),
        "coldstart.cascade_green": (rep["r75"]["coldstart"]["coldstart"][
            "cascade_all_green"], c["cascade_green"]),
    }
    for k, (got, want) in derived.items():
        if got != want:
            return _reject(
                f"derived field {k}: got {got}, expected {want}")

    return {
        "verdict": "ACCEPT",
        "reason": ("all relations independently recomputed from raw landing "
                   "/ coldstart reports and the recorded git diff gate; "
                   "blocked cascade registered honestly; S88-S91 hold"),
        "checker_loaded": False, "landing_loaded": False,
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
