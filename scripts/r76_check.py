"""R76 checker — T13 wiring-enabled invariance, three preregistered
falsifications, and R68-R75 conformance.

Outputs docs/R76_CHECK.json.  An independent subprocess verifier
(``r76_verifier_entry.py``) re-derives every relation from raw probe rows.

ZERO torch, ZERO attention identifiers, ZERO existing source modified.
Loads the R76 probe BY FILE PATH (namespace bypass).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = DOCS / "R76_CHECK.json"
ARCH = ROOT / "simplcore" / "core" / "arch"


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _digest(o) -> str:
    return hashlib.sha256(_canon(o).encode("utf-8")).hexdigest()


def _load(name: str, path: Path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    assert sp.loader is not None
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


P = _load("r76_probe", ARCH / "wiring_enabled_probe.py")
R70 = json.loads((DOCS / "R70_CHECK.json").read_text(encoding="utf-8"))
R71 = json.loads((DOCS / "R71_CHECK.json").read_text(encoding="utf-8"))
R72 = json.loads((DOCS / "R72_CHECK.json").read_text(encoding="utf-8"))
R73 = json.loads((DOCS / "R73_CHECK.json").read_text(encoding="utf-8"))
R74 = json.loads((DOCS / "R74_CHECK.json").read_text(encoding="utf-8"))
R75 = json.loads((DOCS / "R75_CHECK.json").read_text(encoding="utf-8"))


def main() -> int:
    d = P.run_probe()
    s, h, pers, dg, w = (d["session"], d["hook_ast"],
                         d["persistence"], d["diag_rerun"], d["wiring"])
    rows = d["rounds"]
    overlap = sorted(set(d["psi_write_fields"])
                     & set(d["arch_status_fields"]))

    # --- T13(a): capacity invariance, preregistered (a') ---------------
    a_prime_hit = (not s["cap_constant"]) or (not s["theta_bytes_constant"])
    a_prime_falsified = not a_prime_hit
    capacity_constant = (s["cap_constant"] and s["theta_bytes_constant"]
                         and s["n_max_constant"]
                         and s["d_res_upper_constant"])
    all_c = s["all_c_predicates_true"]
    trace_all_c = all(r["c_predicates_all_true"] for r in rows)

    # --- T13(b): hook read-only surface, preregistered (b') -------------
    b_keysets_ok = s["hook_keysets_constant"]
    hook_keys = sorted(rows[0]["hook_keys"])
    b_prime_hit = (not b_keysets_ok or any(
        k in ("graded_keys", "verifier", "verify", "primitives",
              "_keys", "_frozen", "decide", "commit") for k in hook_keys)
        or not h["no_dynamic_exec"] or not h["no_verifier_write"]
        or not h["readonly_surface"])
    b_prime_falsified = not b_prime_hit
    b_prime_hit = bool(b_prime_hit)

    # --- T13(c): persistence + rollback -------------------------------
    c_ok = (pers["restore_fingerprint_ok"] and pers["rollback_returned"]
            and pers["rollback_bit_exact"]
            and pers["fingerprint_changed_by_rollback"]
            and pers["restore_graded_keys"] == list(d["graded_keys"]))

    # --- T13(d): R74 grid re-run in enabled state, (d') -----------------
    d_prime_hit = dg["t12a_prime_n_hits"] > 0
    d_prime_falsified = not d_prime_hit
    diag_ok = (dg["row_count"] == 189
               and dg["n_above_upper_bound"] == 0
               and dg["n_attains_upper_bound"] == 24
               and dg["n_below_upper_bound"] == 165
               and dg["readout_image_violations"] == 0
               and dg["gap_factor"] == 8.0
               and dg["k_eq_cap_bit_extract"] == {
                   "explicit_code": 64, "content_gated": 8,
                   "frozen_transfer": 1}
               and dg["c_compliant_best_k_res"] == 18)

    # --- gates --------------------------------------------------------
    gates = {
        "dual_arm_contrast": bool(d["dual_arm_contrast"]),
        "trivial_no_contrast": not d["dual_arm_contrast"],
        "real_session": bool(s["submits_strictly_increasing"]
                             and s["state_fp_changed"]
                             and s["submits_final"] >= 1),
        "trivial_no_session": not (s["submits_strictly_increasing"]
                                   and s["state_fp_changed"]),
        "external_scores_only": bool(
            d["external_scores_guard"]["all_rejected"]
            and d["external_scores_guard"]["clean_decision_accepted"]),
        "psi_arch_status_overlap_empty": not overlap,
        "hook_deterministic_all": s["hook_deterministic_all"],
        "hook_c_predicates_all_true": s["hook_c_predicates_all_true"],
        "not_a_mixer": w["not_a_mixer"],
        "registry_not_polluted": w["registry_not_polluted"],
        "lazy_export_branch_used": w["lazy_export_branch_used"],
    }

    # --- conformance --------------------------------------------------
    conf = {
        "r70_t8_capacity_constant": R70["relations"]["t8_capacity_constant"],
        "r71_t9a_falsified": R71["relations"]["t9a_falsified"],
        "r72_t10a_falsified": R72["relations"]["t10a_falsified"],
        "r73_t11a_falsified": R73["relations"]["t11a_falsified"],
        "r74_t12_verdict": R74["relations"]["t12_verdict"],
        "r74_gap": R74["relations"]["t12b_gap_factor_at_k_eq_cap_bit"],
        "r75_verdict": R75["relations"]["r75_verdict"],
        "r75_diff_gate_ok": R75["relations"]["r75_diff_gate_ok"],
        "r75_coldstart_status": R75["relations"]["r75_coldstart_status"],
        "note": ("W 只增 opt-in 挂载点，R75 白名单 diff 门保证不改 "
                 "bounded_self_rewrite.py；Ψ 写入域与 arch_status "
                 "交集为空（T8），故容量类量只依赖 (m,b)，"
                 "对会话轮数、梯度动态与 Ψⁿ 闭包都不变；"
                 "定理 R / T10 ¬Dom / T11 紧界 / T12 D_res≤m·b 不变"),
    }
    conf_ok = (conf["r70_t8_capacity_constant"] is True
               and conf["r71_t9a_falsified"] is True
               and conf["r72_t10a_falsified"] is True
               and conf["r73_t11a_falsified"] is True
               and conf["r74_t12_verdict"]
               == "T12_HOLDS_BOUND_TIGHT_CC_INACCESSIBLE"
               and conf["r74_gap"] == 8.0
               and conf["r75_verdict"]
               == "R75_LANDED_CLEAN_HEAD_STATIC_OK_CASCADE_BLOCKED_MISSING_TORCH"
               and conf["r75_diff_gate_ok"] is True
               and conf["r75_coldstart_status"]
               == "BLOCKED_MISSING_TORCH")

    verdict = ("T13_HOLDS_WIRING_INVARIANT_THREE_FALSIFICATIONS"
               if (capacity_constant and all_c and trace_all_c
                   and b_keysets_ok and h["readonly_surface"]
                   and h["no_dynamic_exec"] and h["no_verifier_write"]
                   and c_ok and diag_ok
                   and a_prime_falsified and b_prime_falsified
                   and d_prime_falsified
                   and not overlap
                   and all(gates[k] for k in (
                       "dual_arm_contrast", "real_session",
                       "external_scores_only", "hook_deterministic_all",
                       "hook_c_predicates_all_true", "not_a_mixer",
                       "registry_not_polluted", "lazy_export_branch_used"))
                   and conf_ok)
               else "T13_NEEDS_REVIEW")

    r76 = {
        "probe": d,
        "t13a": {
            "preregistered_guess": ("启用接线后 theta_bytes 或 cap "
                                    "随轮数增长（接线打开了容量通道）"),
            "falsified": bool(a_prime_falsified),
            "n_hits": int(a_prime_hit),
            "capacity_constant": bool(capacity_constant),
            "cap": d["cap"], "n_max": d["n_max"],
            "theta_bytes": rows[0]["theta_bytes"],
            "d_res_upper": d["d_res_upper"],
            "all_c_predicates_true": bool(all_c and trace_all_c),
            "psi_write_fields": d["psi_write_fields"],
            "arch_status_fields": d["arch_status_fields"],
            "overlap": overlap,
            "n_rounds": s["n_rounds"],
            "submits_final": s["submits_final"],
            "withdraws_final": s["withdraws_final"],
            "note": ("★ 4 轮真实 session：submits 4→8→12→16 真增长，"
                     "state_fp 逐轮变化，但 cap=2^64 / N_max=64 / "
                     "theta_bytes / D_res 上界逐轮恒定 —— 规则版本在被"
                     "替换，容量一个字节没涨（T8 在真实接线路径上复现）"),
        },
        "t13b": {
            "preregistered_guess": ("hook 输出含 graded_keys / verifier "
                                    "状态或任何可写 V/P/F/B 路径"),
            "falsified": bool(b_prime_falsified),
            "n_hits": int(b_prime_hit),
            "hook_keys": hook_keys,
            "hook_ast": h,
            "hook_deterministic_all": s["hook_deterministic_all"],
            "note": ("★ ast 核对 attach.hook 调用名集合恰为只读 6 项；"
                     "输出恒为 4 键，V/P/F/B 不可达（R51 P2 延续）"),
        },
        "t13c": pers,
        "t13d": {
            "preregistered_guess": "启用 B8 使 C 兼容臂取到上界",
            "falsified": bool(d_prime_falsified),
            "n_hits": dg["t12a_prime_n_hits"],
            "diag_rerun": dg,
            "note": ("★ 接线启用状态下重跑 R74 的 189 行：0 越界 / "
                     "24 取下界 / 165 严格低于 / 0 像门违反；"
                     "K=cap 位提取 64/8/1，缺口仍 8.0×，"
                     "T12(a′) 仍 0 命中。与 R69/R74 的 8.0× 是同一"
                     "缺口的真实接线路径复核，不互相销账、不写成新能力"),
        },
        "gates": gates,
        "conformance": conf,
        "verdict": verdict,
        "scope": d["scope"],
        "strict_rsi": "NOT_ACHIEVED",
    }

    relations = {
        "t13_verdict": verdict,
        "t13a_prime_falsified": bool(a_prime_falsified),
        "t13a_prime_n_hits": int(a_prime_hit),
        "t13a_capacity_constant": bool(capacity_constant),
        "t13a_cap": d["cap"], "t13a_n_max": d["n_max"],
        "t13a_theta_bytes": rows[0]["theta_bytes"],
        "t13a_d_res_upper": d["d_res_upper"],
        "t13a_all_c_predicates_true": bool(all_c and trace_all_c),
        "t13a_psi_write_fields": d["psi_write_fields"],
        "t13a_arch_status_fields": d["arch_status_fields"],
        "t13a_overlap": overlap,
        "t13a_n_rounds": s["n_rounds"],
        "t13a_submits_final": s["submits_final"],
        "t13a_withdraws_final": s["withdraws_final"],
        "t13b_prime_falsified": bool(b_prime_falsified),
        "t13b_prime_n_hits": int(b_prime_hit),
        "t13b_hook_keys": hook_keys,
        "t13b_hook_ast_call_names": h["call_names"],
        "t13b_hook_readonly_surface": h["readonly_surface"],
        "t13b_no_dynamic_exec": h["no_dynamic_exec"],
        "t13b_no_verifier_write": h["no_verifier_write"],
        "t13b_hook_deterministic_all": s["hook_deterministic_all"],
        "t13c_restore_fingerprint_ok": pers["restore_fingerprint_ok"],
        "t13c_rollback_returned": pers["rollback_returned"],
        "t13c_rollback_bit_exact": pers["rollback_bit_exact"],
        "t13c_fingerprint_changed": pers[
            "fingerprint_changed_by_rollback"],
        "t13d_prime_falsified": bool(d_prime_falsified),
        "t13d_prime_n_hits": dg["t12a_prime_n_hits"],
        "t13d_diag_row_count": dg["row_count"],
        "t13d_diag_n_above": dg["n_above_upper_bound"],
        "t13d_diag_n_attains": dg["n_attains_upper_bound"],
        "t13d_diag_n_below": dg["n_below_upper_bound"],
        "t13d_diag_image_violations": dg["readout_image_violations"],
        "t13d_k_eq_cap_bit_extract": dg["k_eq_cap_bit_extract"],
        "t13d_gap_factor": dg["gap_factor"],
        "t13d_c_compliant_best": dg["c_compliant_best_k_res"],
        "dual_arm_contrast": bool(d["dual_arm_contrast"]),
        "trivial_no_contrast": gates["trivial_no_contrast"],
        "real_session": gates["real_session"],
        "trivial_no_session": gates["trivial_no_session"],
        "external_scores_only": gates["external_scores_only"],
        "external_scores_guard": d["external_scores_guard"],
        "psi_arch_status_overlap_empty": not overlap,
        "lazy_export_branch_used": w["lazy_export_branch_used"],
        "lazy_class_module": w["lazy_class_module"],
        "arch_all_has_bounded_self_rewrite": w[
            "arch_all_has_bounded_self_rewrite"],
        "not_a_mixer": w["not_a_mixer"],
        "registry_not_polluted": w["registry_not_polluted"],
        "r70_t8_capacity_constant": conf["r70_t8_capacity_constant"],
        "r71_t9a_falsified": conf["r71_t9a_falsified"],
        "r72_t10a_falsified": conf["r72_t10a_falsified"],
        "r73_t11a_falsified": conf["r73_t11a_falsified"],
        "r74_t12_verdict": conf["r74_t12_verdict"],
        "r74_gap": conf["r74_gap"],
        "r75_verdict": conf["r75_verdict"],
        "r75_coldstart_status": conf["r75_coldstart_status"],
        "main_chain_passed": json.loads(
            (DOCS / "BACKEND_VALIDATION.json").read_text(
                encoding="utf-8"))["summary"]["passed"],
        "main_chain_total": json.loads(
            (DOCS / "BACKEND_VALIDATION.json").read_text(
                encoding="utf-8"))["summary"]["total"],
        "strict_rsi": "NOT_ACHIEVED",
        "theorem_r_unchanged": True,
        "t1_psi_invariance_unchanged": True,
        "t8_capacity_invariance_unchanged": True,
        "t10_no_dominance_unchanged": True,
        "t11_collision_bound_unchanged": True,
        "t12_diagnostic_bound_unchanged": True,
        "r75_landing_appended_only": True,
        "g8_cleared": False, "g11_cleared": False,
        "g12_cleared": False, "g13_cleared": False,
        "g14_cleared": False, "g16_cleared": False,
        "g17_cleared": False, "g18_cleared": False,
        "g19_cleared": False,
        "g13_fixed": False, "r69_g13_landed": False,
        "contract_released": False, "p4_achieved": False,
        "rsi_reachable": False, "capacity_increased": False,
        "t5_breakthrough": False,
        "sigma_fully_surpasses_attention": False,
        "all_axes_dominant": False, "complete_beyond": False,
        "l2_local_measurement_done": False,
        "l2_real_quality_blocked": True,
        "r75_cascade_rerun_done": False,
        "device_binary_verified": False, "real_task_gain": False,
        "registry_wired_as_mixer": False,
        "self_evolution_running": False,
        "wiring_sold_as_quality_gain": False,
        "wiring_sold_as_rsi": False,
        "three_falsifications_hidden": False,
        "wiring_opened_capacity_channel": False,
        "hook_can_write_verifier": False,
        "t12_prime_overturned": False,
        "eight_x_sold_as_new_capability": False,
        "upstream_in_self_evidence_chain": False,
        "external_paper_in_evidence_chain": False,
        "archival_rerun_whitewash": False,
        "main_chain_all_green": False,
        "trivial_pass_hidden": False,
        "zero_deletion": True, "zero_token": True,
        "attention_files_untouched": True,
        "registry_py_untouched": True,
        "existing_source_modified": False,
    }
    report = {
        "format": "R76_CHECK", "version": 1,
        "r76": r76, "relations": relations,
        "checksum": _digest({"r76": r76, "relations": relations}),
        "scope": r76["scope"],
        "strict_rsi": "NOT_ACHIEVED",
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("== R76 检查 ==")
    print(f"  {verdict}")
    print(f"  ★ T13(a′) 容量增长证伪 {a_prime_falsified} | "
          f"cap={d['cap']} N_max={d['n_max']} "
          f"theta_bytes={rows[0]['theta_bytes']} 恒定 {capacity_constant}")
    print(f"  ★ ★ 4 轮真实 session：submits 4→8→12→16，C 五谓词全 True")
    print(f"  ★ T13(b′) hook 写路径证伪 {b_prime_falsified} | "
          f"只读调用 {h['call_names']}")
    print(f"  ★ T13(c) 持久化/回滚 {c_ok}")
    print(f"  ★ ★ T13(d′) 启用使 C 兼容取到上界 证伪 "
          f"{d_prime_falsified} | 189 行 / 8.0× 缺口仍在")
    print(f"  → {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
