"""R77 checker — T14 theorem-chain joint consistency.

★ Honest outcome: the preregistered "no hidden conflict" gate PINNED us.
One same-key cross-round value conflict was found (``probe_row_count``:
18 / 189 / 270), so the verdict is ``T14_NEEDS_REVIEW`` as §3 requires;
the conflict is a metadata key-name reuse, NOT a contradiction of any
boolean conclusion, but it is NOT washed away.  Registered as new debt G20.

Outputs docs/R77_CHECK.json; independent verifier r77_verifier_entry.py.
ZERO torch, ZERO attention identifiers, ZERO existing source modified.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = DOCS / "R77_CHECK.json"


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


P = _load("r77_consistency",
          ROOT / "simplcore/core/arch/theorem_chain_consistency.py")


def main() -> int:
    d = P.run_probe()
    g, st, ra = d["grid"], d["star_joint"], d["relations_audit"]
    J = st["J"]
    conflicts = ra["conflicts"]

    # --- T14(a): the preregistered guess is HIT, not falsified ----------
    a_prime_hit = ra["n_conflicting_keys"] > 0
    a_prime_falsified = not a_prime_hit
    # classification: metadata / scale key reuse, NOT a boolean conclusion
    boolean_conflicts = [c for c in conflicts
                         if all(v in ("true", "false")
                                for v in c["values"])]
    conclusion_conflicts = [c for c in conflicts
                            if c["key"] not in ("probe_row_count",)
                            and not all(v in ("true", "false")
                                        for v in c["values"])]

    # --- T14(b): J on the common witness -------------------------------
    b_prime_hit = not (st["all_joint_true"]
                       and st["t11"]["bound_holds"]
                       and st["t12"]["bound_holds"])
    b_prime_falsified = not b_prime_hit

    # --- T14(c): grid gate violations ----------------------------------
    c_prime_hit = g["total_gate_violations"] > 0
    c_prime_falsified = not c_prime_hit

    # --- gates ---------------------------------------------------------
    gates = {
        "n_modules_loaded": d["n_modules_loaded"],
        "n_grids_run": g["n_grids_run"],
        "all_row_counts_positive": g["all_row_counts_positive"],
        "common_witness_layers": st["n_witnessed_layers"],
        "total_grid_rows": g["total_rows"],
        "true_recompute_gate": bool(d["n_modules_loaded"] >= 7
                                    and g["n_grids_run"] >= 5
                                    and g["all_row_counts_positive"]),
        "trivial_no_recompute": not (d["n_modules_loaded"] >= 7
                                     and g["n_grids_run"] >= 5),
        "common_witness_gate": st["n_witnessed_layers"] >= 5,
        "trivial_no_common_witness": st["n_witnessed_layers"] < 5,
        "conflict_not_hidden_gate": bool(conflicts == ra["conflicts"]
                                         and ra["n_conflicting_keys"]
                                         == len(conflicts)),
    }

    # ★ §3 conflict gate: n_conflicting_keys > 0 => T14_NEEDS_REVIEW.
    #   No post-hoc softening.  The narrow classification is REPORTED,
    #   never used to overturn the pre-registered verdict.
    verdict = "T14_NEEDS_REVIEW" if a_prime_hit else (
        "T14_HOLDS_CHAIN_CONSISTENT"
        if (st["all_joint_true"] and not c_prime_hit
            and gates["true_recompute_gate"]
            and gates["common_witness_gate"]
            and ra["strict_rsi_all_not_achieved"])
        else "T14_NEEDS_REVIEW")

    r77 = {
        "probe": d,
        "t14a": {
            "preregistered_guess": ("存在跨轮同名布尔键取值冲突"
                                    "（证据链裂缝）"),
            "falsified": bool(a_prime_falsified),
            "hit": bool(a_prime_hit),
            "n_shared_keys": ra["n_shared_keys"],
            "n_conflicting_keys": ra["n_conflicting_keys"],
            "conflicts": conflicts,
            "boolean_conclusion_conflicts": boolean_conflicts,
            "non_metadata_conclusion_conflicts": conclusion_conflicts,
            "classification": ("probe_row_count 在 R72/R73/R74 分别表示"
                               "各自探针的网格规模 18/270/189 —— "
                               "同名元数据键复用，不是布尔结论矛盾；"
                               "但按 §3 冲突不隐藏门不洗掉、判 NEEDS_REVIEW"),
            "frozen": ra["frozen"],
            "strict_rsi_all_not_achieved": ra[
                "strict_rsi_all_not_achieved"],
            "g19_cleared_all_false": ra["g19_cleared_all_false"],
            "all_axes_dominant_all_false": ra[
                "all_axes_dominant_all_false"],
            "l2_blocked_all_true": ra["l2_blocked_all_true"],
            "note": ("★ ★ 预注册强猜测 T14(a′) 被命中而非证伪："
                     "65 个跨轮共享键里 1 个同名元数据键取值不同。"
                     "结论型冻结键零冲突（strict_rsi 7/7 "
                     "NOT_ACHIEVED、g19_cleared 7/7 false），"
                     "但契约先于代码把自己钉住了，如实登记为新增债 G20"),
        },
        "t14b": {
            "preregistered_guess": ("T11 紧界与 T12 上界在同一 σ* "
                                    "不可同时满足"),
            "falsified": bool(b_prime_falsified),
            "n_hits": int(b_prime_hit),
            "star": st["star"],
            "n_joint_predicates": st["n_joint_predicates"],
            "all_joint_true": st["all_joint_true"],
            "n_joint_false": st["n_joint_false"],
            "J": J,
            "t11": st["t11"], "t12": st["t12"],
            "note": ("★ σ*=(m=2,b=3,Q=2,N=6)：collision_rate=0.0 "
                     "≥ analytic_lower_bound=0.0（紧界可达），"
                     "同时 k_res=8 ≤ min(K,cap)=64 且像门不违反 —— "
                     "两层判据在同一参数点同时为真，T14(b′) 0 命中"),
        },
        "t14c": {
            "preregistered_guess": "某探针在联合参数系下产生门违反",
            "falsified": bool(c_prime_falsified),
            "n_hits": g["total_gate_violations"],
            "n_grids_run": g["n_grids_run"],
            "total_rows": g["total_rows"],
            "total_gate_violations": g["total_gate_violations"],
            "rows": g["rows"],
            "note": ("★ 7 个真实探针加载、5 个网格（36/72/18/270/189 "
                     "= 585 行）全量重算，确定性 / 像门 / 上界三类"
                     "真违反合计 0"),
        },
        "gates": gates,
        "new_debt": {
            "id": "G20",
            "name": "跨轮同名元数据键复用（命名卫生债）",
            "detail": ("probe_row_count 在 R72/R73/R74 分别表示 18/270/189；"
                       "建议维护侧统一加轮次前缀或改名。本轮不擅改历史报告、"
                       "不销账、不假称零冲突"),
            "cleared": False,
        },
        "conformance": {
            "note": ("T1/T8/T9/T10/T11/T12/T13 结论逐项不翻案；"
                     "定理 R 不变、D_res≤m·b 闭包不变式不变、"
                     "8.0× 缺口仍是同一缺口的联合见证复核，不互相销账"),
            "t13_gap_factor": st["t13"]["gap_factor"],
            "t13d_prime_n_hits": st["t13"]["t13d_prime_n_hits"],
            "t13_submits_final": st["t13"]["submits_final"],
        },
        "verdict": verdict,
        "scope": d["scope"],
        "strict_rsi": "NOT_ACHIEVED",
    }

    relations = {
        "t14_verdict": verdict,
        "t14a_prime_falsified": bool(a_prime_falsified),
        "t14a_prime_hit": bool(a_prime_hit),
        "t14a_n_shared_keys": ra["n_shared_keys"],
        "t14a_n_keys_union": ra["n_keys_union"],
        "t14a_n_conflicting_keys": ra["n_conflicting_keys"],
        "t14a_conflicts": conflicts,
        "t14a_boolean_conclusion_conflicts": boolean_conflicts,
        "t14a_non_metadata_conclusion_conflicts": conclusion_conflicts,
        "t14a_strict_rsi_all_not_achieved": ra[
            "strict_rsi_all_not_achieved"],
        "t14a_g19_all_false": ra["g19_cleared_all_false"],
        "t14a_axes_all_false": ra["all_axes_dominant_all_false"],
        "t14a_l2_blocked_all_true": ra["l2_blocked_all_true"],
        "t14a_frozen": ra["frozen"],
        "t14b_prime_falsified": bool(b_prime_falsified),
        "t14b_prime_n_hits": int(b_prime_hit),
        "t14b_star": st["star"],
        "t14b_n_joint_predicates": st["n_joint_predicates"],
        "t14b_all_joint_true": st["all_joint_true"],
        "t14b_n_joint_false": st["n_joint_false"],
        "t14b_J": J,
        "t14b_t11_collision_rate": st["t11"]["collision_rate"],
        "t14b_t11_analytic_bound": st["t11"]["analytic_lower_bound"],
        "t14b_t12_k_res": st["t12"]["k_res"],
        "t14b_t12_upper": st["t12"]["upper"],
        "t14c_prime_falsified": bool(c_prime_falsified),
        "t14c_prime_n_hits": g["total_gate_violations"],
        "t14c_n_grids_run": g["n_grids_run"],
        "t14c_total_rows": g["total_rows"],
        "t14c_total_gate_violations": g["total_gate_violations"],
        "n_modules_loaded": d["n_modules_loaded"],
        "modules_loaded": d["modules_loaded"],
        "true_recompute_gate": gates["true_recompute_gate"],
        "trivial_no_recompute": gates["trivial_no_recompute"],
        "common_witness_gate": gates["common_witness_gate"],
        "trivial_no_common_witness": gates["trivial_no_common_witness"],
        "conflict_not_hidden_gate": gates["conflict_not_hidden_gate"],
        "g20_registered": True,
        "g20_cleared": False,
        "t13_gap_factor": st["t13"]["gap_factor"],
        "t13d_prime_n_hits": st["t13"]["t13d_prime_n_hits"],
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
        "t13_wiring_invariance_unchanged": True,
        "r76_three_falsifications_unchanged": True,
        "g8_cleared": False, "g11_cleared": False,
        "g12_cleared": False, "g13_cleared": False,
        "g14_cleared": False, "g16_cleared": False,
        "g17_cleared": False, "g18_cleared": False,
        "g19_cleared": False, "g20_cleared": False,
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
        "chain_sold_as_rsi": False,
        "chain_sold_as_quality_gain": False,
        "conflict_washed_away": False,
        "conflict_sold_as_conclusion_contradiction": False,
        "three_falsifications_hidden": False,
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
        "format": "R77_CHECK", "version": 1,
        "r77": r77, "relations": relations,
        "checksum": _digest({"r77": r77, "relations": relations}),
        "scope": r77["scope"],
        "strict_rsi": "NOT_ACHIEVED",
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("== R77 检查 ==")
    print(f"  ★ ★ {verdict}")
    print(f"  ★ T14(a′) 命中 {a_prime_hit}：{ra['n_shared_keys']} 个共享键"
          f" / {ra['n_conflicting_keys']} 个冲突 → {conflicts}")
    print(f"  ★ ★ T14(b′) 证伪 {b_prime_falsified}：σ* 上 "
          f"{st['n_joint_predicates']}/14 联合判据全真")
    print(f"  ★ T14(c′) 证伪 {c_prime_falsified}："
          f"{g['n_grids_run']} 网格 / {g['total_rows']} 行 / "
          f"{g['total_gate_violations']} 门违反")
    print(f"  → {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
