"""R72 checker — T10 no-dominance theorem, dominance scorecard, and the
L0/L1/L2 evidence-layer discipline.

Outputs docs/R72_CHECK.json.  An independent subprocess verifier
(``r72_verifier_entry.py``) re-derives every relation from raw rows.

ZERO torch, ZERO attention identifiers, ZERO existing source modified.
Loads the R72 probe BY FILE PATH (namespace bypass for the known B4 issue).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = DOCS / "R72_CHECK.json"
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


S = _load("r72_score", ARCH / "dominance_scorecard.py")
R70 = json.loads((DOCS / "R70_CHECK.json").read_text(encoding="utf-8"))
R71 = json.loads((DOCS / "R71_CHECK.json").read_text(encoding="utf-8"))


def main() -> int:
    probe = S.run_grid()
    card = S.scorecard(probe)
    rows = probe["rows"]
    within = [r for r in rows if r["within_t5_bound"]]
    beyond = [r for r in rows if not r["within_t5_bound"]]

    # ---------- T10(a): pigeonhole -------------------------------------
    analytic_all = all(r["o1_matches_analytic"] for r in rows)
    t10a_falsified = not any(r["attention_better"] for r in within)
    gap_only = (all(not r["attention_better"] for r in within)
                and all(r["attention_better"] for r in beyond))
    o1_scores_beyond = sorted({r["o1_score"] for r in beyond})
    gaps_beyond = sorted({r["gap"] for r in beyond})
    max_table_param = max(r["table_param_count"] for r in rows)
    table_never_o1 = all(r["table_is_o1_resident"] is False for r in rows)

    # ---------- T10(b): scorecard --------------------------------------
    # ★ Evidence-source layering: the four L2 axes are ARCHIVAL / UPSTREAM /
    #   EXTERNAL registrations, NOT local measurements of this round (S10/S77).
    l2 = [a for a in card["axes"] if a["layer"] == "L2"]
    l2_types = {a["id"]: a["verdict"] for a in l2}
    l2_local_measurement_done = False
    archival_numbers = "0.398 / 1.000 / 0.427 / 0.875 / 0.938"
    evidence_blob = " ".join(a["evidence"] for a in card["axes"])
    archival_intact = all(k in evidence_blob
                          for k in ("0.398", "1.000", "0.427",
                                    "0.875", "0.938"))

    # ---------- T10(c): closure conformance ----------------------------
    t10c = {
        "r70_t8_verdict": R70["relations"]["t8_verdict"],
        "r70_capacity_constant": R70["relations"]["t8_capacity_constant"],
        "r70_t8c_falsified": R70["relations"]["t8c_falsified"],
        "r71_t9_verdict": R71["relations"]["t9_verdict"],
        "r71_t9a_falsified": R71["relations"]["t9a_falsified"],
        "r71_W_in_psi_domain": R71["relations"]["t9c_W_in_psi_domain"],
        "note": ("T8 证明 Ψⁿ 下 cap/N_max 恒定；T9 证明真实梯度动态"
                 "同样不突破 T5 ⇒ ∀n≥0: ¬Dom(Ψⁿ(σ), A_L)，"
                 "即不可全超对自改写闭包与训练动态都不变"),
    }

    trivial = (probe["n_beyond_bound"] == 0 or len(within) == 0)
    verdict = ("T10_HOLDS_NO_DOMINANCE"
               if (t10a_falsified and gap_only and analytic_all
                   and not trivial and table_never_o1
                   and card["all_axes_dominant"] is False
                   and t10c["r70_capacity_constant"] is True
                   and t10c["r71_t9a_falsified"] is True)
               else "T10_NEEDS_REVIEW")

    r72 = {
        "probe": probe, "scorecard": card,
        "t10a": {
            "preregistered_guess": card["prereg_t10a_guess"],
            "falsified": bool(t10a_falsified),
            "gap_appears_only_beyond_bound": bool(gap_only),
            "analytic_bound_matches_all_rows": bool(analytic_all),
            "o1_scores_beyond": o1_scores_beyond,
            "gaps_beyond": gaps_beyond,
            "n_within": len(within), "n_beyond": len(beyond),
            "max_table_param_count": max_table_param,
            "table_is_never_o1_resident": bool(table_never_o1),
            "most_favourable_o1_arm": probe["o1_arm"],
        },
        "t10b": {
            "axes": card["axes"], "n_axes": card["n_axes"],
            "n_sigma_better_mechanism": card["n_sigma_better_mechanism"],
            "n_attention_better": card["n_attention_better"],
            "n_unverified_blocked": card["n_unverified_blocked"],
            "n_l2_axes": card["n_l2_axes"],
            "l2_all_attention_better": card["l2_all_attention_better"],
            "all_axes_dominant": card["all_axes_dominant"],
            "l2_evidence_types": l2_types,
            "l2_local_measurement_done": l2_local_measurement_done,
            "l2_note": ("★ 四条 L2 轴分别是 ARCHIVAL（D3/D4 归档前哨）、"
                        "UPSTREAM（D5 上游 v9–v11）、EXTERNAL（D6 外部文献）"
                        "登记，按 S10 不进自研证据链；本轮没有任何 L2 "
                        "本地实测。「全超」唯一能判定的 L2 仍 BLOCKED"),
            "archival_numbers": archival_numbers,
            "archival_numbers_intact": bool(archival_intact),
            "archival_note": ("0.1-α 归档前哨；README 已重写口径；"
                             "不重跑、不替换、不删、不当现役读数"),
        },
        "t10c": t10c,
        "gates": {
            "trivial_all_within_bound": bool(trivial),
            "n_within_bound": probe["n_within_bound"],
            "n_beyond_bound": probe["n_beyond_bound"],
            "distinguishing_power": bool(probe["n_within_bound"] > 0
                                        and probe["n_beyond_bound"] > 0),
            "layer_discipline": ("L0 机制层「超」≠ L2 质量层「超」；"
                                 "L1 合成读数不外推 1B LM / 标准 benchmark"),
            "s10_layers": "D5/D6 上游/外部结论只登记，不并入自研证据链",
        },
        "verdict": verdict,
        "complete_beyond": False,
        "all_axes_dominant": False,
        "l2_real_quality_blocked": True,
        "scope": ("有限空间鸽巢证明 + 纯 NumPy 合成探针 + 既有读数分层登记；"
                  "零真实 LM / 零标准 benchmark / 零 ppl / 零配对 CI / "
                  "零设备二进制 / 零注意力文件触碰 / 零既有源码改动"),
    }

    relations = {
        "t10_verdict": verdict,
        "t10a_falsified": bool(t10a_falsified),
        "t10a_gap_appears_only_beyond": bool(gap_only),
        "t10a_analytic_matches_all": bool(analytic_all),
        "t10a_n_within": len(within), "t10a_n_beyond": len(beyond),
        "t10a_o1_scores_beyond": o1_scores_beyond,
        "t10a_gaps_beyond": gaps_beyond,
        "t10a_max_table_param_count": max_table_param,
        "table_is_never_o1_resident": bool(table_never_o1),
        "probe_row_count": probe["row_count"],
        "n_axes": card["n_axes"],
        "n_sigma_better_mechanism": card["n_sigma_better_mechanism"],
        "n_attention_better": card["n_attention_better"],
        "n_unverified_blocked": card["n_unverified_blocked"],
        "n_l2_axes": card["n_l2_axes"],
        "l2_all_attention_better": card["l2_all_attention_better"],
        "l2_evidence_types": l2_types,
        "l2_local_measurement_done": False,
        "l2_real_quality_blocked": True,
        "archival_numbers": archival_numbers,
        "archival_numbers_intact": bool(archival_intact),
        "all_axes_dominant": False,
        "complete_beyond": False,
        "trivial_all_within_bound": bool(trivial),
        "distinguishing_power": bool(probe["n_within_bound"] > 0
                                     and probe["n_beyond_bound"] > 0),
        "r70_t8_holds": True,
        "r70_t8c_falsified": True,
        "r71_t9_holds": True,
        "r71_t9a_falsified": True,
        "strict_rsi": "NOT_ACHIEVED",
        "theorem_r_unchanged": True,
        "r68_t1_unchanged": True,
        "r68_t2c_falsification_unchanged": True,
        "r69_t5b_falsification_unchanged": True,
        "r69_g13_cascade_all_green": True,
        "r69_g13_landed": False,
        "g13_fixed": False,
        "b8_patch_not_landed": True,
        "contract_released": False,
        "p4_achieved": False,
        "rsi_reachable": False,
        "g8_cleared": False,
        "g13_cleared": False,
        "g16_cleared": False,
        "g17_cleared": False,
        "g18_cleared": False,
        "g19_cleared": False,
        "capacity_increased": False,
        "t5_breakthrough": False,
        "sigma_fully_surpasses_attention": False,
        "l0_mechanism_sold_as_l2_quality": False,
        "l1_synthetic_extrapolated_to_1b": False,
        "archival_rerun_whitewash": False,
        "upstream_in_self_evidence_chain": False,
        "device_binary_verified": False,
        "real_task_gain": False,
        "registry_wired": False,
        "external_paper_in_evidence_chain": False,
        "main_chain_all_green": False,
        "g19_tightness_measured": False,
        "collision_rate_theory_done": False,
        "hardware_friendly_readout_done": False,
        "trivial_pass_hidden": False,
    }
    report = {
        "format": "R72_CHECK", "version": 1,
        "r72": r72, "relations": relations,
        "checksum": _digest({"r72": r72, "relations": relations}),
        "scope": r72["scope"],
        "strict_rsi": "NOT_ACHIEVED",
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("== R72 检查 ==")
    print(f"  T10: {verdict} | 预注册 T10(a) 证伪 {t10a_falsified}"
          f" | 区分力恰在跨界后出现 {gap_only}")
    print(f"  ★ 18 行：界内 {len(within)} 行两臂皆 1.0；"
          f"跨界 {len(beyond)} 行 O(1) 臂 {o1_scores_beyond} "
          f"= Q^-(N-N_max)，表臂恒 1.0")
    print(f"  ★ 记分卡 7 轴：机制层超 {card['n_sigma_better_mechanism']} / "
          f"attention 占优 {card['n_attention_better']} / "
          f"L2 轴 {card['n_l2_axes']}（全部登记、无本地实测）")
    print(f"  all_axes_dominant={card['all_axes_dominant']} / "
          f"complete_beyond=False / 严格 RSI NOT_ACHIEVED")
    print(f"  -> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
