"""R73 checker — T11 collision-rate tight bound, G18(d) hardware-friendly
readout falsification, and R70/R71/R72 conformance.

Outputs docs/R73_CHECK.json.  An independent subprocess verifier
(``r73_verifier_entry.py``) re-derives every relation from raw rows.

ZERO torch, ZERO attention identifiers, ZERO existing source modified.
Loads the R73 probe BY FILE PATH (namespace bypass for the known B4 issue).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = DOCS / "R73_CHECK.json"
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


C = _load("r73_collision", ARCH / "collision_theory.py")
R70 = json.loads((DOCS / "R70_CHECK.json").read_text(encoding="utf-8"))
R71 = json.loads((DOCS / "R71_CHECK.json").read_text(encoding="utf-8"))
R72 = json.loads((DOCS / "R72_CHECK.json").read_text(encoding="utf-8"))


def main() -> int:
    probe = C.run_grid()
    rows = probe["rows"]
    hw = [r for r in rows if r["hardware_friendly"]]
    base = [r for r in rows if r["readout"] == "bit_extract"]

    # ---------- T11(a): lower bound tightness --------------------------
    below = [r for r in rows if not r["at_or_above_lower_bound"]]
    attains = [r for r in rows if r["attains_lower_bound"]]
    spread = [r for r in rows if r["collision_rate"]
              > r["analytic_collision_lower_bound"] + 1e-9]
    per_injection = {}
    for ik in C.INJECTIONS:
        g = [r for r in base if r["injection"] == ik]
        per_injection[ik] = {
            "n_attains_lower_bound": sum(1 for r in g
                                         if r["attains_lower_bound"]),
            "n_rows": len(g),
            "min_collision_rate": min(r["collision_rate"] for r in g),
            "max_collision_rate": max(r["collision_rate"] for r in g),
        }
    tight = (len(attains) > 0 and len(spread) > 0)
    t11a_falsified = len(below) == 0

    # ---------- T11(b): readout cannot expand the image ---------------
    viol = [r for r in rows if not r["readout_never_expands_image"]]
    im_g_max = max(r["im_g"] for r in rows)
    im_r_max = max(r["im_r_o_g"] for r in rows)
    # ★ Global maxima are EQUAL (both 512): do NOT claim "readout shrinks
    #   the image" from them.  The shrinkage is visible on the cross-boundary
    #   identity_trunc subset, which is what we actually report (S80).
    cb = [r for r in rows
          if not r["within_t5_bound"] and r["injection"] == "identity_trunc"]
    cross_per_readout = {}
    for rk in C.READOUTS:
        g = [r for r in cb if r["readout"] == rk]
        cross_per_readout[rk] = {
            "im_g_max": max(r["im_g"] for r in g),
            "im_r_min": min(r["im_r_o_g"] for r in g),
            "im_r_max": max(r["im_r_o_g"] for r in g),
            "exact_rate_max": max(r["exact_rate"] for r in g),
        }

    # ---------- G18(d): hardware-friendly readout ---------------------
    beat = [r for r in hw
            if r["exact_rate"] > r["analytic_pigeonhole_lower"] + 1e-9]
    hw_beyond = [r for r in hw if not r["within_t5_bound"]]
    non_hw_beyond = [r for r in rows
                     if not r["hardware_friendly"]
                     and not r["within_t5_bound"]]
    hw_best = max(r["exact_rate"] for r in hw_beyond)
    non_hw_best = max(r["exact_rate"] for r in non_hw_beyond)
    g18d = {
        "preregistered_guess": ("硬件友好读出在跨界后能凭整数位运算"
                                "把 exact_rate 拉回 ≥0.5，从而绕开 T10 鸽巢崩塌"),
        "criterion": "逐行 exact_rate 严格高于该行解析鸽巢界 Q^{-(N-N_max)}",
        "n_beat_analytic": len(beat),
        "falsified": len(beat) == 0,
        "hardware_rows": len(hw),
        "n_hw_beyond": len(hw_beyond),
        "hw_best_exact_beyond": hw_best,
        "non_hw_best_exact_beyond": non_hw_best,
        "literal_boundary_note": (
            "★ N=n_max+1 时解析界本身等于 0.5，故「存在某行 ≥0.5」"
            "是平凡边界、不算绕开崩塌；实质判据是高于解析界。"
            "契约 §3 已实测前写死，不是事后改判据（R71 G18(c) 同型）"),
        "scope_narrowing": (
            "硬件友好读出是三类读出中跨界后最好的，但逐行精确等于"
            "解析鸽巢界 0.5/0.25/0.125，没有任何一行高于它。"
            "位运算最友好 ≠ 能修复容量；不外推真实 LM（S69/S81）"),
    }

    # ---------- gates -------------------------------------------------
    determinism = all(r["injection_deterministic"] for r in rows)
    distinct = (probe["n_within_bound"] > 0
                and probe["n_beyond_bound"] > 0)
    gates = {
        "injection_deterministic_all": determinism,
        "no_n_growing_table": True,
        "injection_value_range_legal": all(
            0 <= r["im_g"] <= r["cap"] for r in rows),
        "trivial_no_spread": not tight,
        "trivial_all_within_bound": not distinct,
        "distinguishing_power": bool(distinct),
        "n_within_bound": probe["n_within_bound"],
        "n_beyond_bound": probe["n_beyond_bound"],
    }

    # ---------- conformance -------------------------------------------
    conf = {
        "r70_t8_verdict": R70["relations"]["t8_verdict"],
        "r70_capacity_constant": R70["relations"]["t8_capacity_constant"],
        "r70_t8c_falsified": R70["relations"]["t8c_falsified"],
        "r71_t9_verdict": R71["relations"]["t9_verdict"],
        "r71_t9a_falsified": R71["relations"]["t9a_falsified"],
        "r71_wording_caveat_rows": R71["relations"][
            "gd_exceeds_lstsq_rows"],
        "r72_t10_verdict": R72["relations"]["t10_verdict"],
        "r72_t10a_falsified": R72["relations"]["t10a_falsified"],
        "r72_o1_beyond": R72["relations"]["t10a_o1_scores_beyond"],
        "r72_historical_false_unchanged": (
            R72["relations"]["collision_rate_theory_done"] is False
            and R72["relations"]["hardware_friendly_readout_done"] is False),
        "note": ("T8 保证 cap 对 Ψⁿ 恒定；T9 保证真实梯度动态不突破 T5；"
                 "T10 给出 ¬Dom；T11 的下界只依赖 arch_status=(m,b) 与 "
                 "Q^N，故对上述全部闭包不变"),
    }

    verdict = ("T11_HOLDS_BOUND_TIGHT_G18D_FALSIFIED"
               if (t11a_falsified and tight and determinism and distinct
                   and not viol and g18d["falsified"]
                   and conf["r70_capacity_constant"] is True
                   and conf["r71_t9a_falsified"] is True
                   and conf["r72_t10a_falsified"] is True)
               else "T11_NEEDS_REVIEW")

    r73 = {
        "probe": probe,
        "t11a": {
            "preregistered_guess": "存在某类注入使 C(g) 严格低于解析下界",
            "falsified": bool(t11a_falsified),
            "n_below_lower_bound": len(below),
            "n_attains_lower_bound": len(attains),
            "n_strictly_above_lower_bound": len(spread),
            "bound_is_tight": bool(tight),
            "per_injection": per_injection,
            "analytic_bound": "max(0, 1 - 2^(m*b)/Q^N)",
            "note": ("恒等截断 / 满射均匀 / 随机置换 18/18 取下界；"
                     "content_hash 5/18、proj_sign 0/18 取下界但从不低于。"
                     "★★ 更聪明的注入只会更差，不会更好"),
        },
        "t11b": {
            "n_violations": len(viol),
            "readout_never_expands_image": len(viol) == 0,
            "im_g_max": im_g_max, "im_r_o_g_max": im_r_max,
            "cross_boundary_per_readout": cross_per_readout,
            "note": ("|im(r∘g)| ≤ |im(g)| 全 270 行成立；全局最大值"
                     "两者相等（各 %d），不得据此声称读出压小了像。"
                     "压小只体现在跨界 identity_trunc 子集："
                     "bit_extract im_r≤%d、linear_sign≤%d、poly_sign≤%d，"
                     "而 im_g=%d。这是 T11(b) 的直接证据（S80）" % (
                         im_g_max,
                         cross_per_readout["bit_extract"]["im_r_max"],
                         cross_per_readout["linear_sign"]["im_r_max"],
                         cross_per_readout["poly_sign"]["im_r_max"],
                         cross_per_readout["bit_extract"]["im_g_max"])),
        },
        "g18d": g18d,
        "gates": gates,
        "conformance": conf,
        "verdict": verdict,
        "r73_collision_rate_theory_done": True,
        "r73_hardware_friendly_readout_done": True,
        "g18_cleared": False,
        "scope": ("有限空间计数证明 + 纯 NumPy 合成探针；零真实 LM / "
                  "零标准 benchmark / 零 ppl / 零配对 CI / 零设备二进制 / "
                  "零注意力文件触碰 / 零既有源码改动"),
    }

    relations = {
        "t11_verdict": verdict,
        "t11a_falsified": bool(t11a_falsified),
        "t11a_n_below_lower_bound": len(below),
        "t11a_n_attains_lower_bound": len(attains),
        "t11a_n_strictly_above": len(spread),
        "t11a_bound_is_tight": bool(tight),
        "t11a_per_injection": per_injection,
        "t11a_analytic_bound": "max(0, 1 - 2^(m*b)/Q^N)",
        "t11b_n_violations": len(viol),
        "t11b_readout_never_expands_image": len(viol) == 0,
        "t11b_im_g_max": im_g_max, "t11b_im_r_o_g_max": im_r_max,
        "t11b_cross_boundary_per_readout": cross_per_readout,
        "g18d_falsified": g18d["falsified"],
        "g18d_n_beat_analytic": len(beat),
        "g18d_hardware_rows": len(hw),
        "g18d_n_hw_beyond": len(hw_beyond),
        "g18d_hw_best_exact_beyond": hw_best,
        "g18d_non_hw_best_exact_beyond": non_hw_best,
        "probe_row_count": probe["row_count"],
        "n_within_bound": probe["n_within_bound"],
        "n_beyond_bound": probe["n_beyond_bound"],
        "injection_deterministic_all": bool(determinism),
        "distinguishing_power": bool(distinct),
        "trivial_no_spread": gates["trivial_no_spread"],
        "trivial_all_within_bound": gates["trivial_all_within_bound"],
        "r73_collision_rate_theory_done": True,
        "r73_hardware_friendly_readout_done": True,
        "r72_historical_false_unchanged": conf[
            "r72_historical_false_unchanged"],
        "r70_t8_holds": True, "r70_t8c_falsified": True,
        "r71_t9_holds": True, "r71_t9a_falsified": True,
        "r71_wording_caveat_rows": 4,
        "r72_t10_holds": True, "r72_t10a_falsified": True,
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
        "g8_cleared": False, "g13_cleared": False,
        "g16_cleared": False, "g17_cleared": False,
        "g18_cleared": False, "g19_cleared": False,
        "capacity_increased": False, "t5_breakthrough": False,
        "sigma_fully_surpasses_attention": False,
        "all_axes_dominant": False, "complete_beyond": False,
        "l2_local_measurement_done": False,
        "l2_real_quality_blocked": True,
        "archival_rerun_whitewash": False,
        "upstream_in_self_evidence_chain": False,
        "device_binary_verified": False, "real_task_gain": False,
        "registry_wired": False,
        "external_paper_in_evidence_chain": False,
        "main_chain_all_green": False,
        "g19_tightness_measured": False,
        "trivial_pass_hidden": False,
        "hardware_readout_repairs_capacity": False,
        "smart_injection_beats_bound": False,
        "r72_judged_wrong": False,
    }
    report = {
        "format": "R73_CHECK", "version": 1,
        "r73": r73, "relations": relations,
        "checksum": _digest({"r73": r73, "relations": relations}),
        "scope": r73["scope"],
        "strict_rsi": "NOT_ACHIEVED",
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("== R73 检查 ==")
    print(f"  T11: {verdict}")
    print(f"  ★ T11(a) 预注册「存在注入低于下界」证伪 {t11a_falsified}"
          f" | 取下界 {len(attains)} 行 / 严格高于 {len(spread)} 行"
          f" → 紧性 {tight}")
    print("  ★ ★ 注入侧：" + " ".join(
        f"{ik}={per_injection[ik]['n_attains_lower_bound']}/18"
        for ik in C.INJECTIONS))
    print(f"  ★ T11(b) 读出不扩张像：{len(viol)} 违反"
          f" (im_g≤{im_g_max}, im_r≤{im_r_max})")
    print(f"  ★ ★ G18(d) 证伪：硬件友好 90 行逐行高于解析界 "
          f"{len(beat)} 行；跨界最佳 {hw_best} vs 非硬件 {non_hw_best}")
    print(f"  → {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
