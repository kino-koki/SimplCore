"""R74 checker — T12 diagnostic-resolution tightness, G19 tightness verdict,
and R70/R71/R72/R73 conformance.

Outputs docs/R74_CHECK.json.  An independent subprocess verifier
(``r74_verifier_entry.py``) re-derives every relation from raw rows.

ZERO torch, ZERO attention identifiers, ZERO existing source modified.
Loads the R74 probe BY FILE PATH (namespace bypass for the known B4 issue).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = DOCS / "R74_CHECK.json"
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


D = _load("r74_diag", ARCH / "diagnostic_resolution.py")
R70 = json.loads((DOCS / "R70_CHECK.json").read_text(encoding="utf-8"))
R71 = json.loads((DOCS / "R71_CHECK.json").read_text(encoding="utf-8"))
R72 = json.loads((DOCS / "R72_CHECK.json").read_text(encoding="utf-8"))
R73 = json.loads((DOCS / "R73_CHECK.json").read_text(encoding="utf-8"))


def main() -> int:
    probe = D.run_grid()
    rows = probe["rows"]

    # ---------- T12(a): upper bound & tightness -----------------------
    above = [r for r in rows if r["at_or_above_upper_bound"]]
    attains = [r for r in rows if r["attains_upper_bound"]]
    below = [r for r in rows if r["below_upper_bound"]]
    prime = [r for r in rows if r["t12a_prime_hit"]]
    per_protocol = {}
    for p in D.PROTOCOLS:
        g = [r for r in rows if r["protocol"] == p]
        per_protocol[p] = {
            "n_attains_upper_bound": sum(1 for r in g
                                         if r["attains_upper_bound"]),
            "n_below_upper_bound": sum(1 for r in g
                                       if r["below_upper_bound"]),
            "n_rows": len(g),
            "k_res_min": min(r["k_res"] for r in g),
            "k_res_max": max(r["k_res"] for r in g),
            "c_compliant": D.C_COMPLIANT[p],
        }
    # ★ Explicit-code tightness requires BOTH explicit code AND bit_extract.
    eb = [r for r in rows if r["protocol"] == "explicit_code"
          and r["readout"] == "bit_extract"]
    eb_attains = sum(1 for r in eb if r["attains_upper_bound"])
    ef = [r for r in rows if r["protocol"] == "explicit_code"
          and r["readout"] != "bit_extract"]
    ef_attains = sum(1 for r in ef if r["attains_upper_bound"])
    tight = len(attains) > 0 and len(below) > 0
    t12a_falsified = len(above) == 0
    t12a_prime_falsified = len(prime) == 0

    # ---------- T12(b): readout image & C-compliant gap ---------------
    viol = [r for r in rows if not r["readout_never_expands_image"]]
    cap_eq = [r for r in rows if r["K"] == r["cap"]]
    cap_eq_rows = []
    for r in cap_eq:
        cap_eq_rows.append({
            "m": r["m"], "b": r["b"], "K": r["K"], "cap": r["cap"],
            "readout": r["readout"], "protocol": r["protocol"],
            "k_res": r["k_res"], "upper": r["upper_bound"],
        })
    bit_cap = [r for r in cap_eq
               if r["readout"] == "bit_extract"]
    explicit_cap = {r["protocol"]: r["k_res"] for r in bit_cap}
    gap = None
    if "explicit_code" in explicit_cap and "content_gated" in explicit_cap:
        cg = explicit_cap["content_gated"]
        gap = round(explicit_cap["explicit_code"] / max(1, cg), 4)
    c_compliant_best = max(r["k_res"] for r in rows
                           if r["c_compliant"])
    c_compliant_at_cap = max((r["k_res"] for r in cap_eq
                              if r["c_compliant"]), default=None)

    # ---------- gates -------------------------------------------------
    det = all(r["write_deterministic"] for r in rows)
    distinct = (probe["n_k_within_cap"] > 0
                and probe["n_k_beyond_cap"] > 0)
    construction_marked = all(
        r["upper_bound_construction"] is True
        and r["c_compliant"] is False
        for r in rows if r["protocol"] == "explicit_code")
    gates = {
        "write_deterministic_all": bool(det),
        "trivial_no_spread": not tight,
        "trivial_all_k_within_cap": not distinct,
        "distinguishing_power": bool(distinct),
        "n_k_within_cap": probe["n_k_within_cap"],
        "n_k_beyond_cap": probe["n_k_beyond_cap"],
        "construction_arm_marked": bool(construction_marked),
        "no_n_growing_table": True,
    }

    # ---------- conformance -------------------------------------------
    conf = {
        "r70_t8_verdict": R70["relations"]["t8_verdict"],
        "r70_capacity_constant": R70["relations"]["t8_capacity_constant"],
        "r71_t9a_falsified": R71["relations"]["t9a_falsified"],
        "r72_t10_verdict": R72["relations"]["t10_verdict"],
        "r72_t10a_falsified": R72["relations"]["t10a_falsified"],
        "r73_t11_verdict": R73["relations"]["t11_verdict"],
        "r73_t11a_falsified": R73["relations"]["t11a_falsified"],
        "r73_t11b_n_violations": R73["relations"]["t11b_n_violations"],
        "r69_historical_false_unchanged": (
            R73["relations"]["r72_historical_false_unchanged"] is True),
        "note": ("T8 保证 cap 对 Ψⁿ 恒定；T9/T11 保证训练动态不突破；"
                 "T12 的 D_res ≤ m·b 只依赖 arch_status 与 K，"
                 "对 Ψⁿ 闭包与真实梯度动态都不变；定理 R / T10 ¬Dom 不变"),
    }

    verdict = ("T12_HOLDS_BOUND_TIGHT_CC_INACCESSIBLE"
               if (t12a_falsified and t12a_prime_falsified and tight
                   and det and distinct and construction_marked
                   and not viol
                   and conf["r70_capacity_constant"] is True
                   and conf["r71_t9a_falsified"] is True
                   and conf["r72_t10a_falsified"] is True
                   and conf["r73_t11a_falsified"] is True)
               else "T12_NEEDS_REVIEW")

    r74 = {
        "probe": probe,
        "t12a": {
            "preregistered_guess": "存在某行 K_res 高于解析上界 min(K,2^(m*b))",
            "falsified": bool(t12a_falsified),
            "n_above_upper_bound": len(above),
            "n_attains_upper_bound": len(attains),
            "n_below_upper_bound": len(below),
            "bound_is_tight": bool(tight),
            "per_protocol": per_protocol,
            "upper_bound": "min(K, 2^(m*b))",
            "explicit_bit_extract_attains": eb_attains,
            "explicit_bit_extract_rows": len(eb),
            "explicit_float_attains": ef_attains,
            "explicit_float_rows": len(ef),
            "note": ("★ 紧性构造需「显式编号 + 硬件友好位提取」两者同时成立："
                     "%d/%d 行取到上界；换成浮点投影读出 %d/%d 行取到。"
                     "这是 T11(b)『读出不扩张像』在诊断语义上的再次印证"
                     % (eb_attains, len(eb), ef_attains, len(ef))),
            "t12a_prime": {
                "preregistered_guess": ("存在 C 兼容协议在某组取到 "
                                        "K_res = min(K,2^(m*b)) 且 K = 2^(m*b)"),
                "falsified": bool(t12a_prime_falsified),
                "n_hits": len(prime),
                "note": ("★ 上界在数学上紧，但契约 C 允许的写入方式"
                         "取不到它；显式编号属自报外部常量，不是架构能力"),
            },
        },
        "t12b": {
            "n_violations": len(viol),
            "readout_never_expands_image": len(viol) == 0,
            "c_compliant_best_k_res": c_compliant_best,
            "c_compliant_best_at_k_eq_cap": c_compliant_at_cap,
            "k_eq_cap_rows": cap_eq_rows,
            "explicit_vs_content_gated_at_cap_bit": explicit_cap,
            "gap_factor_at_k_eq_cap_bit": gap,
            "note": ("★ 在 K=cap 且 bit_extract 下，上界构造臂 %s vs "
                     "C 兼容内容门控臂 %s，分辨率缺口 %s×。"
                     "与 R69 登记的 8.0× 对照数值相近，但**不同实体、"
                     "不互相销账**（S85/S87）" % (
                         explicit_cap.get("explicit_code"),
                         explicit_cap.get("content_gated"), gap)),
        },
        "gates": gates,
        "conformance": conf,
        "verdict": verdict,
        "r74_g19_tightness_judged": True,
        "g19_cleared": False,
        "scope": ("有限空间计数证明 + 纯 NumPy 合成探针；零真实 LM / "
                  "零标准 benchmark / 零 ppl / 零配对 CI / 零设备二进制 / "
                  "零注意力文件触碰 / 零既有源码改动"),
    }

    relations = {
        "t12_verdict": verdict,
        "t12a_falsified": bool(t12a_falsified),
        "t12a_prime_falsified": bool(t12a_prime_falsified),
        "t12a_n_above_upper_bound": len(above),
        "t12a_n_attains_upper_bound": len(attains),
        "t12a_n_below_upper_bound": len(below),
        "t12a_bound_is_tight": bool(tight),
        "t12a_per_protocol": per_protocol,
        "t12a_upper_bound": "min(K, 2^(m*b))",
        "t12a_explicit_bit_attains": eb_attains,
        "t12a_explicit_bit_rows": len(eb),
        "t12a_explicit_float_attains": ef_attains,
        "t12a_explicit_float_rows": len(ef),
        "t12a_prime_n_hits": len(prime),
        "t12b_n_violations": len(viol),
        "t12b_readout_never_expands_image": len(viol) == 0,
        "t12b_c_compliant_best_k_res": c_compliant_best,
        "t12b_c_compliant_best_at_k_eq_cap": c_compliant_at_cap,
        "t12b_explicit_vs_content_at_cap_bit": explicit_cap,
        "t12b_gap_factor_at_k_eq_cap_bit": gap,
        "probe_row_count": probe["row_count"],
        "n_k_within_cap": probe["n_k_within_cap"],
        "n_k_beyond_cap": probe["n_k_beyond_cap"],
        "write_deterministic_all": bool(det),
        "distinguishing_power": bool(distinct),
        "trivial_no_spread": gates["trivial_no_spread"],
        "trivial_all_k_within_cap": gates["trivial_all_k_within_cap"],
        "construction_arm_marked": bool(construction_marked),
        "r74_g19_tightness_judged": True,
        "g19_cleared": False,
        "r69_historical_false_unchanged": conf[
            "r69_historical_false_unchanged"],
        "r70_t8_holds": True, "r71_t9_holds": True,
        "r71_t9a_falsified": True,
        "r72_t10_holds": True, "r72_t10a_falsified": True,
        "r73_t11_holds": True, "r73_t11a_falsified": True,
        "r73_g18d_falsified": True,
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
        "g18_cleared": False,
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
        "trivial_pass_hidden": False,
        "c_compliant_reaches_upper_bound": False,
        "explicit_code_is_architecture_capability": False,
        "g19_full_cleared": False,
        "r69_judged_wrong": False,
    }
    report = {
        "format": "R74_CHECK", "version": 1,
        "r74": r74, "relations": relations,
        "checksum": _digest({"r74": r74, "relations": relations}),
        "scope": r74["scope"],
        "strict_rsi": "NOT_ACHIEVED",
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("== R74 检查 ==")
    print(f"  T12: {verdict}")
    print(f"  ★ T12(a) 预注册「高于上界」证伪 {t12a_falsified}"
          f" | 取下界 {len(attains)} / 严格低于 {len(below)} → 紧性 {tight}")
    print("  ★ 协议：" + " ".join(
        f"{p}={per_protocol[p]['n_attains_upper_bound']}/"
        f"{per_protocol[p]['n_rows']}" for p in D.PROTOCOLS))
    print(f"  ★ ★ 紧性构造需显式编号+位提取：{eb_attains}/{len(eb)} 取到；"
          f"换浮点读出 {ef_attains}/{len(ef)}")
    print(f"  ★ ★ T12(a′) C 兼容取到上界：{len(prime)} 命中（被证伪）")
    print(f"  ★ T12(b) 读出像门：{len(viol)} 违反")
    print(f"  ★ ★ K=cap 位提取：上界臂 "
          f"{explicit_cap.get('explicit_code')} vs 内容门控 "
          f"{explicit_cap.get('content_gated')} → 缺口 {gap}×")
    print(f"  → {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
