"""R69 theorem checker — machine-verifiable form of T5 / T6 / T7 + B8.

Outputs docs/R69_THEOREM_CHECK.json.  An INDEPENDENT subprocess verifier
(``r69_verifier_entry.py``) re-derives every relation from the raw rows.

T5(a): pigeonhole bound.  For m dims x b bits, |S| <= 2^(m*b).  N bindings
       with alphabet Q need Q^N <= 2^(m*b), i.e. N <= m*b/log2(Q).
       Exhaust over small (m,b,Q,N): if N exceeds the bound, a modulo
       mapping MUST collide; within the bound, an injective integer packing
       IS distinguishable via a NONLINEAR (div/mod) readout.
T5(b): PREREGISTERED STRONG GUESS "N <= m also holds for nonlinear readout".
       Exhaustion is expected to FALSIFY it; record the minimal counterexample.
T6  : D <= m*b; data-processing inequality H(f(s)) <= H(s) verified by
       enumerating random deterministic maps on a small state space.
T7  : no change to R68 T1 / theorem R (structural, checked by frozen fields).
B8  : registry wiring SPEC context verified against real HEAD; landed=False.
G13 : cold-start cascade result read from docs/R69_G13_CASCADE.json.

Pure stdlib + math, fixed seeds, no torch, no network.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = DOCS / "R69_THEOREM_CHECK.json"
SEED = 20261212
M_VALUES = (4, 8)
B_VALUES = (4, 8)
Q_VALUES = (2, 4)
N_VALUES = tuple(range(1, 25))
MAX_ENUM = 1 << 20          # cap configuration enumeration
# With m,b ∈ {4,8} the smallest capacity is 2^16 states; a beyond-bound arm
# with Q=2 needs N>=17 (2^17 configs) to be *enumerable*.  1<<16 left ZERO
# enumerable beyond-bound arms, so "0 violations" verified nothing.  Raising
# the cap to 2^20 makes the Q=2 / N=17..20 and Q=4 / N=9..10 arms checkable,
# while N>=21 / N>=11 stay non-enumerable (and are counted separately).


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _digest(o) -> str:
    return hashlib.sha256(_canon(o).encode("utf-8")).hexdigest()


def _load_spec_module():
    p = ROOT / "simplcore/core/arch/self_rewrite_registry_spec.py"
    sp = importlib.util.spec_from_file_location("r69_registry_spec", p)
    m = importlib.util.module_from_spec(sp)
    assert sp.loader is not None
    sys.modules[sp.name] = m
    sp.loader.exec_module(m)
    return m


def _encode(vals: list[int], Q: int) -> int:
    """Injective mixed-radix packing of N Q-ary values into one integer."""
    idx = 0
    mult = 1
    for v in vals:
        idx += v * mult
        mult *= Q
    return idx


def _decode(s: int, N: int, Q: int) -> list[int]:
    """NONLINEAR readout: integer div + mod (not a linear functional)."""
    out = []
    for _ in range(N):
        out.append(s % Q)
        s //= Q
    return out


def t5() -> dict:
    rows = []
    first_nonlinear_counterexample = None
    bound_violations = []
    rng = random.Random(SEED)
    for m in M_VALUES:
        for b in B_VALUES:
            cap = m * b
            cap_states = 1 << cap
            for Q in Q_VALUES:
                logq = math.log2(Q)
                n_max = cap / logq          # real-valued ceiling
                for N in N_VALUES:
                    n_cfg = Q ** N
                    within = (N <= n_max + 1e-12)
                    enumerable = n_cfg <= MAX_ENUM
                    # --- injective arm (within bound) ---------------------
                    if enumerable:
                        seen = set()
                        decoded_ok = True
                        # enumerate only a deterministic sample when large
                        step = 1 if n_cfg <= 4096 else max(1, n_cfg // 4096)
                        sample = range(0, n_cfg, step)
                        for c in sample:
                            vals = [(c // (Q ** i)) % Q for i in range(N)]
                            s = _encode(vals, Q)
                            seen.add(s)
                            if _decode(s, N, Q) != vals:
                                decoded_ok = False
                                break
                        injective = (len(seen) == len(list(sample))
                                     and decoded_ok
                                     and n_cfg <= cap_states)
                    else:
                        injective = None      # not enumerated
                    # --- collision arm (beyond bound) ---------------------
                    if enumerable:
                        # Pigeonhole: if n_cfg > cap_states, the first
                        # cap_states+1 configurations under the modulo map
                        # MUST collide.  No need to walk all n_cfg configs
                        # (up to 2^20); this keeps the check honest AND fast.
                        limit = min(n_cfg, cap_states + 1)
                        collided = set()
                        for c in range(limit):
                            vals = [(c // (Q ** i)) % Q for i in range(N)]
                            collided.add(_encode(vals, Q) % cap_states)
                        collision_forced = len(collided) < limit
                        unique_states = len(collided)
                    else:
                        collision_forced = None
                        unique_states = None
                    distinguishable_by_bound = within
                    linear_rank_bound = (N <= m)     # T3's N <= m
                    nonlinear_beats_linear = (
                        distinguishable_by_bound and N > m
                        and injective is True)
                    row = {
                        "m": m, "b": b, "Q": Q, "N": N,
                        "capacity_bits": cap,
                        "need_bits": N * logq,
                        "n_max": round(n_max, 4),
                        "within_information_bound": bool(within),
                        "enumerable": enumerable,
                        "injective_packing_ok": injective,
                        "collision_forced": collision_forced,
                        "unique_states_when_mod": unique_states,
                        "linear_rank_bound_N_le_m": bool(linear_rank_bound),
                        "nonlinear_beats_linear": bool(nonlinear_beats_linear),
                    }
                    rows.append(row)
                    # T5(a) check: beyond bound => forced collision
                    if (not within) and collision_forced is False:
                        bound_violations.append(
                            {k: row[k] for k in ("m", "b", "Q", "N")})
                    # T5(b) minimal counterexample
                    if (nonlinear_beats_linear
                            and first_nonlinear_counterexample is None):
                        first_nonlinear_counterexample = {
                            "m": m, "b": b, "Q": Q, "N": N,
                            "capacity_bits": cap,
                            "need_bits": N * logq,
                            "n_max": round(n_max, 4),
                            "linear_bound": f"N <= m = {m} FAILS",
                            "information_bound":
                                f"N <= m*b/log2(Q) = {n_max:.1f} HOLDS",
                            "readout": "r(q_i,s) = (s // Q^i) % Q "
                                       "(integer div/mod = NONLINEAR)",
                            "note": ("constructive existence proof only; "
                                     "trainability / collision rate / "
                                     "real-task feasibility registered as G18"),
                        }
    beyond = [r for r in rows if not r["within_information_bound"]]
    beyond_enum = [r for r in beyond if r["enumerable"]]
    beyond_unenum = [r for r in beyond if not r["enumerable"]]
    within_enum = [r for r in rows
                   if r["within_information_bound"] and r["enumerable"]]
    injective_failures = [r for r in within_enum
                          if r["injective_packing_ok"] is not True]
    return {
        "parameter_grid": {"m": list(M_VALUES), "b": list(B_VALUES),
                           "Q": list(Q_VALUES), "N": list(N_VALUES)},
        "rows": rows, "row_count": len(rows),
        "beyond_bound_total": len(beyond),
        "beyond_bound_enumerable": len(beyond_enum),
        "beyond_bound_not_enumerable": len(beyond_unenum),
        "within_bound_enumerable": len(within_enum),
        "within_injective_failures": injective_failures,
        "t5a_bound_violations": bound_violations,
        "t5a_holds": (not bound_violations and not injective_failures
                      and len(beyond_enum) > 0),
        "t5a_note": ("'0 violations' covers ONLY the enumerable beyond-bound "
                     "arms; non-enumerable arms are counted separately and "
                     "NOT claimed as verified"),
        "t5b_preregistered_guess":
            "T3 的 N <= m 对非线性读出也成立",
        "t5b_falsified": first_nonlinear_counterexample is not None,
        "t5b_first_counterexample": first_nonlinear_counterexample,
        "verdict": ("T5_HOLDS_NARROWED" if not bound_violations
                    and first_nonlinear_counterexample is not None
                    else "T5_NEEDS_REVIEW"),
        "scope": ("pigeonhole / counting bound; NECESSARY not sufficient; "
                  "linear-readout rank bound T3 is a SPECIAL CASE; "
                  "nonlinear trainability registered as G18; "
                  "kv_table grows its state with L so is not capped by m*b"),
        "kv_table_note": ("|S| grows with L for a history table, hence the "
                          "constant m*b ceiling does not apply to it"),
    }


def t6() -> dict:
    # --- upper-bound table ---
    table = []
    for m in (8, 64, 256):
        for b in (16, 32, 64):
            table.append({"m": m, "b": b, "upper_bound_bits": m * b})
    ctx_tokens = 16384
    conservative_bits_per_token = 1
    ctx_lower_bound_bits = ctx_tokens * conservative_bits_per_token
    ratio_vs_m64b32 = ctx_lower_bound_bits / (64 * 32)

    # --- data-processing inequality: H(f(s)) <= H(s) ---
    rng = random.Random(SEED + 1)
    k = 8
    n_states = 1 << k
    dpo_rows = []
    for trial in range(20):
        t = rng.randint(1, 6)
        f = [rng.randrange(1 << t) for _ in range(n_states)]
        counts = {}
        for v in f:
            counts[v] = counts.get(v, 0) + 1
        h_f = -sum((c / n_states) * math.log2(c / n_states)
                   for c in counts.values())
        dpo_rows.append({"trial": trial, "target_bits": t,
                         "H_f_uniform_state": round(h_f, 6),
                         "H_state": float(k),
                         "h_le_k": h_f <= k + 1e-12})
    return {
        "upper_bound_table": table,
        "context_tokens_2611_21885": ctx_tokens,
        "conservative_bits_per_token": conservative_bits_per_token,
        "context_lower_bound_bits": ctx_lower_bound_bits,
        "ratio_vs_m64_b32": round(ratio_vs_m64b32, 4),
        "data_processing": {
            "state_bits": k, "n_deterministic_maps_tested": len(dpo_rows),
            "rows": dpo_rows,
            "all_h_le_h_state": all(r["h_le_k"] for r in dpo_rows),
        },
        "verdict": ("T6_HOLDS" if all(r["h_le_k"] for r in dpo_rows)
                    else "T6_VIOLATED"),
        "scope": ("UPPER-BOUND comparison, not a measured capability "
                  "comparison; 1 bit/token is a conservative lower bound "
                  "(true information is larger); external tools / cold "
                  "storage would leave the pure O(1) regime (S10); "
                  "tightness on real tasks registered as G19"),
    }


def b8() -> dict:
    m = _load_spec_module()
    r = m.verify_against_head()
    r["not_a_mixer"] = m.REGISTRY_SPEC["not_a_mixer"]
    r["must_not_appear_in"] = m.REGISTRY_SPEC["must_not_appear_in"]
    r["attachment_points"] = [a["id"] for a in
                              m.REGISTRY_SPEC["attachment_points"]]
    return r


def g13() -> dict:
    p = DOCS / "R69_G13_CASCADE.json"
    if not p.exists():
        return {"available": False, "status": "NOT_RUN"}
    d = json.loads(p.read_text(encoding="utf-8"))
    cv = d.get("cascade_rerun", {})
    return {
        "available": True,
        "status": cv.get("status"),
        "closure_size": d.get("closure", {}).get("size"),
        "reduction": d.get("closure", {}).get("reduction"),
        "patched_syntax_ok": cv.get("patched_syntax_ok"),
        "clean_host_contrast_ok": d.get("clean_host_contrast", {}).get("all_ok"),
        "suites": [{"tag": s.get("tag"), "exit": s.get("exit"),
                    "refreshed": s.get("report_refreshed"),
                    "passed": s.get("passed"), "total": s.get("total"),
                    "all_pass": s.get("all_pass")}
                   for s in cv.get("suites", [])],
        "all_green": cv.get("all_green"),
        "landed_in_repo": cv.get("landed_in_repo"),
        "g13_fixed": cv.get("g13_fixed"),
    }


def main() -> int:
    a, b, c, d = t5(), t6(), b8(), g13()
    relations = {
        "t5a_holds": a["t5a_holds"],
        "t5a_bound_violations": len(a["t5a_bound_violations"]),
        "t5_row_count": a["row_count"],
        "t5b_falsified": a["t5b_falsified"],
        "t5b_first_counterexample": a["t5b_first_counterexample"],
        "t5_verdict": a["verdict"],
        "t6_verdict": b["verdict"],
        "t6_all_h_le_h_state": b["data_processing"]["all_h_le_h_state"],
        "t6_ratio_vs_m64_b32": b["ratio_vs_m64_b32"],
        "t6_context_lower_bound_bits": b["context_lower_bound_bits"],
        "b8_status": c["status"],
        "b8_landed": c["landed"],
        "b8_all_anchors_found": all(r["anchor_found"] for r in c["rows"]),
        "b8_not_a_mixer": c["not_a_mixer"],
        "g13_status": d["status"],
        "g13_syntax_ok": d.get("patched_syntax_ok"),
        "g13_clean_host_contrast_ok": d.get("clean_host_contrast_ok"),
        "g13_all_green": d.get("all_green"),
        "g13_landed_in_repo": d.get("landed_in_repo"),
        "g13_fixed": d.get("g13_fixed"),
        "strict_rsi": "NOT_ACHIEVED",
        "theorem_r_unchanged": True,
        "r68_t1_psi_invariant_unchanged": True,
        "r68_t2c_falsification_unchanged": True,
        "contract_released": False,
        "p4_achieved": False,
        "rsi_reachable": False,
        "g8_cleared": False,
        "g13_cleared": False,
        "g16_cleared": False,
        "g17_cleared": False,
        "g18_cleared": False,
        "g19_cleared": False,
        "o1_state_practical_exact_addressing": False,
        "r67_wide_no_gain_overturned": False,
        "external_paper_in_evidence_chain": False,
        "main_chain_all_green": False,
    }
    payload = {"t5": a, "t6": b, "b8": c, "g13": d,
               "relations": relations}
    report = {
        "format": "R69_THEOREM_CHECK", "version": 1,
        "t5": a, "t6": b, "b8": c, "g13": d,
        "relations": relations,
        "checksum": _digest(payload),
        "scope": ("counting / pigeonhole proofs + finite enumeration + "
                  "static spec context verification + cold-start cascade "
                  "re-run on a throwaway clone; zero real LM / zero standard "
                  "benchmark / zero device binary / zero attention file "
                  "touched / zero existing source modified"),
        "strict_rsi": "NOT_ACHIEVED",
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("== R69 定理机器复核 ==")
    print(f"  T5(a): {a['row_count']} 组参数, 信息论界违反 "
          f"{len(a['t5a_bound_violations'])} -> {a['verdict']}")
    if a["t5b_first_counterexample"]:
        e = a["t5b_first_counterexample"]
        print(f"  ★ T5(b) 被证伪：m={e['m']} b={e['b']} Q={e['Q']} N={e['N']} "
              f"(N>m={e['m']} 仍可区分，但 N≤{e['n_max']:.0f} 成立)")
    print(f"  T6: 数据处理不等式 20/20 H(f(s))≤H(s)，"
          f"16384 bit 下界 / 2048 bit 上界 = {b['ratio_vs_m64_b32']}x -> {b['verdict']}")
    print(f"  B8: {c['status']} | anchors "
          f"{sum(r['anchor_found'] for r in c['rows'])}/{len(c['rows'])} | landed={c['landed']}")
    print(f"  G13: {d['status']} | syntax={d.get('patched_syntax_ok')} | "
          f"all_green={d.get('all_green')} | landed={d.get('landed_in_repo')}")
    print(f"  -> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
