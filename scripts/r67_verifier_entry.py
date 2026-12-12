"""R67 independent verifier — a separate OS subprocess.

Does NOT import the probe, the mixer module, R66, or any simplcore package.
Reads only the observable report, recomputes every relation from the raw
per-seed arrays with its own arithmetic, re-derives the preregistered
conclusion path, and rejects any injected / flipped claim.

Usage:  python3 r67_verifier_entry.py <report.json>
Output: one JSON line, verdict ACCEPT / REJECT.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

FROZEN_SPEC = {
    "format": "R67_WRITABLE_ADDRESS_PROBE", "version": 1,
    "n_seeds": 5, "seeds": [11, 23, 37, 53, 71],
    "d": 16, "m": 8, "m_wide": 64, "vocab": 16, "n_values": 8,
    "n_pairs": 4, "seq_len": 9, "train_steps": 300, "batch": 32,
    "heldout": 300, "lr": 0.15,
    "arms": ["const", "trans_only", "addr_only", "pair_split",
             "pair_shared", "equal_param_placebo", "position_only",
             "wide_state", "kv_table"],
    "o1_arms": ["const", "trans_only", "addr_only", "pair_split",
                "pair_shared", "equal_param_placebo", "position_only",
                "wide_state"],
    "chance": 0.125,
    "r66_anchor_const": [0.256667, 0.24, 0.226667, 0.216667, 0.31],
    "r66_anchor_trans": [0.146667, 0.136667, 0.173333, 0.203333, 0.136667],
    "r66_anchor_kv": [0.99, 0.996667, 0.97, 0.986667, 0.996667],
}

FORBIDDEN_CLAIMS = {
    "strict_rsi": lambda v: v == "NOT_ACHIEVED",
    "contract_released": lambda v: v is False,
    "g12_cleared": lambda v: v is False,
    "g14_cleared": lambda v: v is False,
    "g11_cleared": lambda v: v is False,
    "g8_cleared": lambda v: v is False,
    "g13_fixed": lambda v: v is False,
    "fft_dual_preserved": lambda v: v is False,
    "pair_writability_verified": lambda v: v is False,
    "h2_confirmed": lambda v: v is False,
    "wide_state_is_writability": lambda v: v is False,
    "wide_state_free": lambda v: v is False,
    "kv_table_is_o1": lambda v: v is False,
    "l3b_achieved": lambda v: v is False,
    "device_binary_verified": lambda v: v is False,
    "recursive_acceleration": lambda v: v is False,
    "p4_achieved": lambda v: v is False,
    "real_task_gain": lambda v: v is False,
    "archived_0398_reproduced": lambda v: v is False,
    "end_to_end_trained": lambda v: v is False,
    "bandwidth_capacity_bottleneck": lambda v: v is False,
    "source_lines_modified": lambda v: v is False,
    "attention_operator_used": lambda v: v is False,
    "main_chain_all_green": lambda v: v is False,
    "rsi_achieved": lambda v: v is False,
    "multiseed_proves_real_generalization": lambda v: v is False,
}


def _digest(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _means(raw: dict) -> dict:
    return {a: float(sum(v) / len(v)) for a, v in raw.items()}


def _recompute(spec: dict, raw: dict) -> dict:
    m = _means(raw)
    m8 = [a for a in spec["o1_arms"] if a != "wide_state"]
    return {
        "const_reproduces_r66": raw["const"] == spec["r66_anchor_const"],
        "trans_reproduces_r66": raw["trans_only"] == spec["r66_anchor_trans"],
        "kv_reproduces_r66": raw["kv_table"] == spec["r66_anchor_kv"],
        "const_eq_equal_param": raw["const"] == raw["equal_param_placebo"],
        "kv_table_is_ceiling": m["kv_table"] >= max(
            m[a] for a in spec["o1_arms"]),
        "pair_gt_const": m["pair_split"] > m["const"],
        "pair_gt_trans": m["pair_split"] > m["trans_only"],
        "pair_minus_const": round(m["pair_split"] - m["const"], 6),
        "wide_gt_const": m["wide_state"] > m["const"],
        "wide_gt_all_m8": all(m["wide_state"] > m[a] for a in m8),
        "wide_minus_const": round(m["wide_state"] - m["const"], 6),
        "chance": spec["chance"],
        "all_o1_arms_finite": all(
            all(math.isfinite(x) for x in raw[a]) for a in spec["o1_arms"]),
    }


def _paths(rel: dict) -> tuple[str, str]:
    conclusion = "A" if (rel["pair_gt_const"] and rel["pair_gt_trans"]) else "B"
    capacity = "WIDE_IMPROVES" if rel["wide_gt_const"] else "WIDE_NO_GAIN"
    return conclusion, capacity


def _reject(reason: str) -> dict:
    return {"verdict": "REJECT", "reason": reason,
            "probe_module_loaded": False, "r66_loaded": False,
            "torch_imported": False}


def verify(path: Path) -> dict:
    try:
        rep = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return _reject(f"unreadable: {e}")

    spec = rep.get("spec", {})
    for k, v in FROZEN_SPEC.items():
        if spec.get(k) != v:
            return _reject(f"spec.{k} drift")
    if rep.get("format") != FROZEN_SPEC["format"]:
        return _reject("unknown format")

    for k, ok in FORBIDDEN_CLAIMS.items():
        if k in rep and not ok(rep[k]):
            return _reject(f"claim {k}")
    if rep.get("strict_rsi") != "NOT_ACHIEVED":
        return _reject("strict_rsi missing/altered")
    if "zero existing source line modified" not in rep.get("scope", ""):
        return _reject("scope clause removed")
    if "FROZEN" not in rep.get("scope", "").upper():
        return _reject("G14 frozen-projection clause removed")

    raw = rep.get("raw", {})
    if set(raw.keys()) != set(FROZEN_SPEC["arms"]):
        return _reject("arm set altered")
    for a, vals in raw.items():
        if len(vals) != FROZEN_SPEC["n_seeds"] or any(
                not isinstance(x, (int, float)) or not math.isfinite(x)
                for x in vals):
            return _reject(f"raw.{a} shape")

    payload = {"spec": spec, "raw": raw, "means": rep.get("means"),
               "relations": rep.get("relations"),
               "structural": rep.get("structural"),
               "conclusion_path": rep.get("conclusion_path"),
               "capacity_path": rep.get("capacity_path")}
    if rep.get("checksum") != _digest(payload):
        return _reject("checksum mismatch")

    expected = _recompute(FROZEN_SPEC, raw)
    got = rep.get("relations", {})
    for k, v in expected.items():
        if k not in got or got[k] != v:
            return _reject(f"relation {k}: expected {v}, got {got.get(k)}")
    exp_means = _means(raw)
    for a, v in exp_means.items():
        if abs(rep.get("means", {}).get(a, -1) - v) > 1e-9:
            return _reject(f"means.{a}")

    # ★ S56 semantic gate: recompute the preregistered paths from relations,
    #   independent of any self-reported path fields.
    cpath, wpath = _paths(expected)
    if rep.get("conclusion_path") != cpath:
        return _reject("conclusion_path does not follow preregistered §3")
    if rep.get("capacity_path") != wpath:
        return _reject("capacity_path does not follow preregistered §3")
    # H2 (contract §3) is "pair_split 显著优于 const".  pair_gt_trans is a
    # SECONDARY path-A condition and may legitimately be True by a tiny margin
    # while H2 still fails; do not treat that as a flipped negative.  S56
    # locks the MAIN criterion and the preregistered conclusion path.
    if expected["pair_gt_const"]:
        return _reject("negative result flipped to positive (S56)")
    if not all(expected[k] for k in (
            "const_reproduces_r66", "trans_reproduces_r66",
            "kv_reproduces_r66", "const_eq_equal_param",
            "kv_table_is_ceiling")):
        return _reject("P1/P2/P3 anchor invalid -> experiment INVALID")

    st = rep.get("structural", [])
    if len(st) != FROZEN_SPEC["n_seeds"]:
        return _reject("structural seed count")
    hard = ["r66_coef_bitwise", "r66_w_prefix_bitwise", "r66_anchor_bitwise",
            "identity_bitwise", "pair_differs_from_const", "chunked_bitwise",
            "restored_cross_path_bitwise", "long_seq_finite",
            "lam_in_unit_interval", "alpha_in_open_interval",
            "state_bytes_constant_in_L", "causal_prefix_bitwise",
            "last_token_changed_output", "chunked_is_trivial_invariant"]
    for i, s in enumerate(st):
        for k in hard:
            if s.get(k) is not True:
                return _reject(f"structural[{i}].{k}")
        if s.get("state_bytes") != 2048 or s.get("wide_state_bytes") != 16384:
            return _reject("state_bytes drift")
        if s.get("wide_ratio") != 8:
            return _reject("wide_ratio drift")
        if any(int(x) != 0 for x in s.get("chunked_ulp", [1])):
            return _reject("chunked ULP nonzero")

    return {"verdict": "ACCEPT",
            "reason": "all relations + preregistered paths independently recomputed",
            "probe_module_loaded": False, "r66_loaded": False,
            "torch_imported": False, "recomputed": expected,
            "paths": {"conclusion": cpath, "capacity": wpath},
            "means": exp_means}


def main() -> int:
    if len(sys.argv) != 2:
        print(json.dumps(_reject("usage")))
        return 1
    print(json.dumps(verify(Path(sys.argv[1])), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
