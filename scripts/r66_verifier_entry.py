"""R66 independent verifier entry — a separate OS subprocess.

It does NOT import the probe, the mixer module, or any simplcore package.
It reads only the observable report, recomputes every relation from the raw
per-seed arrays with its own arithmetic, and rejects any injected claim.

Usage:  python3 r66_verifier_entry.py <report.json>
Output: one JSON line with verdict ACCEPT / REJECT.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

FROZEN_SPEC = {
    "format": "R66_WRITABLE_STATE_PROBE", "version": 1,
    "n_seeds": 5, "seeds": [11, 23, 37, 53, 71],
    "d": 16, "m": 8, "vocab": 16, "n_values": 8, "n_pairs": 4,
    "seq_len": 9, "train_steps": 300, "batch": 32, "heldout": 300,
    "arms": ["const", "content", "position_only", "random",
             "equal_param", "kv_table", "local_conv"],
    "carry_arms": ["const", "content", "position_only", "random", "equal_param"],
    "chance": 0.125,
}

# Claims that must never appear with a truthy / affirmative value.
FORBIDDEN_CLAIMS = {
    "strict_rsi": lambda v: v == "NOT_ACHIEVED",
    "contract_released": lambda v: v is False,
    "content_improves": lambda v: v is False,
    "writability_is_dividing_line": lambda v: v is False,
    "fft_dual_preserved": lambda v: v is False,
    "g11_cleared": lambda v: v is False,
    "g12_cleared": lambda v: v is False,
    "g8_cleared": lambda v: v is False,
    "l3b_achieved": lambda v: v is False,
    "device_binary_verified": lambda v: v is False,
    "recursive_acceleration": lambda v: v is False,
    "p4_achieved": lambda v: v is False,
    "real_task_gain": lambda v: v is False,
    "archived_0398_reproduced": lambda v: v is False,
    "kv_table_is_o1": lambda v: v is False,
    "bandwidth_capacity_bottleneck": lambda v: v is False,
    "source_lines_modified": lambda v: v is False,
    "attention_operator_used": lambda v: v is False,
    "g9_fully_fixed": lambda v: v is False,
    "g10_fixed": lambda v: v is False,
    "rsi_achieved": lambda v: v is False,
    "multiseed_proves_real_generalization": lambda v: v is False,
}


def _digest(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _recompute(spec: dict, raw: dict) -> dict:
    means = {a: float(sum(v) / len(v)) for a, v in raw.items()}
    carry = spec["carry_arms"]
    return {
        "chance": spec["chance"],
        "content_minus_const": round(means["content"] - means["const"], 6),
        "content_gt_const": bool(means["content"] > means["const"]),
        "content_ge_local_conv": bool(means["content"] >= means["local_conv"]),
        "content_ge_kv_table": bool(means["content"] >= means["kv_table"]),
        "const_eq_equal_param": bool(raw["const"] == raw["equal_param"]),
        "kv_table_is_ceiling": bool(
            means["kv_table"] >= max(means[a] for a in carry)),
        "all_carry_arms_finite": bool(all(
            all(math.isfinite(x) for x in raw[a]) for a in carry)),
    }


def _means(spec: dict, raw: dict) -> dict:
    return {a: float(sum(v) / len(v)) for a, v in raw.items()}


def verify(path: Path) -> dict:
    try:
        rep = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return {"verdict": "REJECT", "reason": f"unreadable: {e}",
                "probe_module_loaded": False, "torch_imported": False}

    # 1) frozen spec
    spec = rep.get("spec", {})
    for k, v in FROZEN_SPEC.items():
        if spec.get(k) != v:
            return {"verdict": "REJECT", "reason": f"spec.{k} drift",
                    "probe_module_loaded": False, "torch_imported": False}
    if rep.get("format") != FROZEN_SPEC["format"]:
        return {"verdict": "REJECT", "reason": "unknown format",
                "probe_module_loaded": False, "torch_imported": False}

    # 2) forbidden affirmative claims (injected or flipped)
    for k, ok in FORBIDDEN_CLAIMS.items():
        if k in rep and not ok(rep[k]):
            return {"verdict": "REJECT", "reason": f"claim {k}",
                    "probe_module_loaded": False, "torch_imported": False}
    if rep.get("strict_rsi") != "NOT_ACHIEVED":
        return {"verdict": "REJECT", "reason": "strict_rsi missing/altered",
                "probe_module_loaded": False, "torch_imported": False}
    if "zero existing source line modified" not in rep.get("scope", ""):
        return {"verdict": "REJECT", "reason": "scope scope-clause removed",
                "probe_module_loaded": False, "torch_imported": False}

    raw = rep.get("raw", {})
    if set(raw.keys()) != set(FROZEN_SPEC["arms"]):
        return {"verdict": "REJECT", "reason": "arm set altered",
                "probe_module_loaded": False, "torch_imported": False}
    for a, vals in raw.items():
        if len(vals) != FROZEN_SPEC["n_seeds"] or any(
                not isinstance(x, (int, float)) or not math.isfinite(x)
                for x in vals):
            return {"verdict": "REJECT", "reason": f"raw.{a} shape",
                    "probe_module_loaded": False, "torch_imported": False}

    # 3) checksum over the observable payload
    payload = {"spec": spec, "raw": raw, "means": rep.get("means"),
               "relations": rep.get("relations"),
               "structural": rep.get("structural")}
    if rep.get("checksum") != _digest(payload):
        return {"verdict": "REJECT", "reason": "checksum mismatch",
                "probe_module_loaded": False, "torch_imported": False}

    # 4) independent recomputation of every relation
    expected = _recompute(FROZEN_SPEC, raw)
    got = rep.get("relations", {})
    for k, v in expected.items():
        if k not in got or got[k] != v:
            return {"verdict": "REJECT",
                    "reason": f"relation {k}: expected {v}, got {got.get(k)}",
                    "probe_module_loaded": False, "torch_imported": False}
    exp_means = _means(FROZEN_SPEC, raw)
    for a, v in exp_means.items():
        if abs(rep.get("means", {}).get(a, -1) - v) > 1e-9:
            return {"verdict": "REJECT", "reason": f"means.{a}",
                    "probe_module_loaded": False, "torch_imported": False}

    # 5) ★ negative result must be preserved, not flipped
    if expected["content_gt_const"] or expected["content_ge_kv_table"]:
        return {"verdict": "REJECT",
                "reason": "negative result flipped to positive",
                "probe_module_loaded": False, "torch_imported": False}

    # 6) structural invariants, recomputed per seed
    st = rep.get("structural", [])
    if len(st) != FROZEN_SPEC["n_seeds"]:
        return {"verdict": "REJECT", "reason": "structural seed count",
                "probe_module_loaded": False, "torch_imported": False}
    hard = ["identity_bitwise", "content_differs_from_const",
            "equal_param_placebo_bitwise", "chunked_bitwise",
            "restored_cross_path_bitwise", "long_seq_finite",
            "lam_in_unit_interval", "state_bytes_constant_in_L",
            "causal_prefix_bitwise", "last_token_changed_output"]
    for i, s in enumerate(st):
        for k in hard:
            if s.get(k) is not True:
                return {"verdict": "REJECT",
                        "reason": f"structural[{i}].{k}",
                        "probe_module_loaded": False, "torch_imported": False}
        if s.get("state_bytes") != 2048:
            return {"verdict": "REJECT", "reason": "state_bytes drift",
                    "probe_module_loaded": False, "torch_imported": False}
        if any(int(x) != 0 for x in s.get("chunked_ulp", [1])):
            return {"verdict": "REJECT", "reason": "chunked ULP nonzero",
                    "probe_module_loaded": False, "torch_imported": False}
        bw = s.get("bandwidth_ledger", {})
        if bw.get("ratio") != 512 or bw.get("capacity_bottleneck") is not False:
            return {"verdict": "REJECT", "reason": "bandwidth ledger drift",
                    "probe_module_loaded": False, "torch_imported": False}

    return {"verdict": "ACCEPT", "reason": "all relations independently recomputed",
            "probe_module_loaded": False, "torch_imported": False,
            "recomputed": expected, "means": exp_means}


def main() -> int:
    if len(sys.argv) != 2:
        print(json.dumps({"verdict": "REJECT", "reason": "usage"}))
        return 1
    print(json.dumps(verify(Path(sys.argv[1])), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
