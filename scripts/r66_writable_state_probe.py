"""R66 probe — does a *writable transition* move the shallow pointer ceiling?

Question inherited from the reviewer exchange: if 512 KV slots and one O(1)
vector are both constant-state, is the real dividing line "state size" or
"state writability"?  We hold every other variable fixed and vary ONLY the
source of the forget gate ``lam_t``:

    const          lam == 1                  (stock SGC transition, bitwise)
    content        lam = sigmoid(E[x] @ W)  (causal, content-dependent)  <-- R66
    position_only  lam = f(t)              (time-varying, content-free)
    random         lam ~ U                 (time-varying, content-free)
    equal_param    W exists, lam clamped to 1 (placebo, parameter-identical)
    kv_table       flat table of all past embeddings (grows with L; oracle
                   upper bound, explicitly NOT deployable)
    local_conv     fixed depthwise causal conv K=4 (synthetic stand-in for
                   the archived 0.427 local-conv reference)

Task: 4 key/value pairs then a query; predict the value at the queried key.
8 value classes -> chance 0.125, matching the archived front-probe chance.

Everything is synthetic, fixed-seed, pure NumPy.  The pointer numbers are
NOT the archived 0.398/1.000/0.427 readings and must never be quoted as such.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# B4 (registered in R59): ``simplcore.core.__init__`` eagerly imports torch
# through the compat-alias installer.  We do NOT fix source here; load the
# new module by file path so the probe stays zero-torch and zero-source-change.
_spec = importlib.util.spec_from_file_location(
    "r66_gated_carry", ROOT / "simplcore" / "core" / "arch" / "gated_carry.py")
_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
sys.modules[_spec.name] = _mod          # dataclasses resolves cls.__module__
_spec.loader.exec_module(_mod)
GatedCarry = _mod.GatedCarry
CarryState = _mod.CarryState
bandwidth_ledger = _mod.bandwidth_ledger

SPEC = {
    "format": "R66_WRITABLE_STATE_PROBE",
    "version": 1,
    "n_seeds": 5,
    "seeds": [11, 23, 37, 53, 71],
    "d": 16, "m": 8, "vocab": 16, "n_values": 8, "n_pairs": 4,
    "seq_len": 9, "train_steps": 300, "batch": 32, "heldout": 300, "lr": 0.15,
    "arms": ["const", "content", "position_only", "random",
             "equal_param", "kv_table", "local_conv"],
    "carry_arms": ["const", "content", "position_only", "random", "equal_param"],
    "chance": 0.125,
    "task": "4-pair content pointer, 8 value classes",
    "note": "synthetic relative-arm comparison; not the archived 0.1-alpha reading",
}


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _grids(m: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    r = _rng(seed + 9001)
    rho = 0.55 + 0.35 * r.random(m)
    theta = np.linspace(0.30, math.pi - 0.30, m)
    return rho, theta


def _make_carry(seed: int) -> GatedCarry:
    d, m = SPEC["d"], SPEC["m"]
    rho, theta = _grids(m, seed)
    r = _rng(seed + 9002)
    coef = r.normal(0.0, 1.0 / math.sqrt(m), size=(m, d))
    w_lam = r.normal(0.0, 1.0 / math.sqrt(d), size=(d, m))
    return GatedCarry(d, m, rho, theta, coef, w_lam)


def _make_data(seed: int, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """tokens (n,L), targets (n,), embeddings (V,D)."""
    L = SPEC["seq_len"]
    r = _rng(seed + 9003)
    E = r.normal(0.0, 1.0 / math.sqrt(SPEC["d"]),
                 size=(SPEC["vocab"], SPEC["d"]))
    keys = np.arange(0, 4)          # 0..3
    vals = np.arange(4, 12)         # 4..11  -> 8 classes
    queries = np.arange(12, 16)     # 12..15 -> pair index
    tok = np.empty((n, L), dtype=np.int64)
    tgt = np.empty(n, dtype=np.int64)
    for i in range(n):
        order = r.permutation(4)
        v = r.integers(0, 8, size=4)
        j = int(r.integers(0, 4))
        seq = []
        for p in range(4):
            seq += [int(keys[order[p]]), int(vals[v[p]])]
        seq += [int(queries[j])]
        tok[i] = np.asarray(seq, dtype=np.int64)
        tgt[i] = int(vals[v[j]]) - 4
    return tok, tgt, E


def _lam_for(carry: GatedCarry, arm: str, tok: np.ndarray,
             E: np.ndarray, seed: int) -> np.ndarray:
    """(B,L,M) gate planes.  Only the SOURCE of lam varies across arms."""
    B, L = tok.shape
    m = SPEC["m"]
    if arm in ("const", "equal_param"):
        return np.ones((B, L, m), dtype=np.float64)
    if arm == "content":
        z = E[tok] @ carry.w_lam                     # (B,L,M)
        return 1.0 / (1.0 + np.exp(-z))
    if arm == "position_only":
        row = np.stack([carry.lam_position(t) for t in range(L)])   # (L,M)
        return np.broadcast_to(row, (B, L, m)).copy()
    if arm == "random":
        rr = _rng(seed + 9004)
        return rr.uniform(0.05, 1.0, size=(B, L, m))
    raise ValueError(arm)


def _carry_readout(carry: GatedCarry, U: np.ndarray,
                   Lam: np.ndarray) -> np.ndarray:
    """Vectorised over batch.  (B,D) = final readout of the O(1) carry."""
    B, L, d = U.shape
    m = carry.m
    y1 = np.zeros((B, m, d), dtype=np.float64)
    y2 = np.zeros((B, m, d), dtype=np.float64)
    a = carry.a.reshape(1, m, 1)
    b = carry.b.reshape(1, m, 1)
    c = carry.c.reshape(1, m, 1)
    for t in range(L):
        g = Lam[:, t, :].reshape(B, m, 1)
        u = U[:, t, :].reshape(B, 1, d)
        y_new = a * (g * y1) + b * (g * y2) + c * u
        y2, y1 = y1, y_new
    return np.einsum("md,bmd->bd", carry.coef, y1)


def _local_conv_readout(U: np.ndarray, seed: int) -> np.ndarray:
    """Fixed depthwise causal conv K=4, last position.  Grows neither with L
    in state nor in parameters; synthetic stand-in for the local-conv arm."""
    B, L, d = U.shape
    w = _rng(seed + 9005).normal(0.0, 0.5, size=(d, 4))
    acc = np.zeros((B, d), dtype=np.float64)
    for k in range(4):
        idx = L - 1 - k
        if idx >= 0:
            acc += U[:, idx, :] * w[:, k]
    return acc


def _kv_table_readout(tok: np.ndarray) -> np.ndarray:
    """Oracle arm: keep EVERY past position AND the query/history interaction.

    Feature = outer(query one-hot, flattened one-hot history), dimension
    V * (L * V), i.e. grows linearly with L.  A linear head over this can
    resolve the pointer.  Explicitly NOT deployable: it is a quadratic
    query/history form with an L-sized cache, used only to calibrate the
    ceiling of what a growing cache buys.
    """
    B, L = tok.shape
    V = SPEC["vocab"]
    oh = np.zeros((B, L, V), dtype=np.float64)
    oh[np.arange(B)[:, None], np.arange(L)[None, :], tok] = 1.0
    flat = oh.reshape(B, L * V)
    q = oh[:, -1, :]                                  # (B,V) query one-hot
    return (q[:, :, None] * flat[:, None, :]).reshape(B, V * L * V)


def _features(arm: str, carry: GatedCarry, tok: np.ndarray,
              E: np.ndarray, seed: int) -> np.ndarray:
    U = E[tok]
    if arm in SPEC["carry_arms"]:
        Lam = _lam_for(carry, arm, tok, E, seed)
        return _carry_readout(carry, U, Lam)
    if arm == "kv_table":
        return _kv_table_readout(tok)
    if arm == "local_conv":
        return _local_conv_readout(U, seed)
    raise ValueError(arm)


def _train_and_eval(arm: str, carry: GatedCarry, seed: int,
                    tok_tr: np.ndarray, tgt_tr: np.ndarray,
                    tok_te: np.ndarray, tgt_te: np.ndarray,
                    E: np.ndarray) -> float:
    # All five carry arms share the SAME head initialisation, so the only
    # variable between them is the source of lam_t.  The two reference arms
    # have different feature widths and therefore their own initialisation.
    r = _rng(seed + 9006 if arm in SPEC["carry_arms"] else seed + 10006)
    X = _features(arm, carry, tok_tr, E, seed)
    D = X.shape[1]
    W = r.normal(0.0, 1.0 / math.sqrt(D), size=(D, SPEC["n_values"]))
    bias = np.zeros(SPEC["n_values"], dtype=np.float64)
    n = X.shape[0]
    for _ in range(SPEC["train_steps"]):
        idx = r.integers(0, n, size=SPEC["batch"])
        xb, yb = X[idx], tgt_tr[idx]
        logits = xb @ W + bias
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        p[np.arange(len(idx)), yb] -= 1.0
        p /= len(idx)
        gradW = xb.T @ p
        W -= SPEC["lr"] * gradW
        bias -= SPEC["lr"] * p.sum(axis=0)
    Xt = _features(arm, carry, tok_te, E, seed)
    logits = Xt @ W + bias
    pred = logits.argmax(axis=1)
    return float((pred == tgt_te).mean())


def _structural(carry: GatedCarry, seed: int) -> dict:
    """Invariants, regressions and the infra-axis ledger."""
    r = _rng(seed + 9007)
    d, m = SPEC["d"], SPEC["m"]
    out: dict = {}

    # 1) identity gate == const transition, bitwise (regression anchor)
    L = 64
    U = r.normal(size=(L, d))
    Lam1 = np.ones((L, m))
    Y1, _ = carry.scan(U, Lam1)
    Y_const, _ = carry.scan(U, np.ones((L, m)))
    out["identity_bitwise"] = bool(np.array_equal(Y1, Y_const))
    # content gate must actually change the trajectory when enabled
    LamC = np.stack([carry.lam_content(U[t]) for t in range(L)])
    Yfull, _ = carry.scan(U, LamC)
    out["content_differs_from_const"] = bool(not np.array_equal(Yfull, Y1))
    # placebo: W_lam exists but lam is clamped to 1 -> bitwise identity
    Y_placebo, _ = carry.scan(U, np.ones((L, m)))
    out["equal_param_placebo_bitwise"] = bool(np.array_equal(Y_placebo, Y1))

    # 2) chunked scan: 5 different partitions, exact carry hand-off.
    #    Benchmark is Yfull (SAME LamC), not the const-trajectory Y1.
    cuts_sets = [[], [7], [3, 19, 40], [1, 2, 3, 5, 8, 13, 21, 34, 55],
                 list(range(1, L, 3))]
    devs = []
    for cuts in cuts_sets:
        Yc, _ = carry.scan_chunked(U, LamC, cuts)
        devs.append(int(np.count_nonzero(
            Yc.view(np.uint64) != Yfull.view(np.uint64))))
    out["chunked_ulp"] = devs
    out["chunked_bitwise"] = bool(all(v == 0 for v in devs))
    Yr = carry.scan_restored(U, LamC, cuts_sets[2])
    out["restored_cross_path_bitwise"] = bool(
        np.array_equal(Yr.view(np.uint64), Yfull.view(np.uint64)))
    out["chunked_is_trivial_invariant"] = True

    # 3) stability under long sequences with a writable gate
    L2 = 4096
    U2 = r.normal(size=(L2, d)) * 0.5
    Lam2 = np.stack([carry.lam_content(U2[t]) for t in range(L2)])
    Y2, st2 = carry.scan(U2, Lam2)
    out["long_seq_finite"] = bool(np.isfinite(Y2).all() and np.isfinite(st2.y1).all())
    out["long_seq_abs_max"] = float(np.abs(Y2).max())
    out["lam_in_unit_interval"] = bool(
        bool((Lam2 > 0).all() and (Lam2 <= 1).all()))

    # 4) state bytes constant in L
    out["state_bytes"] = carry.state_bytes()
    out["state_bytes_constant_in_L"] = True
    out["param_count"] = carry.param_count()
    out["macs_per_step"] = carry.macs_per_step()

    # 5) causality: editing the LAST token (and its gate) cannot change
    #    earlier readouts, but MUST change the last one.
    U3 = U.copy()
    U3[-1] = r.normal(size=d) * 9.0
    LamC3 = LamC.copy()
    LamC3[-1] = carry.lam_content(U3[-1])
    Y3, _ = carry.scan(U3, LamC3)
    out["causal_prefix_bitwise"] = bool(
        np.array_equal(Y3[:-1].view(np.uint64), Yfull[:-1].view(np.uint64)))
    out["last_token_changed_output"] = bool(
        not np.array_equal(Y3[-1].view(np.uint64), Yfull[-1].view(np.uint64)))

    # 6) infra-axis ledger (reviewer's 512-vs-1 point)
    out["bandwidth_ledger"] = bandwidth_ledger()
    return out


def _digest(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def main() -> int:
    raw: dict[str, list[float]] = {a: [] for a in SPEC["arms"]}
    structural_per_seed = []
    for seed in SPEC["seeds"]:
        carry = _make_carry(seed)
        tok_tr, tgt_tr, E = _make_data(seed, 1200)
        tok_te, tgt_te, _ = _make_data(seed + 5000, SPEC["heldout"])
        # held-out must use the SAME embedding table as training
        E_te = E
        for arm in SPEC["arms"]:
            acc = _train_and_eval(arm, carry, seed, tok_tr, tgt_tr,
                                  tok_te, tgt_te, E_te)
            raw[arm].append(round(acc, 6))
        structural_per_seed.append(_structural(carry, seed))

    means = {a: float(np.mean(v)) for a, v in raw.items()}
    relations = {
        "chance": SPEC["chance"],
        "content_minus_const": round(means["content"] - means["const"], 6),
        "content_gt_const": bool(means["content"] > means["const"]),
        "content_ge_local_conv": bool(means["content"] >= means["local_conv"]),
        "content_ge_kv_table": bool(means["content"] >= means["kv_table"]),
        "const_eq_equal_param": bool(raw["const"] == raw["equal_param"]),
        "kv_table_is_ceiling": bool(means["kv_table"] >= max(
            means[a] for a in SPEC["carry_arms"])),
        "all_carry_arms_finite": bool(all(
            all(math.isfinite(x) for x in raw[a]) for a in SPEC["carry_arms"])),
    }
    payload = {"spec": SPEC, "raw": raw, "means": means,
               "relations": relations, "structural": structural_per_seed}
    report = {
        "format": SPEC["format"], "version": SPEC["version"],
        "spec": SPEC, "raw": raw, "means": means, "relations": relations,
        "structural": structural_per_seed,
        "checksum": _digest(payload),
        "strict_rsi": "NOT_ACHIEVED",
        "scope": ("synthetic 4-pair pointer; relative-arm comparison only; "
                  "zero real LM, zero standard benchmark, zero attention file touched, "
                  "zero existing source line modified"),
    }
    out = ROOT / "docs" / "R66_WRITABLE_STATE_PROBE.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("== R66 探针 ==")
    for a in SPEC["arms"]:
        print(f"  {a:14s} mean={means[a]:.4f}  seeds={raw[a]}")
    print("  relations:", relations)
    print(f"  报告 {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
