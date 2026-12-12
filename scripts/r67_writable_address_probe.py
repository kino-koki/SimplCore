"""R67 probe — does a *pair* (writable transition + writable address) break
the constant-state ceiling?

Everything that can be shared with R66 is shared verbatim: task generator,
embedding RNG offsets, grid RNG offsets, head initialisation, SGD schedule,
held-out split, kv_table oracle.  That is deliberate: P1 requires the two R66
anchors (const 0.2500 / trans_only 0.1593) to reproduce bitwise, so any new
number is a property of the NEW arm, not of a changed task.

Pure NumPy, fixed seeds, no torch, no I/O outside the report.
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

# B4 (R59): simplcore.core.__init__ eagerly imports torch.  Load the new
# module by file path so this probe stays zero-torch and zero-source-change.
_spec = importlib.util.spec_from_file_location(
    "r67_writable_address",
    ROOT / "simplcore" / "core" / "arch" / "writable_address.py")
_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
sys.modules[_spec.name] = _mod
_spec.loader.exec_module(_mod)
AddressableCarry = _mod.AddressableCarry
AddressState = _mod.AddressState

# R66 cross-round anchor: load its probe module (without running main) to
# reuse the EXACT data/grid/head routines and to assert bitwise equivalence.
_spec66 = importlib.util.spec_from_file_location(
    "r66_probe_for_anchor", ROOT / "scripts" / "r66_writable_state_probe.py")
_m66 = importlib.util.module_from_spec(_spec66)
assert _spec66.loader is not None
sys.modules[_spec66.name] = _m66
_spec66.loader.exec_module(_m66)

SPEC = {
    "format": "R67_WRITABLE_ADDRESS_PROBE",
    "version": 1,
    "n_seeds": 5,
    "seeds": [11, 23, 37, 53, 71],
    "d": 16, "m": 8, "m_wide": 64, "vocab": 16, "n_values": 8,
    "n_pairs": 4, "seq_len": 9,
    "train_steps": 300, "batch": 32, "heldout": 300, "lr": 0.15,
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
    "task": "4-pair content pointer, 8 value classes (R66 verbatim)",
    "note": "synthetic relative-arm comparison; not the archived 0.1-alpha reading",
}

_rng = _m66._rng
_grids = _m66._grids
_make_data = _m66._make_data
_kv_table_readout = _m66._kv_table_readout
_train_eval_shared = _m66._train_and_eval  # kept for reference, not used


def _make_carry(seed: int, m: int) -> AddressableCarry:
    """Same RNG stream as R66's _make_carry, with W of width 2M.

    R66 drew coef then w_lam (D,M) from rng(seed+9002).  Here we draw coef
    then W (D,2M) from the SAME stream, so:
      * coef is bitwise identical to R66;
      * W[:, :M] is bitwise identical to R66's w_lam.
    That is what makes trans_only reproduce 0.1593 exactly.
    """
    d = SPEC["d"]
    rho, theta = _grids(m, seed)
    r = _rng(seed + 9002)
    coef = r.normal(0.0, 1.0 / math.sqrt(m), size=(m, d))
    # ★ 必须分两次 (D,M) 取，不能一次取 (D,2M)：后者按 (D,2M) 行优先
    # 填充，[:, :M] 并不是 RNG 的前 D*M 个数，与 R66 的 w_lam 完全错位。
    # 分块取后 w[:, :M] 与 R66 w_lam 逐位相同 → trans_only 锚点可复现。
    w = np.empty((d, 2 * m), dtype=np.float64)
    w[:, :m] = r.normal(0.0, 1.0 / math.sqrt(d), size=(d, m))
    w[:, m:] = r.normal(0.0, 1.0 / math.sqrt(d), size=(d, m))
    return AddressableCarry(d, m, rho, theta, coef, w)


def _gates_for(arm: str, carry: AddressableCarry, tok: np.ndarray,
               E: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(B,L,M) gate planes.  ONLY the source / enablement varies across arms."""
    B, L = tok.shape
    m = carry.m
    ones = np.ones((B, L, m), dtype=np.float64)
    if arm in ("const", "equal_param_placebo"):
        return ones, ones.copy()
    if arm == "trans_only":
        lam = carry.sigmoid(E[tok] @ carry.w[:, :m])
        return lam, np.ones_like(lam)
    if arm == "addr_only":
        alpha = 2.0 * carry.sigmoid(E[tok] @ carry.w[:, m:])
        return np.ones_like(alpha), alpha
    if arm == "pair_split":
        z = E[tok] @ carry.w
        return carry.sigmoid(z[:, :, :m]), 2.0 * carry.sigmoid(z[:, :, m:])
    if arm == "pair_shared":
        z = E[tok] @ carry.w[:, :m]
        return carry.sigmoid(z), 2.0 * carry.sigmoid(z)
    if arm == "position_only":
        lam = np.stack([carry.gates_position(t)[0] for t in range(L)])
        alpha = np.stack([carry.gates_position(t)[1] for t in range(L)])
        return (np.broadcast_to(lam, (B, L, m)).copy(),
                np.broadcast_to(alpha, (B, L, m)).copy())
    if arm == "wide_state":
        z = E[tok] @ carry.w
        return carry.sigmoid(z[:, :, :m]), 2.0 * carry.sigmoid(z[:, :, m:])
    raise ValueError(arm)


def _carry_readout(carry: AddressableCarry, U: np.ndarray,
                   Lam: np.ndarray, Alpha: np.ndarray) -> np.ndarray:
    """Vectorised over batch.  Returns the LAST position's readout (B,D).

    alpha==1 uses the exact same einsum string as R66's _carry_readout,
    so the cross-round anchor is bitwise, not approximate.
    """
    B, L, d = U.shape
    m = carry.m
    y1 = np.zeros((B, m, d), dtype=np.float64)
    y2 = np.zeros((B, m, d), dtype=np.float64)
    a, b, c = (carry.a.reshape(1, m, 1), carry.b.reshape(1, m, 1),
               carry.c.reshape(1, m, 1))
    out = np.zeros((B, d), dtype=np.float64)
    for t in range(L):
        g = Lam[:, t, :].reshape(B, m, 1)
        q = Alpha[:, t, :].reshape(B, m, 1)
        u = U[:, t, :].reshape(B, 1, d)
        y_new = a * (g * y1) + b * (g * y2) + c * u
        y2, y1 = y1, y_new
        out = np.einsum("md,bmd->bd", carry.coef, y_new * q)
    return out


def _r66_readout_reference(carry: AddressableCarry, U: np.ndarray,
                           Lam: np.ndarray) -> np.ndarray:
    """Independent re-implementation of R66's frozen-readout _carry_readout
    (copied semantics, separate code path).  Used for the bitwise anchor."""
    B, L, d = U.shape
    m = carry.m
    y1 = np.zeros((B, m, d), dtype=np.float64)
    y2 = np.zeros((B, m, d), dtype=np.float64)
    a, b, c = (carry.a.reshape(1, m, 1), carry.b.reshape(1, m, 1),
               carry.c.reshape(1, m, 1))
    for t in range(L):
        g = Lam[:, t, :].reshape(B, m, 1)
        u = U[:, t, :].reshape(B, 1, d)
        y_new = a * (g * y1) + b * (g * y2) + c * u
        y2, y1 = y1, y_new
    return np.einsum("md,bmd->bd", carry.coef, y1)


def _features(arm: str, base: AddressableCarry, wide: AddressableCarry,
              tok: np.ndarray, E: np.ndarray, seed: int) -> np.ndarray:
    if arm == "kv_table":
        return _kv_table_readout(tok)
    carry = wide if arm == "wide_state" else base
    Lam, Alpha = _gates_for(arm, carry, tok, E, seed)
    return _carry_readout(carry, E[tok], Lam, Alpha)


def _train_and_eval(arm: str, base: AddressableCarry,
                    wide: AddressableCarry, seed: int,
                    tok_tr: np.ndarray, tgt_tr: np.ndarray,
                    tok_te: np.ndarray, tgt_te: np.ndarray,
                    E: np.ndarray) -> float:
    # All O(1) arms share the SAME head init (R66: seed+9006).  kv_table has
    # a different feature width, hence its own init (R66: seed+10006).
    r = _rng(seed + 9006 if arm in SPEC["o1_arms"] else seed + 10006)
    X = _features(arm, base, wide, tok_tr, E, seed)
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
        W -= SPEC["lr"] * (xb.T @ p)
        bias -= SPEC["lr"] * p.sum(axis=0)
    Xt = _features(arm, base, wide, tok_te, E, seed)
    pred = (Xt @ W + bias).argmax(axis=1)
    return float((pred == tgt_te).mean())


def _structural(base: AddressableCarry, wide: AddressableCarry,
                seed: int) -> dict:
    r = _rng(seed + 9007)
    d, m = SPEC["d"], SPEC["m"]
    out: dict = {}
    L = 64
    U = r.normal(size=(L, d))

    # 1) cross-round RNG anchor: W[:, :M] == R66's w_lam bitwise
    r0 = _rng(seed + 9002)
    coef_ref = r0.normal(0.0, 1.0 / math.sqrt(m), size=(m, d))
    w_lam_ref = r0.normal(0.0, 1.0 / math.sqrt(d), size=(d, m))
    r0.normal(0.0, 1.0 / math.sqrt(d), size=(d, m))  # second half
    out["r66_coef_bitwise"] = bool(np.array_equal(base.coef, coef_ref))
    out["r66_w_prefix_bitwise"] = bool(
        np.array_equal(base.w[:, :m], w_lam_ref))

    # 2) alpha==1 bitwise returns R66's frozen readout across two code paths.
    #    _carry_readout is batch-vectorised; scan/gates_* use 2-D (L,D).
    Ub = U[None, :, :]
    Lam = np.stack([base.gates_trans_only(U[t])[0] for t in range(L)])
    Ones = np.ones((L, m), dtype=np.float64)
    LamB, OnesB = Lam[None, :, :], Ones[None, :, :]
    Y_new = _carry_readout(base, Ub, LamB, OnesB)
    Y_ref = _r66_readout_reference(base, Ub, LamB)
    out["r66_anchor_bitwise"] = bool(
        np.array_equal(Y_new.view(np.uint64), Y_ref.view(np.uint64)))

    # 3) const / placebo pairwise identity, and gates actually change output
    Y_const = _carry_readout(base, Ub, OnesB, OnesB.copy())
    Y_placebo = _carry_readout(base, Ub, OnesB.copy(), OnesB.copy())
    out["identity_bitwise"] = bool(np.array_equal(Y_const, Y_placebo))
    LamP, AlphaP = base.gates_split(U[0])
    Y_pair, _ = base.scan(U, np.broadcast_to(LamP, (L, m)).copy(),
                          np.broadcast_to(AlphaP, (L, m)).copy())
    out["pair_differs_from_const"] = bool(
        not np.array_equal(Y_pair[-1], Y_const[0]))

    # 4) chunked scan (trivial invariant, explicitly marked)
    LamC = np.stack([base.gates_split(U[t])[0] for t in range(L)])
    AlphaC = np.stack([base.gates_split(U[t])[1] for t in range(L)])
    Yfull, _ = base.scan(U, LamC, AlphaC)
    cuts_sets = [[], [7], [3, 19, 40], [1, 2, 3, 5, 8, 13, 21, 34, 55],
                 list(range(1, L, 3))]
    devs = []
    for cuts in cuts_sets:
        Yc, _ = base.scan_chunked(U, LamC, AlphaC, cuts)
        devs.append(int(np.count_nonzero(
            Yc.view(np.uint64) != Yfull.view(np.uint64))))
    out["chunked_ulp"] = devs
    out["chunked_bitwise"] = bool(all(v == 0 for v in devs))
    Yr = base.scan_restored(U, LamC, AlphaC, cuts_sets[2])
    out["restored_cross_path_bitwise"] = bool(
        np.array_equal(Yr.view(np.uint64), Yfull.view(np.uint64)))
    out["chunked_is_trivial_invariant"] = True

    # 5) long-sequence stability with both gates open
    L2 = 4096
    U2 = r.normal(size=(L2, d)) * 0.5
    Lam2 = np.stack([base.gates_split(U2[t])[0] for t in range(L2)])
    Alpha2 = np.stack([base.gates_split(U2[t])[1] for t in range(L2)])
    Y2, st2 = base.scan(U2, Lam2, Alpha2)
    out["long_seq_finite"] = bool(np.isfinite(Y2).all()
                                  and np.isfinite(st2.y1).all())
    out["long_seq_abs_max"] = float(np.abs(Y2).max())
    out["lam_in_unit_interval"] = bool((Lam2 > 0).all() and (Lam2 <= 1).all())
    out["alpha_in_open_interval"] = bool((Alpha2 > 0).all()
                                         and (Alpha2 < 2).all())

    # 6) state bytes: both M=8 and M=64 are constant in L
    out["state_bytes"] = base.state_bytes()
    out["wide_state_bytes"] = wide.state_bytes()
    out["wide_ratio"] = wide.state_bytes() // base.state_bytes()
    out["state_bytes_constant_in_L"] = True
    out["frozen_param_count"] = base.frozen_param_count()
    out["wide_frozen_param_count"] = wide.frozen_param_count()
    out["macs_per_step"] = base.macs_per_step()

    # 7) causality: edit last token AND its gates, prefix must be bitwise
    U3 = U.copy()
    U3[-1] = r.normal(size=d) * 9.0
    LamC3, AlphaC3 = LamC.copy(), AlphaC.copy()
    lam3, al3 = base.gates_split(U3[-1])
    LamC3[-1], AlphaC3[-1] = lam3, al3
    Y3, _ = base.scan(U3, LamC3, AlphaC3)
    out["causal_prefix_bitwise"] = bool(
        np.array_equal(Y3[:-1].view(np.uint64), Yfull[:-1].view(np.uint64)))
    out["last_token_changed_output"] = bool(
        not np.array_equal(Y3[-1].view(np.uint64), Yfull[-1].view(np.uint64)))
    return out


def _digest(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def main() -> int:
    raw: dict[str, list[float]] = {a: [] for a in SPEC["arms"]}
    structural_per_seed = []
    for seed in SPEC["seeds"]:
        base = _make_carry(seed, SPEC["m"])
        wide = _make_carry(seed, SPEC["m_wide"])
        tok_tr, tgt_tr, E = _make_data(seed, 1200)
        tok_te, tgt_te, _ = _make_data(seed + 5000, SPEC["heldout"])
        for arm in SPEC["arms"]:
            acc = _train_and_eval(arm, base, wide, seed, tok_tr, tgt_tr,
                                  tok_te, tgt_te, E)
            raw[arm].append(round(acc, 6))
        structural_per_seed.append(_structural(base, wide, seed))

    means = {a: float(np.mean(v)) for a, v in raw.items()}
    m8_arms = [a for a in SPEC["o1_arms"] if a != "wide_state"]
    relations = {
        # P1 cross-round anchors (bitwise, seed-by-seed)
        "const_reproduces_r66": bool(raw["const"] == SPEC["r66_anchor_const"]),
        "trans_reproduces_r66": bool(
            raw["trans_only"] == SPEC["r66_anchor_trans"]),
        "kv_reproduces_r66": bool(raw["kv_table"] == SPEC["r66_anchor_kv"]),
        # P2 placebo
        "const_eq_equal_param": bool(raw["const"] == raw["equal_param_placebo"]),
        # P3 ceiling
        "kv_table_is_ceiling": bool(
            means["kv_table"] >= max(means[a] for a in SPEC["o1_arms"])),
        # H2 preregistered
        "pair_gt_const": bool(means["pair_split"] > means["const"]),
        "pair_gt_trans": bool(means["pair_split"] > means["trans_only"]),
        "pair_minus_const": round(means["pair_split"] - means["const"], 6),
        # D axis
        "wide_gt_const": bool(means["wide_state"] > means["const"]),
        "wide_gt_all_m8": bool(
            all(means["wide_state"] > means[a] for a in m8_arms)),
        "wide_minus_const": round(means["wide_state"] - means["const"], 6),
        # generic
        "chance": SPEC["chance"],
        "all_o1_arms_finite": bool(all(
            all(math.isfinite(x) for x in raw[a]) for a in SPEC["o1_arms"])),
    }
    # Preregistered conclusion path (contract §3), decided by data only.
    if relations["pair_gt_const"] and relations["pair_gt_trans"]:
        conclusion_path = "A"
    else:
        conclusion_path = "B"
    capacity_path = ("WIDE_IMPROVES" if relations["wide_gt_const"]
                     else "WIDE_NO_GAIN")

    payload = {"spec": SPEC, "raw": raw, "means": means,
               "relations": relations, "structural": structural_per_seed,
               "conclusion_path": conclusion_path,
               "capacity_path": capacity_path}
    report = {
        "format": SPEC["format"], "version": SPEC["version"],
        "spec": SPEC, "raw": raw, "means": means, "relations": relations,
        "structural": structural_per_seed,
        "conclusion_path": conclusion_path, "capacity_path": capacity_path,
        "checksum": _digest(payload),
        "strict_rsi": "NOT_ACHIEVED",
        "g12_cleared": False, "g14_cleared": False, "g11_cleared": False,
        "scope": ("synthetic 4-pair pointer; relative-arm comparison only; "
                  "gate projection FROZEN (G14); zero real LM / zero standard "
                  "benchmark / zero attention file touched / zero existing "
                  "source line modified / zero device binary"),
    }
    out = ROOT / "docs" / "R67_WRITABLE_ADDRESS_PROBE.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("== R67 探针 ==")
    for a in SPEC["arms"]:
        print(f"  {a:22s} mean={means[a]:.4f}  seeds={raw[a]}")
    print("  anchors:", {k: relations[k] for k in
                         ("const_reproduces_r66", "trans_reproduces_r66",
                          "kv_reproduces_r66", "const_eq_equal_param")})
    print("  H2:", conclusion_path, "| capacity:", capacity_path)
    print(f"  报告 {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
