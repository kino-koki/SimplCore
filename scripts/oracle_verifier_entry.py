#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""M3 独立验证器**子进程入口**：stdin witness → stdout 独立重算结论。

只加载本仓冻结数值规格 ``numpy_lm.py`` + 标准库 + NumPy；
**不加载** ``self_backbone_oracle`` / ``rsi_like_improver`` /
``independent_verifier`` 等任何被验证对象。从 ``(config, tokens)``
**独立重算** E3a/E3b/E3c 的关键量，不接收任何自报结论。

    python3 scripts/oracle_verifier_entry.py < witness.json

这是把 R51 已达成的 P2「验证者 ≠ 被验证者」能力**部署到 M3 实证债**，
不是新增里程碑。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "simplcore.self_backbone.oracle"
VERSION = 1
_KEYS = {"format", "version", "config", "tokens", "checksum"}
_CFG_KEYS = {"V", "d", "R", "K", "n_layers", "rho", "seed"}
_FORBIDDEN = ("confidence", "score", "verdict", "weight", "selector",
              "safetensors", "self_attn", "logits_digest", "digest",
              "ulp", "bitwise", "passed", "tolerance_pass", "e3a", "e3b", "e3c")


def _sha(o: Any) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def _canon(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: d[k] for k in sorted(_KEYS - {"checksum"}) if k in d}


def _dg(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    return hashlib.sha256(
        (str(a.dtype) + "|" + str(a.shape) + "|").encode("utf-8")
        + a.tobytes()).hexdigest()


def _bits(a, b) -> bool:
    a = np.asarray(a); b = np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return False
    return np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


def _load_numpy_lm():
    name = "simplcore_numpy_lm_oracle_verifier"
    p = ROOT / "numpy_lm.py"
    spec = importlib.util.spec_from_file_location(name, str(p))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _recompute(w: Dict[str, Any]) -> Dict[str, Any]:
    """从原始输入独立重算；判定逻辑自己写，不 import oracle 模块。"""
    NL = _load_numpy_lm()
    m = NL.SimplCoreV7(**w["config"])
    tok = np.asarray(w["tokens"], dtype=np.int64)
    if tok.ndim != 2:
        raise ValueError("tokens 必须是 (B, L)")
    B, L = tok.shape

    # E3a：两次 forward 的 logits 逐位
    with np.errstate(over="ignore"):
        m.forward(tok)
        a1 = np.ascontiguousarray(m.cache["xf"] @ m.P["E"].T)
        m.forward(tok)
        a2 = np.ascontiguousarray(m.cache["xf"] @ m.P["E"].T)
    e3a = {"bitwise": _bits(a1, a2), "digest": _dg(a1),
           "shape": list(a1.shape), "dtype": str(a1.dtype),
           "finite": bool(np.isfinite(a1).all())}

    # E3b：第 0 层稠密 Toeplitz ↔ O(1) streaming，逐位 + ULP
    m.forward(tok)
    c0 = m.cache["blocks"][0]
    dense = np.ascontiguousarray(c0["ys_flat"] * c0["wg"])
    S = None; rec = []
    for t in range(L):
        y, S = m.stream_step(tok[:, t], S, 0)
        rec.append(y / c0["a"])
    stream = np.ascontiguousarray(np.stack(rec, axis=1))
    ia, ib = dense.view(np.int64), stream.view(np.int64)
    nz = int(np.count_nonzero(ia != ib))
    rel = float(np.max(np.abs(dense - stream)) /
                (np.max(np.abs(dense)) + 1e-12))
    e3b = {
        "bitwise": bool(nz == 0),
        "max_ulp": int(np.max(np.abs(ia - ib))) if nz else 0,
        "n_unequal": nz, "n_elements": int(ia.size),
        "max_abs_err": float(np.max(np.abs(dense - stream))),
        "max_rel_err": rel,
        "tolerance_pass": bool(rel < 1e-9),   # 本仓 check_stream_equivalence 口径
        "state_bytes": int(S.nbytes),
    }

    # E3c：gate 关闭（alpha=0 主路径）→ y==local 逐位、开/关 logits 不同
    saved = [m.P[f"L{l}.alpha"] for l in range(m.n_layers)]
    try:
        with np.errstate(over="ignore"):
            for l in range(m.n_layers):
                m.P[f"L{l}.alpha"] = np.float64(-1e9)
            m.forward(tok)
            a_vals = [float(m.cache["blocks"][l]["a"])
                      for l in range(m.n_layers)]
            local_eq = [_bits(m.cache["blocks"][l]["y"],
                              m.cache["blocks"][l]["local"])
                        for l in range(m.n_layers)]
            off = np.ascontiguousarray(m.cache["xf"] @ m.P["E"].T)
    finally:
        for l, v in enumerate(saved):
            m.P[f"L{l}.alpha"] = v
    e3c = {
        "a_values": a_vals,
        "y_equals_local_bitwise": all(local_eq),
        "per_layer": local_eq,
        "logits_off_digest": _dg(off),
        "gate_on_vs_off_differs": not _bits(a1, off),
        "max_abs_delta": float(np.max(np.abs(a1 - off))),
    }
    return {"e3a": e3a, "e3b": e3b, "e3c": e3c}


def verify(w: Dict[str, Any]) -> Dict[str, Any]:
    reasons: list = []
    checks: Dict[str, bool] = {}

    def chk(name, ok, why=""):
        checks[name] = bool(ok)
        if not ok:
            reasons.append(f"{name}: {why}")

    chk("format", w.get("format") == FORMAT and w.get("version") == VERSION,
        "format/version 不匹配")
    extra = set(w) - _KEYS
    chk("field_whitelist", not extra, f"多出字段 {sorted(extra)}")
    flat = json.dumps(w, ensure_ascii=False, sort_keys=True).lower()
    hits = [t for t in _FORBIDDEN if t in flat]
    chk("no_self_reported_verdict", not hits,
        f"含自报结论/权重/判定字段 {hits}")
    chk("checksum", w.get("checksum") == _sha(_canon(w)),
        "canonical 校验和不匹配（witness 被篡改）")
    cfg = w.get("config")
    chk("config_whitelist", isinstance(cfg, dict) and set(cfg) == _CFG_KEYS,
        f"config 字段异常 {sorted(cfg) if isinstance(cfg, dict) else type(cfg)}")
    tok = w.get("tokens")
    tok_ok = (isinstance(tok, list) and len(tok) >= 1
              and all(isinstance(r, list) and r and
                      all(isinstance(v, int) and 0 <= v < cfg["V"]
                          for v in r) for r in tok)) if isinstance(cfg, dict) else False
    chk("tokens_range", tok_ok, "token 越界或形状非法")
    if tok_ok:
        lens = {len(r) for r in tok}
        chk("tokens_rectangular", len(lens) == 1 and min(lens) >= 4,
            "各序列长度不一致或过短")

    recomputed = None
    if all(checks.values()):
        try:
            recomputed = _recompute(w)
        except Exception as e:                       # noqa: BLE001
            chk("recompute", False, f"独立重算异常 {type(e).__name__}: {e}")
    # 硬规则：容差通过 != 逐位通过，不得被包装
    if recomputed is not None:
        chk("no_tolerance_as_bitwise",
            not (recomputed["e3b"]["tolerance_pass"]
                 and recomputed["e3b"]["bitwise"] is False
                 and "bitwise_override" in w),
            "禁止把容差通过表述成逐位通过（S9）")

    accepted = all(checks.values())
    out = {
        "verdict": "ACCEPT" if accepted else "REJECT",
        "reasons": reasons, "checks": checks,
        "recomputed": recomputed,
        "isolated_process": True,
        "fingerprint": _sha({"checksum": w.get("checksum"),
                             "recomputed": recomputed, "reasons": reasons}),
    }
    return out


def _main() -> int:
    v = verify(json.loads(sys.stdin.read()))
    banned = ("self_backbone_oracle", "rsi_like_improver",
              "independent_verifier", "endogenous_probe", "l3_improver")
    v["oracle_module_loaded"] = any(b in k for k in sys.modules for b in banned)
    v["backbone_module_loaded"] = any("numpy_lm" in k for k in sys.modules)
    print(json.dumps(v, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
