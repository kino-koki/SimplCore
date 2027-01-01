#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""G8 独立验证器**子进程入口**：stdin witness → stdout 独立重算结论。

只加载本仓冻结数值规格 ``numpy_lm.py`` + 标准库 + NumPy；
**不加载** ``g8_cpu_ref_probe`` / ``self_backbone_oracle`` /
``rsi_like_improver`` / ``independent_verifier`` 等任何被验证对象。
从 ``(config, tokens, boundaries, rollback_points)`` **独立重算**
D1（双形式逐位）/ D2（分块状态携带）/ D3（回滚逐位恢复），
不接收任何自报 verdict。

    python3 scripts/g8_verifier_entry.py < witness.json

这是把 R51 已达成的 P2「验证者 ≠ 被验证者」能力继续部署到 G8-a，
不是新增里程碑、不改 P1–P6 判定表。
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
FORMAT = "simplcore.g8_cpu_ref.probe"
VERSION = 1
_KEYS = {"format", "version", "config", "tokens", "boundaries",
         "rollback_points", "checksum"}
_CFG_KEYS = {"V", "d", "R", "K", "n_layers", "rho", "seed"}
_FORBIDDEN = ("confidence", "score", "verdict", "weight", "selector",
              "g8_cleared", "device_verified", "safetensors", "self_attn",
              "logits_digest", "bitwise_override", "ulp", "passed")


def _sha(o: Any) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def _canon(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: d[k] for k in sorted(_KEYS - {"checksum"}) if k in d}


def _bits(a, b) -> bool:
    a = np.asarray(a); b = np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return False
    return np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


def _ulp(a, b):
    a = np.ascontiguousarray(np.asarray(a, np.float64))
    b = np.ascontiguousarray(np.asarray(b, np.float64))
    ia, ib = a.view(np.int64), b.view(np.int64)
    nz = int(np.count_nonzero(ia != ib))
    return {"max_ulp": int(np.max(np.abs(ia - ib))) if nz else 0,
            "n_unequal": nz, "n_elements": int(ia.size),
            "max_rel_err": float(np.max(np.abs(a - b)) /
                                 (np.max(np.abs(b)) + 1e-12))}


def _load_numpy_lm():
    name = "simplcore_numpy_lm_g8_verifier"
    p = ROOT / "numpy_lm.py"
    spec = importlib.util.spec_from_file_location(name, str(p))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _run_stream(m, tok, boundaries=()):
    S = None; out = []
    for t in range(tok.shape[1]):
        if t in boundaries and S is not None:
            S = S.copy()            # 序列化→反序列化
        y, S = m.stream_step(tok[:, t], S, 0)
        out.append(y)
    return np.ascontiguousarray(np.stack(out, axis=1)), S


def _recompute(w: Dict[str, Any]) -> Dict[str, Any]:
    NL = _load_numpy_lm()
    m = NL.SimplCoreV7(**w["config"])
    tok = np.asarray(w["tokens"], dtype=np.int64)
    B, L = tok.shape; ds = m.ds

    # ---- D1：稠密（optimize=True）↔ 流式 ----
    m.forward(tok); c0 = m.cache["blocks"][0]
    C = NL._toeplitz(L, m.rho)
    Sd = np.einsum("tu,buri,burj->btrij", C, c0["k"], c0["v"],
                   optimize=True)
    ysd = np.einsum("btrij,btrj->btri", Sd, c0["q"],
                    optimize=True) / math.sqrt(ds)
    dense = np.ascontiguousarray(ysd.reshape(B, L, m.d) * c0["wg"])
    S = None; rec = []
    for t in range(L):
        y, S = m.stream_step(tok[:, t], S, 0)
        rec.append(y / c0["a"])
    stream = np.ascontiguousarray(np.stack(rec, axis=1))
    u = _ulp(dense, stream)
    d1 = {"bitwise": _bits(dense, stream), "max_ulp": u["max_ulp"],
          "n_unequal": u["n_unequal"], "n_elements": u["n_elements"],
          "tolerance_pass": bool(u["max_rel_err"] < 1e-9)}

    # ---- D2：分块状态携带 ----
    full, S_full = _run_stream(m, tok)
    d2rows = []
    for bd in w["boundaries"]:
        ch, S_ch = _run_stream(m, tok, set(bd))
        d2rows.append({"boundaries": sorted(bd),
                       "y_bitwise": _bits(full, ch),
                       "final_state_bitwise": _bits(S_full, S_ch)})
    d2 = {"all_bitwise": all(r["y_bitwise"] and r["final_state_bitwise"]
                             for r in d2rows),
          "n_splits": len(d2rows), "rows": d2rows}

    # ---- D3：回滚逐位恢复 ----
    d3rows = []
    for cut in w["rollback_points"]:
        S = None; tail = []; snap = None
        for t in range(L):
            y, S = m.stream_step(tok[:, t], S, 0)
            if t == cut:
                snap = S.copy()
            elif t > cut:
                tail.append(y)
        S2 = snap.copy(); tail2 = []
        for t in range(cut + 1, L):
            y2, S2 = m.stream_step(tok[:, t], S2, 0)
            tail2.append(y2)
        t1 = np.stack(tail, axis=1) if tail else None
        t2 = np.stack(tail2, axis=1) if tail2 else None
        tail_eq = (_bits(t1, t2) if t1 is not None and t2 is not None
                   else True)
        d3rows.append({"rollback_point": cut, "tail_bitwise": tail_eq,
                       "final_state_bitwise": _bits(S, S2)})
    d3 = {"all_bitwise": all(r["tail_bitwise"] and r["final_state_bitwise"]
                             for r in d3rows),
          "n_points": len(d3rows), "rows": d3rows}

    # ---- 恒真对照（显式标无区分力）----
    a, _ = _run_stream(m, tok)
    b, _ = _run_stream(m, tok)
    trivial = {"same_code_twice_bitwise": _bits(a, b),
               "health_gate_informative": False}

    # G8 状态是硬规则结论，不从 witness 读、也不因 D2/D3 为绿而销账
    g8 = {"status": "PARTIAL_CPU_REF_ONLY", "g8_cleared": False,
          "g8b_cpu_ref_compile": "BLOCKED",
          "g8c_device_binary": "BLOCKED",
          "reason": "D1 逐位不成立；cpu_ref 编译层与设备二进制仍须目标机"}
    return {"d1": d1, "d2": d2, "d3": d3, "trivial": trivial, "g8": g8}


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
        f"含自报结论/权重/销账字段 {hits}")
    chk("checksum", w.get("checksum") == _sha(_canon(w)),
        "canonical 校验和不匹配（witness 被篡改）")
    cfg = w.get("config")
    chk("config_whitelist", isinstance(cfg, dict) and set(cfg) == _CFG_KEYS,
        f"config 字段异常 {sorted(cfg) if isinstance(cfg, dict) else type(cfg)}")
    tok = w.get("tokens")
    tok_ok = (isinstance(tok, list) and len(tok) >= 1
              and all(isinstance(r, list) and r and
                      all(isinstance(v, int) and 0 <= v < cfg["V"] for v in r)
                      for r in tok)) if isinstance(cfg, dict) else False
    chk("tokens_range", tok_ok, "token 越界或形状非法")
    if tok_ok:
        L = len(tok[0])
        chk("tokens_rectangular", all(len(r) == L for r in tok) and L >= 4,
            "各序列长度不一致或过短")
    bd = w.get("boundaries"); pts = w.get("rollback_points")
    chk("boundaries_shape", isinstance(bd, list) and len(bd) >= 1
        and all(isinstance(x, list) for x in bd), "boundaries 非法")
    chk("rollback_points_shape", isinstance(pts, list) and len(pts) >= 1
        and all(isinstance(x, int) and 0 <= x < (len(tok[0]) if tok_ok else 0)
                for x in pts), "rollback_points 非法")

    recomputed = None
    if all(checks.values()):
        try:
            recomputed = _recompute(w)
        except Exception as e:                        # noqa: BLE001
            chk("recompute", False, f"独立重算异常 {type(e).__name__}: {e}")
    # 硬规则：D2/D3 为绿也不得把 G8 销账；容差通过也不得冒充逐位
    if recomputed is not None:
        chk("g8_not_cleared_by_green_d2d3",
            recomputed["g8"]["g8_cleared"] is False
            and recomputed["g8"]["status"] == "PARTIAL_CPU_REF_ONLY",
            "禁止把 D2/D3 逐位成立包装成 G8 销账（S18）")
        chk("no_tolerance_as_bitwise",
            not (recomputed["d1"]["tolerance_pass"]
                 and recomputed["d1"]["bitwise"] is False
                 and "bitwise_override" in w),
            "禁止把容差通过表述成逐位通过（S9/S17）")

    accepted = all(checks.values())
    return {
        "verdict": "ACCEPT" if accepted else "REJECT",
        "reasons": reasons, "checks": checks,
        "recomputed": recomputed,
        "isolated_process": True,
        "fingerprint": _sha({"checksum": w.get("checksum"),
                             "recomputed": recomputed, "reasons": reasons}),
    }


def _main() -> int:
    v = verify(json.loads(sys.stdin.read()))
    banned = ("g8_cpu_ref_probe", "self_backbone_oracle",
              "rsi_like_improver", "independent_verifier",
              "endogenous_probe", "l3_improver")
    v["probe_module_loaded"] = any(b in k for k in sys.modules for b in banned)
    v["backbone_module_loaded"] = any("numpy_lm" in k for k in sys.modules)
    print(json.dumps(v, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
