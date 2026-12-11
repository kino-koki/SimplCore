#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R54 独立验证器**子进程入口**：stdin witness → stdout 独立重编译结论。

只加载标准库 + NumPy + ctypes，**不加载**
``g8b_claim_audit`` / ``g8_cpu_ref_probe`` /
``self_backbone_oracle`` / ``rsi_like_improver`` /
``independent_verifier`` 等任何被验证对象。

从 witness（C 源 basename、编译 flags、期望 14 符号、5 算子清单）
**独立真编译 → dlopen → ABI/符号核对 → 5 算子 ctypes 数值冒烟**，
不接收任何自报 verdict。

    python3 scripts/g8b_verifier_entry.py < witness.json
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "simplcore.g8b.witness"
VERSION = 1
_KEYS = {"format", "version", "src", "cflags", "expected_abi_version",
         "expected_symbols", "smoke_ops", "checksum"}
_REQUIRED_CFLAGS = {"-std=c99", "-O2", "-ffp-contract=off", "-fPIC", "-shared"}
_FORBIDDEN = ("confidence", "score", "verdict", "weight", "selector",
              "g8_cleared", "d1_repaired", "device_verified", "safetensors",
              "self_attn", "bitwise_override", "ulp", "passed")


def _sha(o: Any) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def _canon(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: d[k] for k in sorted(_KEYS - {"checksum"}) if k in d}


def _p(a: np.ndarray):
    return a.ctypes.data_as(ctypes.c_void_p)


def _s(a: np.ndarray):
    return ((ctypes.c_int64 * len(a.shape))(*a.shape),
            ctypes.c_int32(len(a.shape)))


def _recompute(w: Dict[str, Any]) -> Dict[str, Any]:
    src = ROOT / "simplcore/csrc" / w["src"]
    if not src.exists():
        raise FileNotFoundError("C 源不存在: " + w["src"])
    so_path = Path(tempfile.mkdtemp(prefix="sc_g8b_")) / "libsc_ref.so"
    cmd = [os.environ.get("CC", "cc"), *w["cflags"], str(src), "-lm",
           "-o", str(so_path)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        raise RuntimeError("编译失败: " + r.stderr[:200])
    lib = ctypes.CDLL(str(so_path))
    lib.sc_abi_version.restype = ctypes.c_int32
    abi = int(lib.sc_abi_version())
    syms = w["expected_symbols"]
    missing = [s for s in syms if not hasattr(lib, s)]

    f32 = np.float32
    dev: Dict[str, float] = {}
    W = np.arange(15, dtype=f32).reshape(5, 3) / 7.0
    ids = np.array([4, 0, 2, 2], dtype=np.int64)
    o = np.zeros((4, 3), dtype=f32)
    lib.sc_emb_lookup(_p(W), *_s(W), _p(ids), *_s(ids), _p(o), *_s(o))
    dev["emb_lookup"] = float(np.max(np.abs(o - W[ids])))
    x = np.array([[1, 2, 3, 4], [-2, .5, 1, -1]], dtype=f32)
    wt = np.array([.8, 1.1, .9, 1.3], dtype=f32)
    o = np.zeros_like(x)
    lib.sc_rmsnorm(_p(x), *_s(x), _p(wt), *_s(wt), _p(o), *_s(o),
                   ctypes.c_double(1e-5))
    ref = x * (1. / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)) * wt
    dev["rmsnorm"] = float(np.max(np.abs(o - ref)))
    a = np.arange(6, dtype=f32).reshape(2, 3) / 3.
    b = np.arange(12, dtype=f32).reshape(3, 4) / 5.
    g = np.zeros((2, 4), dtype=f32)
    lib.sc_gemm(_p(a), *_s(a), _p(b), *_s(b), _p(g), *_s(g))
    dev["gemm"] = float(np.max(np.abs(g - a @ b)))
    gu = np.array([[.5, -1., 2.], [0., 3., -2.5]], dtype=f32)
    up = np.array([[1., 2., .5], [-1., .3, 1.5]], dtype=f32)
    sg_out = np.zeros_like(gu)
    lib.sc_swiglu(_p(gu), *_s(gu), _p(up), *_s(up), _p(sg_out), *_s(sg_out))
    dev["swiglu"] = float(np.max(np.abs(
        sg_out - gu * (1. / (1. + np.exp(-gu))) * up)))
    ra = np.arange(6, dtype=f32).reshape(2, 3)
    rb = np.ones((2, 3), dtype=f32) * .25
    ro = np.zeros_like(ra)
    lib.sc_residual_add(_p(ra), *_s(ra), _p(rb), *_s(rb), _p(ro), *_s(ro))
    dev["residual_add"] = float(np.max(np.abs(ro - (ra + rb))))

    # 硬规则：G8 状态不由证据推导、不因编译层全绿而销账
    g8 = {"g8b_cpu_ref_compile": "ACHIEVED",
          "g8_cleared": False,
          "d1_dual_form_bitwise": False,
          "status": "PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED",
          "reason": "D1 逐位不成立 + G8-c / 9 项 conformance 仍 BLOCKED"}
    return {
        "compile_ok": True, "abi_version": abi,
        "n_symbols_expected": len(syms),
        "n_symbols_hit": len(syms) - len(missing), "missing": missing,
        "smoke_dev": dev,
        "smoke_all_pass_tolerance": all(v < 1e-5 for v in dev.values()),
        "criterion": "max|Δ| < 1e-5（容差，非逐位）",
        "g8": g8,
        "src_size_bytes": src.stat().st_size,
        "so_size_bytes": so_path.stat().st_size,
    }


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
        f"含自报结论/销账/修复字段 {hits}")
    chk("checksum", w.get("checksum") == _sha(_canon(w)),
        "canonical 校验和不匹配（witness 被篡改）")
    chk("src_basename", isinstance(w.get("src"), str)
        and "/" not in w["src"] and "\\" not in w["src"]
        and w["src"].endswith(".c"), "src 必须是 C 源 basename（防路径注入）")
    cflags = w.get("cflags")
    chk("cflags_ffp_contract_off",
        isinstance(cflags, list) and _REQUIRED_CFLAGS.issubset(set(cflags)),
        "编译 flags 缺 -ffp-contract=off 等契约硬要求")
    chk("expected_abi_version", w.get("expected_abi_version") == 1,
        "ABI 版本期望必须为 1")
    syms = w.get("expected_symbols")
    chk("symbols_14", isinstance(syms, list) and len(syms) == 14
        and all(isinstance(s, str) and s.startswith("sc_") for s in syms),
        "期望符号须为 14 个 sc_* 名")
    ops = w.get("smoke_ops")
    chk("smoke_ops_whitelist", isinstance(ops, list) and len(ops) == 5
        and set(ops) == {"emb_lookup", "rmsnorm", "gemm", "swiglu",
                         "residual_add"}, "5 算子清单异常")

    recomputed = None
    if all(checks.values()):
        try:
            recomputed = _recompute(w)
        except Exception as e:                       # noqa: BLE001
            chk("recompute", False, f"独立重算异常 {type(e).__name__}: {e}")
    if recomputed is not None:
        chk("abi_v1", recomputed["abi_version"] == 1, "ABI 版本不符")
        chk("symbols_all_hit", recomputed["n_symbols_hit"] == 14
            and not recomputed["missing"], "符号缺失")
        chk("smoke_tolerance_pass", recomputed["smoke_all_pass_tolerance"],
            "5 算子容差冒烟未过")
        # 硬规则：编译层绿 ≠ 销账 / ≠ D1 修复
        chk("g8_not_cleared", recomputed["g8"]["g8_cleared"] is False
            and recomputed["g8"]["d1_dual_form_bitwise"] is False
            and recomputed["g8"]["status"]
            == "PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED",
            "禁止把 G8-b ACHIEVED 包装成 G8 销账或 D1 已修复（S20/S21）")

    accepted = all(checks.values())
    return {
        "verdict": "ACCEPT" if accepted else "REJECT",
        "reasons": reasons, "checks": checks,
        "recomputed": recomputed, "isolated_process": True,
        "fingerprint": _sha({"checksum": w.get("checksum"),
                             "recomputed": recomputed, "reasons": reasons}),
    }


def _main() -> int:
    v = verify(json.loads(sys.stdin.read()))
    banned = ("g8b_claim_audit", "g8_cpu_ref_probe", "self_backbone_oracle",
              "rsi_like_improver", "independent_verifier", "l3_improver")
    v["audit_module_loaded"] = any(b in k for k in sys.modules for b in banned)
    v["ctypes_used"] = "ctypes" in sys.modules
    print(json.dumps(v, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
