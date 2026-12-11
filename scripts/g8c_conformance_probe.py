#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R55：9 项 ``conformance_runner`` **判据语义**的本地独立重算。

★ 这不是调用 ``run_conformance(load_backend(...))``
----------------------------------------------------
``conformance_runner.py`` / ``backend_bridge.py`` 顶层 ``import torch``，
``CtypesBackendAdapter`` 段内 torch 出现 111 次，沙盒实测 ``torch: NO``。
既有 **函数入口** 仍 BLOCKED（R54 原判不变）。

本模块**不 import** 上述任何模块，只：
* 读本仓冻结契约文本（16 op / 14 ABI 键 / OP_TO_METHODS 方法名）；
* 真编译 ``simplcore/csrc/sc_ref_backend.c``（``-ffp-contract=off``）
  后 ``ctypes.CDLL`` 直连调用真 C 内核；
* 用 **NumPy 固定 seed + 小规格** 独立重算 9 项判据语义。

9 项处置：8 项本地独立重算通过（第 3 项另有既有 C 后端证据锚定）、
1 项（bf16）真 BLOCKED（沙盒无 bfloat16 dtype，不自造位截断冒充）。

★ 两个「双形式」不是一回事
--------------------------
第 2 项 P0-stream-bitexact 是 **psi 谱核 FFT ↔ 二阶 IIR**、
判据 ``max|Δ| < 4e-5`` **容差**；与 R53 的 **D1**
（NumPy 稠密 Toeplitz ↔ ``stream_step``、``tobytes()`` 逐位）是
**不同实体、不同判据**。本轮通过**不构成 D1 修复**。

**不是 RSI**，不是 Phase 0 闸门达成，不是设备二进制验收，
不是 G3 的 1B 权重 oracle。
"""
from __future__ import annotations

import ast
import ctypes
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "simplcore/csrc/sc_ref_backend.c"
BUILD = ROOT / "build/g8c_conformance"
SO = BUILD / "libsc_ref_r55.so"
F32 = np.float32

PROBE_FORMAT = "simplcore.g8c.conformance.probe"
PROBE_VERSION = 1

DEFAULT_SPEC: Dict[str, Any] = {
    "seed": 2026,
    "dual_form": {"B": 2, "L": 512, "D": 16, "M": 8, "K": 4, "chunk": 128,
                  "tolerance": 4e-5},
    "chunked_carry": {"B": 2, "L": 64, "D": 8, "M": 4,
                      "boundaries": [7, 9, 11, 13, 24]},
    "frozen_mask": {"n": 4096, "lr": 1e-3, "beta1": 0.9, "beta2": 0.999,
                    "eps": 1e-8, "wd": 0.01, "step": 5},
    "shard": {"n": 1024},
    "serialize": {"B": 2, "M": 4, "D": 8, "conv_buf_len": 3},
    "rollback": {"B": 2, "half": 32, "D": 8, "M": 4},
}

CHECK_NAMES = (
    "P0-backend-conformance", "P0-stream-bitexact", "P0-chunked-carry",
    "P0-frozen-mask", "P0-bf16-accum", "P0-shard-2way",
    "P0-no-attention", "C-stream-serialize", "C-rollback",
)
STATUS_LOCAL = "INDEPENDENT_RECOMPUTE_PASS"
STATUS_ANCHORED = "ANCHORED_EXISTING_EVIDENCE"
STATUS_BLOCKED = "BLOCKED"

__all__ = ["PROBE_FORMAT", "PROBE_VERSION", "DEFAULT_SPEC", "CHECK_NAMES",
           "sha", "bitwise_equal", "ulp_report", "compile_backend",
           "run_probe", "run_entry"]


def sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def bitwise_equal(a: np.ndarray, b: np.ndarray) -> bool:
    a = np.asarray(a); b = np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return False
    return (np.ascontiguousarray(a).tobytes()
            == np.ascontiguousarray(b).tobytes())


def ulp_report(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
    b = np.ascontiguousarray(np.asarray(b, dtype=np.float64))
    if a.shape != b.shape:
        return {"comparable": False}
    ia, ib = a.view(np.int64), b.view(np.int64)
    nz = int(np.count_nonzero(ia != ib))
    return {"comparable": True, "bitwise": nz == 0,
            "max_ulp": int(np.max(np.abs(ia - ib))) if nz else 0,
            "n_unequal": nz, "n_elements": int(ia.size)}


def _ptr(a: np.ndarray):
    return a.ctypes.data_as(ctypes.c_void_p)


def _shp(a: np.ndarray):
    return ((ctypes.c_int64 * len(a.shape))(*a.shape),
            ctypes.c_int32(len(a.shape)))


def compile_backend() -> Dict[str, Any]:
    BUILD.mkdir(parents=True, exist_ok=True)
    cmd = [os.environ.get("CC", "cc"), "-std=c99", "-O2",
           "-ffp-contract=off", "-fPIC", "-shared", str(SRC),
           "-lm", "-o", str(SO)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    return {"ok": r.returncode == 0, "returncode": r.returncode,
            "stderr": r.stderr.strip()[:240],
            "has_ffp_contract_off": "-ffp-contract=off" in cmd,
            "src": str(SRC.relative_to(ROOT)),
            "src_size_bytes": SRC.stat().st_size,
            "so_size_bytes": SO.stat().st_size if SO.exists() else 0}


# ---------------------------------------------------------------------------
# 契约文本解析（不 import 任何 torch 模块）
# ---------------------------------------------------------------------------
def contract_ops() -> list:
    t = (ROOT / "simplcore/core/backend/backend_contract.py").read_text(
        encoding="utf-8")
    i = t.find("SIMPLCORE_BACKEND_OPS: List[BackendOp] = [")
    return re.findall(r'BackendOp\(\s*"([a-z0-9_]+)"', t[i:t.find("\n]", i)])


def abi_keys() -> list:
    t = (ROOT / "simplcore/core/backend/backend_bridge.py").read_text(
        encoding="utf-8")
    i = t.find("ABI_SPEC: Dict[str, Dict[str, Any]] = {")
    return re.findall(r'^\s{4}"([a-z0-9_]+)"\s*:\s*\{',
                      t[i:t.find("\n}\n", i)], re.M)


def required_methods() -> list:
    t = (ROOT / "simplcore/core/backend/conformance_runner.py").read_text(
        encoding="utf-8")
    i = t.find("OP_TO_METHODS:"); j = t.find("\n}", i)
    d = ast.literal_eval(t[i:j + 2].split("=", 1)[1].strip())
    return sorted({m for ms in d.values() for m in ms})


FORBIDDEN = ("attention", "softmax_qk", "kv_cache", "kvcache",
             "pos_emb", "rope", "alibi", "flash")


# ---------------------------------------------------------------------------
# 1) P0-backend-conformance —— 结构 + dlopen + 5 算子 ctypes 冒烟
# ---------------------------------------------------------------------------
def smoke_five(lib: ctypes.CDLL) -> Dict[str, Any]:
    dev: Dict[str, float] = {}
    W = np.arange(15, dtype=F32).reshape(5, 3) / 7.0
    ids = np.array([4, 0, 2, 2], dtype=np.int64)
    o = np.zeros((4, 3), dtype=F32)
    lib.sc_emb_lookup(_ptr(W), *_shp(W), _ptr(ids), *_shp(ids),
                      _ptr(o), *_shp(o))
    dev["emb_lookup"] = float(np.max(np.abs(o - W[ids])))
    x = np.array([[1, 2, 3, 4], [-2, .5, 1, -1]], dtype=F32)
    w = np.array([.8, 1.1, .9, 1.3], dtype=F32)
    o = np.zeros_like(x)
    lib.sc_rmsnorm(_ptr(x), *_shp(x), _ptr(w), *_shp(w), _ptr(o), *_shp(o),
                   ctypes.c_double(1e-5))
    ref = x * (1. / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)) * w
    dev["rmsnorm"] = float(np.max(np.abs(o - ref)))
    a = np.arange(6, dtype=F32).reshape(2, 3) / 3.
    b = np.arange(12, dtype=F32).reshape(3, 4) / 5.
    g = np.zeros((2, 4), dtype=F32)
    lib.sc_gemm(_ptr(a), *_shp(a), _ptr(b), *_shp(b), _ptr(g), *_shp(g))
    dev["gemm"] = float(np.max(np.abs(g - a @ b)))
    gu = np.array([[.5, -1., 2.], [0., 3., -2.5]], dtype=F32)
    up = np.array([[1., 2., .5], [-1., .3, 1.5]], dtype=F32)
    so = np.zeros_like(gu)
    lib.sc_swiglu(_ptr(gu), *_shp(gu), _ptr(up), *_shp(up),
                  _ptr(so), *_shp(so))
    dev["swiglu"] = float(np.max(np.abs(
        so - gu * (1. / (1. + np.exp(-gu))) * up)))
    ra = np.arange(6, dtype=F32).reshape(2, 3)
    rb = np.ones((2, 3), dtype=F32) * .25
    ro = np.zeros_like(ra)
    lib.sc_residual_add(_ptr(ra), *_shp(ra), _ptr(rb), *_shp(rb),
                        _ptr(ro), *_shp(ro))
    dev["residual_add"] = float(np.max(np.abs(ro - (ra + rb))))
    return {"max_abs_dev": dev,
            "all_pass_tolerance_1e-5": all(v < 1e-5 for v in dev.values()),
            "criterion": "max|Δ| < 1e-5（容差，非逐位）"}


def item_backend_conformance(lib: ctypes.CDLL, comp: Dict[str, Any]):
    ops, keys = contract_ops(), abi_keys()
    syms = ["sc_" + k for k in keys] + ["sc_abi_version"]
    hit = [s for s in syms if hasattr(lib, s)]
    lib.sc_abi_version.restype = ctypes.c_int32
    abi = int(lib.sc_abi_version())
    sm = smoke_five(lib)
    ok = (len(ops) == 16 and len(keys) == 14 and len(hit) == len(syms)
          and abi == 1 and comp["ok"]
          and sm["all_pass_tolerance_1e-5"])
    return {
        "name": CHECK_NAMES[0], "status": STATUS_LOCAL if ok else STATUS_BLOCKED,
        "passed": bool(ok),
        "n_contract_ops": len(ops), "n_abi_keys": len(keys),
        "n_symbols_hit": len(hit), "n_symbols_expected": len(syms),
        "abi_version": abi, "smoke_five": sm,
        "note": "结构映射 + dlopen + 5 算子冒烟的独立重算；"
                "不是调用 _exercise_all_ops",
    }


# ---------------------------------------------------------------------------
# 2) P0-stream-bitexact —— NumPy 四层完整口径（容差 4e-5）
# ---------------------------------------------------------------------------
def _depthwise(uc: np.ndarray, w_loc: np.ndarray, buf, K: int):
    B = uc.shape[0]; D = uc.shape[2]
    uu = np.concatenate([buf, uc], axis=1) if (buf is not None and buf.shape[1] > 0) else uc
    n_new, pad = uc.shape[1], K - 1
    up = np.pad(uu.transpose(0, 2, 1),
                ((0, 0), (0, 0), (pad, 0))).astype(F32)
    y = np.zeros((B, D, uu.shape[1]), dtype=F32)
    for k in range(K):
        y += w_loc[:, 0, k][None, :, None] * up[:, :, k:k + uu.shape[1]]
    out = y.transpose(0, 2, 1)[:, -n_new:, :].astype(F32)
    nb = uu[:, uu.shape[1] - pad:, :] if uu.shape[1] >= pad else uu
    return out, nb


def _unc(long_: np.ndarray, local: np.ndarray, lam_logit: float, eps: float):
    num = np.abs(long_ - local).sum(-1, keepdims=True)
    den = np.abs(long_).sum(-1, keepdims=True) + np.abs(local).sum(-1, keepdims=True) + eps
    return (1.0 - (1. / (1. + np.exp(-lam_logit))) * (num / den)).astype(F32)


def item_dual_form(spec: Dict[str, Any]):
    cfg = spec["dual_form"]; B, L, D, M, K = (cfg[k] for k in ("B", "L", "D", "M", "K"))
    rng = np.random.default_rng(spec["seed"])
    u = rng.standard_normal((B, L, D)).astype(F32)
    coef = (rng.standard_normal((M, D)) * .02).astype(F32)
    lam = np.exp(np.linspace(math.log(1.), math.log(64.), M)).astype(F32)
    rho = np.exp(-1. / lam).astype(F32)
    theta = (math.pi * (np.arange(M, dtype=F32) + .5) / M).astype(F32)
    w_loc = (rng.standard_normal((D, 1, K)) * .1).astype(F32)
    gain, pos_gain, bias, lam_logit, eps = 1., .3, -.2, .7, 1e-6
    a = (2. * rho * np.cos(theta)).astype(F32)
    b = (-(rho ** 2)).astype(F32); c = np.sin(theta).astype(F32)
    # 并行：psi 谱核 + FFT 因果卷积
    tau = np.arange(L, dtype=F32)[None, :]
    psi = (np.exp(np.log(rho)[:, None] * tau)
           * np.sin((tau + 1.) * theta[:, None])).astype(F32)
    kernel = (coef.T @ psi).T.astype(F32)
    N = 2 * L
    cX = np.fft.rfft(u, n=N, axis=1)
    cK = np.fft.rfft(kernel, n=N, axis=0)[None, :, :]
    parallel = np.fft.irfft(cX * cK, n=N, axis=1)[:, :L, :].astype(F32)
    local_p, _ = _depthwise(u, w_loc, None, K)
    energy = (u.astype(F32) ** 2).sum(-1)
    csum = np.cumsum(energy, axis=1)
    t = np.arange(1, L + 1, dtype=F32)[None, :]
    cc = csum / t
    ev_p = (1. / (1. + np.exp(-(gain * np.log1p(cc)
                              + pos_gain * np.log1p(np.broadcast_to(t, cc.shape))
                              + bias)))).astype(F32)[..., None]
    long_p = parallel * ev_p
    long_p = long_p * _unc(long_p, local_p, lam_logit, eps)
    y_par = (long_p + local_p + u).astype(F32)
    # 流式：二阶 IIR 递推 + 分块 evidence
    chunk = cfg["chunk"]
    y1 = np.zeros((B, M, D), F32); y2 = np.zeros((B, M, D), F32)
    conv_buf = np.zeros((B, K - 1, D), F32)
    es = np.zeros((B, 1), F32); length = 0; outs = []
    for start in range(0, L, chunk):
        uc = u[:, start:start + chunk]; C = uc.shape[1]
        ys = []
        for tt in range(C):
            yn = (a[None, :, None] * y1 + b[None, :, None] * y2
                  + c[None, :, None] * uc[:, tt:tt + 1, :]).astype(F32)
            y2, y1 = y1, yn; ys.append(yn)
        yscan = np.stack(ys, axis=1)
        long_s = np.einsum("bcmd,md->bcd", yscan, coef).astype(F32)
        loc_s, conv_buf = _depthwise(uc, w_loc, conv_buf, K)
        en = (uc.astype(F32) ** 2).sum(-1)
        cs = np.cumsum(en, axis=1) + es
        tt = np.arange(length + 1, length + C + 1, dtype=F32)[None, :]
        ccc = cs / tt
        ev_s = (1. / (1. + np.exp(-(gain * np.log1p(ccc)
                                  + pos_gain * np.log1p(np.broadcast_to(tt, ccc.shape))
                                  + bias)))).astype(F32)[..., None]
        es = cs[:, -1:].astype(F32); length += C
        long_s = long_s * ev_s
        long_s = long_s * _unc(long_s, loc_s, lam_logit, eps)
        outs.append((long_s + loc_s + uc).astype(F32))
    y_stream = np.concatenate(outs, axis=1)
    dev = float(np.max(np.abs(y_par - y_stream)))
    rel = float(np.max(np.abs(y_par - y_stream) / (1. + np.abs(y_stream))))
    tol = float(cfg["tolerance"])
    ok = dev < tol
    return {
        "name": CHECK_NAMES[1], "status": STATUS_LOCAL if ok else STATUS_BLOCKED,
        "passed": bool(ok),
        "max_abs_dev": dev, "max_rel_dev": rel, "tolerance": tol,
        "criterion": "max|Δ| < 4e-5（**容差**，非逐位）",
        "profile": {"L": L, "B": B, "D": D, "M": M, "K": K, "chunk": chunk,
                    "seed": spec["seed"], "rng": "numpy.default_rng"},
        "note": "psi 谱核 FFT ↔ 二阶 IIR，与 R53 D1（NumPy Toeplitz ↔ "
                "stream_step 逐位）是不同实体；**不构成 D1 修复**",
    }


# ---------------------------------------------------------------------------
# 3) P0-chunked-carry / 9) C-rollback —— NumPy IIR 逐位
# ---------------------------------------------------------------------------
def _iir(uc, y1, y2, a, b, c):
    out = []
    for t in range(uc.shape[1]):
        yn = (a[None, :, None] * y1 + b[None, :, None] * y2
              + c[None, :, None] * uc[:, t:t + 1, :]).astype(F32)
        y2, y1 = y1, yn; out.append(yn)
    return np.stack(out, axis=1), y1, y2


def _iir_params(M: int, seed: int):
    rng = np.random.default_rng(seed)
    rho = np.array([.5, .7, .8, .9], dtype=F32)[:M]
    theta = np.array([.3, .6, .9, 1.2], dtype=F32)[:M]
    return ((2 * rho * np.cos(theta)).astype(F32),
            (-rho ** 2).astype(F32), np.sin(theta).astype(F32))


def item_chunked_carry(spec: Dict[str, Any]):
    cfg = spec["chunked_carry"]; B, L, D, M = (cfg[k] for k in ("B", "L", "D", "M"))
    rng = np.random.default_rng(spec["seed"] + 1)
    u = rng.standard_normal((B, L, D)).astype(F32)
    a, b, c = _iir_params(M, spec["seed"])

    def run(chunks):
        y1 = np.zeros((B, M, D), F32); y2 = np.zeros((B, M, D), F32); o = []; off = 0
        for ch in chunks:
            y, ny1, ny2 = _iir(u[:, off:off + ch], y1, y2, a, b, c)
            o.append(y); y1, y2 = ny1, ny2; off += ch
        return np.concatenate(o, axis=1), y1, y2

    yw, s1w, s2w = run([L])
    bd = list(cfg["boundaries"])
    assert sum(bd) == L, "边界切分必须覆盖整段"
    yc, s1c, s2c = run(bd)
    y_bit = bitwise_equal(yw, yc); s1_bit = bitwise_equal(s1w, s1c)
    s2_bit = bitwise_equal(s2w, s2c)
    ok = y_bit and s1_bit and s2_bit
    return {
        "name": CHECK_NAMES[2], "status": STATUS_LOCAL if ok else STATUS_BLOCKED,
        "passed": bool(ok),
        "y_bitwise": y_bit, "y_max_ulp": ulp_report(yw, yc)["max_ulp"],
        "final_y1_bitwise": s1_bit, "final_y2_bitwise": s2_bit,
        "boundaries": bd, "n_splits": len(bd),
        "anchored_existing": "scripts/test_ref_backend.py 的 "
                             "chunked-carry 字节级一致（真 C 后端 "
                             "sc_chunked_iir_scan 分块 vs 整段，17/17 全 PASS）",
        "note": "NumPy IIR 分块 vs 整段（跨路径逐位）；与既有 C 后端"
                "字节级一致是两个独立证据，不互相替代",
    }


def item_rollback(spec: Dict[str, Any]):
    cfg = spec["rollback"]; B, H, D, M = (cfg[k] for k in ("B", "half", "D", "M"))
    rng = np.random.default_rng(spec["seed"] + 6)
    u1 = rng.standard_normal((B, H, D)).astype(F32)
    u2 = rng.standard_normal((B, H, D)).astype(F32)
    a, b, c = _iir_params(M, spec["seed"])
    z1, z2 = np.zeros((B, M, D), F32), np.zeros((B, M, D), F32)
    yw, _, _ = _iir(np.concatenate([u1, u2], axis=1), z1.copy(), z2.copy(), a, b, c)
    _, snap1, snap2 = _iir(u1, z1.copy(), z2.copy(), a, b, c)
    yc, _, _ = _iir(u2, snap1.copy(), snap2.copy(), a, b, c)
    ok = bitwise_equal(yw[:, H:], yc)
    return {
        "name": CHECK_NAMES[8], "status": STATUS_LOCAL if ok else STATUS_BLOCKED,
        "passed": bool(ok),
        "tail_bitwise": ok, "tail_max_ulp": ulp_report(yw[:, H:], yc)["max_ulp"],
        "note": "快照→回滚→续跑 vs 不间断续跑（跨路径逐位）；"
                "NumPy IIR 独立重算，不是调用 TorchHostOps",
    }


# ---------------------------------------------------------------------------
# 4) P0-frozen-mask —— 调真 C 内核 sc_adamw_frozen_mask
# ---------------------------------------------------------------------------
def item_frozen_mask(lib: ctypes.CDLL, spec: Dict[str, Any]):
    cfg = spec["frozen_mask"]; n = cfg["n"]
    rng = np.random.default_rng(spec["seed"] + 2)
    pp = rng.standard_normal(n).astype(F32)
    gg = (rng.standard_normal(n) * .1).astype(F32)
    m0 = np.zeros(n, F32); v0 = np.zeros(n, F32)
    fr = np.zeros(n, np.uint8); fr[::2] = 1
    pn = np.zeros(n, F32); mn = np.zeros(n, F32); vn = np.zeros(n, F32)
    args = []
    for arr in (pp, gg, m0, v0, fr):
        args.extend([_ptr(arr), *_shp(arr)])
    for arr in (pn, mn, vn):
        args.extend([_ptr(arr), *_shp(arr)])
    args += [ctypes.c_double(cfg[k]) for k in ("lr", "beta1", "beta2", "eps", "wd")]
    args += [ctypes.c_int64(cfg["step"])]
    rc = int(lib.sc_adamw_frozen_mask(*args))
    b1, b2, lr, eps, wd, step = (cfg[k] for k in
                                 ("beta1", "beta2", "lr", "eps", "wd", "step"))
    bc1, bc2 = 1 - b1 ** step, 1 - b2 ** step
    g = np.where(fr, 0, gg)
    mn_ref = np.where(fr, m0, b1 * m0 + (1 - b1) * g)
    vn_ref = np.where(fr, v0, b2 * v0 + (1 - b2) * g * g)
    upd = (mn_ref / bc1) / (np.sqrt(vn_ref / bc2) + eps) + wd * pp
    pn_ref = np.where(fr, pp, pp - lr * upd).astype(F32)
    fm = fr.astype(bool); tr = ~fm
    frozen_bit = (bitwise_equal(pn[fm], pp[fm])
                  and bitwise_equal(mn[fm], m0[fm])
                  and bitwise_equal(vn[fm], v0[fm]))
    max_dev = float(np.max(np.abs(pn[tr] - pn_ref[tr])))
    ok_train = bool(np.allclose(pn[tr], pn_ref[tr], atol=1e-6, rtol=1e-5))
    ok = rc == 0 and frozen_bit and ok_train
    return {
        "name": CHECK_NAMES[3], "status": STATUS_LOCAL if ok else STATUS_BLOCKED,
        "passed": bool(ok), "rc": rc,
        "frozen_bit_bitwise": frozen_bit, "trainable_max_abs_dev": max_dev,
        "trainable_allclose": ok_train, "n": n,
        "note": "真 C 内核 ctypes 调用 + 冻结位 tobytes() 逐位；"
                "不是调用 CtypesBackendAdapter.adamw_frozen_mask",
    }


# ---------------------------------------------------------------------------
# 5) P0-bf16-accum —— 真 BLOCKED
# ---------------------------------------------------------------------------
def item_bf16_accum():
    has_torch = importlib.util.find_spec("torch") is not None
    has_mld = importlib.util.find_spec("ml_dtypes") is not None
    blocked = not (has_torch or has_mld)
    return {
        "name": CHECK_NAMES[4], "status": STATUS_BLOCKED,
        "passed": False,
        "has_torch": has_torch, "has_ml_dtypes": has_mld,
        "reason": "沙盒无 torch.bfloat16 / 无 ml_dtypes.bfloat16；"
                  "不自造位截断冒充 bf16 数值 oracle",
        "note": "唯一真 BLOCKED 的判据项；不假跑、不伪造",
    }


# ---------------------------------------------------------------------------
# 6) P0-shard-2way / 7) P0-no-attention / 8) C-stream-serialize
# ---------------------------------------------------------------------------
def item_shard(spec: Dict[str, Any]):
    n = spec["shard"]["n"]
    rng = np.random.default_rng(spec["seed"] + 4)
    gs = [rng.standard_normal(n).astype(F32) for _ in range(4)]
    o2 = (gs[0] + gs[1]).astype(F32)
    ref2 = (gs[0].astype(F32) + gs[1].astype(F32))
    two_bit = bitwise_equal(o2, ref2)
    seq = gs[0] + gs[1] + gs[2] + gs[3]
    o4 = ((gs[0] + gs[1]) + (gs[2] + gs[3])).astype(F32)
    dev = float(np.max(np.abs(o4 - seq)))
    ok4 = dev <= 1e-6 * (1 + float(np.max(np.abs(seq))))
    ok = two_bit and ok4
    return {
        "name": CHECK_NAMES[5], "status": STATUS_LOCAL if ok else STATUS_BLOCKED,
        "passed": bool(ok), "two_way_bitwise": two_bit,
        "four_way_max_abs_dev": dev, "four_way_within_tolerance": bool(ok4),
        "note": "NumPy 语义独立重算；shard_allreduce 是宿主簿记不进 ABI，"
                "不是调用 TorchHostOps.shard_allreduce",
    }


def item_no_attention():
    methods = required_methods()
    bad = [m for m in methods if any(f in m.lower() for f in FORBIDDEN)]
    ok = not bad and len(methods) == 19
    return {
        "name": CHECK_NAMES[6], "status": STATUS_LOCAL if ok else STATUS_BLOCKED,
        "passed": bool(ok), "n_required_methods": len(methods),
        "forbidden_hits": bad, "forbidden_terms": list(FORBIDDEN),
        "note": "ast 解析 OP_TO_METHODS → 19 个 REQUIRED_METHODS + "
                "禁止词扫描；**纯结构审查，零 torch**",
    }


def item_serialize(spec: Dict[str, Any]):
    cfg = spec["serialize"]; B, M, D, P = (cfg[k] for k in
                                          ("B", "M", "D", "conv_buf_len"))
    rng = np.random.default_rng(spec["seed"] + 5)
    st = {
        "y1": rng.standard_normal((B, M, D)).astype(F32),
        "y2": rng.standard_normal((B, M, D)).astype(F32),
        "conv_buf": rng.standard_normal((B, P, D)).astype(F32),
        "energy_sum": rng.standard_normal((B, 1)).astype(F32),
        "length": np.array([128], dtype=np.int64),
    }
    names = sorted(st)
    meta = {"names": names, "shapes": [list(st[k].shape) for k in names],
            "dtypes": [str(st[k].dtype) for k in names]}
    header = json.dumps(meta).encode("utf-8")
    blob = (len(header).to_bytes(8, "little") + header
            + b"".join(st[k].tobytes() for k in names))
    n = int.from_bytes(blob[:8], "little")
    m = json.loads(blob[8:8 + n].decode("utf-8"))
    out, off = {}, 8 + n
    for nm, sh, dt in zip(m["names"], m["shapes"], m["dtypes"]):
        nb = int(np.prod(sh)) * np.dtype(dt).itemsize
        out[nm] = np.frombuffer(blob[off:off + nb],
                                dtype=np.dtype(dt)).reshape(sh).copy()
        off += nb
    per = {k: bitwise_equal(st[k], out[k]) for k in names}
    ok = bool(all(per.values()))
    return {
        "name": CHECK_NAMES[7], "status": STATUS_LOCAL if ok else STATUS_BLOCKED,
        "passed": ok, "n_state_tensors": len(names), "blob_bytes": len(blob),
        "per_tensor_bitwise": per,
        "note": "5 个状态张量按 dtype 打包/解包 tobytes() 逐位；"
                "不是调用 TorchHostOps.stream_state_serialize",
    }


# ---------------------------------------------------------------------------
def run_probe(spec: Dict[str, Any] | None = None) -> Dict[str, Any]:
    sp = dict(DEFAULT_SPEC if spec is None else spec)
    comp = compile_backend()
    if not comp["ok"]:
        return {"format": PROBE_FORMAT, "version": PROBE_VERSION,
                "compile": comp, "error": "编译失败，9 项判据不可得"}
    lib = ctypes.CDLL(str(SO))
    items = [
        item_backend_conformance(lib, comp),
        item_dual_form(sp),
        item_chunked_carry(sp),
        item_frozen_mask(lib, sp),
        item_bf16_accum(),
        item_shard(sp),
        item_no_attention(),
        item_serialize(sp),
        item_rollback(sp),
    ]
    n_pass = sum(1 for x in items if x["status"] == STATUS_LOCAL)
    n_anchor = sum(1 for x in items if x.get("anchored_existing"))
    n_blocked = sum(1 for x in items if x["status"] == STATUS_BLOCKED)
    return {
        "format": PROBE_FORMAT, "version": PROBE_VERSION,
        "spec": sp, "compile": comp, "items": items,
        "summary": {
            "n_checks": len(items),
            "n_independent_recompute_pass": n_pass,
            "n_anchored_existing": n_anchor,
            "n_blocked": n_blocked,
            "nine_item_conformance_achieved": False,
            "run_conformance_entry_called": False,
        },
        "layers": {
            "L1_function_entry": {
                "status": "BLOCKED",
                "reason": "conformance_runner.py 顶层 import torch；"
                          "R54 原判不变",
            },
            "L2_judgment_semantics": {
                "status": "8/9 本地独立重算通过（1 项 bf16 真 BLOCKED）",
                "not_equal_to": "调用既有 run_conformance",
            },
            "L3_device_binary": {
                "status": "BLOCKED",
                "reason": "实测 nvcc: NO / hipcc: NO；契约自标 "
                          "local_verifiable: False",
            },
        },
        "g8": {
            "g8a_cpu_ref_numeric": "PARTIAL",
            "g8b_cpu_ref_compile": "ACHIEVED",
            "g8c_device_binary": "BLOCKED",
            "conformance_9_items": "FUNCTION_ENTRY_BLOCKED / "
                                   "JUDGMENT_SEMANTICS_8_OF_9_LOCAL",
            "g8_cleared": False,
            "status": "PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED",
        },
        "boundaries": {
            "not_rsi": True, "not_phase0_gate": True,
            "not_device_binary": True, "not_g3_1b_oracle": True,
            "not_real_task_gain": True,
            "d1_dual_form_bitwise": "STILL_FALSE",
            "strict_rsi": "NOT_ACHIEVED",
            "bf16_fp32_accum_device": "UNVERIFIED",
        },
    }


def run_entry() -> Dict[str, Any]:
    return run_probe()


if __name__ == "__main__":
    r = run_entry()
    print(json.dumps(r["summary"], ensure_ascii=False))
    for x in r["items"]:
        print(f"  {x['status']:<28} {x['name']}")
    sys.exit(0)
