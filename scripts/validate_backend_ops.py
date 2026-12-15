#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""SimplCore 后端「全算子」本地验收 —— 纯 numpy + ctypes，零 torch / 零 GPU。

上一轮 validate_backend.py 的 V3 只冒烟了 5 个最简单的算子。本模块把
**ABI_SPEC 的 14 个设备内核全部**走一遍真 ctypes 编组，与 numpy 数值规格
逐项对照；并补上契约里此前只能在目标机跑的 7 条硬项。

与设备实跑的界线
----------------
这里验的是 **fp32 CPU 参考后端（sc_ref_backend.c）的数学正确性**，
不是 nvcc / hipcc 编译产物，也不是海光 DCU 上的执行结果。
它的价值是：把「参考 oracle 自身是否正确」在无 GPU 机器上钉死，
使得目标机上 9 项 conformance_runner 的对照对象可信。

用法::

    python3 scripts/validate_backend_ops.py
    python3 scripts/validate_backend_ops.py --so build/backend/libsc_ref.so

输出 docs/BACKEND_OPS_VALIDATION.json；退出码 0 = 全绿。
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "backend"
SO = BUILD / "libsc_ref.so"
OUT_JSON = ROOT / "docs/BACKEND_OPS_VALIDATION.json"

P = ctypes.c_void_p
SH = ctypes.POINTER(ctypes.c_int64)
I32 = ctypes.c_int32
I64 = ctypes.c_int64
D = ctypes.c_double
PI64 = ctypes.POINTER(ctypes.c_int64)
F32 = np.float32
I64N = np.int64
U8 = np.uint8

RESULT: dict = {"items": [], "timestamp": datetime.now().isoformat(timespec="seconds")}


def add(name: str, ok: bool, dev: float, tol: float, note: str = "") -> None:
    RESULT["items"].append({"name": name, "ok": bool(ok),
                            "dev": float(dev), "tol": float(tol), "note": note})
    print(f"  {'PASS' if ok else 'FAIL'} {name:<44} dev={dev:.3e} tol={tol:.1e}"
          + (f"  {note}" if note else ""))


# ---------------------------------------------------------------------------
# ctypes 编组：显式 argtypes（上一轮 V3 是隐式转换，这里升级为契约级）
# ---------------------------------------------------------------------------
def compile_so() -> Path:
    BUILD.mkdir(parents=True, exist_ok=True)
    cmd = [os.environ.get("CC", "cc"), "-std=c99", "-O2", "-ffp-contract=off",
           "-fPIC", "-shared", str(ROOT / "simplcore/csrc/sc_ref_backend.c"),
           "-lm", "-o", str(SO)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("CPU 参考后端编译失败: " + r.stderr[:400])
    return SO


class Marshaller:
    """张量 -> (void* ptr, const int64_t* shape, int32 rank)，保活所有缓冲。"""

    def __init__(self):
        self.keep: list = []

    def t(self, arr):
        if arr is None:                      # 可空张量：NULL 指针 + rank 0
            sh = (ctypes.c_int64 * 1)(0)
            self.keep.append(sh)
            return [ctypes.c_void_p(0), ctypes.cast(sh, SH), 0]
        a = np.ascontiguousarray(arr)
        sh = (ctypes.c_int64 * a.ndim)(*a.shape)
        self.keep.extend([a, sh])
        return [a.ctypes.data_as(P), ctypes.cast(sh, SH), a.ndim]


def sig(fn, n_tensors: int, doubles: int = 0, i64s: int = 0, pi64: bool = False):
    types = (P, SH, I32) * n_tensors + (D,) * doubles + (I64,) * i64s
    if pi64:
        types = types + (PI64,)
    fn.argtypes = list(types)
    fn.restype = I32
    return fn


RC_LOG: list = []


class Checked:
    """包装 ctypes 函数，记录每次调用的 int32 错误码（契约：0 = 成功）。"""

    def __init__(self, fn, name):
        self.fn, self.name = fn, name

    def __call__(self, *args):
        rc = self.fn(*args)
        RC_LOG.append((self.name, int(rc)))
        return rc


def bind(lib) -> dict:
    """为 14 个 ABI 内核设显式签名。张量数 / double 数 / int64 数逐一对 C 声明。"""
    raw = {
        "emb_lookup":            sig(lib.sc_emb_lookup, 3),
        "rmsnorm":               sig(lib.sc_rmsnorm, 3, doubles=1),
        "gemm":                  sig(lib.sc_gemm, 3),
        "swiglu":                sig(lib.sc_swiglu, 3),
        "residual_add":          sig(lib.sc_residual_add, 3),
        "spectral_causal_conv":  sig(lib.sc_spectral_causal_conv, 3),
        "causal_depthwise_conv": sig(lib.sc_causal_depthwise_conv, 5, pi64=True),
        "chunked_iir_scan":      sig(lib.sc_chunked_iir_scan, 10, i64s=1),
        "content_gate":          sig(lib.sc_content_gate, 3),
        "evidence_gate_parallel": sig(lib.sc_evidence_gate_parallel, 2, doubles=3),
        "evidence_gate_chunk":   sig(lib.sc_evidence_gate_chunk, 4, doubles=3, i64s=1),
        "uncertainty_gate":      sig(lib.sc_uncertainty_gate, 3, doubles=2),
        "ce_loss":               sig(lib.sc_ce_loss, 3),
        "adamw_frozen_mask":     sig(lib.sc_adamw_frozen_mask, 8, doubles=5, i64s=1),
    }
    return {k: Checked(v, k) for k, v in raw.items()}


# ---------------------------------------------------------------------------
# numpy 数值规格（严格对齐 C 的 fp32 顺序累加，不用 BLAS 的并行求和）
# ---------------------------------------------------------------------------
def f(x):
    return F32(x)


def sigm(x):
    return f(1.0 / (1.0 + np.exp(-f(x))))


def ref_spectral(u, k):
    B, T, Dd = u.shape
    out = np.zeros_like(u)
    for b in range(B):
        for t in range(T):
            acc = np.zeros(Dd, F32)
            for s in range(t + 1):
                acc += f(k[t - s] * u[b, s])
            out[b, t] = acc
    return out


def ref_dwconv(u, w, buf):
    B, T, Dd = u.shape
    K = w.shape[2]              # ABI_SPEC: weight(D,1,K)
    Pn = buf.shape[1] if buf is not None else 0
    out = np.zeros_like(u)
    for b in range(B):
        for t in range(T):
            acc = np.zeros(Dd, F32)
            for k in range(K):
                j = Pn + t + k - (K - 1)
                if j < 0:
                    continue
                if j < Pn:
                    src = buf[b, j] if buf is not None else None
                else:
                    src = u[b, j - Pn]
                if src is None:
                    continue
                acc += f(w[:, 0, k] * src)
            out[b, t] = acc
    TT = Pn + T
    plen = min(TT, K - 1) if K > 1 else 0
    nb = np.zeros((B, max(K - 1, 0), Dd), F32)
    if plen > 0:
        for b in range(B):
            for i in range(plen):
                j = TT - plen + i
                nb[b, i] = buf[b, j] if (j < Pn and buf is not None) else u[b, j - Pn]
    return out, nb, plen


def ref_iir(u, y1, y2, a, b, c, coef, use_coef):
    B, C, Dd = u.shape
    M = y1.shape[1]
    y1c = y1.copy()
    y2c = y2.copy()
    out = np.zeros((B, C, Dd) if use_coef else (B, C, M, Dd), F32)
    for t in range(C):
        for bi in range(B):
            for m in range(M):
                for d in range(Dd):
                    yn = f(f(a[m] * y1c[bi, m, d]) + f(f(b[m] * y2c[bi, m, d])
                                                        + f(c[m] * u[bi, t, d])))
                    y2c[bi, m, d] = y1c[bi, m, d]
                    y1c[bi, m, d] = yn
                    if use_coef:
                        if m == 0:
                            out[bi, t, d] = f(0)
                        out[bi, t, d] = f(out[bi, t, d] + f(yn * coef[m, d]))
                    else:
                        out[bi, t, m, d] = yn
    return out, y1c, y2c


def ref_content_gate(h, w):
    rows = h.reshape(-1, h.shape[-1])
    K, Dh = w.shape
    out = np.zeros((rows.shape[0], K), F32)
    for r in range(rows.shape[0]):
        for k in range(K):
            acc = f(0)
            for d in range(Dh):
                acc = f(acc + f(rows[r, d] * w[k, d]))
            out[r, k] = sigm(acc)
    return out.reshape(h.shape[:-1] + (K,))


def _evidence_core(es, cnt, gain, pos_gain, bias):
    c = f(es / f(cnt))
    logit = f(f(f(gain) * f(np.log1p(c))) + f(f(f(pos_gain) * f(np.log1p(f(cnt))))
                                                 + f(bias)))
    return sigm(logit)


def ref_evidence_parallel(u, gain, pos_gain, bias):
    B, L, Dd = u.shape
    out = np.zeros((B, L, 1), F32)
    for b in range(B):
        es = f(0)
        for t in range(L):
            for d in range(Dd):
                es = f(es + f(u[b, t, d] * u[b, t, d]))
            out[b, t, 0] = _evidence_core(es, t + 1, gain, pos_gain, bias)
    return out


def ref_evidence_chunk(u, es0, gain, pos_gain, bias, length):
    B, C, Dd = u.shape
    out = np.zeros((B, C, 1), F32)
    oes = np.zeros((B, 1), F32)
    for b in range(B):
        es = f(float(es0[b, 0]) if es0 is not None else 0.0)
        for t in range(C):
            for d in range(Dd):
                es = f(es + f(u[b, t, d] * u[b, t, d]))
            out[b, t, 0] = _evidence_core(es, length + t + 1, gain, pos_gain, bias)
        oes[b, 0] = es
    return out, oes


def ref_uncertainty(lg, lc, logit, eps):
    flat_l = lg.reshape(-1, lg.shape[-1])
    flat_c = lc.reshape(-1, lc.shape[-1])
    out = np.zeros((flat_l.shape[0], 1), F32)
    for i in range(flat_l.shape[0]):
        num, den = f(0), f(0)
        for d in range(flat_l.shape[1]):
            num = f(num + f(abs(f(flat_l[i, d] - flat_c[i, d]))))
            den = f(den + f(abs(f(flat_l[i, d])) + abs(f(flat_c[i, d]))))
        dd = f(num / f(den + f(eps)))
        out[i, 0] = f(1.0 - f(sigm(logit) * dd))
    return out.reshape(lg.shape[:2] + (1,))


def ref_ce(logits, labels):
    x = logits.reshape(-1, logits.shape[-1])
    y = labels.reshape(-1)
    V = x.shape[1]
    s, cnt = f(0), 0
    for r in range(x.shape[0]):
        if y[r] == -100:
            continue
        mx = x[r, 0]
        for v in range(1, V):
            if x[r, v] > mx:
                mx = x[r, v]
        z = f(0)
        for v in range(V):
            z = f(z + f(np.exp(f(x[r, v] - mx))))
        s = f(s + f(f(mx + f(np.log(z))) - x[r, y[r]]))
        cnt += 1
    return f(s / f(cnt)) if cnt else f(float("nan"))


def ref_adamw(p, g, m, v, fz, lr, b1, b2, eps, wd, step):
    pp, gg, mm, vv, ff = [a.reshape(-1) for a in (p, g, m, v, fz)]
    pn, mn, vn = [np.zeros_like(a) for a in (pp, mm, vv)]
    bc1 = f(1.0 - math.pow(b1, step))
    bc2 = f(1.0 - math.pow(b2, step))
    for i in range(pp.size):
        if ff[i]:
            pn[i], mn[i], vn[i] = pp[i], mm[i], vv[i]
        else:
            mnew = f(f(f(b1) * mm[i]) + f(f(1.0 - f(b1)) * gg[i]))
            vnew = f(f(f(b2) * vv[i]) + f(f(1.0 - f(b2)) * f(gg[i] * gg[i])))
            upd = f(f(f(mnew / bc1) / f(f(np.sqrt(f(vnew / bc2))) + f(eps)))
                    + f(f(wd) * pp[i]))
            pn[i] = f(pp[i] - f(f(lr) * upd))
            mn[i], vn[i] = mnew, vnew
    return pn, mn, vn


# ---------------------------------------------------------------------------
# 14 个 ABI 内核：真 ctypes 编组 + numpy 对照
# ---------------------------------------------------------------------------
rng = np.random.default_rng(20261207)


def r32(shape, scale=1.0):
    return (rng.standard_normal(shape) * scale).astype(F32)


def run_ops(F: dict) -> None:
    M = Marshaller()
    def dev(a, b):
        return float(np.max(np.abs(np.asarray(a, F32) - np.asarray(b, F32))))

    # 1 emb_lookup
    W = r32((7, 4), 0.7); ids = np.array([6, 0, 3, 3, 1], I64N)
    o = np.zeros((5, 4), F32)
    F["emb_lookup"](*(M.t(W) + M.t(ids) + M.t(o)))
    add("op emb_lookup", dev(o, W[ids]) < 1e-6, dev(o, W[ids]), 1e-6, "真指针/int64 ids")

    # 2 rmsnorm
    x = r32((3, 5), 1.2); w = r32((5,), 0.9); o = np.zeros_like(x); eps = 1e-5
    F["rmsnorm"](*(M.t(x) + M.t(w) + M.t(o)), D(eps))
    ref = x * f(1 / np.sqrt(f(np.mean(f(x * x), axis=-1, keepdims=True) + f(eps)))) * w
    add("op rmsnorm", dev(o, ref) < 1e-5, dev(o, ref), 1e-5)

    # 3 gemm
    a = r32((3, 6), 0.5); b = r32((6, 4), 0.5); o = np.zeros((3, 4), F32)
    F["gemm"](*(M.t(a) + M.t(b) + M.t(o)))
    add("op gemm", dev(o, a @ b) < 1e-5, dev(o, a @ b), 1e-5, "顺序 fp32 累加")

    # 4 swiglu
    g = r32((3, 5)); u = r32((3, 5)); o = np.zeros_like(g)
    F["swiglu"](*(M.t(g) + M.t(u) + M.t(o)))
    ref = f(g * sigm(g) * u)
    add("op swiglu", dev(o, ref) < 1e-5, dev(o, ref), 1e-5)

    # 5 residual_add
    aa = r32((2, 4)); bb = r32((2, 4)); o = np.zeros_like(aa)
    F["residual_add"](*(M.t(aa) + M.t(bb) + M.t(o)))
    add("op residual_add", dev(o, f(aa + bb)) < 1e-6, dev(o, f(aa + bb)), 1e-6)

    # 6 spectral_causal_conv
    u6 = r32((2, 9, 3), 0.5); k6 = r32((9, 3), 0.3); o6 = np.zeros_like(u6)
    F["spectral_causal_conv"](*(M.t(u6) + M.t(k6) + M.t(o6)))
    d6 = dev(o6, ref_spectral(u6, k6))
    add("op spectral_causal_conv", d6 < 1e-5, d6, 1e-5, "O(T²D) 直接时域因果卷积")

    # 7 causal_depthwise_conv（buf 非空 + 可空两种）
    for label, buf in (("with_buf", r32((2, 2, 3), 0.4)), ("null_buf", None)):
        u7 = r32((2, 6, 3), 0.5); w7 = r32((3, 1, 4), 0.4)
        o7 = np.zeros_like(u7); nb = np.zeros((2, 3, 3), F32)
        nbl = ctypes.c_int64(-1)
        F["causal_depthwise_conv"](*(M.t(u7) + M.t(w7) + M.t(buf)
                                     + M.t(o7) + M.t(nb)), ctypes.byref(nbl))
        ro, rn, plen = ref_dwconv(u7, w7, buf)
        d7 = max(dev(o7, ro), dev(nb[:, :plen], rn[:, :plen]))
        ok = d7 < 1e-5 and nbl.value == plen
        add(f"op causal_depthwise_conv [{label}]", ok, d7, 1e-5,
            f"new_buf_len={nbl.value} (ref {plen})")

    # 8 chunked_iir_scan（use_coef 0/1）
    for uc in (0, 1):
        B, C, Dd, Mm = 2, 8, 3, 3
        u8 = r32((B, C, Dd), 0.5)
        y1 = r32((B, Mm, Dd), 0.2); y2 = r32((B, Mm, Dd), 0.2)
        av = r32((Mm,), 0.3); bv = r32((Mm,), 0.2); cv = r32((Mm,), 0.4)
        coef = r32((Mm, Dd), 0.3) if uc else None
        o8 = np.zeros((B, C, Dd) if uc else (B, C, Mm, Dd), F32)
        oy1 = np.zeros_like(y1); oy2 = np.zeros_like(y2)
        F["chunked_iir_scan"](*(M.t(u8) + M.t(y1) + M.t(y2) + M.t(av)
                                + M.t(bv) + M.t(cv) + M.t(coef)
                                + M.t(o8) + M.t(oy1) + M.t(oy2)), I64(uc))
        ro, ry1, ry2 = ref_iir(u8, y1, y2, av, bv, cv, coef, uc)
        d8 = max(dev(o8, ro), dev(oy1, ry1), dev(oy2, ry2))
        add(f"op chunked_iir_scan [use_coef={uc}]", d8 < 1e-5, d8, 1e-5,
            "含终态 y1/y2 逐项对照")

    # 9 content_gate
    h9 = r32((2, 4, 5), 0.6); w9 = r32((3, 5), 0.5)
    o9 = np.zeros((2, 4, 3), F32)
    F["content_gate"](*(M.t(h9) + M.t(w9) + M.t(o9)))
    d9 = dev(o9, ref_content_gate(h9, w9))
    add("op content_gate", d9 < 1e-5, d9, 1e-5)

    # 10 evidence_gate_parallel
    gain, pg, bias = 0.35, 0.12, -0.4
    u10 = r32((2, 7, 4), 0.6)
    o10 = np.zeros((2, 7, 1), F32)
    F["evidence_gate_parallel"](*(M.t(u10) + M.t(o10)), D(gain), D(pg), D(bias))
    d10 = dev(o10, ref_evidence_parallel(u10, gain, pg, bias))
    add("op evidence_gate_parallel", d10 < 1e-5, d10, 1e-5)

    # 11 evidence_gate_chunk
    es0 = r32((2, 1), 0.5); length = 5
    o11 = np.zeros((2, 6, 1), F32); oes = np.zeros((2, 1), F32)
    F["evidence_gate_chunk"](*(M.t(u10[:, :6]) + M.t(es0) + M.t(o11) + M.t(oes)),
                             D(gain), D(pg), D(bias), I64(length))
    ro, roes = ref_evidence_chunk(u10[:, :6], es0, gain, pg, bias, length)
    d11 = max(dev(o11, ro), dev(oes, roes))
    add("op evidence_gate_chunk", d11 < 1e-5, d11, 1e-5, "带 energy_sum 初值 + length")

    # 12 uncertainty_gate
    lg = r32((2, 5, 4), 0.7); lc = r32((2, 5, 4), 0.7)
    o12 = np.zeros((2, 5, 1), F32); logit, ueps = 1.1, 1e-5
    F["uncertainty_gate"](*(M.t(lg) + M.t(lc) + M.t(o12)), D(logit), D(ueps))
    d12 = dev(o12, ref_uncertainty(lg, lc, logit, ueps))
    add("op uncertainty_gate", d12 < 1e-5, d12, 1e-5)

    # 13 ce_loss（含 -100 忽略）
    logits = r32((3, 6), 1.5); labels = np.array([2, -100, 5, 0, -100, 3], I64N)
    o13 = np.zeros(1, F32)
    F["ce_loss"](*(M.t(logits) + M.t(labels) + M.t(o13)))
    d13 = dev(o13[0], ref_ce(logits, labels))
    add("op ce_loss", d13 < 1e-5, d13, 1e-5, "max-shift logsumexp / -100 跳过")

    # 14 adamw_frozen_mask
    shp = (11,)
    p14 = r32(shp, 0.5); g14 = r32(shp, 0.3); m14 = r32(shp, 0.1)
    v14 = np.abs(r32(shp, 0.1)) + f(1e-4)
    fz = np.zeros(shp, U8); fz[[1, 4, 7, 9]] = 1
    pn = np.zeros_like(p14); mn = np.zeros_like(m14); vn = np.zeros_like(v14)
    lr, b1, b2, aeps, wd, step = 0.01, 0.9, 0.999, 1e-8, 0.01, 7
    F["adamw_frozen_mask"](*(M.t(p14) + M.t(g14) + M.t(m14) + M.t(v14)
                             + M.t(fz) + M.t(pn) + M.t(mn) + M.t(vn)),
                           D(lr), D(b1), D(b2), D(aeps), D(wd), I64(step))
    rp, rm, rv = ref_adamw(p14, g14, m14, v14, fz, lr, b1, b2, aeps, wd, step)
    d14 = max(dev(pn, rp), dev(mn, rm), dev(vn, rv))
    add("op adamw_frozen_mask", d14 < 1e-5, d14, 1e-5, "冻结位 + bias-correction")
    return F


# ---------------------------------------------------------------------------
# 契约硬项（此前只能在目标机 / import torch 才能验的，本地补实）
# ---------------------------------------------------------------------------
def run_hard_items(F: dict) -> None:
    M = Marshaller()
    def dev(a, b):
        return float(np.max(np.abs(np.asarray(a, F32) - np.asarray(b, F32))))

    # H1 P0-chunked-carry：整段 vs 分两段带状态，**逐位一致**
    B, C, Dd, Mm = 2, 12, 3, 3
    u = r32((B, C, Dd), 0.5)
    y1 = r32((B, Mm, Dd), 0.2); y2 = r32((B, Mm, Dd), 0.2)
    av = r32((Mm,), 0.3); bv = r32((Mm,), 0.2); cv = r32((Mm,), 0.4)
    full = np.zeros((B, C, Mm, Dd), F32); fy1 = np.zeros_like(y1); fy2 = np.zeros_like(y2)
    F["chunked_iir_scan"](*(M.t(u) + M.t(y1) + M.t(y2) + M.t(av) + M.t(bv)
                            + M.t(cv) + M.t(None) + M.t(full) + M.t(fy1) + M.t(fy2)), I64(0))
    C1 = 5
    p1 = np.zeros((B, C1, Mm, Dd), F32); py1 = np.zeros_like(y1); py2 = np.zeros_like(y2)
    F["chunked_iir_scan"](*(M.t(u[:, :C1]) + M.t(y1) + M.t(y2) + M.t(av) + M.t(bv)
                            + M.t(cv) + M.t(None) + M.t(p1) + M.t(py1) + M.t(py2)), I64(0))
    p2 = np.zeros((B, C - C1, Mm, Dd), F32); qy1 = np.zeros_like(y1); qy2 = np.zeros_like(y2)
    F["chunked_iir_scan"](*(M.t(u[:, C1:]) + M.t(py1) + M.t(py2) + M.t(av) + M.t(bv)
                            + M.t(cv) + M.t(None) + M.t(p2) + M.t(qy1) + M.t(qy2)), I64(0))
    d = max(dev(np.concatenate([p1, p2], axis=1), full), dev(qy1, fy1), dev(qy2, fy2))
    add("H1 P0-chunked-carry 分块 vs 整段逐位", d == 0.0, d, 0.0,
        "-ffp-contract=off 禁止 FMA 的直接体现")

    # H2 因果性：改未来输入不影响过去输出
    for nm, call in (("spectral", "spectral_causal_conv"), ("depthwise", "causal_depthwise_conv")):
        uu = r32((2, 10, 3), 0.5)
        if nm == "spectral":
            kk = r32((10, 3), 0.3)
            oa = np.zeros_like(uu); ob = np.zeros_like(uu)
            F[call](*(M.t(uu) + M.t(kk) + M.t(oa)))
            uu2 = uu.copy(); uu2[:, 6:] = r32((2, 4, 3), 3.0)
            F[call](*(M.t(uu2) + M.t(kk) + M.t(ob)))
        else:
            ww = r32((3, 1, 4), 0.4)
            oa = np.zeros_like(uu); ob = np.zeros_like(uu)
            nb1 = np.zeros((2, 3, 3), F32); nb2 = np.zeros((2, 3, 3), F32)
            l1, l2 = ctypes.c_int64(-1), ctypes.c_int64(-1)
            F[call](*(M.t(uu) + M.t(ww) + M.t(None) + M.t(oa) + M.t(nb1)), ctypes.byref(l1))
            uu2 = uu.copy(); uu2[:, 6:] = r32((2, 4, 3), 3.0)
            F[call](*(M.t(uu2) + M.t(ww) + M.t(None) + M.t(ob) + M.t(nb2)), ctypes.byref(l2))
        d = dev(oa[:, :6], ob[:, :6])
        add(f"H2 因果性 [{nm}] 改未来不影响过去", d == 0.0, d, 0.0)

    # H3 FFT↔IIR 双形式：二阶递推冲激响应核 K 与时域谱卷积一致
    a0, b0, c0 = F32(0.65), F32(-0.18), F32(1.0)
    T = 14; Dd = 3; B = 2
    K = np.zeros((T, Dd), F32)
    K[0] = c0
    K[1] = f(a0 * c0)
    for t in range(2, T):
        K[t] = f(f(a0 * K[t - 1]) + f(b0 * K[t - 2]))
    u3 = r32((B, T, Dd), 0.6)
    o_spec = np.zeros_like(u3)
    F["spectral_causal_conv"](*(M.t(u3) + M.t(K) + M.t(o_spec)))
    av = np.array([a0], F32); bv = np.array([b0], F32); cv = np.array([c0], F32)
    y1 = np.zeros((B, 1, Dd), F32); y2 = np.zeros((B, 1, Dd), F32)
    coef = np.ones((1, Dd), F32)
    o_iir = np.zeros((B, T, Dd), F32); oy1 = np.zeros_like(y1); oy2 = np.zeros_like(y2)
    F["chunked_iir_scan"](*(M.t(u3) + M.t(y1) + M.t(y2) + M.t(av) + M.t(bv)
                            + M.t(cv) + M.t(coef) + M.t(o_iir) + M.t(oy1) + M.t(oy2)), I64(1))
    d = dev(o_spec, o_iir)
    add("H3 FFT↔IIR 双形式一致 (二阶冲激核)", d < 4e-5, d, 4e-5,
        "契约 C-dual-form 容差口径")

    # H4 evidence parallel ≡ chunk 分块携带
    gain, pg, bias = 0.35, 0.12, -0.4
    u4 = r32((2, 9, 4), 0.6)
    op = np.zeros((2, 9, 1), F32)
    F["evidence_gate_parallel"](*(M.t(u4) + M.t(op)), D(gain), D(pg), D(bias))
    C1 = 4
    oc1 = np.zeros((2, C1, 1), F32); es1 = np.zeros((2, 1), F32)
    F["evidence_gate_chunk"](*(M.t(u4[:, :C1]) + M.t(None) + M.t(oc1) + M.t(es1)),
                             D(gain), D(pg), D(bias), I64(0))
    oc2 = np.zeros((2, 9 - C1, 1), F32); es2 = np.zeros((2, 1), F32)
    F["evidence_gate_chunk"](*(M.t(u4[:, C1:]) + M.t(es1) + M.t(oc2) + M.t(es2)),
                             D(gain), D(pg), D(bias), I64(C1))
    d = dev(np.concatenate([oc1, oc2], axis=1), op)
    add("H4 evidence parallel ≡ chunk 携带", d < 1e-5, d, 1e-5)

    # H5 冻结位逐位不动
    shp = (9,)
    p = r32(shp, 0.5); g = r32(shp, 0.3); m = r32(shp, 0.1)
    v = np.abs(r32(shp, 0.1)) + f(1e-4)
    fz = np.zeros(shp, U8); fz[[1, 3, 6]] = 1
    pn = np.zeros_like(p); mn = np.zeros_like(m); vn = np.zeros_like(v)
    F["adamw_frozen_mask"](*(M.t(p) + M.t(g) + M.t(m) + M.t(v) + M.t(fz)
                             + M.t(pn) + M.t(mn) + M.t(vn)),
                           D(0.01), D(0.9), D(0.999), D(1e-8), D(0.01), I64(4))
    mask = fz.astype(bool)
    d = max(dev(pn[mask], p[mask]), dev(mn[mask], m[mask]), dev(vn[mask], v[mask]))
    add("H5 AdamW 冻结位逐位不动", d == 0.0, d, 0.0,
        f"{int(mask.sum())} 个冻结位")

    # H6 ce_loss -100 忽略 == 有效位子集 mean
    logits = r32((5, 6), 1.5)
    lb_mix = np.array([2, -100, 5, 0, 3], I64N)
    o_mix = np.zeros(1, F32); o_sub = np.zeros(1, F32)
    F["ce_loss"](*(M.t(logits) + M.t(lb_mix) + M.t(o_mix)))
    keep = lb_mix != -100
    F["ce_loss"](*(M.t(np.ascontiguousarray(logits[keep]))
                   + M.t(np.ascontiguousarray(lb_mix[keep])) + M.t(o_sub)))
    d = dev(o_mix[0], o_sub[0])
    add("H6 ce_loss -100 忽略 == 有效子集 mean", d < 1e-6, d, 1e-6)

    # H7 参考后端零注意力算子符号
    src = (ROOT / "simplcore/csrc/sc_ref_backend.c").read_text(encoding="utf-8")
    banned = ["softmax", "scaled_dot_product", "q_proj", "k_proj", "v_proj",
              "attention", "kv_cache", "rotary", "rope"]
    low = src.lower()
    hits = [k for k in banned if k in low]
    add("H7 参考后端零注意力算子符号", not hits, float(len(hits)), 0.0,
        f"扫描 {len(banned)} 个禁用名 / hits={hits}")

    # H8 全部 ctypes 调用返回码 == 0（契约：非 0 由桥接层转成 RuntimeError）
    bad = [(n, rc) for n, rc in RC_LOG if rc != 0]
    add("H8 全部 ABI 调用返回码 == 0", not bad, float(len(bad)), 0.0,
        f"共 {len(RC_LOG)} 次调用 / 非零返回 {bad[:3]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default=None)
    args = ap.parse_args()
    print("== SimplCore 后端全算子本地验收（14 ABI + 7 硬项，零 torch / 零 GPU）==")
    so = Path(args.so) if args.so else (SO if SO.exists() else compile_so())
    lib = ctypes.CDLL(str(so))
    F = bind(lib)
    run_ops(F)
    run_hard_items(F)
    n = len(RESULT["items"]); k = sum(1 for x in RESULT["items"] if x["ok"])
    RESULT["summary"] = {"total": n, "passed": k, "failed": n - k, "all_pass": k == n,
                         "scope": "fp32 CPU 参考后端数学正确性；设备二进制 / DCU 实跑 / 性能仍须目标机"}
    OUT_JSON.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n== 合计 {k}/{n} | 报告 docs/BACKEND_OPS_VALIDATION.json ==")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
