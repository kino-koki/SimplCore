#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""SimplCore 后端边界/鲁棒性验收 —— 纯 numpy + ctypes，零 torch / 零 GPU。

前两轮把 14 个 ABI 算子与 7 条契约硬项跑实了；本轮补**长序列、多段携带、
低精度累加、空块、退化形状**这些最容易在目标机上才暴露的边界。

其中 E7 是实打实的 bug 回归：参考后端原先把 batch 维算成
``numel / (seq * D)``，``seq == 0``（空块）时整数除零 SIGFPE。本轮改为
直接读 ``ush[0]`` 并加 C==0 早退；E7 把它钉成回归测试。

用法::

    python3 scripts/validate_backend_edges.py
    python3 scripts/validate_backend_edges.py --so build/backend/libsc_ref.so

输出 docs/BACKEND_EDGES_VALIDATION.json；退出码 0 = 全绿。
"""
from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import validate_backend_ops as O  # noqa: E402  复用显式 argtypes / numpy oracle / Marshaller

SO = ROOT / "build" / "backend" / "libsc_ref.so"
OUT_JSON = ROOT / "docs/BACKEND_EDGES_VALIDATION.json"
F32 = np.float32
I64N = np.int64
I32 = ctypes.c_int32
I64 = ctypes.c_int64
D = ctypes.c_double

RESULT: dict = {"items": [], "timestamp": datetime.now().isoformat(timespec="seconds")}


def add(name: str, ok: bool, val, note: str = "") -> None:
    RESULT["items"].append({"name": name, "ok": bool(ok), "value": str(val)[:120],
                            "note": note})
    print(f"  {'PASS' if ok else 'FAIL'} {name:<48} {str(val)[:34]}"
          + (f"  {note}" if note else ""))


def dev(a, b):
    return float(np.max(np.abs(np.asarray(a, F32) - np.asarray(b, F32))))


def bf16(x):
    """把 fp32 截断到 bf16（保留高 16 位）；标量进标量出、数组进数组出。"""
    a = np.asarray(x, dtype=np.float32)
    scalar = (a.ndim == 0)
    if scalar:
        a = a.reshape(1)
    a = np.ascontiguousarray(a)
    u = a.view(np.uint32)
    r = (u & np.uint32(0xFFFF0000)).view(np.float32)
    return np.float32(r[0]) if scalar else r


def run(F: dict) -> None:
    M = O.Marshaller()

    # ---------------------------------------------------------------- E1
    # 契约 P0-bf16-accum：bf16 输入 / fp32 累加 vs fp64 真值 ≤ 1e-2；
    # 纯 bf16 累加必须显著超容差，否则闸门形同虚设。
    rng = np.random.default_rng(20261208)
    vals = bf16(np.abs(rng.standard_normal(4096)) * 0.5 + 0.25)
    truth = float(np.float64(vals).sum())
    acc32, accb = np.float32(0.0), np.float32(0.0)
    for v in vals:
        acc32 = np.float32(acc32 + v)
        accb = bf16(np.float32(accb + v))
    r32 = abs(float(acc32) - truth) / max(1.0, abs(truth))
    rb = abs(float(accb) - truth) / max(1.0, abs(truth))
    add("E1 P0-bf16-accum fp32 累加 ≤1e-2", r32 <= 1e-2, f"rel={r32:.3e}",
        f"fp64 真值 {truth:.1f} / 4096 项")
    add("E1 纯 bf16 累加必须超 1e-2（闸门有效）", rb > 1e-2, f"rel={rb:.3e}",
        "契约文档在另一构造下记 ~9%；本构造大数吃小数更极端")

    # ---------------------------------------------------------------- E2
    # 长序列双形式：把 H3 从 T=14 推到 CI profile 规模 L=4096。
    a0, b0, c0 = np.float32(0.65), np.float32(-0.18), np.float32(1.0)
    T, Dd, B = 4096, 2, 1
    K = np.zeros((T, Dd), F32)
    K[0] = c0
    K[1] = O.f(a0 * c0)
    for t in range(2, T):
        K[t] = O.f(O.f(a0 * K[t - 1]) + O.f(b0 * K[t - 2]))
    u = (O.rng.standard_normal((B, T, Dd)) * 0.6).astype(F32)
    o_spec = np.zeros_like(u)
    F["spectral_causal_conv"](*(M.t(u) + M.t(K) + M.t(o_spec)))
    av = np.array([a0], F32); bv = np.array([b0], F32); cv = np.array([c0], F32)
    y1 = np.zeros((B, 1, Dd), F32); y2 = np.zeros((B, 1, Dd), F32)
    coef = np.ones((1, Dd), F32)
    o_iir = np.zeros((B, T, Dd), F32); oy1 = np.zeros_like(y1); oy2 = np.zeros_like(y2)
    F["chunked_iir_scan"](*(M.t(u) + M.t(y1) + M.t(y2) + M.t(av) + M.t(bv)
                            + M.t(cv) + M.t(coef) + M.t(o_iir)
                            + M.t(oy1) + M.t(oy2)), I64(1))
    d = dev(o_spec, o_iir)
    add("E2 L=4096 FFT↔IIR 双形式 <4e-5", d < 4e-5, f"dev={d:.3e}",
        "CI profile 规模；误差不随 T 线性增长")

    # ---------------------------------------------------------------- E3
    # 多段随机切分 IIR：5 段携带，输出与终态逐位一致。
    rng2 = np.random.default_rng(77)
    B3, C3, D3, M3 = 2, 23, 3, 3
    u3 = (rng2.standard_normal((B3, C3, D3)) * 0.5).astype(F32)
    y1 = (rng2.standard_normal((B3, M3, D3)) * 0.2).astype(F32)
    y2 = (rng2.standard_normal((B3, M3, D3)) * 0.2).astype(F32)
    a3 = (rng2.standard_normal(M3) * 0.3).astype(F32)
    b3 = (rng2.standard_normal(M3) * 0.2).astype(F32)
    c3 = (rng2.standard_normal(M3) * 0.4).astype(F32)

    def iir_chunk(useg, s1, s2):
        C = useg.shape[1]
        o = np.zeros((B3, C, M3, D3), F32)
        n1 = np.zeros_like(s1); n2 = np.zeros_like(s2)
        F["chunked_iir_scan"](*(M.t(useg) + M.t(s1) + M.t(s2) + M.t(a3) + M.t(b3)
                                + M.t(c3) + M.t(None) + M.t(o) + M.t(n1) + M.t(n2)), I64(0))
        return o, n1, n2

    full, fy1, fy2 = iir_chunk(u3, y1, y2)
    cuts = sorted(set([0, C3] + list(rng2.integers(1, C3, size=4))))
    parts, s1, s2, length = [], y1.copy(), y2.copy(), 0
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        o, s1, s2 = iir_chunk(u3[:, lo:hi], s1, s2)
        parts.append(o); length += hi - lo
    joined = np.concatenate(parts, axis=1)
    d3 = max(dev(joined, full), dev(s1, fy1), dev(s2, fy2))
    add("E3 IIR 5 段随机切分逐位一致", d3 == 0.0 and length == C3,
        f"dev={d3:.3e}", f"切点 {cuts} / 共 {length} token")

    # ---------------------------------------------------------------- E4
    # evidence chunk 多段携带 ≡ parallel
    gain, pg, bias = 0.35, 0.12, -0.4
    u4 = (rng2.standard_normal((2, 17, 4)) * 0.6).astype(F32)
    op = np.zeros((2, 17, 1), F32)
    F["evidence_gate_parallel"](*(M.t(u4) + M.t(op)), D(gain), D(pg), D(bias))
    pieces, es, pos = [], None, 0
    for hi in (3, 8, 9, 15, 17):
        seg = u4[:, pos:hi]
        o = np.zeros((2, hi - pos, 1), F32)
        oes = np.zeros((2, 1), F32)
        F["evidence_gate_chunk"](*(M.t(seg) + M.t(es) + M.t(o) + M.t(oes)),
                                 D(gain), D(pg), D(bias), I64(pos))
        pieces.append(o); es = oes; pos = hi
    d4 = dev(np.concatenate(pieces, axis=1), op)
    add("E4 evidence 5 段携带 ≡ parallel", d4 < 1e-5, f"dev={d4:.3e}",
        "段长 3/5/1/6/2")

    # ---------------------------------------------------------------- E5
    # K=1：无 conv_buf 的退化深度卷积
    u5 = (rng2.standard_normal((2, 6, 3)) * 0.5).astype(F32)
    w5 = (rng2.standard_normal((3, 1, 1)) * 0.4).astype(F32)
    o5 = np.zeros_like(u5); nb = np.zeros((2, 0, 3), F32)
    nbl = ctypes.c_int64(-1)
    F["causal_depthwise_conv"](*(M.t(u5) + M.t(w5) + M.t(None)
                                 + M.t(o5) + M.t(nb)), ctypes.byref(nbl))
    ref5 = u5 * w5[:, 0, 0][None, None, :]
    d5 = dev(o5, ref5)
    add("E5 K=1 无 buf 退化分支", d5 < 1e-6 and nbl.value == 0,
        f"dev={d5:.3e}", f"new_buf_len={nbl.value}")

    # ---------------------------------------------------------------- E6
    # ce_loss 全 -100 -> NaN（契约语义，不是错误）
    lg = (rng2.standard_normal((3, 5)) * 1.5).astype(F32)
    lb = np.full(3, -100, I64N)
    oc = np.zeros(1, F32)
    F["ce_loss"](*(M.t(lg) + M.t(lb) + M.t(oc)))
    add("E6 ce_loss 全 -100 -> NaN（契约语义）", bool(np.isnan(oc[0])),
        f"out={oc[0]}", "cnt=0 时 0.0f/0.0f，桥接层须按 NaN 处理")

    # D=1 的 rmsnorm（方差退化为 x²）
    x1 = np.array([[2.0], [-3.0]], F32); w1 = np.array([1.3], F32)
    o1 = np.zeros_like(x1)
    F["rmsnorm"](*(M.t(x1) + M.t(w1) + M.t(o1)), D(1e-5))
    ref1 = x1 * np.float32(1 / np.sqrt(np.float32(x1 * x1) + np.float32(1e-5))) * w1
    add("E6 D=1 rmsnorm 退化形状", dev(o1, ref1) < 1e-5, f"dev={dev(o1, ref1):.3e}")

    # ---------------------------------------------------------------- E7
    # 空块回归：seq==0 曾因 numel/(seq*D) 整数除零 SIGFPE（修复前 exit -8）
    # IIR 空块：终态逐位等于初态
    ue = np.zeros((1, 0, 3), F32)
    se1 = np.arange(6, dtype=F32).reshape(1, 2, 3); se2 = se1 + np.float32(0.5)
    ae = np.full(2, 0.3, F32); be = np.full(2, 0.2, F32); ce = np.full(2, 0.4, F32)
    oe = np.zeros((1, 0, 2, 3), F32); n1 = np.zeros_like(se1); n2 = np.zeros_like(se2)
    rc = F["chunked_iir_scan"](*(M.t(ue) + M.t(se1) + M.t(se2) + M.t(ae) + M.t(be)
                                 + M.t(ce) + M.t(None) + M.t(oe)
                                 + M.t(n1) + M.t(n2)), I64(0))
    add("E7 IIR 空块 C=0 不 SIGFPE / 状态原样", rc == 0 and
        bool(np.array_equal(n1, se1) and np.array_equal(n2, se2)),
        f"rc={rc}", "修复前子进程 exit -8 (SIGFPE)")

    # evidence 空块：能量初值原样带回
    oe2 = np.zeros((1, 0, 1), F32); es0 = np.array([[2.5]], F32); oes = np.zeros((1, 1), F32)
    rc2 = F["evidence_gate_chunk"](*(M.t(ue) + M.t(es0) + M.t(oe2) + M.t(oes)),
                                   D(gain), D(pg), D(bias), I64(5))
    add("E7 evidence 空块能量初值原样带回", rc2 == 0 and oes[0, 0] == np.float32(2.5),
        f"rc={rc2}, es={float(oes[0,0])}")

    # spectral / depthwise 空块：不崩、返回 0
    ke = np.zeros((0, 3), F32); ose = np.zeros_like(ue)
    rc3 = F["spectral_causal_conv"](*(M.t(ue) + M.t(ke) + M.t(ose)))
    we = (rng2.standard_normal((3, 1, 3)) * 0.3).astype(F32)
    ode = np.zeros_like(ue); nbe = np.zeros((1, 2, 3), F32); nbl2 = ctypes.c_int64(-1)
    rc4 = F["causal_depthwise_conv"](*(M.t(ue) + M.t(we) + M.t(None)
                                       + M.t(ode) + M.t(nbe)), ctypes.byref(nbl2))
    add("E7 spectral / depthwise 空块返回 0", rc3 == 0 and rc4 == 0,
        f"rc={rc3},{rc4}", f"depthwise new_buf_len={nbl2.value}")

    # ---------------------------------------------------------------- E8
    # adamw step=0：bc1=0 会静默产出 inf，现返回错误码 3
    p = np.ones(4, F32); g = np.ones(4, F32); m = np.zeros(4, F32); v = np.ones(4, F32)
    fz = np.zeros(4, np.uint8)
    pn = np.zeros_like(p); mn = np.zeros_like(m); vn = np.zeros_like(v)
    rc5 = F["adamw_frozen_mask"](*(M.t(p) + M.t(g) + M.t(m) + M.t(v) + M.t(fz)
                                   + M.t(pn) + M.t(mn) + M.t(vn)),
                                 D(0.01), D(0.9), D(0.999), D(1e-8), D(0.01), I64(0))
    add("E8 adamw step<1 返回错误码 3（不再静默 inf）", rc5 == 3, f"rc={rc5}",
        "契约 step 为 1-based bias-correction 步数")

    # ---------------------------------------------------------------- E9
    # 严格告警编译（不改产物，只验证源码纪律）
    r = subprocess.run(["cc", "-std=c99", "-O2", "-ffp-contract=off", "-fPIC",
                        "-Wall", "-Wextra", "-Wpedantic", "-c",
                        str(ROOT / "simplcore/csrc/sc_ref_backend.c"),
                        "-o", str(ROOT / "build/backend/_warncheck.o")],
                       capture_output=True, text=True)
    warn = (r.stdout + r.stderr).strip()
    add("E9 参考后端 -Wall -Wextra -Wpedantic 零告警",
        r.returncode == 0 and warn == "", f"rc={r.returncode}, 输出 {len(warn)} 字符",
        warn[:80])

    # ---------------------------------------------------------------- E10
    # 零输入不产生 NaN/Inf（全算子退化输入烟测）
    zu = np.zeros((1, 4, 3), F32)
    zo = np.zeros((1, 4, 1), F32)
    F["evidence_gate_parallel"](*(M.t(zu) + M.t(zo)), D(gain), D(pg), D(bias))
    ok10 = bool(np.all(np.isfinite(zo)))
    zlg = r32z = np.zeros((2, 5), F32); zlb = np.array([0, 1], I64N); zout = np.zeros(1, F32)
    F["ce_loss"](*(M.t(zlg) + M.t(zlb) + M.t(zout)))
    ok10 &= bool(np.all(np.isfinite(zout)))
    add("E10 全零输入产出有限值（无 NaN/Inf）", ok10,
        f"evidence={float(zo.flat[0]):.4f}, ce={float(zout[0]):.4f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default=None)
    args = ap.parse_args()
    print("== SimplCore 后端边界/鲁棒性验收（零 torch / 零 GPU）==")
    so = Path(args.so) if args.so else (SO if SO.exists() else O.compile_so())
    F = O.bind(ctypes.CDLL(str(so)))
    run(F)
    n = len(RESULT["items"]); k = sum(1 for x in RESULT["items"] if x["ok"])
    RESULT["summary"] = {"total": n, "passed": k, "failed": n - k, "all_pass": k == n,
                         "scope": "fp32 CPU 参考后端边界；设备二进制 / DCU 实跑仍须目标机"}
    OUT_JSON.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n== 合计 {k}/{n} | 报告 docs/BACKEND_EDGES_VALIDATION.json ==")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
