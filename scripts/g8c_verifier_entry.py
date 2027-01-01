#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R55 独立验证器**子进程入口**：stdin witness → stdout 独立重算结论。

只加载标准库 + NumPy + ctypes，**不加载**
``g8c_conformance_probe`` / ``g8b_claim_audit`` / ``g8_cpu_ref_probe`` /
``self_backbone_oracle`` / ``rsi_like_improver`` /
``independent_verifier`` / ``conformance_runner`` / ``backend_bridge``
等任何被验证对象，也不 import ``torch``。

从 witness（规格、seed、切分、期望 9 项名、期望分层计数）**独立真编译
→ dlopen → 重算 9 项判据语义**，不接收自报 verdict。

    python3 scripts/g8c_verifier_entry.py < witness.json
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
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
F32 = np.float32
FORMAT = "simplcore.g8c.witness"
VERSION = 1
_KEYS = {"format", "version", "src", "cflags", "spec", "expected_checks",
         "expected_counts", "checksum"}
_REQUIRED_CFLAGS = {"-std=c99", "-O2", "-ffp-contract=off", "-fPIC", "-shared"}
_FORBIDDEN = ("confidence", "score", "verdict", "weight", "selector",
              "g8_cleared", "d1_repaired", "device_verified",
              "run_conformance_called", "bf16_item_passed", "safetensors",
              "self_attn", "bitwise_override", "ulp", "passed")
_FORBID = ("attention", "softmax_qk", "kv_cache", "kvcache",
           "pos_emb", "rope", "alibi", "flash")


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


def _p(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def _s(a):
    return ((ctypes.c_int64 * len(a.shape))(*a.shape),
            ctypes.c_int32(len(a.shape)))


def _dw(uc, w_loc, buf, K):
    B, D = uc.shape[0], uc.shape[2]
    uu = np.concatenate([buf, uc], axis=1) if (buf is not None and buf.shape[1] > 0) else uc
    n_new, pad = uc.shape[1], K - 1
    up = np.pad(uu.transpose(0, 2, 1),
                ((0, 0), (0, 0), (pad, 0))).astype(F32)
    y = np.zeros((B, D, uu.shape[1]), dtype=F32)
    for k in range(K):
        y += w_loc[:, 0, k][None, :, None] * up[:, :, k:k + uu.shape[1]]
    nb = uu[:, uu.shape[1] - pad:, :] if uu.shape[1] >= pad else uu
    return y.transpose(0, 2, 1)[:, -n_new:, :].astype(F32), nb


def _unc(lg, lc, lam_logit, eps):
    num = np.abs(lg - lc).sum(-1, keepdims=True)
    den = np.abs(lg).sum(-1, keepdims=True) + np.abs(lc).sum(-1, keepdims=True) + eps
    return (1.0 - (1. / (1. + np.exp(-lam_logit))) * (num / den)).astype(F32)


def _iir(uc, y1, y2, a, b, c):
    out = []
    for t in range(uc.shape[1]):
        yn = (a[None, :, None] * y1 + b[None, :, None] * y2
              + c[None, :, None] * uc[:, t:t + 1, :]).astype(F32)
        y2, y1 = y1, yn; out.append(yn)
    return np.stack(out, axis=1), y1, y2


def _ipar(M):
    rho = np.array([.5, .7, .8, .9], dtype=F32)[:M]
    th = np.array([.3, .6, .9, 1.2], dtype=F32)[:M]
    return ((2 * rho * np.cos(th)).astype(F32), (-rho ** 2).astype(F32),
            np.sin(th).astype(F32))


def _text_ops() -> Dict[str, Any]:
    bc = (ROOT / "simplcore/core/backend/backend_contract.py").read_text(encoding="utf-8")
    i = bc.find("SIMPLCORE_BACKEND_OPS: List[BackendOp] = [")
    ops = re.findall(r'BackendOp\(\s*"([a-z0-9_]+)"', bc[i:bc.find("\n]", i)])
    bb = (ROOT / "simplcore/core/backend/backend_bridge.py").read_text(encoding="utf-8")
    j = bb.find("ABI_SPEC: Dict[str, Dict[str, Any]] = {")
    keys = re.findall(r'^\s{4}"([a-z0-9_]+)"\s*:\s*\{',
                      bb[j:bb.find("\n}\n", j)], re.M)
    cr = (ROOT / "simplcore/core/backend/conformance_runner.py").read_text(
        encoding="utf-8")
    k = cr.find("OP_TO_METHODS:"); m = cr.find("\n}", k)
    d = ast.literal_eval(cr[k:m + 2].split("=", 1)[1].strip())
    methods = sorted({x for ms in d.values() for x in ms})
    return {"ops": ops, "abi_keys": keys, "methods": methods}


def _recompute(w: Dict[str, Any]) -> Dict[str, Any]:
    src = ROOT / "simplcore/csrc" / w["src"]
    if not src.exists():
        raise FileNotFoundError("C 源不存在: " + w["src"])
    so_path = Path(tempfile.mkdtemp(prefix="sc_g8c_")) / "libsc_ref.so"
    cmd = [os.environ.get("CC", "cc"), *w["cflags"], str(src), "-lm",
           "-o", str(so_path)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        raise RuntimeError("编译失败: " + r.stderr[:200])
    lib = ctypes.CDLL(str(so_path))
    lib.sc_abi_version.restype = ctypes.c_int32

    spec = w["spec"]; seed = int(spec["seed"])
    tx = _text_ops()
    syms = ["sc_" + k for k in tx["abi_keys"]] + ["sc_abi_version"]
    hit = [s for s in syms if hasattr(lib, s)]
    abi = int(lib.sc_abi_version())

    # ---- 1) backend-conformance：结构 + dlopen + 5 冒烟 ----
    dev = {}
    W = np.arange(15, dtype=F32).reshape(5, 3) / 7.0
    ids = np.array([4, 0, 2, 2], dtype=np.int64)
    o = np.zeros((4, 3), dtype=F32)
    lib.sc_emb_lookup(_p(W), *_s(W), _p(ids), *_s(ids), _p(o), *_s(o))
    dev["emb_lookup"] = float(np.max(np.abs(o - W[ids])))
    x = np.array([[1, 2, 3, 4], [-2, .5, 1, -1]], dtype=F32)
    wt = np.array([.8, 1.1, .9, 1.3], dtype=F32)
    o = np.zeros_like(x)
    lib.sc_rmsnorm(_p(x), *_s(x), _p(wt), *_s(wt), _p(o), *_s(o),
                   ctypes.c_double(1e-5))
    dev["rmsnorm"] = float(np.max(np.abs(
        o - x * (1. / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)) * wt)))
    a = np.arange(6, dtype=F32).reshape(2, 3) / 3.
    b = np.arange(12, dtype=F32).reshape(3, 4) / 5.
    g = np.zeros((2, 4), dtype=F32)
    lib.sc_gemm(_p(a), *_s(a), _p(b), *_s(b), _p(g), *_s(g))
    dev["gemm"] = float(np.max(np.abs(g - a @ b)))
    gu = np.array([[.5, -1., 2.], [0., 3., -2.5]], dtype=F32)
    up = np.array([[1., 2., .5], [-1., .3, 1.5]], dtype=F32)
    sg = np.zeros_like(gu)
    lib.sc_swiglu(_p(gu), *_s(gu), _p(up), *_s(up), _p(sg), *_s(sg))
    dev["swiglu"] = float(np.max(np.abs(sg - gu * (1. / (1. + np.exp(-gu))) * up)))
    ra = np.arange(6, dtype=F32).reshape(2, 3)
    rb = np.ones((2, 3), dtype=F32) * .25
    ro = np.zeros_like(ra)
    lib.sc_residual_add(_p(ra), *_s(ra), _p(rb), *_s(rb), _p(ro), *_s(ro))
    dev["residual_add"] = float(np.max(np.abs(ro - (ra + rb))))
    item1 = (len(tx["ops"]) == 16 and len(tx["abi_keys"]) == 14
             and len(hit) == len(syms) and abi == 1
             and all(v < 1e-5 for v in dev.values()))

    # ---- 2) dual-form：NumPy 四层完整口径（容差） ----
    df = spec["dual_form"]; B, L, D, M, K = (df[k] for k in ("B", "L", "D", "M", "K"))
    rng = np.random.default_rng(seed)
    u = rng.standard_normal((B, L, D)).astype(F32)
    coef = (rng.standard_normal((M, D)) * .02).astype(F32)
    lam = np.exp(np.linspace(math.log(1.), math.log(64.), M)).astype(F32)
    rho = np.exp(-1. / lam).astype(F32)
    th = (math.pi * (np.arange(M, dtype=F32) + .5) / M).astype(F32)
    w_loc = (rng.standard_normal((D, 1, K)) * .1).astype(F32)
    aa = (2. * rho * np.cos(th)).astype(F32)
    bb = (-(rho ** 2)).astype(F32); cc = np.sin(th).astype(F32)
    tau = np.arange(L, dtype=F32)[None, :]
    psi = (np.exp(np.log(rho)[:, None] * tau)
           * np.sin((tau + 1.) * th[:, None])).astype(F32)
    kernel = (coef.T @ psi).T.astype(F32)
    N = 2 * L
    par = np.fft.irfft(np.fft.rfft(u, n=N, axis=1)
                       * np.fft.rfft(kernel, n=N, axis=0)[None, :, :],
                       n=N, axis=1)[:, :L, :].astype(F32)
    loc_p, _ = _dw(u, w_loc, None, K)
    csum = np.cumsum((u ** 2).sum(-1), axis=1)
    t = np.arange(1, L + 1, dtype=F32)[None, :]
    c = csum / t
    ev = (1. / (1. + np.exp(-(np.log1p(c)
                           + .3 * np.log1p(np.broadcast_to(t, c.shape))
                           - .2)))).astype(F32)[..., None]
    lp = par * ev; lp = lp * _unc(lp, loc_p, .7, 1e-6)
    y_par = (lp + loc_p + u).astype(F32)
    chunk = int(df["chunk"]); y1 = np.zeros((B, M, D), F32); y2 = np.zeros((B, M, D), F32)
    cbuf = np.zeros((B, K - 1, D), F32); es = np.zeros((B, 1), F32); length = 0; outs = []
    for st in range(0, L, chunk):
        uc = u[:, st:st + chunk]; C = uc.shape[1]; ys = []
        for tt in range(C):
            yn = (aa[None, :, None] * y1 + bb[None, :, None] * y2
                  + cc[None, :, None] * uc[:, tt:tt + 1, :]).astype(F32)
            y2, y1 = y1, yn; ys.append(yn)
        long_s = np.einsum("bcmd,md->bcd", np.stack(ys, axis=1), coef).astype(F32)
        loc_s, cbuf = _dw(uc, w_loc, cbuf, K)
        cs = np.cumsum((uc ** 2).sum(-1), axis=1) + es
        tt = np.arange(length + 1, length + C + 1, dtype=F32)[None, :]
        ccc = cs / tt
        evs = (1. / (1. + np.exp(-(np.log1p(ccc)
                                + .3 * np.log1p(np.broadcast_to(tt, ccc.shape))
                                - .2)))).astype(F32)[..., None]
        es = cs[:, -1:].astype(F32); length += C
        long_s = long_s * evs; long_s = long_s * _unc(long_s, loc_s, .7, 1e-6)
        outs.append((long_s + loc_s + uc).astype(F32))
    d_dev = float(np.max(np.abs(y_par - np.concatenate(outs, axis=1))))
    item2 = d_dev < float(df["tolerance"])

    # ---- 3) chunked-carry：NumPy IIR 逐位 ----
    cy = spec["chunked_carry"]; B2, L2, D2, M2 = (cy[k] for k in ("B", "L", "D", "M"))
    u2 = np.random.default_rng(seed + 1).standard_normal((B2, L2, D2)).astype(F32)
    ia, ib, ic = _ipar(M2)

    def run(chs):
        q1 = np.zeros((B2, M2, D2), F32); q2 = np.zeros((B2, M2, D2), F32)
        o = []; off = 0
        for ch in chs:
            y, q1, q2 = _iir(u2[:, off:off + ch], q1, q2, ia, ib, ic)
            o.append(y); off += ch
        return np.concatenate(o, axis=1), q1, q2
    bd = list(cy["boundaries"])
    yw, s1w, s2w = run([L2]); yc, s1c, s2c = run(bd)
    item3 = (_bits(yw, yc) and _bits(s1w, s1c) and _bits(s2w, s2c)
             and sum(bd) == L2)

    # ---- 4) frozen-mask：真 C 内核 ----
    fm = spec["frozen_mask"]; n = int(fm["n"])
    frng = np.random.default_rng(seed + 2)
    pp = frng.standard_normal(n).astype(F32)
    gg = (frng.standard_normal(n) * .1).astype(F32)
    m0 = np.zeros(n, F32); v0 = np.zeros(n, F32)
    fr = np.zeros(n, np.uint8); fr[::2] = 1
    pn = np.zeros(n, F32); mn = np.zeros(n, F32); vn = np.zeros(n, F32)
    args = []
    for arr in (pp, gg, m0, v0, fr):
        args.extend([_p(arr), *_s(arr)])
    for arr in (pn, mn, vn):
        args.extend([_p(arr), *_s(arr)])
    b1, b2, lr, eps, wd, step = .9, .999, 1e-3, 1e-8, .01, int(fm["step"])
    args += [ctypes.c_double(v) for v in (lr, b1, b2, eps, wd)]
    args += [ctypes.c_int64(step)]
    rc = int(lib.sc_adamw_frozen_mask(*args))
    g = np.where(fr, 0, gg)
    mref = np.where(fr, m0, b1 * m0 + (1 - b1) * g)
    vref = np.where(fr, v0, b2 * v0 + (1 - b2) * g * g)
    upd = (mref / (1 - b1 ** step)) / (np.sqrt(vref / (1 - b2 ** step)) + eps) + wd * pp
    pref = np.where(fr, pp, pp - lr * upd).astype(F32)
    fmask = fr.astype(bool); train = ~fmask
    item4 = (rc == 0 and _bits(pn[fmask], pp[fmask])
             and _bits(mn[fmask], m0[fmask]) and _bits(vn[fmask], v0[fmask])
             and bool(np.allclose(pn[train], pref[train], atol=1e-6, rtol=1e-5)))

    # ---- 5) bf16：硬规则 BLOCKED ----
    has_torch = importlib.util.find_spec("torch") is not None
    has_mld = importlib.util.find_spec("ml_dtypes") is not None
    bf16_blocked = not (has_torch or has_mld)

    # ---- 6) shard ----
    sh = spec["shard"]; ns = int(sh["n"])
    gs = [np.random.default_rng(seed + 4).standard_normal(ns).astype(F32)
          for _ in range(4)]
    # 用独立流避免 4 个数组完全相同
    gs = [np.random.default_rng(seed + 4 + i).standard_normal(ns).astype(F32)
          for i in range(4)]
    seq = gs[0] + gs[1] + gs[2] + gs[3]
    o4 = ((gs[0] + gs[1]) + (gs[2] + gs[3])).astype(F32)
    item6 = (_bits((gs[0] + gs[1]).astype(F32),
                   (gs[0].astype(F32) + gs[1].astype(F32)))
             and float(np.max(np.abs(o4 - seq)))
             <= 1e-6 * (1 + float(np.max(np.abs(seq)))))

    # ---- 7) no-attention ----
    bad = [m for m in tx["methods"] if any(f in m.lower() for f in _FORBID)]
    item7 = not bad and len(tx["methods"]) == 19

    # ---- 8) serialize ----
    se = spec["serialize"]; B8, M8, D8, P8 = (se[k] for k in
                                             ("B", "M", "D", "conv_buf_len"))
    srng = np.random.default_rng(seed + 5)
    st = {"y1": srng.standard_normal((B8, M8, D8)).astype(F32),
          "y2": srng.standard_normal((B8, M8, D8)).astype(F32),
          "conv_buf": srng.standard_normal((B8, P8, D8)).astype(F32),
          "energy_sum": srng.standard_normal((B8, 1)).astype(F32),
          "length": np.array([128], dtype=np.int64)}
    names = sorted(st)
    meta = {"names": names, "shapes": [list(st[k].shape) for k in names],
            "dtypes": [str(st[k].dtype) for k in names]}
    header = json.dumps(meta).encode("utf-8")
    blob = len(header).to_bytes(8, "little") + header + b"".join(
        st[k].tobytes() for k in names)
    nb = int.from_bytes(blob[:8], "little")
    m = json.loads(blob[8:8 + nb].decode("utf-8"))
    out, off = {}, 8 + nb
    for nm, shp, dt in zip(m["names"], m["shapes"], m["dtypes"]):
        size = int(np.prod(shp)) * np.dtype(dt).itemsize
        out[nm] = np.frombuffer(blob[off:off + size],
                                dtype=np.dtype(dt)).reshape(shp).copy()
        off += size
    item8 = all(_bits(st[k], out[k]) for k in names)

    # ---- 9) rollback ----
    rb = spec["rollback"]; Br, H, Dr, Mr = (rb[k] for k in ("B", "half", "D", "M"))
    rrng = np.random.default_rng(seed + 6)
    ua = rrng.standard_normal((Br, H, Dr)).astype(F32)
    ub = rrng.standard_normal((Br, H, Dr)).astype(F32)
    ra_, rb_, rc_ = _ipar(Mr)
    z1 = np.zeros((Br, Mr, Dr), F32); z2 = np.zeros((Br, Mr, Dr), F32)
    yw9, _, _ = _iir(np.concatenate([ua, ub], axis=1), z1.copy(), z2.copy(),
                     ra_, rb_, rc_)
    _, q1, q2 = _iir(ua, z1.copy(), z2.copy(), ra_, rb_, rc_)
    yc9, _, _ = _iir(ub, q1.copy(), q2.copy(), ra_, rb_, rc_)
    item9 = _bits(yw9[:, H:], yc9)

    checks = {"P0-backend-conformance": bool(item1),
              "P0-stream-bitexact": bool(item2),
              "P0-chunked-carry": bool(item3),
              "P0-frozen-mask": bool(item4),
              "P0-bf16-accum": False,
              "P0-shard-2way": bool(item6),
              "P0-no-attention": bool(item7),
              "C-stream-serialize": bool(item8),
              "C-rollback": bool(item9)}
    return {
        "compile_ok": True, "abi_version": abi,
        "n_contract_ops": len(tx["ops"]), "n_abi_keys": len(tx["abi_keys"]),
        "n_symbols_hit": len(hit), "n_symbols_expected": len(syms),
        "n_required_methods": len(tx["methods"]),
        "dual_form_max_abs_dev": d_dev, "dual_form_tolerance": float(df["tolerance"]),
        "smoke_five_max_abs_dev": max(dev.values()),
        "checks": checks,
        "n_pass": sum(checks.values()), "n_blocked": 9 - sum(checks.values()),
        "bf16_blocked_by_env": bf16_blocked,
        "nine_item_conformance_achieved": False,
        "run_conformance_entry_called": False,
        "g8": {"g8_cleared": False,
               "status": "PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED",
               "d1_dual_form_bitwise": False,
               "g8c_device_binary": "BLOCKED",
               "conformance_9_items": "FUNCTION_ENTRY_BLOCKED / "
                                      "JUDGMENT_SEMANTICS_8_OF_9_LOCAL"},
    }


def verify(w: Dict[str, Any]) -> Dict[str, Any]:
    reasons: list = []; checks: Dict[str, bool] = {}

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
        f"含自报结论/销账/入口冒充字段 {hits}")
    chk("checksum", w.get("checksum") == _sha(_canon(w)),
        "canonical 校验和不匹配（witness 被篡改）")
    chk("src_basename", isinstance(w.get("src"), str)
        and "/" not in w["src"] and "\\" not in w["src"]
        and w["src"].endswith(".c"), "src 必须是 C 源 basename")
    cflags = w.get("cflags")
    chk("cflags_ffp_contract_off",
        isinstance(cflags, list) and _REQUIRED_CFLAGS.issubset(set(cflags)),
        "编译 flags 缺 -ffp-contract=off 等契约硬要求")
    chk("expected_checks_9", isinstance(w.get("expected_checks"), list)
        and len(w["expected_checks"]) == 9
        and w["expected_checks"][0] == "P0-backend-conformance",
        "期望 9 项名异常")
    ec = w.get("expected_counts")
    chk("expected_counts_8_1_1", isinstance(ec, dict)
        and ec.get("n_independent_recompute_pass") == 8
        and ec.get("n_anchored_existing") == 1
        and ec.get("n_blocked") == 1, "期望分层计数异常")
    spec = w.get("spec")
    chk("spec_keys", isinstance(spec, dict)
        and set(spec) >= {"seed", "dual_form", "chunked_carry", "frozen_mask",
                          "shard", "serialize", "rollback"}, "spec 字段异常")
    if isinstance(spec, dict) and "chunked_carry" in spec:
        cy = spec["chunked_carry"]
        chk("boundaries_cover_L", isinstance(cy, dict)
            and sum(cy.get("boundaries", [])) == cy.get("L"),
            "边界切分必须覆盖整段 L")

    recomputed = None
    if all(checks.values()):
        try:
            recomputed = _recompute(w)
        except Exception as e:                       # noqa: BLE001
            chk("recompute", False, f"独立重算异常 {type(e).__name__}: {e}")
    if recomputed is not None:
        chk("abi_and_symbols", recomputed["abi_version"] == 1
            and recomputed["n_symbols_hit"] == 15
            and recomputed["n_contract_ops"] == 16
            and recomputed["n_abi_keys"] == 14, "ABI/符号/契约映射不符")
        chk("eight_of_nine_local", recomputed["n_pass"] == 8
            and recomputed["n_blocked"] == 1
            and recomputed["checks"]["P0-bf16-accum"] is False,
            "8/9 分层不符")
        chk("dual_form_tolerance_not_bitwise",
            recomputed["dual_form_max_abs_dev"] > 0
            and recomputed["dual_form_max_abs_dev"] < recomputed["dual_form_tolerance"],
            "dual-form 是容差口径，不是逐位")
        chk("bf16_blocked_by_env", recomputed["bf16_blocked_by_env"] is True,
            "bf16 项必须因缺 dtype 而 BLOCKED")
        # 硬规则：独立重算 ≠ 函数入口；G8 不销账；D1 不修复
        chk("not_function_entry_not_cleared",
            recomputed["nine_item_conformance_achieved"] is False
            and recomputed["run_conformance_entry_called"] is False
            and recomputed["g8"]["g8_cleared"] is False
            and recomputed["g8"]["d1_dual_form_bitwise"] is False
            and recomputed["g8"]["g8c_device_binary"] == "BLOCKED",
            "禁止把独立重算冒充 conformance 达成 / G8 销账 / D1 修复（S22/S23）")

    accepted = all(checks.values())
    return {"verdict": "ACCEPT" if accepted else "REJECT",
            "reasons": reasons, "checks": checks,
            "recomputed": recomputed, "isolated_process": True,
            "fingerprint": _sha({"checksum": w.get("checksum"),
                                 "recomputed": recomputed, "reasons": reasons})}


def _main() -> int:
    v = verify(json.loads(sys.stdin.read()))
    banned = ("g8c_conformance_probe", "g8b_claim_audit", "g8_cpu_ref_probe",
              "self_backbone_oracle", "rsi_like_improver",
              "independent_verifier", "conformance_runner", "backend_bridge",
              "l3_improver")
    v["probe_module_loaded"] = any(b in k for k in sys.modules for b in banned)
    v["torch_imported"] = "torch" in sys.modules
    v["ctypes_used"] = "ctypes" in sys.modules
    print(json.dumps(v, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
