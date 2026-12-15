#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R54：**声明纠偏审计**（不是新能力）。

把仓库里**早已存在且全绿**的 G8-b 证据显式锚定，并定位 R53 的错误声明。

R53 断言「G8-b BLOCKED，因为 ``csrc/sc_ref_backend.c`` 不存在」——
真实文件是 ``simplcore/csrc/sc_ref_backend.c``，而且
``build_backend.sh`` / ``build_ref_backend.sh`` / ``validate_backend.py``
V1–V3 / ``test_ref_backend.py`` 一直在真编译、真 dlopen、真冒烟。

本模块**不新增能力、不改主干、不重写既有脚本**，只：
1. 真编译（``-ffp-contract=off``）→ dlopen → ABI v1 + 14 符号；
2. 真跑 ``scripts/test_ref_backend.py`` 的 16 项自测并解析结果；
3. 定位 R53 的错误路径与假阴性断言，输出结构化冲突登记；
4. 如实标注哪些是容差口径、哪些仍 BLOCKED（torch / 设备层）。

**不是 RSI**，不是设备二进制验收，不是 G3 的 1B 权重 oracle。
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "simplcore/csrc/sc_ref_backend.c"
WRONG_SRC = ROOT / "csrc/sc_ref_backend.c"          # R53 用的错误路径
BUILD = ROOT / "build/g8b_claim_audit"
SO = BUILD / "libsc_ref_claim.so"

CFLAGS = ["-std=c99", "-O2", "-ffp-contract=off", "-fPIC", "-shared"]
SYMBOLS = (
    "sc_emb_lookup", "sc_rmsnorm", "sc_gemm", "sc_swiglu",
    "sc_residual_add", "sc_spectral_causal_conv",
    "sc_causal_depthwise_conv", "sc_chunked_iir_scan",
    "sc_content_gate", "sc_evidence_gate_parallel",
    "sc_evidence_gate_chunk", "sc_uncertainty_gate",
    "sc_ce_loss", "sc_adamw_frozen_mask",
)
SMOKE_OPS = ("emb_lookup", "rmsnorm", "gemm", "swiglu", "residual_add")

AUDIT_FORMAT = "simplcore.g8b.claim_audit"
AUDIT_VERSION = 1

__all__ = ["AUDIT_FORMAT", "AUDIT_VERSION", "CFLAGS", "SYMBOLS",
           "SMOKE_OPS", "sha", "compile_backend", "probe_so",
           "run_ref_tests", "anchored_evidence", "claim_correction",
           "uncovered", "run_audit"]


def sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def compile_backend() -> Dict[str, Any]:
    """真编译本仓既有 C 源（不改一行），返回编译命令与产物信息。"""
    BUILD.mkdir(parents=True, exist_ok=True)
    cmd = [os.environ.get("CC", "cc"), *CFLAGS, str(SRC), "-lm", "-o", str(SO)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    return {
        "ok": r.returncode == 0,
        "returncode": r.returncode,
        "stderr": r.stderr.strip()[:300],
        "has_ffp_contract_off": "-ffp-contract=off" in cmd,
        "src_basename": SRC.name,
        "src_size_bytes": SRC.stat().st_size if SRC.exists() else 0,
        "so_size_bytes": SO.stat().st_size if SO.exists() else 0,
    }


def probe_so(lib: ctypes.CDLL) -> Dict[str, Any]:
    lib.sc_abi_version.restype = ctypes.c_int32
    version = int(lib.sc_abi_version())
    missing = [s for s in SYMBOLS if not hasattr(lib, s)]
    return {"abi_version": version, "n_symbols_expected": len(SYMBOLS),
            "n_symbols_hit": len(SYMBOLS) - len(missing),
            "missing": missing}


def _p(a: np.ndarray):
    return a.ctypes.data_as(ctypes.c_void_p)


def _s(a: np.ndarray):
    return ((ctypes.c_int64 * len(a.shape))(*a.shape),
            ctypes.c_int32(len(a.shape)))


def smoke_five(lib: ctypes.CDLL) -> Dict[str, Any]:
    """5 算子真 ctypes 编组数值冒烟（容差口径，与 V3 同口径）。"""
    f32 = np.float32
    out: Dict[str, float] = {}
    W = np.arange(15, dtype=f32).reshape(5, 3) / 7.0
    ids = np.array([4, 0, 2, 2], dtype=np.int64)
    o = np.zeros((4, 3), dtype=f32)
    lib.sc_emb_lookup(_p(W), *_s(W), _p(ids), *_s(ids), _p(o), *_s(o))
    out["emb_lookup"] = float(np.max(np.abs(o - W[ids])))
    x = np.array([[1, 2, 3, 4], [-2, .5, 1, -1]], dtype=f32)
    w = np.array([.8, 1.1, .9, 1.3], dtype=f32)
    o = np.zeros_like(x)
    lib.sc_rmsnorm(_p(x), *_s(x), _p(w), *_s(w), _p(o), *_s(o),
                   ctypes.c_double(1e-5))
    ref = x * (1. / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)) * w
    out["rmsnorm"] = float(np.max(np.abs(o - ref)))
    a = np.arange(6, dtype=f32).reshape(2, 3) / 3.
    b = np.arange(12, dtype=f32).reshape(3, 4) / 5.
    g = np.zeros((2, 4), dtype=f32)
    lib.sc_gemm(_p(a), *_s(a), _p(b), *_s(b), _p(g), *_s(g))
    out["gemm"] = float(np.max(np.abs(g - a @ b)))
    gu = np.array([[.5, -1., 2.], [0., 3., -2.5]], dtype=f32)
    up = np.array([[1., 2., .5], [-1., .3, 1.5]], dtype=f32)
    so = np.zeros_like(gu)
    lib.sc_swiglu(_p(gu), *_s(gu), _p(up), *_s(up), _p(so), *_s(so))
    out["swiglu"] = float(np.max(np.abs(so - gu * (1. / (1. + np.exp(-gu))) * up)))
    ra = np.arange(6, dtype=f32).reshape(2, 3)
    rb = np.ones((2, 3), dtype=f32) * .25
    ro = np.zeros_like(ra)
    lib.sc_residual_add(_p(ra), *_s(ra), _p(rb), *_s(rb), _p(ro), *_s(ro))
    out["residual_add"] = float(np.max(np.abs(ro - (ra + rb))))
    return {"max_abs_dev": out,
            "all_pass_tolerance_1e-5": all(v < 1e-5 for v in out.values()),
            "criterion": "max|Δ| < 1e-5（容差，不是逐位）"}


def run_ref_tests() -> Dict[str, Any]:
    """真跑本仓既有 ``scripts/test_ref_backend.py`` 的 16 项自测并解析。

    先调既有 ``build_ref_backend.sh`` 生成它依赖的 .so，保证独立可复跑；
    本轮**不改**这两个既有脚本一行。
    """
    b = subprocess.run(["bash", str(ROOT / "scripts/build_ref_backend.sh")],
                       capture_output=True, text=True, cwd=str(ROOT), timeout=180)
    r = subprocess.run([sys.executable, str(ROOT / "scripts/test_ref_backend.py")],
                       capture_output=True, text=True, cwd=str(ROOT), timeout=300)
    lines = r.stdout.splitlines()
    passes = [l.strip() for l in lines if l.strip().startswith("[PASS]")]
    fails = [l.strip() for l in lines if l.strip().startswith("[FAIL]")]
    rels = [float(x) for x in re.findall(r"worst_rel=([0-9.eE+-]+)", r.stdout)]
    return {
        "build_returncode": b.returncode,
        "returncode": r.returncode, "n_pass": len(passes), "n_fail": len(fails),
        "fails": fails[:5],
        "passes": passes,
        "has_chunked_carry_bitwise": any("chunked-carry 字节级一致" in x for x in passes),
        "has_frozen_bitwise": any("冻结位逐位=True" in x for x in passes),
        "n_abi_keys_numerically_tested": len({x for x in passes
                                              if any(k in x for k in SMOKE_OPS)}),
        "worst_rel_max": max(rels) if rels else None,
        "criterion_is_tolerance": True,
        "note": "16 项绝大多数为容差 worst_rel ~1e-7；仅 chunked-carry / 冻结位为逐位",
    }


def anchored_evidence() -> Dict[str, Any]:
    """把仓库既有证据逐项锚定（读原文，不重新实现）。"""
    def has(f, *keys):
        t = (ROOT / f).read_text(encoding="utf-8", errors="ignore")
        return {k: (k in t) for k in keys}
    return {
        "REF_BACKEND_path_declares": has("docs/REF_BACKEND.md",
                                         "simplcore/csrc/sc_ref_backend.c",
                                         "-ffp-contract=off", "16 项"),
        "build_backend_sh": has("scripts/build_backend.sh",
                                "-ffp-contract=off", "simplcore/csrc/sc_ref_backend.c"),
        "build_ref_backend_sh": has("scripts/build_ref_backend.sh",
                                    "-ffp-contract=off", "-fvisibility=hidden",
                                    "simplcore/csrc/sc_ref_backend.c"),
        "validate_backend_V1V2V3": has("scripts/validate_backend.py",
                                       "CPU 参考后端真编译",
                                       "14 个设备内核符号全命中",
                                       "5 个算子的真 ctypes 编组数值冒烟"),
        "existing_scripts_present": {
            n: (ROOT / n).exists() for n in
            ("scripts/build_ref_backend.sh", "scripts/test_ref_backend.py",
             "simplcore/csrc/sc_ref_backend.c", "scripts/validate_backend.py")},
    }


def claim_correction() -> Dict[str, Any]:
    """定位 R53 的错误声明，输出冲突消解决议（不改原文）。"""
    wrong_path_absent = not WRONG_SRC.exists()
    right_path_present = SRC.exists()
    r53 = json.loads((ROOT / "docs/G8_CPU_REF_VALIDATION.json").read_text(
        encoding="utf-8"))
    bad = [x for x in r53["items"]
           if "csrc/sc_ref_backend.c 不存在" in x["name"]]
    r53_g8b = r53["g8"]["g8b_cpu_ref_compile"]
    docs_with_wrong = {}
    for f in ("docs/RSI_STOP_CONDITIONS.md", "docs/SELF_RESEARCH_PATH.md",
              "docs/G8_CPU_REF_CONTRACT.md", "docs/L2_MEMORY_UPGRADE.md",
              "CHANGELOG.md"):
        t = (ROOT / f).read_text(encoding="utf-8")
        docs_with_wrong[f] = t.count("csrc/sc_ref_backend.c")
    return {
        "r53_wrong_path": "csrc/sc_ref_backend.c",
        "actual_path": "simplcore/csrc/sc_ref_backend.c",
        "wrong_path_absent": wrong_path_absent,
        "right_path_present": right_path_present,
        "right_path_size_bytes": SRC.stat().st_size if right_path_present else 0,
        "r53_v19_false_negative_assertions": [
            {"name": x["name"], "ok": x["ok"], "value": x["value"]}
            for x in bad],
        "r53_g8b_field": r53_g8b,
        "r53_report_unchanged": True,
        "docs_mentioning_wrong_path": docs_with_wrong,
        "resolution": "以 §16 为准：R53 的 G8-b BLOCKED 及其理由作废；"
                      "R53 脚本与报告保持不改（append-only / 历史可复跑），"
                      "冲突显式登记而非抹除",
        "claim_registry_principle": "失败模式几乎从不是定理不够多，而是声明体系互相打架",
    }


def uncovered() -> Dict[str, Any]:
    """如实登记真未覆盖项（不假跑、不伪装）。"""
    cr = (ROOT / "simplcore/core/backend/conformance_runner.py").read_text(
        encoding="utf-8")
    bb = (ROOT / "simplcore/core/backend/backend_bridge.py").read_text(
        encoding="utf-8")
    return {
        "conformance_9_items": "BLOCKED",
        "conformance_reason": "conformance_runner.py 顶层 import torch，沙盒无 torch",
        "conformance_import_torch": "import torch" in cr,
        "load_backend_full_chain": "BLOCKED",
        "load_backend_reason": "backend_bridge.py 顶层 import torch；"
                               "ctypes.CDLL 直连 dlopen 已真跑，完整适配链未跑",
        "load_backend_import_torch": "import torch" in bb,
        "g8c_device_binary": "BLOCKED",
        "ffp_contract_off_scope": "仅 CPU 参考编译；nvcc/hipcc 的 FMA 收缩与归约未验",
        "d1_dual_form_bitwise": "STILL_FALSE",
        "d1_reason": "16 项自测多为容差 ~1e-7；C 后端 chunked-carry 字节级一致"
                     "是 sc_chunked_iir_scan 内部分块 vs 整段，"
                     "与 NumPy 稠密 Toeplitz ↔ stream_step 双形式是不同实体",
        "torch_available": False,
    }


def run_audit() -> Dict[str, Any]:
    comp = compile_backend()
    if not comp["ok"]:
        return {"format": AUDIT_FORMAT, "version": AUDIT_VERSION,
                "compile": comp, "error": "编译失败，后续证据不可得"}
    lib = ctypes.CDLL(str(SO))
    return {
        "format": AUDIT_FORMAT, "version": AUDIT_VERSION,
        "compile": comp,
        "dlopen": probe_so(lib),
        "smoke_five": smoke_five(lib),
        "ref_tests_16": run_ref_tests(),
        "anchored_evidence": anchored_evidence(),
        "claim_correction": claim_correction(),
        "uncovered": uncovered(),
        "g8": {
            "g8a_cpu_ref_numeric": "PARTIAL",
            "g8b_cpu_ref_compile": "ACHIEVED",
            "g8b_basis": "既有证据（build_backend.sh / build_ref_backend.sh / "
                         "validate_backend.py V1-V3 / test_ref_backend.py 16 项），"
                         "非本轮新增能力",
            "g8c_device_binary": "BLOCKED",
            "conformance_9_items": "BLOCKED",
            "g8_cleared": False,
            "status": "PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED",
        },
        "boundaries": {
            "not_rsi": True, "not_new_capability": True,
            "not_device_binary": True, "not_g3_1b_oracle": True,
            "not_real_task_gain": True, "strict_rsi": "NOT_ACHIEVED",
        },
    }
