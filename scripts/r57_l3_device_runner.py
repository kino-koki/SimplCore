#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R57 L3-b **目标机验收入口**：设备二进制 + 设备内核上重跑 9 项。

两种模式
--------
``python3 scripts/r57_l3_device_runner.py --local``
    本机（无 nvcc/hipcc / 无 GPU）→ 返回 ``BLOCKED``，
    **零** ``run_conformance`` 调用、零自报通过（S27）。
    列出全部 blocker（工具链、设备 .so、PTX/HSACO、torch.cuda、
    静态审计的源码阻塞项）。

``python3 scripts/r57_l3_device_runner.py --so <device.so>``
    **目标机**模式：核验设备 .so 的 ABI v1 14 符号 + PTX/HSACO 段，
    经 ``load_backend`` 完整链在**设备内核**上重跑
    ``run_conformance`` 9 项（既有默认 profile），
    与 R56 CPU 参考层 9/9 结果做对齐检查；
    全部满足才写 ``DEVICE_VERIFIED``，否则 ``PARTIAL`` / ``BLOCKED``。
    ``g8_cleared`` 恒 ``false``（G1–G7 / M3 / G3 未销账前不升级）。

★ 本脚本在本机**不假跑**：BLOCKED 是真的，不是「跳过但算通过」。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import types
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "simplcore.g8c.l3.device.runner"
VERSION = 1
DEFAULT_PROFILE = {"length": 4096, "chunk": 512, "batch": 2, "dim": 16,
                   "num_bases": 8, "local_kernel": 4, "seed": 2026}
R56_REPORT = ROOT / "docs/G8C_L1_INTEGRATION_VALIDATION.json"

# 静态审计登记的源码阻塞项（治理⑨：只登记不修）
SOURCE_BLOCKERS = (
    {"id": "B1", "kind": "UNDEFINED_IDENTIFIER",
     "detail": "mixer/srf *_device.cu 的 phase-0 归约写成 "
               "sc_sc_block_reduce；须目标机修复后编译验证"},
    {"id": "B2", "kind": "BUILD_COMMAND_FILENAME_MISMATCH",
     "detail": "build_backend.sh 的 cuda|hip 命令打印 .cpp，实际文件为 .cu"},
)


def _bypass_import() -> None:
    """命名空间旁路：不执行 core/__init__.py（R56 §4 的 import 回归）。"""
    for name, rel in (
        ("simplcore", "simplcore"),
        ("simplcore.core", "simplcore/core"),
        ("simplcore.core.backend", "simplcore/core/backend"),
        ("simplcore.core.arch", "simplcore/core/arch"),
        ("simplcore.core.deploy", "simplcore/core/deploy"),
    ):
        m = types.ModuleType(name)
        m.__path__ = [str(ROOT / rel)]
        sys.modules[name] = m


def _backend_probe() -> Dict[str, Any]:
    """按文件路径独立加载 device_portability（不触发 core/__init__.py）。"""
    try:
        f = ROOT / "simplcore/core/backend/device_portability.py"
        spec = importlib.util.spec_from_file_location("sc_device_portability", f)
        m = importlib.util.module_from_spec(spec)
        # dataclass 装饰器需要模块已注册在 sys.modules（否则 _is_type 抛 AttributeError）
        sys.modules[spec.name] = m
        try:
            spec.loader.exec_module(m)
            return m.probe_backend().as_dict()
        finally:
            sys.modules.pop(spec.name, None)
    except Exception as e:                                   # noqa: BLE001
        # 错误信息不带任何绝对路径（V7 口径）
        return {"backend": "cpu_ref",
                "probe_error": type(e).__name__}


def _torch_cuda() -> Dict[str, Any]:
    try:
        import torch
        return {"torch_version": torch.__version__,
                "cuda_available": bool(torch.cuda.is_available()),
                "device_count": torch.cuda.device_count()
                if hasattr(torch.cuda, "device_count") else 0}
    except Exception as e:                                   # noqa: BLE001
        return {"torch_version": None, "cuda_available": False,
                "import_error": f"{type(e).__name__}: {e}"}


def _artifact_checks(so: Optional[str]) -> Dict[str, Any]:
    p = Path(so) if so else None
    exists = bool(p and p.is_file())
    tools = {k: shutil.which(k) for k in
             ("nvcc", "hipcc", "cuobjdump", "hipobjdump", "readelf", "strings")}
    binary_markers: Dict[str, bool] = {}
    if exists:
        try:
            r = subprocess.run(["strings", str(p)], capture_output=True,
                               text=True, timeout=60)
            s = r.stdout
            binary_markers = {
                "ptx_marker": (".version" in s and ".target" in s
                               and "sm_" in s),
                "hsaco_marker": ("hsaco" in s.lower() or "gfx9" in s.lower()
                                 or "amdgcn" in s.lower()),
            }
        except Exception as e:                               # noqa: BLE001
            binary_markers = {"marker_error": f"{type(e).__name__}: {e}"}
    return {"so": str(p) if p else None, "so_exists": exists,
            "tools": tools, "binary_markers": binary_markers,
            "ptx_hsaco_present": any(v is True for k, v in
                                     binary_markers.items()
                                     if k.endswith("_marker"))}


def _r56_reference() -> Dict[str, Any]:
    if not R56_REPORT.is_file():
        return {"available": False}
    d = json.loads(R56_REPORT.read_text(encoding="utf-8"))
    nine = d.get("nine_items", [])
    return {"available": True,
            "n": len(nine),
            "names": [x["name"] for x in nine],
            "passed": {x["name"]: bool(x["passed"]) for x in nine},
            "summary": d.get("summary", {}),
            "note": "CPU 参考层（R56）；设备重跑与之同判据、不同实现"}


def _local(art: Dict[str, Any], be: Dict[str, Any], cu: Dict[str, Any]) -> Dict[str, Any]:
    blockers: List[Dict[str, Any]] = []
    if not art["tools"].get("nvcc") and not art["tools"].get("hipcc"):
        blockers.append({"id": "E1", "kind": "TOOLCHAIN_ABSENT",
                         "detail": "nvcc / hipcc 均不在 PATH"})
    if not art["so_exists"]:
        blockers.append({"id": "E2", "kind": "DEVICE_SO_ABSENT",
                         "detail": "未提供设备 .so（--so）"})
    if not art["ptx_hsaco_present"]:
        blockers.append({"id": "E3", "kind": "NO_PTX_HSACO",
                         "detail": "无 PTX / HSACO 产物"})
    if not cu.get("cuda_available"):
        blockers.append({"id": "E4", "kind": "NO_CUDA_DEVICE",
                         "detail": "torch.cuda.is_available() = False"})
    blockers.extend(SOURCE_BLOCKERS)
    return {
        "format": FORMAT, "version": VERSION,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "mode": "local", "verdict": "BLOCKED",
        "l3b_status": "BLOCKED",
        "backend_probe": be, "torch": cu, "artifact": art,
        "device_binary_verified": False,
        "ptx_hsaco_present": False,
        "nine_items_on_device": "NOT_RUN",
        "run_conformance_called": False,
        "full_conformance_including_device": False,
        "g8_cleared": False, "strict_rsi": "NOT_ACHIEVED",
        "blockers": blockers, "n_blockers": len(blockers),
        "r56_reference": _r56_reference(),
        "note": "本机真 BLOCKED：零 run_conformance 调用、零自报通过（S27）；"
                "源码阻塞项只登记不修（治理⑨）",
    }


def _device(so: str, art: Dict[str, Any], be: Dict[str, Any],
            cu: Dict[str, Any]) -> Dict[str, Any]:
    """目标机：真跑设备内核上的 9 项集成跑批。"""
    blockers: List[Dict[str, Any]] = []
    if not art["so_exists"]:
        return {**_local(art, be, cu), "mode": "device",
                "verdict": "BLOCKED", "note": "--so 指向的文件不存在"}
    if not art["ptx_hsaco_present"]:
        blockers.append({"id": "D1", "kind": "PTX_HSACO_UNVERIFIED",
                         "detail": "strings 未检出 PTX/HSACO 标记；"
                                   "须用 cuobjdump/hipobjdump 在目标机复核"})
    try:
        _bypass_import()
        from simplcore.core.backend.backend_bridge import (
            load_backend, symbol_report)
        from simplcore.core.backend.conformance_runner import run_conformance
        sr = symbol_report(so)
        if not sr["compatible"]:
            blockers.append({"id": "D2", "kind": "ABI_INCOMPATIBLE",
                             "detail": json.dumps(sr, ensure_ascii=False)[:240]})
        ad = load_backend(so)
        rep = run_conformance(ad, **DEFAULT_PROFILE).as_dict()
        nine = rep["results"]
        ref = _r56_reference()
        aligned = (ref["available"] and len(nine) == 9
                   and set(x["name"] for x in nine) == set(ref["names"]))
        checks = {x["name"]: bool(x["passed"]) for x in nine}
        all_pass = bool(rep["all_passed"]) and all(checks.values())
        if not all_pass:
            blockers.append({"id": "D3", "kind": "NINE_ITEMS_NOT_ALL_PASS",
                             "detail": json.dumps(checks, ensure_ascii=False)})
        if not aligned:
            blockers.append({"id": "D4", "kind": "REFERENCE_MISALIGNED",
                             "detail": "与 R56 CPU 参考层 9 项名不一致"})
    except Exception as e:                                   # noqa: BLE001
        return {**_local(art, be, cu), "mode": "device",
                "verdict": "BLOCKED",
                "error": f"{type(e).__name__}: {str(e)[:240]}",
                "note": "目标机真跑异常，不假报通过"}
    verified = (not blockers and all_pass and aligned
                and art["ptx_hsaco_present"])
    return {
        "format": FORMAT, "version": VERSION,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "mode": "device", "so": str(so),
        "verdict": "DEVICE_VERIFIED" if verified else "PARTIAL",
        "l3b_status": "ACHIEVED_DEVICE" if verified else "PARTIAL",
        "backend_probe": be, "torch": cu, "artifact": art,
        "symbol_report": sr,
        "adapter": type(ad).__name__,
        "profile": DEFAULT_PROFILE,
        "nine_items_on_device": checks,
        "n_pass": sum(checks.values()), "n_fail": sum(
            1 for v in checks.values() if not v),
        "aligned_with_r56": aligned,
        "r56_reference": ref,
        "run_conformance_called": True,
        "device_binary_verified": bool(verified),
        "ptx_hsaco_present": bool(art["ptx_hsaco_present"]),
        "full_conformance_including_device": bool(verified),
        "blockers": blockers, "n_blockers": len(blockers),
        # 即使设备 9/9 全过，G8 整体仍不销账（G1–G7 / M3 / G3 未达成）
        "g8_cleared": False,
        "g8_status": "PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED",
        "d1_dual_form_bitwise": False,
        "g3_1b_status": "STILL_BLOCKED",
        "strict_rsi": "NOT_ACHIEVED",
        "note": "设备内核上重跑 9 项；与 R56 CPU 参考层同判据、不同实现，"
                "数值不要求相等。仍不是 G8 销账 / 严格 RSI",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="R57 L3-b 设备二进制验收入口")
    ap.add_argument("--so", default=None, help="设备 .so 路径（目标机模式）")
    ap.add_argument("--local", action="store_true",
                    help="强制本机 BLOCKED 检查（默认）")
    args = ap.parse_args()
    be = _backend_probe()
    cu = _torch_cuda()
    art = _artifact_checks(args.so)
    r = _device(args.so, art, be, cu) if (args.so and not args.local) \
        else _local(art, be, cu)
    print(json.dumps(r, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
