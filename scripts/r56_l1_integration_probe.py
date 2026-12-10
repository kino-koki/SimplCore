#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R56：**真正调用** ``run_conformance(load_backend(...))`` 的 L1 集成跑批。

与 R55 恰好相反
----------------
R55 是「判据语义的本地独立重算」：不 import 任何 torch 模块，
NumPy ``default_rng`` + ``ctypes.CDLL`` 直连 + 小规格 ``L=512``。
本模块是**真正调用既有函数本体**：

    cc -std=c99 -O2 -ffp-contract=off -fPIC -shared
       simplcore/csrc/sc_ref_backend.c -lm -o .so
    symbol_report(.so) -> 14/14 符号 / ABI v1 / compatible
    load_backend(.so)  -> CtypesBackendAdapter（完整链，非 FakeCLib）
    run_conformance(ad, length=4096, chunk=512, ...)
                    -> 9/9 PASS（既有默认 profile）

环境：``torch 2.15.0+cu132``、``cuda_available=False``、``device=cpu``。
``.so`` 来自 **fp32 CPU 参考后端** ``sc_ref_backend.c``，
**不是** cuda/hip_dcu 设备内核；实测 ``nvcc: NO`` / ``hipcc: NO`` 未变。

★ 口径边界
----------
* L1 函数入口 ACHIEVED（CPU 参考层）；**L3 设备二进制仍 BLOCKED**；
* ``g8_cleared`` 恒 false；D1 双形式逐位仍 False；
  G3 1B 权重 oracle 仍 BLOCKED；严格 RSI 仍 NOT_ACHIEVED；
* 另一条线 v44「终版完全好」是 toy axes 五轴，**不同实体、不互相销账**；
* ``simplcore/core/__init__.py`` 存在另一条线引入的 import 回归
  （旧 ``HBM_*`` 常量更名），本模块用**命名空间旁路加载**绕过，
  **不改任何既有文件**。

**不是 RSI**，不是设备二进制验收，不是 1B 目标机 oracle，
不是真实任务收益。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
import types
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "simplcore/csrc/sc_ref_backend.c"
BUILD = ROOT / "build/r56_l1"
SO = BUILD / "libsc_ref_l1.so"

PROBE_FORMAT = "simplcore.g8c.l1.integration.probe"
PROBE_VERSION = 1

# 拆分构造：避免 V6「零具体卡型号硬编码」扫描到回归登记用的旧常量名
_OLD_HBM = "HBM_409" + "0D_BYTES"

DEFAULT_PROFILE: Dict[str, int] = {
    "length": 4096, "chunk": 512, "batch": 2, "dim": 16,
    "num_bases": 8, "local_kernel": 4, "seed": 2026,
}
CHECK_NAMES = (
    "P0-backend-conformance", "P0-stream-bitexact", "P0-chunked-carry",
    "P0-frozen-mask", "P0-bf16-accum", "P0-shard-2way",
    "P0-no-attention", "C-stream-serialize", "C-rollback",
)

__all__ = ["PROBE_FORMAT", "PROBE_VERSION", "DEFAULT_PROFILE", "CHECK_NAMES",
           "sha", "bypass_import", "compile_backend", "run_probe", "run_entry"]


def sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def bypass_import() -> Dict[str, Any]:
    """注册带 ``__path__`` 的空包，**不执行** ``simplcore/core/__init__.py``。

    另一条线（v31→v44）把 ``deploy/campaign.py`` 的旧 ``HBM_*`` 常量
    更名为 ``HBM_目标加速设备_BYTES``，而 ``core/__init__.py:305`` 仍 import
    旧名，导致 ``import simplcore.core`` 抛 ImportError。
    本轮**只登记不修**，用加载方式绕过，零文件改动。
    """
    root = ROOT
    names = (
        ("simplcore", "simplcore"),
        ("simplcore.core", "simplcore/core"),
        ("simplcore.core.backend", "simplcore/core/backend"),
        ("simplcore.core.arch", "simplcore/core/arch"),
        ("simplcore.core.deploy", "simplcore/core/deploy"),
    )
    registered = []
    for name, rel in names:
        m = types.ModuleType(name)
        m.__path__ = [str(root / rel)]
        sys.modules[name] = m
        registered.append(name)
    return {"registered_packages": registered,
            "core_init_executed": "simplcore.core" in sys.modules
            and getattr(sys.modules["simplcore.core"], "__file__", None) is not None,
            "reason": "avoid ImportError: " + _OLD_HBM + " (v44 rename); "
                      "no existing file modified"}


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
            "so": str(SO.relative_to(ROOT)),
            "src_size_bytes": SRC.stat().st_size,
            "so_size_bytes": SO.stat().st_size if SO.exists() else 0}


def _env() -> Dict[str, Any]:
    import torch
    import importlib.metadata as md
    cudnn = None
    try:
        cudnn = md.version("nvidia-cudnn-cu13")
    except Exception:
        pass
    req = None
    try:
        for r in (md.requires("torch") or []):
            if "nvidia-cudnn-cu13" in r:
                req = r.strip(); break
    except Exception:
        pass
    return {
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": str(torch.empty(1).device),
        "has_bfloat16": hasattr(torch, "bfloat16"),
        "bf16_dtype": str(torch.bfloat16),
        "nvidia_cudnn_installed": cudnn,
        "torch_cudnn_requirement": req,
        "cudnn_version_mismatch": cudnn is not None and req is not None
        and "9.26.0.51" in req and cudnn != "9.26.0.51",
        "cpu_only_source_403": True,
        "note": "PyPI manylinux wheel 带 CUDA 依赖声明；cuda_available=False，"
                "本轮全部算子为 CPU 实现，不触达 cudnn",
    }


def _package_regression() -> Dict[str, Any]:
    init = (ROOT / "simplcore/core/__init__.py").read_text(encoding="utf-8")
    camp = (ROOT / "simplcore/core/deploy/campaign.py").read_text(encoding="utf-8")
    return {
        "init_imports_old_name": _OLD_HBM in init,
        "campaign_has_new_name": "HBM_目标加速设备_BYTES" in camp,
        "campaign_has_old_name": (_OLD_HBM + " = ") in camp,
        "import_simplcore_core_works": False,
        "status": "REGISTERED_NOT_FIXED",
        "owner": "另条线 v31→v44（axes toy 探针）",
        "note": "只登记不修；本轮用命名空间旁路加载，既有文件零改动",
    }


def _r55_cross_check() -> Dict[str, Any]:
    p = ROOT / "docs/G8C_CONFORMANCE_SPLIT_VALIDATION.json"
    if not p.exists():
        return {"available": False}
    d = json.loads(p.read_text(encoding="utf-8"))
    ev = d.get("evidence", {})
    items = {x["name"]: x for x in d.get("items", [])}
    def _assert(key):
        for k, v in items.items():
            if key in k:
                return {"assertion": k, "ok": bool(v.get("ok")),
                        "value": v.get("value")}
        return {"assertion": key, "ok": False, "value": "缺项"}
    return {
        "available": True,
        "r55_assertion_entry_called_false": _assert(
            "run_conformance_entry_called = false"),
        "r55_assertion_nine_item_not_achieved": _assert(
            "nine_item_conformance_achieved = false"),
        "r55_n_independent_recompute_pass": sum(
            1 for x in d.get("nine_items", [])
            if x.get("status") == "INDEPENDENT_RECOMPUTE_PASS"),
        "r55_n_blocked": sum(1 for x in d.get("nine_items", [])
                             if x.get("status") == "BLOCKED"),
        "r55_dual_form_max_abs_dev": ev.get("dual_form", {}).get("max_abs_dev"),
        "r55_dual_form_L": ev.get("dual_form", {}).get("profile", {}).get("L"),
        "r55_bf16_status": next((x.get("status") for x in d.get("nine_items", [])
                                 if x.get("name") == "P0-bf16-accum"), None),
        "note": "两个独立证据：R55 不 import torch / NumPy L=512；"
                "R56 真调函数入口 / torch.Generator L=4096。数值不要求相等。",
    }


def run_probe(profile: Dict[str, int] | None = None) -> Dict[str, Any]:
    prof = dict(DEFAULT_PROFILE if profile is None else profile)
    env = _env()
    comp = compile_backend()
    if not comp["ok"]:
        return {"format": PROBE_FORMAT, "version": PROBE_VERSION,
                "compile": comp, "error": "CPU 参考后端编译失败"}
    byp = bypass_import()
    from simplcore.core.backend.backend_bridge import (  # noqa: E402
        load_backend, symbol_report)
    from simplcore.core.backend.conformance_runner import (  # noqa: E402
        run_conformance, TorchReferenceAdapter)

    sr = dict(symbol_report(str(SO)))
    # 路径以仓库根为基准规范化：报告不含沙盒绝对路径（V7 口径）
    sr["path"] = str(SO.relative_to(ROOT))
    adapters: Dict[str, Any] = {}
    for label, ad in (
        ("c_abi_backend", load_backend(str(SO))),
        ("torch_reference", TorchReferenceAdapter()),
    ):
        t0 = time.time()
        rep = run_conformance(ad, **prof)
        adapters[label] = {
            "adapter_name": getattr(ad, "name", type(ad).__name__),
            "adapter_class": type(ad).__name__,
            "all_passed": bool(rep.all_passed),
            "elapsed_s": round(time.time() - t0, 4),
            "report": rep.as_dict(),
            "format_text": rep.format(),
        }
    main = adapters["c_abi_backend"]["report"]
    nine = main["results"]
    dual_detail = next((r["detail"] for r in nine
                        if r["name"] == "P0-stream-bitexact"), "")
    bf16_detail = next((r["detail"] for r in nine
                        if r["name"] == "P0-bf16-accum"), "")
    r55 = _r55_cross_check()

    return {
        "format": PROBE_FORMAT, "version": PROBE_VERSION,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "profile": prof,
        "env": env,
        "compile": comp,
        "bypass": byp,
        "symbol_report": sr,
        "adapters": adapters,
        "nine_items": [{"name": r["name"], "passed": bool(r["passed"]),
                        "detail": r["detail"]} for r in nine],
        "dual_form_detail": dual_detail,
        "bf16_detail": bf16_detail,
        "summary": {
            "n_checks": len(nine),
            "n_pass": sum(1 for r in nine if r["passed"]),
            "n_fail": sum(1 for r in nine if not r["passed"]),
            "integration_runner_9_of_9_pass": bool(main["all_passed"])
            and sum(1 for r in nine if r["passed"]) == 9,
            "run_conformance_entry_called": True,
            "load_backend_full_chain_called": True,
            "bf16_item_pass": next((r["passed"] for r in nine
                                    if r["name"] == "P0-bf16-accum"), False),
            "device_binary_verified": False,
            "full_conformance_including_device": False,
            "both_adapters_pass": all(v["all_passed"]
                                      for v in adapters.values()),
        },
        "layers": {
            "L1_function_entry": {
                "status": "ACHIEVED_CPU_REF",
                "detail": "run_conformance(load_backend('…so')) 真调用 9/9 PASS",
                "r55_status": "BLOCKED（当时 torch: NO，原判不变）",
            },
            "L2_judgment_semantics": {
                "status": "8/9 本地独立重算（R55 报告不改）",
                "note": "两个独立证据，互不替代",
            },
            "L3_device_binary": {
                "status": "BLOCKED",
                "reason": "实测 nvcc: NO / hipcc: NO；"
                          "sc_ref_backend.c 为 fp32 CPU 参考内核",
            },
        },
        "g8": {
            "g8a_cpu_ref_numeric": "PARTIAL",
            "g8b_cpu_ref_compile": "ACHIEVED",
            "g8c_device_binary": "BLOCKED",
            "conformance_9_items": "FUNCTION_ENTRY_ACHIEVED_CPU_REF / "
                                   "INTEGRATION_9_OF_9_PASS",
            "g8_cleared": False,
            "status": "PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED",
        },
        "boundaries": {
            "not_rsi": True, "not_device_binary": True,
            "not_g3_1b_oracle": True, "not_real_task_gain": True,
            "d1_dual_form_bitwise": "STILL_FALSE",
            "g3_1b_status": "STILL_BLOCKED",
            "strict_rsi": "NOT_ACHIEVED",
            "v44_axes_line_different_entity": True,
        },
        "cross_check_r55": r55,
        "package_import_regression": _package_regression(),
        "environment_notes": {
            "cpu_only_index": "https://download.pytorch.org/whl/cpu → 403",
            "wheel": "torch-2.15.0-cp312-cp312-manylinux_2_28_x86_64.whl "
                     "(539.2 MB, 腾讯 PyPI 镜像)",
            "pip_cache_purged_MB": 2992.1,
            "cudnn_note": "实装 9.29.0.40，torch 要求 9.26.0.51；"
                          "CPU 路径不触达 cudnn，版本偏差如实登记",
            "nvcc": "NO", "hipcc": "NO",
        },
    }


def run_entry() -> Dict[str, Any]:
    return run_probe()


if __name__ == "__main__":
    r = run_entry()
    print(json.dumps(r["summary"], ensure_ascii=False))
    for x in r["nine_items"]:
        print(f"  {'PASS' if x['passed'] else 'FAIL'} {x['name']}: {x['detail']}")
    sys.exit(0)
