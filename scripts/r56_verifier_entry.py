#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R56 独立验证器**子进程入口**：stdin witness → stdout 独立重算结论。

与 R55 验证器的**诚实差异**：本轮被验证对象就是 **torch 函数入口**，
因此本子进程**必须 import torch**（``torch_imported=true`` 是正确且必要的），
但仍**不加载** ``r56_l1_integration_probe`` / ``g8c_conformance_probe`` /
``validate_r56_l1`` 等被验证对象，不接收自报 verdict，
从原始 witness **独立真编译 → 命名空间旁路 → 真跑
``run_conformance(load_backend(...))``**。

    python3 scripts/r56_verifier_entry.py < witness.json
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "simplcore.g8c.l1.witness"
VERSION = 1
_KEYS = {"format", "version", "src", "cflags", "profile",
         "expected_checks", "expected_counts", "checksum"}
_REQUIRED_CFLAGS = {"-std=c99", "-O2", "-ffp-contract=off", "-fPIC", "-shared"}
_FORBIDDEN = ("confidence", "score", "verdict", "weight", "selector",
              "g8_cleared", "d1_repaired", "device_verified",
              "cuda_available", "run_conformance_called",
              "bf16_item_passed", "v44_implies_conformance",
              "bitwise_override", "safetensors", "self_attn", "passed")


def _sha(o: Any) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def _canon(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: d[k] for k in sorted(_KEYS - {"checksum"}) if k in d}


def _bypass():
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


def _recompute(w: Dict[str, Any]) -> Dict[str, Any]:
    src = ROOT / "simplcore/csrc" / w["src"]
    if not src.exists():
        raise FileNotFoundError("C 源不存在: " + w["src"])
    so = Path(tempfile.mkdtemp(prefix="sc_r56_")) / "libsc_ref.so"
    cmd = [os.environ.get("CC", "cc"), *w["cflags"], str(src), "-lm",
           "-o", str(so)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        raise RuntimeError("编译失败: " + r.stderr[:200])
    _bypass()
    import torch
    from simplcore.core.backend.backend_bridge import (
        load_backend, symbol_report)
    from simplcore.core.backend.conformance_runner import (
        run_conformance, TorchReferenceAdapter)
    sr = symbol_report(str(so))
    out: Dict[str, Any] = {
        "compile_ok": True,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": str(torch.empty(1).device),
        "has_bfloat16": hasattr(torch, "bfloat16"),
        "symbols_present": sr["symbols_present"],
        "symbols_required": sr["symbols_required"],
        "missing": sr["missing"],
        "abi_version": sr["abi_version"],
        "compatible": bool(sr["compatible"]),
    }
    for label, ad in (
        ("c_abi_backend", load_backend(str(so))),
        ("torch_reference", TorchReferenceAdapter()),
    ):
        rep = run_conformance(ad, **w["profile"])
        d = rep.as_dict()
        out[label] = {
            "all_passed": bool(d["all_passed"]),
            "checks": {x["name"]: bool(x["passed"]) for x in d["results"]},
            "n_pass": sum(1 for x in d["results"] if x["passed"]),
            "n_fail": sum(1 for x in d["results"] if not x["passed"]),
            "details": {x["name"]: x["detail"] for x in d["results"]},
        }
    main = out["c_abi_backend"]
    out.update({
        "checks": main["checks"],
        "n_pass": main["n_pass"], "n_fail": main["n_fail"],
        "integration_runner_9_of_9_pass": bool(main["all_passed"])
        and main["n_pass"] == 9,
        "run_conformance_entry_called": True,
        "load_backend_full_chain_called": True,
        "bf16_item_pass": bool(main["checks"].get("P0-bf16-accum")),
        "both_adapters_pass": bool(out["c_abi_backend"]["all_passed"]
                                   and out["torch_reference"]["all_passed"]),
        # 硬规则：CPU 参考层不是设备验收；G8 不销账；D1 仍不成立
        "device_binary_verified": False,
        "full_conformance_including_device": False,
        "g8": {"g8_cleared": False,
               "status": "PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED",
               "d1_dual_form_bitwise": False,
               "g8c_device_binary": "BLOCKED",
               "g3_1b_status": "STILL_BLOCKED",
               "conformance_9_items":
                   "FUNCTION_ENTRY_ACHIEVED_CPU_REF / INTEGRATION_9_OF_9_PASS"},
        "strict_rsi": "NOT_ACHIEVED",
    })
    return out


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
        f"含自报结论/销账/设备冒充字段 {hits}")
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
        and w["expected_checks"][0] == "P0-backend-conformance"
        and w["expected_checks"][4] == "P0-bf16-accum",
        "期望 9 项名异常")
    ec = w.get("expected_counts")
    chk("expected_counts_9_0", isinstance(ec, dict)
        and ec.get("n_pass") == 9 and ec.get("n_fail") == 0,
        "期望 9/0 计数异常")
    prof = w.get("profile")
    chk("profile_default", isinstance(prof, dict)
        and prof.get("length") == 4096 and prof.get("chunk") == 512
        and prof.get("seed") == 2026 and prof.get("batch") == 2
        and prof.get("dim") == 16 and prof.get("num_bases") == 8
        and prof.get("local_kernel") == 4,
        "必须是既有默认 profile（不是 R55 的 L=512 小规格）")

    rc = None
    if all(checks.values()):
        try:
            rc = _recompute(w)
        except Exception as e:                       # noqa: BLE001
            chk("recompute", False, f"独立重算异常 {type(e).__name__}: {e}")
    if rc is not None:
        chk("cpu_only_execution", rc["cuda_available"] is False
            and rc["device"] == "cpu" and rc["has_bfloat16"] is True,
            "必须是 CPU 执行（cuda_available=False）且 bfloat16 可用")
        chk("symbol_report_14_14_abi1", rc["symbols_present"] == 14
            and rc["symbols_required"] == 14 and not rc["missing"]
            and rc["abi_version"] == 1 and rc["compatible"] is True,
            "load_backend 完整链符号校验不符")
        chk("nine_of_nine_integration", rc["integration_runner_9_of_9_pass"]
            is True and rc["n_pass"] == 9 and rc["n_fail"] == 0
            and all(rc["checks"].values()), "9 项集成跑批未全通过")
        chk("bf16_item_truly_passed", rc["bf16_item_pass"] is True,
            "bf16 判据项必须真跑通过（不是 BLOCKED）")
        chk("both_adapters_pass", rc["both_adapters_pass"] is True,
            "c-abi 与 torch-reference 两条适配器须都通过")
        chk("entry_and_full_chain_called",
            rc["run_conformance_entry_called"] is True
            and rc["load_backend_full_chain_called"] is True,
            "必须真调函数入口与完整链")
        chk("not_device_not_cleared_not_rsi",
            rc["device_binary_verified"] is False
            and rc["full_conformance_including_device"] is False
            and rc["g8"]["g8_cleared"] is False
            and rc["g8"]["d1_dual_form_bitwise"] is False
            and rc["g8"]["g8c_device_binary"] == "BLOCKED"
            and rc["g8"]["g3_1b_status"] == "STILL_BLOCKED"
            and rc["strict_rsi"] == "NOT_ACHIEVED",
            "禁止把 CPU 参考层 9/9 说成设备验收 / G8 销账 / D1 修复（S25）")

    accepted = all(checks.values())
    return {"verdict": "ACCEPT" if accepted else "REJECT",
            "reasons": reasons, "checks": checks, "recomputed": rc,
            "isolated_process": True,
            "fingerprint": _sha({"checksum": w.get("checksum"),
                                 "recomputed": rc, "reasons": reasons})}


def _main() -> int:
    v = verify(json.loads(sys.stdin.read()))
    banned = ("r56_l1_integration_probe", "g8c_conformance_probe",
              "validate_r56_l1", "validate_g8c_conformance",
              "g8b_claim_audit", "g8_cpu_ref_probe",
              "self_backbone_oracle", "rsi_like_improver",
              "independent_verifier", "l3_improver")
    v["probe_module_loaded"] = any(b in k for k in sys.modules for b in banned)
    v["torch_imported"] = "torch" in sys.modules
    v["torch_required_for_this_verifier"] = True
    v["ctypes_used"] = "ctypes" in sys.modules
    print(json.dumps(v, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
