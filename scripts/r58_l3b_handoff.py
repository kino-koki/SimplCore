#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R58 线 A：L3-b **目标机一键交接包**（本机真 BLOCKED，不改仓库源码）。

契约见 ``docs/R58_TARGET_HANDOFF_AND_RSI_CONTRACT.md`` §1。

做了什么
--------
* 从两个真实 ``*_device.cu`` 抽取 ``sc_sc_block_reduce`` 调用行（各 1 处），
  生成 **unpatched / patched** 两个最小 C++ 翻译单元，用 ``g++ -fsyntax-only``
  **真编译**：前者必须失败（未定义标识符），后者必须成功。
  → 补丁有效性有**编译级证据**（符号级，不是整个 .cu 可编译，S26 不破）。
* 输出 ``docs/R58_TARGET_HANDOFF.json``：精确补丁 + nvcc/hipcc 双路径完整命令
  + 核验步骤 + 与 R56 CPU 参考层 9/9 的对齐要求 + 本机预期 BLOCKED。

★ 仓库源码一行不改（append-only，R57 V23 的「2 处笔误只登记不修」保持成立）。
  补丁只写进交接副本说明，目标机在独立临时目录应用，绝不写回仓库。
★ 交接 READY ≠ 设备已编译 ≠ PTX/HSACO 已产出 ≠ L3-b 达成（S28）。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "simplcore.r58.l3b.handoff"
VERSION = 1

CU_FILES = ("simplcore/csrc/mixer_stream_device.cu",
            "simplcore/csrc/srf_stream_device.cu")
BUILD_SCRIPT = "scripts/build_backend.sh"
R56_REPORT = "docs/G8C_L1_INTEGRATION_VALIDATION.json"
R57_RUNNER = "scripts/r57_l3_device_runner.py"

OLD = "sc_sc_block_reduce"
NEW = "sc_block_reduce"
CFLAGS = ("-std=c++11", "-O2", "-ffp-contract=off", "-fsyntax-only")
CALL_RE = re.compile(r"^\s*float\s+ss\s*=\s*sc_sc_block_reduce\s*\([^;]*\);\s*$")

__all__ = ["FORMAT", "VERSION", "CU_FILES", "OLD", "NEW", "CFLAGS",
           "sha", "extract_calls", "compile_pair", "build_handoff", "run"]


def sha(o: Any) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def extract_calls() -> Dict[str, Any]:
    """从真实 .cu 抽取调用行：不是自造示例。"""
    out = []
    for f in CU_FILES:
        t = (ROOT / f).read_text(encoding="utf-8")
        lines = t.splitlines()
        hits = [(i + 1, l.strip()) for i, l in enumerate(lines)
                if CALL_RE.match(l)]
        out.append({"file": f, "n_hits": len(hits),
                    "hits": [{"line": n, "text": s} for n, s in hits],
                    "total_old_in_file": t.count(OLD),
                    "total_new_in_file": t.count(NEW)})
    return {"per_file": out, "n_files": len(out),
            "n_calls": sum(x["n_hits"] for x in out),
            "all_single_hit": all(x["n_hits"] == 1 for x in out)}


def _unit(call_line: str, patched: bool) -> str:
    line = call_line if not patched else call_line.replace(OLD, NEW)
    return f'''// R58 符号级补丁验证单元（贴入真实 .cu 抽取到的调用行）
#include "device_runtime.h"
#include <cstdio>
static float probe_symbol(void) {{
    float ss_part = 1.0f;
    float warp_buf[SC_MAX_WARPS_PER_BLOCK];
    for (int i = 0; i < SC_MAX_WARPS_PER_BLOCK; ++i) warp_buf[i] = 0.0f;
    {line}
    return ss;
}}
int main() {{ std::printf("%.9g\\n", (double)probe_symbol()); return 0; }}
'''


def compile_pair(calls: Dict[str, Any]) -> Dict[str, Any]:
    """g++ 真编译：unpatched 必须 FAIL，patched 必须 PASS。"""
    inc = ROOT / "simplcore/csrc"
    rows = []
    tmp = Path(tempfile.mkdtemp(prefix="sc_r58_patch_"))
    for entry in calls["per_file"]:
        for h in entry["hits"]:
            line = h["text"]
            res = {}
            for tag, patched in (("unpatched", False), ("patched", True)):
                cpp = tmp / f"{Path(entry['file']).stem}_{h['line']}_{tag}.cpp"
                cpp.write_text(_unit(line, patched), encoding="utf-8")
                cmd = [os.environ.get("CXX", "g++"), *CFLAGS,
                       f"-I{inc}", str(cpp)]
                r = subprocess.run(cmd, capture_output=True, text=True,
                                   timeout=180)
                res[tag] = {"returncode": r.returncode,
                            "stderr": r.stderr.strip()[:300],
                            "contains_old": OLD in r.stderr,
                            "cmd_flags": list(CFLAGS)}
            rows.append({"file": entry["file"], "line": h["line"],
                         "source_line": line,
                         "unpatched": res["unpatched"],
                         "patched": res["patched"]})
    ok = bool(rows) and all(
        r["unpatched"]["returncode"] != 0
        and r["unpatched"]["contains_old"]
        and r["patched"]["returncode"] == 0 for r in rows)
    return {"rows": rows, "n_pairs": len(rows),
            "unpatched_fails_and_patched_passes": ok,
            "compiler": os.environ.get("CXX", "g++"),
            "flags": list(CFLAGS),
            "scope": "符号级补丁有效性验证；不是整个 .cu 可编译 "
                     "（.cu 含 torch:: / __global__ / <<<>>> / __shared__，"
                     "须 torch/extension.h + nvcc/hipcc，S26 不破）"}


def _r56_nine() -> Dict[str, Any]:
    p = ROOT / R56_REPORT
    if not p.is_file():
        return {"available": False}
    d = json.loads(p.read_text(encoding="utf-8"))
    nine = d.get("nine_items", [])
    return {"available": True, "n": len(nine),
            "names": [x["name"] for x in nine],
            "all_pass": d["summary"]["all_pass"],
            "scope": d["summary"]["scope"][:110]}


def build_handoff(calls: Dict[str, Any], cp: Dict[str, Any]) -> Dict[str, Any]:
    """结构化交接：补丁 + 双路径命令 + 核验步骤 + 本机 BLOCKED。"""
    patches = []
    for e in calls["per_file"]:
        for h in e["hits"]:
            patches.append({
                "file": e["file"], "line": h["line"],
                "old": OLD, "new": NEW,
                "old_line": h["text"],
                "new_line": h["text"].replace(OLD, NEW),
                "expected_hits": 1,
            })
    patches.append({
        "file": BUILD_SCRIPT, "kind": "PRINTED_FILENAME_ONLY",
        "old": "{mixer,srf}_stream_device.cpp",
        "new": "{mixer,srf}_stream_device.cu",
        "expected_hits": 1,
        "note": "仅 cuda|hip 分支的 echo 打印；L44/L47 已是 .cu。"
                "交接包内命令全部使用 .cu，不依赖该打印。",
    })
    torch_inc = "$(python -c 'import torch;print(torch.utils.cpp_extension.include_paths()[0])')"
    cuda = [
        "export SC_BACKEND=cuda",
        "export SC_DEVICE_ARCH=${SC_DEVICE_ARCH:-native}",
        f"mkdir -p $SC_DEVICE_SRC_DIR && cp simplcore/csrc/*.h simplcore/csrc/*_device.cu $SC_DEVICE_SRC_DIR/",
        "# 在 $SC_DEVICE_SRC_DIR 内应用 PATCHES（不写回仓库）",
        f"nvcc -O3 -arch=$SC_DEVICE_ARCH -DMIXER_STREAM_BUILD_DEVICE -I{torch_inc} \\",
        "     -I$SC_DEVICE_SRC_DIR -c $SC_DEVICE_SRC_DIR/mixer_stream_device.cu -o mixer_stream_device.o",
        f"nvcc -O3 -arch=$SC_DEVICE_ARCH -DMIXER_STREAM_BUILD_DEVICE -I{torch_inc} \\",
        "     -I$SC_DEVICE_SRC_DIR -c $SC_DEVICE_SRC_DIR/srf_stream_device.cu -o srf_stream_device.o",
        "nvcc -shared mixer_stream_device.o srf_stream_device.o -o libsc_device.so",
        "cuobjdump --dump-ptx libsc_device.so | head -40   # PTX 核验",
    ]
    hip = [
        "export SC_BACKEND=hip",
        "export SC_DEVICE_ARCH=${SC_DEVICE_ARCH:-gfx936}",
        "# DTK 路径通常是 /opt/dtk，不是社区 ROCm 的 /opt/rocm",
        "# DCU 在 DTK 的 torch fork 里以 device.type==\"cuda\" 暴露；",
        "# kernel 用 device_runtime.h 的运行时 warpSize 自适应（64 宽 wavefront）",
        f"hipcc -O3 --offload-arch=$SC_DEVICE_ARCH -DMIXER_STREAM_BUILD_DEVICE \\",
        f"      -I/opt/dtk/include -I{torch_inc} -I$SC_DEVICE_SRC_DIR \\",
        "      -c $SC_DEVICE_SRC_DIR/mixer_stream_device.cu -o mixer_stream_device.o",
        f"hipcc -O3 --offload-arch=$SC_DEVICE_ARCH -DMIXER_STREAM_BUILD_DEVICE \\",
        f"      -I/opt/dtk/include -I{torch_inc} -I$SC_DEVICE_SRC_DIR \\",
        "      -c $SC_DEVICE_SRC_DIR/srf_stream_device.cu -o srf_stream_device.o",
        "hipcc -shared mixer_stream_device.o srf_stream_device.o -o libsc_device.so",
        "hipobjdump --dump-elf libsc_device.so | head -40   # HSACO 核验",
    ]
    verify = [
        "python -c \"from simplcore.core.backend.backend_bridge import symbol_report;"
        "print(symbol_report('libsc_device.so'))\"   # 14/14 + ABI v1",
        f"python {R57_RUNNER} --so libsc_device.so"
        "   # 设备内核上重跑 9 项 + PTX/HSACO 核验 + 与 R56 对齐",
        "python -m simplcore.core.backend_contract   # 16-op 契约不变",
    ]
    return {
        "format": FORMAT, "version": VERSION,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "status": "READY_FOR_TARGET_MACHINE",
        "repo_source_unchanged": True,
        "patches": patches,
        "n_source_blockers_in_repo": 2,
        "n_source_blockers_in_handoff": 0,
        "patch_compile_verified": cp["unpatched_fails_and_patched_passes"],
        "patch_evidence": {"n_pairs": cp["n_pairs"],
                           "scope": cp["scope"], "flags": cp["flags"]},
        "BUILD_CUDA": cuda, "BUILD_HIP_DCU": hip, "VERIFY_STEPS": verify,
        "r56_reference": _r56_nine(),
        "expected_local_verdict": {
            "verdict": "BLOCKED", "l3b_status": "BLOCKED",
            "device_binary_verified": False,
            "ptx_hsaco_present": False,
            "nine_items_on_device": "NOT_RUN",
            "run_conformance_called": False,
            "g8_cleared": False, "strict_rsi": "NOT_ACHIEVED",
        },
        "blockers_remaining_on_target_machine": [
            {"id": "E1", "kind": "TOOLCHAIN", "detail": "nvcc 或 hipcc"},
            {"id": "E2", "kind": "DEVICE_SO", "detail": "链接产出的设备 .so"},
            {"id": "E3", "kind": "PTX_HSACO", "detail": "PTX / HSACO 段核验"},
            {"id": "E4", "kind": "CUDA_DEVICE",
             "detail": "torch.cuda.is_available() / DCU 可见"},
        ],
        "boundary": "交接 READY 不等于设备已编译 / PTX/HSACO 已产出 / "
                    "L3-b 已达成 / G8 已销账（S28）",
    }


def run() -> Dict[str, Any]:
    calls = extract_calls()
    cp = compile_pair(calls)
    handoff = build_handoff(calls, cp)
    out = ROOT / "docs/R58_TARGET_HANDOFF.json"
    out.write_text(json.dumps(handoff, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    env = {"nvcc": shutil.which("nvcc"), "hipcc": shutil.which("hipcc"),
           "gxx": shutil.which("g++")}
    try:
        import torch as _t
        env["torch"] = _t.__version__
        env["cuda_available"] = bool(_t.cuda.is_available())
    except Exception:
        env["torch"] = None
        env["cuda_available"] = False
    return {
        "format": FORMAT, "version": VERSION,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "env": env, "calls": calls, "compile_pair": cp,
        "handoff": handoff,
        "summary": {
            "source_blockers_in_repo": 2,
            "repo_source_unchanged": True,
            "patches_compile_verified": cp["unpatched_fails_and_patched_passes"],
            "handoff_ready": handoff["status"] == "READY_FOR_TARGET_MACHINE"
            and cp["unpatched_fails_and_patched_passes"]
            and calls["all_single_hit"],
            "source_blockers_in_handoff": 0,
            "l3b_status": "BLOCKED",
            "device_binary_verified": False,
            "ptx_hsaco_present": False,
            "nine_items_on_device": "NOT_RUN",
            "g8_cleared": False,
            "strict_rsi": "NOT_ACHIEVED",
            "s28_boundary_held": True,
        },
    }


if __name__ == "__main__":
    r = run()
    print(json.dumps(r["summary"], ensure_ascii=False))
    for x in r["compile_pair"]["rows"]:
        print(f"  {Path(x['file']).name}:{x['line']} "
              f"unpatched_rc={x['unpatched']['returncode']} "
              f"patched_rc={x['patched']['returncode']}")
    sys.exit(0)
