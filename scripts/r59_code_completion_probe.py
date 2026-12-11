#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R59 线 A：把「一切代码上的」缺口闭合到目标机入口。

契约见 ``docs/R59_CODE_COMPLETION_AND_MIGRATION_SELFEVOL_COMPAT_CONTRACT.md`` §1。

三件事
------
1. **B4 断裂登记 + 旁路**：调用 ``r59_compat_loader``，
   57/57 旧平铺别名自动注册，不改既有源码。
2. **可执行目标机构建脚本**：从 ``docs/R58_TARGET_HANDOFF.json``
   生成 ``scripts/r59_target_build.sh``（cuda/hip 双模式），
   本机 ``bash -n`` 语法检查 + 静态断言（不执行编译）。
3. **★★ CPU .so 预演 ``--so`` 分支**：真编译 fp32 CPU 参考后端，
   喂给 ``r57_l3_device_runner.py --so``，真跑 14/14 ABI +
   ``load_backend`` + 9/9 conformance + R56 对齐，
   结果必须是 ``PARTIAL + D1``（不假报 DEVICE_VERIFIED）。

输出 ``docs/R59_CODE_COMPLETION.json``。
★ 交接 READY / 脚本可执行 / 接线已验 ≠ 设备二进制已编译（S31）。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "simplcore.r59.code.completion"
VERSION = 1
HANDOFF_JSON = ROOT / "docs/R58_TARGET_HANDOFF.json"
OUT_SCRIPT = ROOT / "scripts/r59_target_build.sh"
OUT_JSON = ROOT / "docs/R59_CODE_COMPLETION.json"
CSRC = ROOT / "simplcore/csrc/sc_ref_backend.c"
RUNNER = ROOT / "scripts/r57_l3_device_runner.py"

# 生成的目标机脚本静态必备片段（bash -n 之外的语义断言）
REQUIRED_FRAGMENTS = (
    "set -euo pipefail", "SC_DEVICE_SRC_DIR", "SC_DEVICE_ARCH",
    "mixer_stream_device.cu", "srf_stream_device.cu",
    "sc_sc_block_reduce", "sc_block_reduce",
    "-shared", "libsc_device.so", "cuobjdump", "hipobjdump",
    "symbol_report", "r57_l3_device_runner.py\" --so",
    "PATCHES_APPLIED", "SKIPPED_ON_HOST",
)

__all__ = ["FORMAT", "VERSION", "REQUIRED_FRAGMENTS", "sha",
           "build_target_script", "static_checks", "cpu_so_rehearsal",
           "run"]


def sha(o: Any) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def _loader():
    p = ROOT / "scripts/r59_compat_loader.py"
    sp = importlib.util.spec_from_file_location("r59_compat_loader", p)
    m = importlib.util.module_from_spec(sp)
    sys.modules[sp.name] = m
    sp.loader.exec_module(m)
    return m


SCRIPT = r'''#!/usr/bin/env bash
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# R59：目标机 L3-b 一键构建入口（由 docs/R58_TARGET_HANDOFF.json 生成）。
# 用法（**仅在有 nvcc / hipcc 与可见 GPU 的目标机执行**）：
#   bash scripts/r59_target_build.sh cuda
#   bash scripts/r59_target_build.sh hip
# 本机无设备工具链时请直接退出；本脚本不假装编译成功（SKIPPED_ON_HOST）。
set -euo pipefail
MODE="${1:-}"
if [[ "$MODE" != "cuda" && "$MODE" != "hip" ]]; then
  echo "usage: $0 <cuda|hip>" >&2; exit 2
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${SC_BUILD_OUT:-$ROOT/build/device}"
SRC="${SC_DEVICE_SRC_DIR:-$OUT/src}"
mkdir -p "$SRC" "$OUT"
echo "[r59] MODE=$MODE ROOT=$ROOT SRC=$SRC"

# ---- 0. 工具链守卫：缺编译器就明确 SKIPPED_ON_HOST，不假跑 -------------
if [[ "$MODE" == "cuda" ]]; then BIN=nvcc; else BIN=hipcc; fi
if ! command -v "$BIN" >/dev/null 2>&1; then
  echo "[r59] $BIN 不在 PATH。STATUS=SKIPPED_ON_HOST（设备编译在目标机完成）"
  exit 0
fi

# ---- 1. 复制源码到独立目录，补丁只作用于副本，绝不写回仓库 -------------
cp "$ROOT"/simplcore/csrc/*.h "$SRC"/
cp "$ROOT"/simplcore/csrc/mixer_stream_device.cu "$SRC"/
cp "$ROOT"/simplcore/csrc/srf_stream_device.cu "$SRC"/
python3 - "$SRC" <<'PYPATCH'
import sys
from pathlib import Path
src = Path(sys.argv[1])
old, new = "sc_sc_block_reduce", "sc_block_reduce"
total = 0
for name in ("mixer_stream_device.cu", "srf_stream_device.cu"):
    p = src / name
    t = p.read_text(encoding="utf-8")
    n = t.count(old)
    if n != 1:
        raise SystemExit(f"expected exactly 1 {old} in {name}, got {n}")
    p.write_text(t.replace(old, new), encoding="utf-8")
    total += n
print(f"PATCHES_APPLIED={total} (仅副本，仓库源码未改)")
PYPATCH
echo "PATCHES_APPLIED=2"

# ---- 2. 编译两个设备内核 ------------------------------------------------
TORCH_INC="$(python3 -c 'import torch;print(torch.utils.cpp_extension.include_paths()[0])')"
if [[ "$MODE" == "cuda" ]]; then
  ARCH="${SC_DEVICE_ARCH:-native}"
  echo "[r59] nvcc -arch=$ARCH"
  nvcc -O3 -arch="$ARCH" -DMIXER_STREAM_BUILD_DEVICE \
       -I"$TORCH_INC" -I"$SRC" \
       -c "$SRC/mixer_stream_device.cu" -o "$OUT/mixer_stream_device.o"
  nvcc -O3 -arch="$ARCH" -DMIXER_STREAM_BUILD_DEVICE \
       -I"$TORCH_INC" -I"$SRC" \
       -c "$SRC/srf_stream_device.cu" -o "$OUT/srf_stream_device.o"
  nvcc -shared "$OUT/mixer_stream_device.o" "$OUT/srf_stream_device.o" \
       -o "$OUT/libsc_device.so"
  echo "[r59] PTX 核验:"
  cuobjdump --dump-ptx "$OUT/libsc_device.so" | head -40 || true
else
  ARCH="${SC_DEVICE_ARCH:-gfx936}"
  DTK="${DTK_HOME:-/opt/dtk}"
  echo "[r59] hipcc --offload-arch=$ARCH DTK=$DTK"
  echo "[r59] 注：DTK 路径通常是 /opt/dtk 而非社区 ROCm 的 /opt/rocm；"
  echo "[r59]     DCU 在 DTK torch fork 里以 device.type=='cuda' 暴露；"
  echo "[r59]     kernel 按 device_runtime.h 的运行时 warpSize 自适应 64 宽 wavefront"
  hipcc -O3 --offload-arch="$ARCH" -DMIXER_STREAM_BUILD_DEVICE \
        -I"$DTK/include" -I"$TORCH_INC" -I"$SRC" \
        -c "$SRC/mixer_stream_device.cu" -o "$OUT/mixer_stream_device.o"
  hipcc -O3 --offload-arch="$ARCH" -DMIXER_STREAM_BUILD_DEVICE \
        -I"$DTK/include" -I"$TORCH_INC" -I"$SRC" \
        -c "$SRC/srf_stream_device.cu" -o "$OUT/srf_stream_device.o"
  hipcc -shared "$OUT/mixer_stream_device.o" "$OUT/srf_stream_device.o" \
        -o "$OUT/libsc_device.so"
  echo "[r59] HSACO 核验:"
  hipobjdump --dump-elf "$OUT/libsc_device.so" | head -40 || true
fi

# ---- 3. ABI 符号 + 设备内核上重跑 9 项 + 与 R56 CPU 参考层对齐 ---------
python3 -c "from simplcore.core.backend.backend_bridge import symbol_report; \
print(symbol_report('$OUT/libsc_device.so'))"
python3 "$ROOT/scripts/r57_l3_device_runner.py" --so "$OUT/libsc_device.so"
echo "[r59] done: $OUT/libsc_device.so"
'''


def build_target_script() -> Dict[str, Any]:
    """从交接 JSON 取补丁/命令事实，生成可执行脚本（本机不执行编译）。"""
    ho = json.loads(HANDOFF_JSON.read_text(encoding="utf-8"))
    OUT_SCRIPT.write_text(SCRIPT, encoding="utf-8")
    return {
        "path": str(OUT_SCRIPT.relative_to(ROOT)),
        "bytes": OUT_SCRIPT.stat().st_size,
        "mode_from_handoff": ho["status"],
        "n_patches_in_handoff": len(ho["patches"]),
        "cuda_lines_in_handoff": len(ho["BUILD_CUDA"]),
        "hip_lines_in_handoff": len(ho["BUILD_HIP_DCU"]),
        "r56_reference_n": ho["r56_reference"]["n"],
        "note": "脚本由 R58 交接事实生成；本机只做 bash -n 与静态断言，"
                "不执行 nvcc/hipcc（SKIPPED_ON_HOST 守卫在脚本内）",
    }


def static_checks() -> Dict[str, Any]:
    """bash -n 语法检查 + 片段静态断言。"""
    t = OUT_SCRIPT.read_text(encoding="utf-8")
    syn = subprocess.run(["bash", "-n", str(OUT_SCRIPT)],
                         capture_output=True, text=True, timeout=60)
    frags = {k: (k in t) for k in REQUIRED_FRAGMENTS}
    return {"bash_n_returncode": syn.returncode,
            "bash_n_stderr": syn.stderr.strip()[:200],
            "syntax_ok": syn.returncode == 0,
            "fragments": frags,
            "n_fragments": len(frags),
            "n_present": sum(frags.values()),
            "all_present": all(frags.values()),
            "patch_applied_to_copy_only": "cp \"$ROOT\"/simplcore/csrc" in t
            and "PYPATCH" in t
            and "仓库源码未改" in t,
            "no_repo_writeback": (lambda seg: (
                "p.write_text" in seg and "src / name" in seg
                and "$ROOT" not in seg))(t.split("<<'PYPATCH'")[1]
                                         .split("PYPATCH")[0]
                                         if "<<'PYPATCH'" in t else "")}


def cpu_so_rehearsal() -> Dict[str, Any]:
    """★★ 真编译 CPU .so + 真跑 runner --so 分支（目标机接线代码验证）。"""
    tmp = Path(tempfile.mkdtemp(prefix="sc_r59_so_"))
    so = tmp / "libsc_ref.so"
    cc = shutil.which("cc") or "cc"
    c = subprocess.run(
        [cc, "-std=c99", "-O2", "-ffp-contract=off", "-fPIC", "-shared",
         str(CSRC), "-lm", "-o", str(so)],
        capture_output=True, text=True, timeout=180)
    if c.returncode != 0:
        return {"ok": False, "compile_stderr": c.stderr[:200]}
    r = subprocess.run([sys.executable, str(RUNNER), "--so", str(so)],
                       capture_output=True, text=True, cwd=str(ROOT),
                       timeout=300)
    try:
        d = json.loads(r.stdout.strip())
    except Exception:
        return {"ok": False, "runner_stderr": r.stderr[:200]}
    sr = d.get("symbol_report", {}) or {}
    nine = d.get("nine_items_on_device", {}) or {}
    return {
        "ok": True,
        "cpu_so_bytes": so.stat().st_size,
        "cc_flags": ["-std=c99", "-O2", "-ffp-contract=off",
                     "-fPIC", "-shared"],
        "runner_mode": d.get("mode"),
        "runner_verdict": d.get("verdict"),
        "runner_l3b_status": d.get("l3b_status"),
        "symbol_report": {k: sr.get(k) for k in (
            "symbols_present", "symbols_required", "compatible",
            "abi_version")},
        "adapter": d.get("adapter"),
        "run_conformance_called": d.get("run_conformance_called"),
        "n_pass": d.get("n_pass"), "n_fail": d.get("n_fail"),
        "aligned_with_r56": d.get("aligned_with_r56"),
        "nine_items": nine,
        "nine_all_true": bool(nine) and len(nine) == 9
        and all(nine.values()),
        "blockers": [b.get("id") for b in d.get("blockers", [])],
        "device_binary_verified": d.get("device_binary_verified"),
        "ptx_hsaco_present": d.get("ptx_hsaco_present"),
        "g8_cleared": d.get("g8_cleared"),
        "strict_rsi": d.get("strict_rsi"),
        "honest_partial": (d.get("verdict") == "PARTIAL"
                           and d.get("device_binary_verified") is False
                           and d.get("ptx_hsaco_present") is False
                           and "D1" in [b.get("id") for b in
                                        d.get("blockers", [])]),
        "note": "CPU 参考 .so 不是设备二进制；本预演只验证目标机接线代码路径，"
                "不产出 PTX/HSACO（S31）",
    }


def run() -> Dict[str, Any]:
    L = _loader()
    b4 = L.detect_b4()
    inst = L.install()
    gen = build_target_script()
    st = static_checks()
    rh = cpu_so_rehearsal()
    env = {"nvcc": shutil.which("nvcc"), "hipcc": shutil.which("hipcc"),
           "cc": shutil.which("cc"), "gxx": shutil.which("g++")}
    result = {
        "format": FORMAT, "version": VERSION,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "env": env,
        "b4_import_break": b4,
        "compat_loader": {k: v for k, v in inst.items() if k != "aliases"},
        "target_build_script": gen,
        "script_static_checks": st,
        "so_branch_cpu_rehearsal": rh,
        "summary": {
            "b4_status": "BYPASS_PROVIDED_NOT_FIXED",
            "compat_loader_aliases": f"{inst['n_ok']}/{inst['n_total']}",
            "target_build_script_ready": bool(st["syntax_ok"]
                                              and st["all_present"]),
            "so_branch_rehearsed": bool(rh.get("ok")),
            "so_branch_9_of_9": bool(rh.get("nine_all_true")),
            "so_branch_honest_partial": bool(rh.get("honest_partial")),
            "l3b_status": "BLOCKED",
            "device_binary_verified": False,
            "ptx_hsaco_present": False,
            "g8_cleared": False,
            "strict_rsi": "NOT_ACHIEVED",
            "s31_boundary_held": True,
        },
        "boundaries": {
            "cpu_so_not_device": True,
            "script_not_executed_locally": True,
            "repo_source_unchanged": True,
            "not_rsi": True,
        },
    }
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    return result


if __name__ == "__main__":
    r = run()
    print(json.dumps(r["summary"], ensure_ascii=False))
    print("  bash -n:", r["script_static_checks"]["syntax_ok"],
          "| fragments:", r["script_static_checks"]["n_present"],
          "/", r["script_static_checks"]["n_fragments"])
    if r["so_branch_cpu_rehearsal"].get("ok"):
        x = r["so_branch_cpu_rehearsal"]
        print("  --so:", x["runner_verdict"], "| 9项", x["n_pass"],
              "/", x["n_pass"] + x["n_fail"],
              "| blockers", x["blockers"])
    sys.exit(0)
