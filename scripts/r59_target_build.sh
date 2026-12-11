#!/usr/bin/env bash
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
