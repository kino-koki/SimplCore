#!/usr/bin/env bash
# SimplCore 设备后端构建入口 —— 不绑定任何具体加速卡型号。
# 用法: BACKEND=cpu|cuda|hip [SC_DEVICE_ARCH=...] bash scripts/build_backend.sh
set -euo pipefail
BACKEND="${BACKEND:-cpu}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${SC_BUILD_OUT:-$ROOT/build/backend}"
mkdir -p "$OUT"

case "$BACKEND" in
  cpu)
    echo "[cpu] 编译 fp32 CPU 参考后端（数值 oracle）"
    "${CC:-cc}" -std=c99 -O2 -fPIC -shared \
      "$ROOT/simplcore/csrc/sc_ref_backend.c" -o "$OUT/libsc_ref.so"
    ;;
  cuda|hip)
    # arch 由构建机工具链探测或显式 SC_DEVICE_ARCH 给出，脚本不写死型号。
    echo "[$BACKEND] 由 PyTorch C++ 扩展构建；设备源码: simplcore/csrc/*_device.cpp"
    echo "[$BACKEND] 编译器: $([ "$BACKEND" = cuda ] && echo nvcc || echo hipcc)"
    echo "[$BACKEND] 前置: 安装对应工具链后运行 python -m simplcore.core.backend_contract"
    echo "[$BACKEND] 本脚本不代替编译；设备二进制须在目标机验收（见 docs/BACKEND_PORTABILITY.md）"
    ;;
  *) echo "unknown BACKEND=$BACKEND (cpu|cuda|hip)" >&2; exit 2 ;;
esac
echo "[done] $BACKEND -> $OUT"
