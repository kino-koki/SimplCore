#!/usr/bin/env bash
# 编译零依赖 C99 索引核心为共享库。无 BLAS / torch / CUDA 依赖。
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
SRC="$ROOT/simplcore/csrc/hash_table_core.c"
OUT="$ROOT/simplcore/csrc/libhash_table_core.so"
cc -std=c99 -O3 -fPIC -shared -Wall -Wextra -o "$OUT" "$SRC" -lm
echo "built: $OUT"
