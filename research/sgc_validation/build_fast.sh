#!/usr/bin/env bash
# 一键重建 C++ 加速后端（无第三方依赖）。产物 libsgc_fast.so 属本地构建产物，
# 不进 git（平台相关，可由本脚本逐位重建），与 NAMING_POLICY「过程产物只留本地」一致。
set -euo pipefail
cd "$(dirname "$0")"
g++ -O3 -ffp-contract=off -fPIC -shared -o libsgc_fast.so sgc_fast.cpp
echo "built: $(pwd)/libsgc_fast.so"
