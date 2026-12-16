#!/usr/bin/env bash
# 反例攻坚复现入口：单一共同 lr=0.0001 + sgc_h_unified 合并模块，
# 四个档全部跑 3-seed 合格报告（诊断与限定见 docs/FIX_GAIN.md）。
#
# 前置：语料需已打包（demo / paper），paper 档用
#   bash scripts/prepare_paper_corpus.sh
# 全部串行 + OMP=2，避免线程超订导致的口径漂移。
set -uo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

BASE=(--preset small --baseline transformer --mode equal_token
      --seq-len 128 --param-align --lr 0.0001 --seeds 1234 1235 1236
      --sc-override mixer=sgc-h --sc-override sgc_h_unified=true
      --sc-override sgc_h_unified_inject=0.5
      --sc-override sgc_init_mode=linear --sc-override sgc_kernel_norm=analytic_l2)

run() {  # name, extra args...
    local name="$1"; shift
    echo "===== $name ====="
    python -m simplcore.core.eval.equal_budget "${BASE[@]}" "$@" \
        --out "runs/unified_${name}.json" 2>&1 \
        | grep -vE "RuntimeWarning|^<frozen" \
        | grep -E "mean logloss diff|gate |unqualified|report:" | tail -9
}

run budget128k --tokens 128000 --corpus data/processed/demo  --sc-override vocab_size=64
run budget96k  --tokens 96000  --corpus data/processed/demo  --sc-override vocab_size=64
run budget64k  --tokens 64000  --corpus data/processed/demo  --sc-override vocab_size=64
run paper      --tokens 64000  --corpus data/processed/paper --sc-override vocab_size=91
echo "===== DONE ====="
