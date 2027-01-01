#!/usr/bin/env bash
# 统一档「不挑夹具」稳健性扫描：不同预算 / seq_len / 语料 / seed 数。
# 含 96k 转折档（定位 64k→96k 之间的反超，排除语料耗尽假设）。
# 全部串行 + OMP=2，避免线程超订导致的口径漂移。
set -uo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

BASE=(--preset small --baseline transformer --mode equal_token --seq-len 128
      --sc-override mixer=sgc --sc-override sgc_init_mode=linear
      --sc-override sgc_kernel_norm=analytic_l2
      --sc-override sgc_u_trapezoid=true --sc-override sgc_u_phase=true
      --sc-override sgc_u_mimo_rank=4 --param-align)

run() {  # name, extra args...
    local name="$1"; shift
    echo "===== $name ====="
    python -m simplcore.core.eval.equal_budget "${BASE[@]}" "$@" \
        --out "runs/rob_${name}.json" 2>&1 | grep -vE "RuntimeWarning|^<frozen" | tail -10
}

run budget32k   --tokens 32000  --corpus data/processed/demo    --sc-override vocab_size=64 --seeds 1234 1235 1236
run budget96k   --tokens 96000  --corpus data/processed/demo    --sc-override vocab_size=64 --seeds 1234 1235 1236
run budget128k  --tokens 128000 --corpus data/processed/demo    --sc-override vocab_size=64 --seeds 1234 1235 1236
run seq256      --tokens 64000  --corpus data/processed/demo256 --sc-override vocab_size=64 --seeds 1234 1235 1236
run paper       --tokens 64000  --corpus data/processed/paper   --sc-override vocab_size=91 --seeds 1234 1235 1236
run seeds5      --tokens 64000  --corpus data/processed/demo    --sc-override vocab_size=64 --seeds 1234 1235 1236 1237 1238
echo "===== DONE ====="
