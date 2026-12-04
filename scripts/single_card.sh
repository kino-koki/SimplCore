#!/usr/bin/env bash
# 开机第一条命令：单卡、带死线、跑完放卡。
#
#   bash scripts/single_card.sh                      # 只体检（权重+显存账+卡是否空）
#   bash scripts/single_card.sh pull                 # 拉 core 四个权重（74.1 GB）
#   bash scripts/single_card.sh smoke                # 五个模型各摸一次，每个都有死线
#   bash scripts/single_card.sh run <分钟> -- <cmd>   # 任意命令套 guard
#
# 全程只露 0 号卡；不排队等卡（有人就退），到点收进程组。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export HIP_VISIBLE_DEVICES=0
export CUDA_VISIBLE_DEVICES=0
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export TOKENIZERS_PARALLELISM=false
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True

MODE=${1:-check}
shift || true

case "$MODE" in
  check)
    python3 tools/preflight.py --dest /root/models
    python3 tools/gpu_guard.py --check
    ;;
  pull)
    python3 modelzoo/pull_models.py --plan --tier core --xcheck
    python3 modelzoo/pull_models.py --tier core --xcheck \
      --report "runs/pull_core_$(date -u +%Y%m%dT%H%M%SZ).json"
    ;;
  smoke)
    python3 tools/gpu_guard.py --check || exit 2
    for k in qwen3.8-27b-fp8 aescode-8b gui-owl-1.5-4b sophon-realtime-4b; do
      python3 tools/gpu_guard.py --budget-min 8 -- \
        python3 scripts/model_smoke.py --key "$k" --dest /root/models \
        --json "runs/smoke_${k}.json"
    done
    ;;
  guard)
    python3 scripts/model_smoke.py --key sensenova-loop-9b --dest /root/models --dry
    ;;
  run)
    MIN=${1:-30}; shift || true
    [ "${1:-}" = "--" ] && shift
    python3 tools/gpu_guard.py --budget-min "$MIN" -- "$@"
    ;;
  *)
    echo "未知模式 $MODE（check / pull / smoke / run <分钟> -- <cmd>）" >&2
    exit 2
    ;;
esac

rc=$?
echo "[single_card] rc=$rc  记账：python3 tools/gpu_guard.py --ledger"
exit $rc
