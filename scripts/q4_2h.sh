#!/usr/bin/env bash
# Qwen4-35B-A3B → SGC 单卡迁移，2 小时硬预算。一条命令跑完七步：
#
#   bash scripts/q4_2h.sh              # 全跑（没有权重就先下）
#   bash scripts/q4_2h.sh probe        # 只做结构对账
#   bash scripts/q4_2h.sh from=fit     # 从某步开始（断了接上）
#
# 每一步都套 gpu_guard（卡不空就退、到点收进程组、跑完记账），
# 累计超 120 分钟由 qwen4_migrate 自己停手。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export HIP_VISIBLE_DEVICES=0
export CUDA_VISIBLE_DEVICES=0
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

WEIGHTS=${Q4_WEIGHTS:-/root/models/qwen4-35b-a3b-fp8}
OUT=${Q4_OUT:-/root/models/qwen4-35b-a3b-sgc}
FROM=${1:-all}
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p runs
LOG="runs/q4_${STAMP}.log"
exec > >(tee -a "$LOG") 2>&1

echo "[q4] $STAMP weights=$WEIGHTS out=$OUT from=$FROM"
python3 tools/gpu_guard.py --check || {
  echo "[q4] 卡不空，先 --reap 清残留：python3 tools/gpu_guard.py --reap --older-than 15"
  exit 2
}

# 0) 结构对账（不占卡，纯配置）
python3 migration/qwen4_probe.py --out runs/qwen4_plan.json || exit 3

# 0b) 权重在不在
if [ ! -d "$WEIGHTS" ]; then
  echo "[q4] 没有权重，先拉 FP8（60.2 GB）"
  python3 modelzoo/pull_models.py --only qwen4-35b-a3b-fp8 --xcheck \
    --report "runs/pull_q4_${STAMP}.json" || exit 4
fi

case "$FROM" in
  probe) exit 0 ;;
  *) ;;
esac

# 1-5) 捕获 → 视觉塔 → 拟合 → 装配 → 验收，每步独立死线
guard () { local min=$1; shift; python3 tools/gpu_guard.py --budget-min "$min" -- "$@"; }

guard 25 python3 migration/qwen4_migrate.py capture \
  --weights "$WEIGHTS" --out "$OUT" --tokens 512 --batches 1 || exit 5

guard 15 python3 migration/qwen4_migrate.py vision \
  --weights "$WEIGHTS" --out "$OUT" --tokens 256 || exit 6

guard 10 python3 migration/qwen4_migrate.py fit --out "$OUT" --rank 64 --taps 24 || exit 7

python3 migration/qwen4_migrate.py assemble \
  --weights "$WEIGHTS" --out "$OUT" --require-count 10 || exit 8

guard 40 python3 migration/qwen4_migrate.py verify --out "$OUT" --max-new 48 || exit 9

# 6) 汇总
echo
python3 - <<'PY'
import json
st = json.load(open("runs/qwen4_state.json"))
print(f"[q4] 阶段耗时 {st.get('phases')}")
print(f"[q4] 累计 {st.get('total_min')} min / 预算 120 min")
v = st.get("verify", {})
print(f"[q4] PPL {v.get('ppl_teacher')} -> {v.get('ppl_student')} "
      f"= {v.get('ratio')}×  {'PASS' if v.get('ok') else 'FAIL'}")
PY
python3 tools/gpu_guard.py --ledger | tail -3
echo "[q4] 日志 $LOG"
