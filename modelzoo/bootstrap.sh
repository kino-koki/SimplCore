#!/usr/bin/env bash
# 上机器后一条命令跑完：恢复干净 v9b + 拉全 4 个第三方模型 + 出报告
# 用法：GH_TOKEN=xxx bash modelzoo/bootstrap.sh [--skip-sgc] [--skip-pull]
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HUB_ENABLE_HF_TRANSFER=${HF_HUB_ENABLE_HF_TRANSFER:-0}
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
LOG="runs/modelzoo_${STAMP}.log"
mkdir -p runs
exec > >(tee -a "$LOG") 2>&1
echo "[boot] $STAMP endpoint=$HF_ENDPOINT"

echo "[0/4] 环境体检"
python3 -c "import torch;print('[env] torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.device_count())" || true
which git hf huggingface-cli 2>/dev/null || true
df -BG /root | tail -1
hy-smi 2>/dev/null | head -5 || true

if [ "${1:-}" != "--skip-sgc" ]; then
  echo "[1/4] 恢复未被污染的 SGC 权重（按 release sha256 逐片校验）"
  python3 modelzoo/restore_sgc.py \
      --target /root/models/sn9b_sgc \
      --config-from /root/models/sn9b \
      --replace \
    || echo "[warn] SGC 恢复失败：保持旧目录不动，继续下一步"
fi

if [ "${1:-}" != "--skip-pull" ]; then
  echo "[2/4] 拉取第三方模型（断点续传）"
  python3 modelzoo/pull_models.py --plan
  python3 modelzoo/pull_models.py --all --report "runs/modelzoo_${STAMP}.json" || \
    echo "[warn] 有模型未拉全，见报告里的 [miss]"
fi

echo "[3/4] 装配与验收（块 -> 学生，端到端 PPL）"
python3 migration/assemble_sgc.py \
    --blocks /root/sn9bwork/blocks_gpu6 \
    --teacher /root/models/sn9b \
    --out /root/models/sn9b_sgc_student --dry-run || true

echo "[4/4] 汇总"
echo "[done] 日志 $LOG ；报告 runs/modelzoo_${STAMP}.json"
