#!/usr/bin/env bash
# 上机器后一条命令跑完：恢复干净 v9b + 按 tier 拉第三方模型 + 装配预检 + 出报告
#
#   GH_TOKEN=xxx bash modelzoo/bootstrap.sh                 # 默认 tier=core（214.7 GB）
#   TIER=video bash modelzoo/bootstrap.sh                   # 加装 H3 FL2VA（+234 GB，需先清盘）
#   bash modelzoo/bootstrap.sh --skip-pull                  # 只恢复 SGC 权重
#   bash modelzoo/bootstrap.sh --skip-sgc                   # 只拉第三方模型
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HUB_ENABLE_HF_TRANSFER=${HF_HUB_ENABLE_HF_TRANSFER:-0}
TIER=${TIER:-core}
SKIP_SGC=0; SKIP_PULL=0
for a in "$@"; do
  case "$a" in
    --skip-sgc)  SKIP_SGC=1 ;;
    --skip-pull) SKIP_PULL=1 ;;
    --tier=*)    TIER="${a#--tier=}" ;;
    *) echo "[warn] 未知参数 $a" ;;
  esac
done

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
LOG="runs/modelzoo_${STAMP}.log"
mkdir -p runs
exec > >(tee -a "$LOG") 2>&1
echo "[boot] $STAMP tier=$TIER endpoint=$HF_ENDPOINT"

echo "[0/4] 环境体检"
python3 - <<'PY' || true
import shutil, torch
print("[env] torch", torch.__version__, "cuda", torch.cuda.is_available(), "devices", torch.cuda.device_count())
for b in ("git", "hf", "huggingface-cli", "hy-smi"):
    print(f"[env] {b}: {shutil.which(b) or 'MISSING'}")
PY
df -BG /root | tail -1 || true
hy-smi 2>/dev/null | head -4 || true

if [ "$SKIP_SGC" -eq 0 ]; then
  echo "[1/4] 恢复未被污染的 SGC 权重（按 release 的 sha256 逐片校验）"
  python3 modelzoo/restore_sgc.py \
      --target /root/models/sn9b_sgc \
      --config-from /root/models/sn9b \
      --replace \
    || echo "[warn] SGC 恢复失败：旧目录保持不动，继续下一步"
else
  echo "[1/4] 跳过 SGC 恢复"
fi

if [ "$SKIP_PULL" -eq 0 ]; then
  echo "[2/4] 拉取第三方模型（tier=$TIER）"
  python3 modelzoo/pull_models.py --plan --tier "$TIER"
  echo "[2/4] 盘不够就别硬上；下面这行会根据实际空间决定是否真的开始"
  python3 modelzoo/pull_models.py --tier "$TIER" --report "runs/modelzoo_${STAMP}.json" \
    || echo "[warn] 有模型未拉全，见报告里的 [miss]"
else
  echo "[2/4] 跳过第三方模型"
fi

echo "[3/4] 装配与验收（块 -> 学生，端到端 PPL 预检）"
python3 migration/assemble_sgc.py \
    --blocks /root/sn9bwork/blocks_gpu6 \
    --teacher /root/models/sn9b \
    --out /root/models/sn9b_sgc_student --dry-run || true

echo "[4/4] 汇总"
echo "[done] 日志 $LOG ；报告 runs/modelzoo_${STAMP}.json"
