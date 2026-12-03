#!/usr/bin/env bash
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
# 在**有卡的机器上**跑：一条命令从自检到出指标。不要人守着。
#
#   bash scripts/gpu_boot_run.sh [CkptDir] [OutDir]
#
# 设计原则：任何一步失败都要**立刻可见地失败**（写 FAILED 标记 + 打印原因），
# 不能出现"跑了两小时才发现数据路径写错"。
set -u
CKPT="${1:-/root/sn9b/weights}"
OUT="${2:-/root/runs/identity9b}"
SRC="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$OUT/boot.log"
mkdir -p "$OUT"
exec > >(tee -a "$LOG") 2>&1

fail() { echo "[FAILED] $*"; echo "FAILED: $*" > "$OUT/FAILED"; exit 1; }

echo "==== $(date -Is) boot_run start ===="
echo "src=$SRC ckpt=$CKPT out=$OUT"
nvidia-smi -L || echo "[warn] no nvidia-smi"
MODE=gpu
if ! python3 - <<'PY'
import sys, torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit(1)
print("dev0", torch.cuda.get_device_name(0),
      round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), "GB")
PY
then
  MODE=cpu
fi
if [ "$MODE" = cpu ]; then
  if [ "${SIMPLECORE_ALLOW_CPU:-0}" = "1" ]; then
    echo "[warn] 无 GPU：按 SIMPLECORE_ALLOW_CPU=1 只跑冒烟，产物标记为 cpu-smoke"
  else
    fail "torch/cuda 不可用（只想冒烟请设 SIMPLECORE_ALLOW_CPU=1）"
  fi
fi

[ -d "$CKPT" ] || fail "checkpoint dir 不存在: $CKPT"
ls "$CKPT" | head -3

export PYTHONPATH="$SRC:${PYTHONPATH:-}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
[ -d /opt/dtk-26.04/lib/hipblaslt/library_bw ] && \
  export HIPBLASLT_TENSILE_LIBPATH=/opt/dtk-26.04/lib/hipblaslt/library_bw

cd "$SRC" || fail "cd $SRC"

echo "---- smoke: 单元测试 ----"
python3 -m simplcore.mm.run_tests 2>&1 | tail -3

echo "---- smoke: dry-run（替身模型，验代码路径，约 3 分钟）----"
python3 -m simplcore.identity.sft9b_gpu --dry-run --epochs 3 \
    --out "$OUT/dryrun" > "$OUT/dryrun.log" 2>&1 || fail "dry-run 失败，见 $OUT/dryrun.log"
python3 - <<PY || fail "dry-run 报告不完整"
import json,sys
d=json.load(open("$OUT/dryrun/dryrun_report.json",encoding="utf-8"))
assert d["adapter"]["keys"]>0 and d["after_reload"]["n"]>0, d
assert d["adapter_changes_logits"] is True
print("dry-run ok: adapter", d["adapter"]["file_KB"], "KB;",
      "core", d["after_reload"]["core_rate"])
PY

if [ "$MODE" = cpu ]; then
  python3 - <<'PY' || fail "cpu-smoke 汇总失败"
import json
d = json.load(open("$OUT/dryrun/dryrun_report.json", encoding="utf-8"))
rows = [("mode", "cpu-smoke(替身模型，仅验链路)"),
        ("adapter_KB", d["adapter"]["file_KB"]),
        ("core_before", d["before_lora"]["core_rate"]),
        ("core_after", d["after_reload"]["core_rate"]),
        ("reload_consistent", d["after_lora"] == d["after_reload"]),
        ("adapter_changes_logits", d["adapter_changes_logits"])]
open("$OUT/SUMMARY.txt", "w").write("\n".join(f"{k}={v}" for k, v in rows) + "\n")
print("\n".join(f"{k}={v}" for k, v in rows))
PY
  echo "DONE(cpu-smoke) $(date -Is)" | tee "$OUT/DONE"
  exit 0
fi

echo "---- 真训练：9B LoRA 身份 SFT ----"
START=$(date +%s)
python3 -m simplcore.identity.sft9b_gpu --train --ckpt "$CKPT" --out "$OUT" \
    --epochs 3 --rank 16 --alpha 32 --lr 1e-3 --bs 1 --accum 8 --max-len 256 \
    || fail "训练失败"
echo "train wall: $(( $(date +%s) - START ))s"

echo "---- 汇总 ----"
python3 - <<PY || fail "metrics 读取失败"
import json, os
p = "$OUT/metrics.json"
d = json.load(open(p, encoding="utf-8"))
a, b = d["baseline"], d["trained"]
print("adapter MB", d["adapter"]["file_MB"], "targets", d["adapter"]["targets"])
print("baseline core %.3f lang %.3f" % (a["core_rate"], a["lang_rate"]))
print("trained  core %.3f lang %.3f full %.3f vb %.3f"
      % (b["core_rate"], b["lang_rate"], b["full_rate"], b["verbatim_max"]))
open("$OUT/SUMMARY.txt", "w").write(
    "core %.3f -> %.3f | lang %.3f -> %.3f | full %.3f | verbatim %.3f | adapter %.2f MB\n"
    % (a["core_rate"], b["core_rate"], a["lang_rate"], b["lang_rate"],
       b["full_rate"], b["verbatim_max"], d["adapter"]["file_MB"]))
PY

echo "DONE $(date -Is)" | tee "$OUT/DONE"
