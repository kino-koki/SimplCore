#!/usr/bin/env bash
# 5 小时迁移 + 恢复：一条命令跑完，断了重跑会跳过已完成的段。
#
# 设计原则：
#   1. 每段一个 marker（state/<name>.ok），重跑先看 marker，不看"我觉得跑过了"；
#   2. 时间闸：elapsed 超过 DEADLINE_MIN 就只做收尾，不硬塞新一轮 epoch；
#   3. 缺权重不等于失败——记 missing 继续，最后写 metrics.json 说清楚缺什么。
#
# 用法（云端）：
#   export TWOB_DIR=/root/TS2SC WEIGHTS=/root/weights RUN=/root/runs/5h
#   export DAISYROSE_DIR=... OVERALL_DIR=... QWEN3VL_DIR=...
#   bash scripts/cloud_5h.sh
set -uo pipefail
: "${TWOB_DIR:=/root/TS2SC}"
: "${WEIGHTS:=/root/weights}"
: "${RUN:=/root/runs/5h}"
: "${SIMPLECORE_SRC:=/root/simplcore_src}"
: "${DEADLINE_MIN:=285}"          # 4h45m：留 15 分钟收尾，别撞 5h 墙
: "${TOK_PER_S:=0}"               # 0 = 现场测
STATE="$RUN/state"; mkdir -p "$STATE" "$RUN"
START=$(date +%s)
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*" | tee -a "$RUN/boot.log"; }
elapsed_min() { echo $(( ($(date +%s) - START) / 60 )); }
done_mark() { touch "$STATE/$1.ok"; }
is_done() { [ -f "$STATE/$1.ok" ]; }
over_deadline() { [ "$(elapsed_min)" -ge "$DEADLINE_MIN" ]; }

# ---------------------------------------------------------------- 0. 环境
if ! is_done env; then
  log "env: cuda/hccl 自检"
  python3 - <<'PY' || { log "FATAL: 没有可用加速器"; exit 3; }
import torch
assert torch.cuda.is_available(), "no accelerator"
print("device:", torch.cuda.get_device_name(0))
PY
  done_mark env
fi

# ---------------------------------------------------------------- 1. 代码
if ! is_done pull; then
  log "pull: SimplCore + TS2SC"
  git -C "$SIMPLECORE_SRC" pull --ff-only || log "warn: SimplCore pull failed, 用现有代码继续"
  [ -d "$TWOB_DIR/.git" ] && git -C "$TWOB_DIR" pull --ff-only || true
  done_mark pull
fi

# ---------------------------------------------------------------- 2. 预算
if ! is_done plan; then
  log "plan: 实测吞吐 → 选 epoch"
  if [ "$TOK_PER_S" = "0" ]; then
    TOK_PER_S=$(PYTHONPATH="$SIMPLECORE_SRC" python3 - <<'PY'
import time, torch
from simplcore.core.arch.sgc import SGCMixer  # 只为测吞吐，形状对齐 4096
d = 4096
m = SGCMixer(d, num_bases=64).cuda()
x = torch.randn(8, 1024, d, device="cuda")
opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
for _ in range(3):
    opt.zero_grad(); m(x).sum().backward(); opt.step()
torch.cuda.synchronize(); t0 = time.time()
for _ in range(10):
    opt.zero_grad(); m(x).sum().backward(); opt.step()
torch.cuda.synchronize()
print(int(8 * 1024 * 10 / (time.time() - t0)))
PY
)
  fi
  log "measured tok/s = $TOK_PER_S"
  # 门槛按 BW1000（FP16 标称 480 / GEMM 实测 230 TFLOPS）重标：
  #   100 TFLOPS ≈ 1970 tok/s；60 TFLOPS ≈ 1180；再低就是软件栈没跑对
  if [ "$TOK_PER_S" -ge 3950 ]; then EK=3; EP=3
  elif [ "$TOK_PER_S" -ge 1970 ]; then EK=2; EP=2
  elif [ "$TOK_PER_S" -ge 1000 ]; then EK=1; EP=1
  else EK=1; EP=0; fi
  echo "{\"tok_per_s\": $TOK_PER_S, \"epochs_knowledge\": $EK, \"epochs_persona\": $EP}" > "$STATE/plan.json"
  PYTHONPATH="$SIMPLECORE_SRC" python3 -m plan.plan_5h \
     --epochs-knowledge "$EK" --epochs-persona "$EP" >> "$RUN/plan.log" 2>&1 || true
  done_mark plan
fi
EK=$(python3 -c "import json;print(json.load(open('$STATE/plan.json'))['epochs_knowledge'])")
EP=$(python3 -c "import json;print(json.load(open('$STATE/plan.json'))['epochs_persona'])")

# ---------------------------------------------------------------- 3. 权重
dl() {  # dl <name> <dir> <repo>
  local name="$1" dir="$2" repo="$3"
  is_done "w_$name" && { log "weights $name: 已有"; return 0; }
  if [ -z "$repo" ]; then log "weights $name: 未提供仓库，记 missing"; return 1; fi
  log "weights $name: $repo → $dir"
  if huggingface-cli download "$repo" --local-dir "$dir" --resume-download; then
    done_mark "w_$name"; return 0
  fi
  log "weights $name: 下载失败"; return 1
}
MISSING=""
dl loop9b "$WEIGHTS/loop9b" "${HF_LOOP9B:-}" || MISSING="$MISSING loop9b"
dl siglip "$WEIGHTS/siglip" "${HF_SIGLIP:-google/siglip-so400m-patch14-384}" || MISSING="$MISSING siglip"
dl daisyrose "$WEIGHTS/daisyrose" "${HF_DAISYROSE:-}" || MISSING="$MISSING daisyrose"
dl overall "$WEIGHTS/overall" "${HF_OVERALL:-}" || MISSING="$MISSING overall"
# 视觉不再单列专家：Qwen3-VL 已撤，视觉塔是仓里的代码，只要 SigLIP 做对齐初始化
dl wan22 "$WEIGHTS/wan22-a14b" "${HF_WAN22:-}" || MISSING="$MISSING wan22-a14b"
dl u16 "$WEIGHTS/sensenova-u1_6" "${HF_U16:-}" || MISSING="$MISSING sensenova-u1_6"

# ---------------------------------------------------------------- 4. 迁移（分片、可恢复）
if ! is_done migrate; then
  log "migrate: 逐分片，跳过已完成"
  for pair in "loop9b:loop9b_sgc" "daisyrose:daisyrose_sgc" "overall:overall_sgc"; do
    src="${pair%%:*}"; dst="${pair##*:}"
    [ -d "$WEIGHTS/$src" ] || { log "migrate $src: 无权重，跳过"; continue; }
    PYTHONPATH="$TWOB_DIR" python3 -m ts2sc.shard_migrate \
      --src "$WEIGHTS/$src" --dst "$WEIGHTS/$dst" 2>&1 | tee -a "$RUN/migrate.log"
  done
  done_mark migrate
fi

# ---------------------------------------------------------------- 4.5 装视觉塔（冒烟 + 显存）
if ! is_done attach; then
  log "attach: 视觉塔接线与显存实测"
  if PYTHONPATH="$SIMPLECORE_SRC" python3 -m simplcore.mm.attach_vision \
       --out "$RUN/attach_report.json" --frames 4 --size 224 --steps 10 \
       >> "$RUN/attach.log" 2>&1; then
    done_mark attach
  else
    log "FAIL attach: 见 attach.log（装不下就别训，先改帧数/分辨率）"
  fi
fi

# ---------------------------------------------------------------- 5. 恢复训练
if ! is_done train; then
  if over_deadline; then log "train: 已到时间闸，跳过（记 skipped_deadline）"
  else
    log "train: knowledge($EK epoch) + persona($EP epoch) 合成一份语料"
    python3 "$SIMPLECORE_SRC/plan/make_mixed_corpus.py" \
      --authority /root/qinai-knowledge-2026/corpus/authority/train.jsonl \
      --a-copies 4 --k-copies "$EK" --p-copies "$EP" --out "$RUN/train.jsonl" \
      >> "$RUN/train.log" 2>&1 || log "warn: 语料合成失败"
    PYTHONPATH="$SIMPLECORE_SRC" python3 -m simplcore.identity.sft9b_gpu \
      --train --ckpt "$WEIGHTS/loop9b_sgc" \
      --corpus "$RUN/train.jsonl" \
      --eval /root/qinai-knowledge-2026/corpus/persona/eval.jsonl \
      --epochs 1 --out "$RUN/identity9b" \
      2>&1 | tee -a "$RUN/train.log"
    [ -f "$RUN/identity9b/metrics.json" ] && done_mark train
  fi
fi

# ---------------------------------------------------------------- 6. 收尾
log "summary: elapsed $(elapsed_min) min, missing:$MISSING"
python3 - "$RUN" "$MISSING" "$EK" "$EP" "$(elapsed_min)" <<'PY'
import json, os, sys, time
run, missing, ek, ep, mins = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
path = os.path.join(run, "SUMMARY.txt")
with open(path, "w", encoding="utf-8") as f:
    f.write(f"finished_at {time.strftime('%Y-%m-%dT%H:%M:%SZ')}\n")
    f.write(f"elapsed_min {mins}\nepochs knowledge={ek} persona={ep}\n")
    f.write(f"missing {missing.strip() or 'none'}\n")
    f.write("order: env → pull → plan → weights → migrate → train → summary\n")
print(open(path, encoding="utf-8").read())
PY
touch "$RUN/DONE"
