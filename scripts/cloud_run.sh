#!/usr/bin/env bash
# A2.0 full-stack TS2SC pipeline — run ON THE CLOUD GPU MACHINE.
#
# CURRENT SCOPE: Qwen3-0.6B ONLY (dense full softmax attention).
# No MoE / no Qwen4 / no SimplUnity until this baseline passes T5.
#
# No credentials are stored in this file. All paths come from env vars:
#   CKPT   teacher checkpoint dir   (default: /mnt/models/Qwen3-0.6B)
#   OUT    output SimplCore dir
#   CORPUS optional real text corpus for activation caching
#   REPO   path to simplcore_reforged
#   STEPS  distillation steps per layer (default 400; A2.0 saw 0.6659 @195)
#   PRECISION  exact | balanced | cheap  (0.6B baseline uses `exact`)
#   DEVICE cuda | cpu
#
# Usage:
#   OUT=/mnt/out/sc06b REPO=/opt/simplcore_reforged \
#     bash scripts/cloud_run.sh
#
# Stages ①② are gradient-free. Stage ③ IS training (mixer only, 13.4%).
# Stage ④ decides whether the model is actually usable. Do NOT skip ③.

set -euo pipefail

CKPT="${CKPT:-/mnt/models/Qwen3-0.6B}"
OUT="${OUT:?set OUT to the output directory}"
REPO="${REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
CORPUS="${CORPUS:-}"
STEPS="${STEPS:-400}"
LOOP_R="${LOOP_R:-1}"            # 0.6B baseline: no extra loop rounds
PRECISION="${PRECISION:-exact}"  # full-history teacher-equivalent retrieval
PROJ_REDUCE="${PROJ_REDUCE:-full}"  # keep ALL 16 query heads (全注意力)
DEVICE="${DEVICE:-cuda}"

cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"

echo "== [0] environment (target: Qwen3-0.6B dense full attention) =="
python -m simplcore doctor

if [ ! -f "$CKPT/config.json" ]; then
  echo "ERROR: teacher config not found at $CKPT/config.json" >&2
  echo "Mount Qwen3-0.6B and/or set CKPT=/path/to/Qwen3-0.6B" >&2
  exit 1
fi
mkdir -p "$OUT"

echo "== [①②] preflight (config-only, verifies the REAL config.json) =="
python -m simplcore preflight --teacher "$CKPT" --out "$OUT" \
  --loop-recurrence "$LOOP_R" --precision "$PRECISION"

echo "== [①②] tensor audit =="
python -m simplcore convert --teacher "$CKPT" --out "$OUT" --dry-run

echo "== [①②] TS2SC migration (sharded, resumable) =="
CONVERT_ARGS=(--teacher "$CKPT" --out "$OUT"
              --loop-mode additive --loop-recurrence "$LOOP_R"
              --precision "$PRECISION" --progress "$OUT/progress.json")
[ "$PROJ_REDUCE" = "full" ] && CONVERT_ARGS+=(--full-q)
python -m simplcore convert "${CONVERT_ARGS[@]}"

echo "== [①②] static audit =="
python -m simplcore verify --out "$OUT"

echo "== [③] cache REAL teacher activations (one forward pass) =="
CACHE_ARGS=(--teacher "$CKPT" --out "$OUT")
[ -n "$CORPUS" ] && CACHE_ARGS+=(--corpus "$CORPUS")
python -m simplcore cache "${CACHE_ARGS[@]}" --device "$DEVICE"

echo "== [③] distill mixer ONLY, layer by layer (resumable) =="
python -m simplcore distill --out "$OUT" --steps "$STEPS" \
  --mode residual --device "$DEVICE"

echo "== [③] fidelity report (compare with A2.0: 0.1024 -> 0.6659) =="
python -m simplcore eval --out "$OUT" --mode residual

echo "== [④] five capability tests (T5 = coherent speech) =="
python -m simplcore capability --out "$OUT" --teacher "$CKPT"

echo "== serving smoke =="
python -m simplcore chat --out "$OUT" --prompt '用一句话介绍你自己'

echo
echo "Done. Check $OUT/capability_report.json -> \"usable\" must be true."
echo "If false: raise STEPS, re-run distill (it resumes), then capability again."
echo "Do NOT move to Qwen4 / MoE until this 0.6B baseline passes T5."
