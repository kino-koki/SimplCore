#!/usr/bin/env bash
# 一条命令把 Nanbeige4.3-33B 蜂群跑出来：拉权重 → FP8 → 迁移 → 接视觉塔 → 黏合 → 验收
# 用法（开机后）：
#   cd SimplCore && bash scripts/boot_nb43.sh
# 可选：
#   SKIP_PULL=1   权重已在盘上
#   STEP=n        只跑到第 n 步（1..6），方便断了续
#   GH_TOKEN=xxx  恢复 Loop v9b 分片用
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONPATH="$PWD"
STAMP="$(date +%F-%H%M%S)"
LOG="runs/boot_${STAMP}.log"
mkdir -p runs
exec > >(tee -a "$LOG") 2>&1
T0=$(date +%s)
BUDGET_MIN=${BUDGET_MIN:-115}

say() { printf '\n[%s +%dm] %s\n' "$(date +%H:%M:%S)" "$(( ($(date +%s)-T0)/60 ))" "$*"; }
die() { say "失败：$*"; say "日志 $LOG；卡已释放"; python3 tools/gpu_guard.py --reap || true; exit 1; }
elapsed() { echo $(( ($(date +%s)-T0)/60 )); }
guard_budget() {
  local e; e=$(elapsed)
  if [ "$e" -gt "$BUDGET_MIN" ]; then die "已用 ${e} min，超过死线 ${BUDGET_MIN} min（不硬跑）"; fi
}

WEIGHTS=${NB_DIR:-/root/models/Nanbeige4.3-33B}
FP8=${NB_FP8:-/root/models/Nanbeige4.3-33B-fp8}
SGC=${NB_SGC:-/root/models/Nanbeige4.3-33B-sgc}
GUI=${GUI_DIR:-/root/models/gui-owl-1.5-4b}
LOOP=${LOOP_DIR:-/root/models/sn9b_sgc}
TEACHER=${LOOP_TEACHER:-/root/models/sn9b}

RANK=${RANK:-64}
TAPS=${TAPS:-16}
REQUIRE_COUNT=${REQUIRE_COUNT:-52}

say "0 体检"
if [ "${DRY:-0}" = "1" ]; then
  say "DRY=1：跳过卡检查与下载，只验流水线接线"
else
  python3 tools/gpu_guard.py --check || die "卡不空/环境不对"
fi
df -h / | tail -1
free -g | head -2
python3 -c "import torch,transformers,safetensors;print('torch',torch.__version__,'transformers',transformers.__version__)"
python3 tools/selftest.py || die "地面自测没过（先修，不要白跑 40 分钟）"
SKIP_PULL=${SKIP_PULL:-0}

if [ "${STEP:-0}" -le 1 ] && [ "$SKIP_PULL" != "1" ]; then
  say "1 拉权重（Nanbeige 66.3 GB + GUI-Owl 8.9 GB + Loop v9b 15.8 GB）"
  python3 -m pip -q install "huggingface_hub[cli]" >/dev/null 2>&1 || true
  [ -d "$WEIGHTS" ] || hf download Nanbeige/Nanbeige4.3-33B --local-dir "$WEIGHTS" \
      || die "Nanbeige 下载失败"
  [ -d "$GUI" ] || hf download mPLUG/GUI-Owl-1.5-4B-Instruct --local-dir "$GUI" \
      || die "GUI-Owl 下载失败"
  [ -d "$LOOP" ] || python3 modelzoo/restore_sgc.py --target "$LOOP" \
      --config-from "${TEACHER:-/root/models/sn9b}" --replace || die "Loop v9b 恢复失败"
  guard_budget
fi

if [ "${STEP:-0}" -le 2 ]; then
  say "2 FP8 压缩（bf16 66.3 GB → ~34 GB，单卡才装得下）"
  if [ -f "$FP8/QUANT.json" ]; then
    say "已有 $FP8，跳过"
  else
    python3 tools/quant_fp8.py --src "$WEIGHTS" --dst "$FP8" --min-gb 25 || die "FP8 压缩失败"
  fi
  guard_budget
fi

if [ "${STEP:-0}" -le 3 ]; then
  say "3 迁移：probe → capture(52 层) → fit → assemble → verify"
  python3 migration/nb43_migrate.py probe --weights "$FP8" --out "$SGC" \
      --rank "$RANK" --taps "$TAPS" --tokens 512 || die "probe 失败"
  python3 tools/gpu_guard.py --budget-min 40 -- \
      python3 migration/nb43_migrate.py capture --weights "$FP8" --out "$SGC" --tokens 512 \
      || die "capture 失败"
  python3 migration/nb43_migrate.py fit --weights "$FP8" --out "$SGC" --rank "$RANK" --taps "$TAPS" \
      || die "fit 失败"
  python3 migration/nb43_migrate.py assemble --weights "$FP8" --out "$SGC" --require-count "$REQUIRE_COUNT" \
      || die "assemble 失败（层数不足 52，拒绝半迁移）"
  python3 migration/nb43_migrate.py verify --weights "$FP8" --out "$SGC" --max-new 48 \
      || say "verify 报了 FAIL，继续做视觉塔与验收（结论会写进报告）"
  guard_budget
fi

if [ "${STEP:-0}" -le 4 ]; then
  say "4 接视觉塔（Loop 0.543B 塔 → 双向谱卷积 → 投影到 7168）"
  python3 migration/attach_tower.py --tower-src "$TEACHER" --text-src "$FP8" --out "$SGC" \
      --taps "$TAPS" --rank "$RANK" || die "视觉塔失败"
  guard_budget
fi

if [ "${STEP:-0}" -le 5 ]; then
  say "5 SimplUnity 黏合层：三蜂连接件 + 10M 上下文策略"
  python3 migration/fit_links.py --nb "$FP8" --loop "$LOOP" --gui "$GUI" \
      --out "$SGC/unity" || say "连接件拟合未过，验收会标出来"
  python3 -c "
from simplcore.swarm.ctxpolicy import write_policies
from simplcore.swarm.roster import check_coverage
print(check_coverage())
print(write_policies('$SGC/ctx_policy.json'))" || die "上下文策略写入失败"
  guard_budget
fi

if [ "${STEP:-0}" -le 6 ]; then
  say "6 验收：架构 / 说话 / 身份 / 视觉塔 / 黏合"
  python3 tools/accept_nb43.py --weights "$FP8" --sgc "$SGC" --tower "$SGC/tower" \
      --max-new 64 || ACCEPT_RC=$?
  ACCEPT_RC=${ACCEPT_RC:-0}
  python3 - <<PY
import json, pathlib, time
sgc = pathlib.Path("$SGC")
acc = json.loads((sgc/"accept.json").read_text()) if (sgc/"accept.json").exists() else {"ok": False}
summary = {
  "when": time.strftime("%FT%TZ", time.gmtime()),
  "elapsed_min": $(( ($(date +%s)-T0)/60 )),
  "accept_ok": acc.get("ok"),
  "arch": acc.get("arch"), "speech_bad": acc.get("speech", {}).get("bad"),
  "identity": {k: acc.get("identity", {}).get(k) for k in ("eos", "cfg_eos", "eos_mismatch_fixed", "who_answer")},
  "tower": acc.get("tower"), "ctx": "$SGC/ctx_policy.json",
  "verify": json.loads((sgc/"verify.json").read_text()) if (sgc/"verify.json").exists() else None,
}
(sgc/"boot_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False)[:900])
PY
fi

say "放卡"
python3 tools/gpu_guard.py --reap || true
say "完成，总用时 $(elapsed) min；报告 $SGC/boot_report.json；日志 $LOG"
exit "${ACCEPT_RC:-0}"
