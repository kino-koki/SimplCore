#!/usr/bin/env bash
# 把"开机就训"这件事武装起来：后台常驻 watcher，永不自己退出，死了自动重拉。
#
# 为什么需要它：SCNet 的密码会周期性失效，人不可能守着。watcher 每轮重读
# ~/.gpu_ssh，所以改完密码文件下一轮就生效；本脚本再兜一层"进程死了就重拉"，
# 于是"改密码 → 开机 → 自己跑起来"这条链不需要任何人在场。
#
# 用法：
#   bash scripts/arm_boot.sh                 # 装好并启动
#   bash scripts/arm_boot.sh --status        # 看状态
#   bash scripts/arm_boot.sh --stop          # 停
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUN="$ROOT/data/identity/gpu"
LOG="$RUN/arm_boot.log"
HB="$RUN/heartbeat.json"
PID="$RUN/arm_boot.pid"
mkdir -p "$RUN"

status() {
  if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then
    echo "armed: pid $(cat "$PID")"; tail -n 3 "$LOG" 2>/dev/null; return 0
  fi
  echo "not running"; return 1
}

case "${1:-}" in
  --status) status; exit $? ;;
  --stop) [ -f "$PID" ] && kill "$(cat "$PID")" 2>/dev/null; rm -f "$PID"; echo stopped; exit 0 ;;
esac

if status >/dev/null 2>&1; then echo "already armed: $(cat "$PID")"; exit 0; fi

cd "$ROOT"
nohup bash -c '
  while true; do
    date -u +"{\"beat\":\"%Y-%m-%dT%H:%M:%SZ\"}" > "'"$HB"'"
    PYTHONPATH="'"$ROOT"'" python3 -m simplcore.identity.gpu_watch --poll 60
    echo "[arm] watcher exited ($?), restarting in 30s" >> "'"$LOG"'"
    sleep 30
  done
' >> "$LOG" 2>&1 &
echo $! > "$PID"
sleep 2
status
