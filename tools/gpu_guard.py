# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""单卡跑批的守门人：**只在卡空的时候开跑，跑完必须放开卡**.

为什么写它
----------
用户的原话：双卡跑太费额度，而且"你老是不用完，害得白白在后台跑那么久"。
所以缺的不是算力，是**收尾纪律**。这个工具把纪律写成代码，管三件事：

1. **开跑前**：卡上不能有别人（``--check`` 用 ``hy-smi`` 读占用，读不到就看
   ``ps`` 里有没有 python 训练进程）；有就拒绝，不排队空转——"排队等"本身就是
   白烧额度；
2. **跑的时候**：给死线（``--budget-min``），到点先 SIGTERM 整组、再 SIGKILL，
   连 ``torchrun`` 的子进程一起收；
3. **跑完**：等显存真掉回 0（最多等 20 s），把这次"墙钟/峰值/是否释放"写进
   ``runs/gpu_ledger.jsonl``。下次谁再想开跑，先看这本账。

用法::

    python3 tools/gpu_guard.py --check                       # 只体检，不跑
    python3 tools/gpu_guard.py --budget-min 45 -- python3 -m simplcore.identity.sft_chat ...
    python3 tools/gpu_guard.py --reap --older-than 20        # 收掉超过 20 分钟的残留
    python3 tools/gpu_guard.py --ledger                      # 看最近 10 次

注意 ``pkill -f <pattern>`` 会连 SSH 自己的命令行一起匹配（历史上 rc=137 自杀过一次），
所以这里只用 ``/proc/<pid>/cmdline`` 精确匹配 + 显式 PID，不用 pkill。
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

LEDGER = Path(os.environ.get("GPU_LEDGER", "runs/gpu_ledger.jsonl"))
TRAIN_HINTS = ("simplcore", "torchrun", "train_", "sft_chat", "assemble_sgc")
IGNORE = ("gpu_guard", "ps -eo", "hy-smi")


def hy_smi_rows() -> list[dict]:
    """读 hy-smi；没有这个命令就返回空（很多开发机没装."""
    try:
        out = subprocess.run(["hy-smi"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for line in out.splitlines():
        m = [x for x in line.replace("|", " ").split() if x]
        if len(m) >= 6 and m[0].isdigit():
            try:
                rows.append({"id": int(m[0]),
                             "used_mb": int(float(m[-4].rstrip("M")) if m[-4].endswith("M") else 0)})
            except ValueError:
                continue
    return rows


def busy_pids() -> list[tuple[int, str]]:
    """扫 /proc，找"看起来在跑模型"的 python 进程（排除自己）."""
    me = os.getpid()
    hits = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        pid = int(p.name)
        if pid == me:
            continue
        try:
            cmd = (p / "cmdline").read_bytes().replace(b"\x00", b" ").decode(errors="ignore")
        except OSError:
            continue
        if not cmd.strip() or any(x in cmd for x in IGNORE):
            continue
        if "python" in cmd and any(h in cmd for h in TRAIN_HINTS):
            hits.append((pid, cmd[:180]))
    return hits


def check(verbose: bool = True) -> bool:
    ok = True
    rows = hy_smi_rows()
    for r in rows:
        used = r.get("used_mb") or 0
        if used > 512:
            ok = False
            if verbose:
                print(f"[busy] 卡 {r['id']} 已占 {used} MB（>512 MB 视为有人）")
    hits = busy_pids()
    for pid, cmd in hits:
        ok = False
        if verbose:
            print(f"[busy] pid={pid} {cmd}")
    if verbose:
        print("[check] " + ("卡空，可以开跑" if ok else "有人在用，拒绝开跑（不要排队空等）"))
    return ok


def reap(older_than_min: float, dry: bool) -> int:
    killed = 0
    now = time.time()
    for pid, cmd in busy_pids():
        try:
            age = (now - Path(f"/proc/{pid}").stat().st_mtime) / 60
        except OSError:
            continue
        if age < older_than_min:
            continue
        print(f"[reap] pid={pid} 存活 {age:.0f} min -> {'仅报告' if dry else 'TERM'}: {cmd}")
        if not dry:
            try:
                os.kill(pid, signal.SIGTERM)
                time.sleep(2)
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
            killed += 1
    return killed


def wait_release(max_wait: float = 20.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < max_wait:
        rows = hy_smi_rows()
        if not rows or all((r.get("used_mb") or 0) <= 256 for r in rows):
            return True
        time.sleep(2)
    return not hy_smi_rows()


def run_guarded(cmd: list[str], budget_min: float) -> int:
    t0 = time.time()
    env = dict(os.environ)
    env.setdefault("HIP_VISIBLE_DEVICES", "0")          # 单卡：只露 0 号
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    p = subprocess.Popen(cmd, env=env, start_new_session=True)
    rc = 0
    try:
        rc = p.wait(timeout=budget_min * 60)
    except subprocess.TimeoutExpired:
        print(f"[guard] 到死线 {budget_min:.0f} min，收进程组")
        try:
            os.killpg(p.pid, signal.SIGTERM)
            time.sleep(5)
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
        rc = 124
    wall = round(time.time() - t0, 1)
    rows = hy_smi_rows()
    peak = max((r.get("used_mb") or 0 for r in rows), default=0)
    released = wait_release()
    entry = {"when": time.strftime("%FT%TZ", time.gmtime()), "cmd": cmd[:6],
             "rc": rc, "wall_s": wall, "peak_mb": peak, "released": released,
             "budget_min": budget_min}
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[guard] rc={rc} 墙钟 {wall/60:.1f} min 峰值 {peak} MB "
          f"释放={'是' if released else '否（要人工看）'}")
    if not released:
        print("[guard] 显存没掉回 0：可能是僵尸进程，跑 --reap 或手动 hy-smi 查")
        rc = rc or 3
    return rc


def show_ledger(n: int = 10) -> None:
    if not LEDGER.exists():
        print("[ledger] 还没有记录")
        return
    lines = LEDGER.read_text(encoding="utf-8").strip().splitlines()[-n:]
    for line in lines:
        d = json.loads(line)
        print(f"  {d['when']}  {d['wall_s']/60:6.1f} min  峰值 {d['peak_mb']:>6} MB  "
              f"rc={d['rc']}  释放={d['released']}  {' '.join(d['cmd'][:3])}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--reap", action="store_true")
    ap.add_argument("--older-than", type=float, default=20.0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--ledger", action="store_true")
    ap.add_argument("--budget-min", type=float, default=45.0)
    ap.add_argument("--force", action="store_true", help="卡不空也跑（不建议）")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)

    if a.ledger:
        show_ledger()
        return 0
    if a.reap:
        print(f"[reap] 收掉存活 >{a.older_than:.0f} min 的残留，共 {reap(a.older_than, a.dry)} 个")
        return 0
    cmd = [c for c in a.cmd if c != "--"]
    if a.check or not cmd:
        return 0 if check() else 1
    if not a.force and not check():
        print("[guard] 拒绝：先 --reap 或等卡空。排队空等 = 白烧额度")
        return 2
    return run_guarded(cmd, a.budget_min)


if __name__ == "__main__":
    sys.exit(main())
