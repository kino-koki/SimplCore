#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""等机器开机，开机就把 9B 身份 SFT 拉起来，跑完把指标取回来.

为什么要这个脚本：卡不是常开的。人守着等开机是浪费；而"开机后手动敲命令"
必然出现忘设环境变量、路径写错、跑完没人看。这个脚本把三件事连成一条：

    poll ssh → 同步代码（git pull，公开仓库）→ 后台拉起 gpu_boot_run.sh
             → 轮询日志 → metrics.json 一出现就 SFTP 取回本地

用法::

    python3 -m simplcore.identity.gpu_watch                # 一直等，开跑后跟日志
    python3 -m simplcore.identity.gpu_watch --once         # 只探一次（看机器在不在）
    python3 -m simplcore.identity.gpu_watch --timeout 7200 # 最多等 2 小时

凭据从环境变量读，不写死在代码里：``GPU_SSH_HOST/PORT/USER/PASS``。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

HOST = os.environ.get("GPU_SSH_HOST", "ssh.zzai.scnet.cn")
PORT = int(os.environ.get("GPU_SSH_PORT", "58222"))
PASS = os.environ.get("GPU_SSH_PASS", "")
CANDIDATE_USERS = [u for u in [os.environ.get("GPU_SSH_USER", ""),
                               "zhuxinyi.2127365920907939842",
                               "zhuxinyi818.2127365920907939842"] if u]
REPO = "https://github.com/kino-koki/SimplCore.git"
SRC = "/root/simplcore_src"
OUT = "/root/runs/identity9b"
LOCAL_OUT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "identity", "gpu")


def _connect(timeout: float = 15.0):
    import paramiko
    key_path = os.environ.get("GPU_SSH_KEY", "")
    pkey = paramiko.RSAKey.from_private_key_file(key_path) if key_path else None
    last: Optional[Exception] = None
    for user in CANDIDATE_USERS:
        try:
            c = paramiko.SSHClient()
            c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            c.connect(HOST, port=PORT, username=user,
                      password=None if pkey else PASS, pkey=pkey,
                      timeout=timeout, allow_agent=False, look_for_keys=False,
                      banner_timeout=timeout)
            return c, user
        except Exception as exc:           # noqa: BLE001 - 逐个用户试是这里的设计
            last = exc
    raise RuntimeError(f"connect failed: {type(last).__name__}: {last}")


def run(c, cmd: str, timeout: float = 120.0) -> Tuple[int, str]:
    ch = c.get_transport().open_session()
    ch.settimeout(timeout)
    ch.exec_command(cmd)
    buf = []
    t0 = time.time()
    while True:
        if ch.recv_ready():
            buf.append(ch.recv(65536))
        elif ch.exit_status_ready():
            while ch.recv_ready():
                buf.append(ch.recv(65536))
            break
        elif time.time() - t0 > timeout:
            buf.append(b"\n[TIMEOUT]\n")
            break
        else:
            time.sleep(0.1)
    return ch.recv_exit_status() if ch.exit_status_ready() else -1, \
        b"".join(buf).decode("utf-8", "replace")


def sync_and_launch(c) -> str:
    code, head = run(c, f"cd {SRC} 2>/dev/null && git rev-parse --short HEAD || echo MISSING")
    if "MISSING" in head:
        run(c, f"git clone {REPO} {SRC}", timeout=600)
    else:
        run(c, f"cd {SRC} && git fetch --all -q && git reset --hard origin/main", timeout=300)
    run(c, f"mkdir -p {OUT}")
    run(c, f"cd {SRC} && nohup bash scripts/gpu_boot_run.sh > {OUT}/boot.log 2>&1 & echo $!",
        timeout=30)
    code, head = run(c, f"cd {SRC} && git rev-parse --short HEAD")
    return head.strip()


def fetch(c, remote: str, local: str) -> bool:
    try:
        os.makedirs(os.path.dirname(local), exist_ok=True)
        sftp = c.open_sftp()
        sftp.get(remote, local)
        sftp.close()
        return True
    except IOError:
        return False


def watch(poll: float = 60.0, timeout: float = 0.0, once: bool = False) -> Dict[str, object]:
    print(f"[watch] target {HOST}:{PORT} users={CANDIDATE_USERS}", flush=True)
    t0 = time.time()
    c = None
    while True:
        try:
            c, user = _connect()
            print(f"[watch] ssh ok as {user} after {int(time.time() - t0)}s", flush=True)
            break
        except Exception as exc:            # noqa: BLE001 - 机器没开就是预期内的
            if once:
                print(f"[watch] offline: {str(exc)[:90]}")
                return {"state": "offline"}
            if timeout and time.time() - t0 > timeout:
                print("[watch] gave up waiting")
                return {"state": "timeout"}
            print(f"[wait] {int(time.time() - t0):4d}s offline: {str(exc)[:60]}", flush=True)
            time.sleep(poll)

    head = sync_and_launch(c)
    print(f"[launch] repo @ {head}, boot_run started", flush=True)
    if once:
        return {"state": "launched", "head": head}

    last_len = 0
    while True:
        code, log = run(c, f"tail -c 4000 {OUT}/boot.log 2>/dev/null", timeout=60)
        if len(log) > last_len:
            print(log[last_len:], end="", flush=True)
            last_len = len(log)
        code, has = run(c, f"test -f {OUT}/metrics.json && echo YES || echo NO")
        if "YES" in has:
            local = os.path.abspath(os.path.join(LOCAL_OUT, "metrics.json"))
            if fetch(c, f"{OUT}/metrics.json", local):
                d = json.load(open(local, encoding="utf-8"))
                print(f"[done] metrics -> {local}", flush=True)
                print(f"[done] core {d['baseline']['core_rate']} -> "
                      f"{d['trained']['core_rate']}, adapter {d['adapter']['file_MB']}MB",
                      flush=True)
                return {"state": "done", "head": head, "metrics": local}
        code, failed = run(c, f"test -f {OUT}/FAILED && cat {OUT}/FAILED || true")
        if failed.strip():
            print(f"[failed] {failed.strip()}", flush=True)
            fetch(c, f"{OUT}/boot.log", os.path.abspath(os.path.join(LOCAL_OUT, "boot.log")))
            return {"state": "failed", "reason": failed.strip()}
        time.sleep(poll)


def probe() -> Dict[str, object]:
    """分清三种情况：端口不通 / 能连但认证被拒 / 能登陆。"""
    import socket
    out: Dict[str, object] = {"host": HOST, "port": PORT}
    try:
        s = socket.create_connection((HOST, PORT), timeout=8)
        banner = s.recv(128).decode("utf-8", "replace").strip()
        s.close()
        out["tcp"] = "open"
        out["banner"] = banner
    except Exception as exc:               # noqa: BLE001
        out["tcp"] = f"closed: {type(exc).__name__}"
        return out
    try:
        c, user = _connect()
        c.close()
        out["auth"] = f"ok as {user}"
    except Exception as exc:               # noqa: BLE001
        out["auth"] = f"rejected: {type(exc).__name__}"
    return out


def main(argv: Optional[List[str]] = None) -> Dict[str, object]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--poll", type=float, default=60.0)
    ap.add_argument("--timeout", type=float, default=0.0)
    a = ap.parse_args(argv)
    if a.probe:
        return probe()
    if not PASS and not a.once:
        print("需要 GPU_SSH_PASS（或先 --once 探活）")
    return watch(poll=a.poll, timeout=a.timeout, once=a.once)


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False))
