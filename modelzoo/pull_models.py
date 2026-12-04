# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""把蜂群里还没上台的几个模型权重拉全（可断点续传、可校验、可只拉一个）.

为什么单独放在 ``modelzoo/``
---------------------------
这些是**上游第三方模型**：代码在 GitHub、权重在 HF，各有自己的许可证。
它们不属于 SimplCore 的运行时，也不该混进 ``simplcore/`` 包里；
本仓库只保存"怎么把它们拉下来、怎么校验"这件事。

用法::

    python3 modelzoo/pull_models.py --plan            # 只打印计划与所需空间
    python3 modelzoo/pull_models.py --only daisyrose  # 拉一个
    python3 modelzoo/pull_models.py --all             # 拉全部
    python3 modelzoo/pull_models.py --verify          # 只做完整性校验

设计要点
--------
1. **镜像优先**：默认走 ``HF_ENDPOINT=https://hf-mirror.com``，可用 ``--endpoint`` 改；
2. **断点续传**：``hf download`` 自身带续传；git 侧先 ``fetch`` 再 ``reset --hard``，
   半截的 clone 不会被当成完成；
3. **失败不吞**：任何一个 repo 拉不到就记 ``fail`` 并继续下一个，最后汇总非零退出，
   而不是留一个"看起来成功"的空目录；
4. **校验以字节为准**：报告每个目录的实际字节数与文件数，和清单里的期望值比对，
   差超过 2% 就判不完整（HF 的 LFS 文件按分块续传，大小是最便宜的一致性信号）。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "manifest.json"
DEFAULT_DEST = Path(os.environ.get("MODELZOO_HOME", "/root/models"))


def run(cmd, cwd=None, env=None, timeout=60 * 60 * 6, check=False):
    """跑一条命令，返回 (rc, 合并输出). 超时也返回 rc=124，不抛异常."""
    e = dict(os.environ)
    e.setdefault("GIT_TERMINAL_PROMPT", "0")
    if env:
        e.update(env)
    try:
        p = subprocess.run(cmd, cwd=cwd, env=e, capture_output=True, text=True,
                           timeout=timeout, check=False)
        out = (p.stdout or "") + (p.stderr or "")
        return p.returncode, out
    except subprocess.TimeoutExpired as exc:
        return 124, f"timeout after {timeout}s: {exc}"


def have(bin_name: str) -> bool:
    return shutil.which(bin_name) is not None


def safe_size(path: Path) -> float:
    """目录已存在时返回 GB；无权限/不存在一律 0，不让 --plan 崩在权限上."""
    try:
        if not path.exists():
            return 0.0
        return dir_bytes(path)[1] / 2 ** 30
    except OSError:
        return 0.0


def dir_bytes(path: Path) -> tuple[int, int]:
    n = 0
    b = 0
    for p in path.rglob("*"):
        if p.is_file():
            n += 1
            b += p.stat().st_size
    return n, b


def clone_or_update(url: str, dst: Path, log) -> bool:
    """git 侧：已有目录就 fetch+reset，不要用 pull（半截 clone 会卡住）."""
    if (dst / ".git").exists():
        rc1, o1 = run(["git", "-C", str(dst), "fetch", "--depth", "1", "origin"], timeout=1800)
        rc2, o2 = run(["git", "-C", str(dst), "reset", "--hard", "FETCH_HEAD"], timeout=600)
        log(f"  [git] fetch={rc1} reset={rc2}")
        if rc1 != 0:
            log("  [git] " + o1.strip().splitlines()[-1][:200] if o1.strip() else "")
        return rc1 == 0 and rc2 == 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    rc, out = run(["git", "clone", "--depth", "1", "--recursive", url, str(dst)], timeout=3600)
    log(f"  [git] clone rc={rc}")
    if rc != 0 and out.strip():
        log("  [git] " + out.strip().splitlines()[-1][:200])
    return rc == 0


def hf_download(repo: str, dst: Path, endpoint: str, log, allow: str = "") -> bool:
    """HF 侧：优先 hf CLI（2.x），退回 huggingface-cli / hf_hub_download."""
    dst.mkdir(parents=True, exist_ok=True)
    env = {"HF_ENDPOINT": endpoint, "HF_HUB_ENABLE_HF_TRANSFER": "1"}
    if have("hf"):
        cmd = ["hf", "download", repo, "--local-dir", str(dst)]
    elif have("huggingface-cli"):
        cmd = ["huggingface-cli", "download", repo, "--local-dir", str(dst)]
        env["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    else:
        log("  [hf] 没有 hf / huggingface-cli，先 pip install -U huggingface_hub")
        return False
    if allow:
        for pat in [x for x in allow.split(",") if x]:
            cmd += ["--include", pat]
    rc, out = run(cmd, env=env)
    log(f"  [hf] {repo} rc={rc}")
    if rc != 0:
        tail = [l for l in out.strip().splitlines() if l.strip()][-2:]
        for line in tail:
            log("  [hf] " + line[:200])
    return rc == 0


def load_manifest(manifest_path: Path) -> tuple[dict, dict]:
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    return doc["models"], doc.get("tiers", {})


def do_one(name: str, spec: dict, dest: Path, endpoint: str, log, verify_only: bool) -> dict:
    t0 = time.time()
    tgt = dest / name
    res = {"name": name, "dir": str(tgt), "git": None, "hf": [], "ok": False}
    log(f"[pull] {name} -> {tgt}")
    if not verify_only:
        if spec.get("git"):
            res["git"] = clone_or_update(spec["git"], tgt / "code", log)
        for repo in spec.get("hf", []):
            sub = tgt / repo.split("/")[-1].lower()
            res["hf"].append({"repo": repo, "ok": hf_download(repo, sub, endpoint, log,
                                                             spec.get("include", ""))})
    n, b = dir_bytes(tgt) if tgt.exists() else (0, 0)
    gb = b / 2 ** 30
    expect = float(spec.get("size_gb", 0))
    res.update({"files": n, "gb": round(gb, 2), "expect_gb": expect})
    if expect:
        res["ok"] = gb >= expect * 0.98
    elif verify_only:
        res["ok"] = n > 0
    else:
        res["ok"] = any(x["ok"] for x in res["hf"]) or bool(res["git"])
    res["sec"] = round(time.time() - t0, 1)
    log(f"[done] {name}: files={n} {gb:.1f}GB expect={expect}GB ok={res['ok']}")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--dest", default=str(DEFAULT_DEST))
    ap.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    ap.add_argument("--only", default="", help="只处理这一个 key")
    ap.add_argument("--tier", default="core", help="core / video / all，见 manifest.json")
    ap.add_argument("--all", action="store_true", help="等于 --tier all")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--report", default="")
    ap.add_argument("--xcheck", action="store_true", help="和 simplcore.swarm.roster 对体积账")
    a = ap.parse_args(argv)

    specs, tiers = load_manifest(Path(a.manifest))
    dest = Path(a.dest)
    if a.only:
        sel = [a.only]
    elif a.all:
        sel = tiers.get("all", list(specs))
    else:
        sel = tiers.get(a.tier, list(specs))
    unknown = [k for k in sel if k not in specs]
    if unknown:
        print(f"[fail] 清单里没有这些 key：{unknown}")
        return 2
    if getattr(a, "xcheck", False):
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from simplcore.swarm import roster
        except Exception as exc:                     # 不在仓库里跑就跳过
            print(f"[xcheck] 读不到 roster（{exc}），跳过")
        else:
            bad = []
            for k in sel:
                e = next((x for x in roster.ROSTER + roster.PARKED if x.key == k), None)
                if e is None:
                    continue
                sp = specs[k]
                if abs(e.weights_gb - float(sp.get("size_gb", 0))) > 0.5:
                    bad.append((k, e.weights_gb, sp.get("size_gb")))
                if abs(e.gb() - float(sp.get("resident_gb", 0))) > 0.5:
                    bad.append((k + "/resident", e.gb(), sp.get("resident_gb")))
            print("[xcheck] " + ("清单与 roster 一致" if not bad else f"不一致：{bad}"))
            if bad:
                return 3

    lines = []
    log = lambda m: (print(m, flush=True), lines.append(m))
    log(f"[env] dest={dest} endpoint={a.endpoint} hf_cli={have('hf')} git={have('git')} "
        f"transfer={have('hf_transfer_dummy')}")

    if a.plan:
        total = 0.0
        need = 0.0
        resident = 0.0
        for k in sel:
            s = specs[k]
            exp = float(s.get("size_gb", 0))
            got = safe_size(dest / k)
            delta = max(0.0, exp - got)
            res_gb = float(s.get("resident_gb") or 0.0)
            total += exp
            need += delta
            resident += res_gb
            state = "已全" if delta <= 0 else (f"已有 {got:.1f}" if got else "未拉")
            log(f"  - {k:19s} {exp:7.1f} GB  [{state}]  驻留 {res_gb:5.1f} GB  "
                f"{','.join(s.get('hf', [])) or '-'}")
        log(f"[plan] tier={a.only or ('all' if a.all else a.tier)} 权重合计 {total:.1f} GB，"
            f"本次还需 {need:.1f} GB，全驻留要 {resident:.1f} GB")
        if resident > 64:
            log(f"[plan] {resident:.1f} GB > 单卡 64 GB：不能同时驻留，"
                f"按 simplcore.swarm.residency 决定谁让位")
        probe = dest
        while True:
            try:
                shutil.disk_usage(probe).free
                break
            except PermissionError:
                probe = probe.parent
                continue
            except FileNotFoundError:
                if probe == probe.parent:
                    break
                probe = probe.parent
                continue
        free = shutil.disk_usage(probe).free / 2 ** 30
        verdict = "够" if free > need * 1.1 else f"不够（差 {need * 1.1 - free:.1f} GB），先清盘或换 tier"
        log(f"[plan] 目标盘空闲 {free:.1f} GB -> {verdict}")
        if free <= need * 1.1:
            log("[plan] 提醒：先拉 core；parked 里是留档的，别一起拉")
        return 0

    results = [do_one(k, specs[k], dest, a.endpoint, log, a.verify) for k in sel]
    ok = sum(1 for r in results if r["ok"])
    print(f"[summary] {ok}/{len(results)} 完整")
    for r in results:
        if not r["ok"]:
            print(f"  [miss] {r['name']} {r['gb']}GB/{r['expect_gb']}GB")
    if a.report:
        Path(a.report).write_text(json.dumps({"when": time.strftime("%FT%TZ", time.gmtime()),
                                              "results": results},
                                             ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[report] {a.report}")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
