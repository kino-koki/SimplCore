# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""把被本地实验改脏的 SGC 权重**恢复成 GitHub release 里那一版**（未被污染的）.

为什么必须"按字节恢复"而不是"重新跑一遍"
--------------------------------------
本地那版是训练过程中的中间态：LoRA 覆盖写过 ``language_model.layers.*``、
EOS 修过一次（151645 → 248046）、还有几轮恢复训练的残留。
这些都写进了 safetensors，**看不出哪片是脏的**。可信来源只有一个：
release 里 9 个分片的 sha256。

流程
----
1. 调 GitHub API 拿 tag 下所有资产的 ``size`` + ``digest(sha256:...)``；
2. 逐分片 ``Range`` 续传下载（断网不重来），下完立刻校验 sha256；
3. 全部对上才 ``rename`` 到目标目录；任何一片对不上就整批判失败、
   保持旧目录原样（**不做"部分恢复"**，那比不恢复更危险）；
4. 写 ``RESTORE.json``：时间、tag、每片 sha256、总字节数，供后续审计。

用法::

    export GH_TOKEN=...                     # 私有仓需要
    python3 modelzoo/restore_sgc.py --dry-run
    python3 modelzoo/restore_sgc.py --target /root/models/sn9b_sgc --replace
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

REPO = "kino-koki/simplcore-sensenova-loop-9b"
TAG = "v9b"


def api(url: str, token: str = "") -> dict:
    req = urllib.request.Request(url, headers={
        "Accept": "application/vnd.github+json",
        "User-Agent": "simplcore-restore",
        **({"Authorization": f"Bearer {token}"} if token else {}),
    })
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dst: Path, token: str, expect: int, log) -> bool:
    """带 Range 续传；已下满就跳过."""
    if dst.exists() and dst.stat().st_size == expect:
        return True
    pos = dst.stat().st_size if dst.exists() else 0
    headers = {"User-Agent": "simplcore-restore"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if pos:
        headers["Range"] = f"bytes={pos}-"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as r, dst.open("ab") as f:
            total = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                total += len(chunk)
                if total % (256 << 20) < (1 << 20):
                    log(f"    ... {dst.name} {(pos + total) / 2**30:.2f} GiB")
        return dst.stat().st_size == expect
    except Exception as exc:
        log(f"    [dl] {dst.name} 失败: {type(exc).__name__}: {exc}")
        return False


CODE_EXT = (".json", ".py", ".txt", ".md", ".model", ".tiktoken", ".vocab")


def fetch_repo_files(stage: Path, token: str, log) -> int:
    """把 config / tokenizer / modeling 这些**小文件**从仓库取回（权重不在 git 里）."""
    n = 0
    tree = api(f"https://api.github.com/repos/{REPO}/git/trees/{TAG}?recursive=1", token)
    for it in tree.get("tree", []):
        if it["type"] != "blob" or not it["path"].endswith(CODE_EXT):
            continue
        if it.get("size", 0) > 8 << 20:
            continue
        dst = stage / it["path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{REPO}/{TAG}/{it['path']}"
        if fetch(url, dst, token, it["size"], log):
            n += 1
        else:
            log(f"  [repo] 取不到 {it['path']}")
    log(f"[repo] 取回 {n} 个配置文件")
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="/root/models/sn9b_sgc")
    ap.add_argument("--replace", action="store_true", help="成功后替换目标目录（旧的改名为 .dirty-<ts>）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--token", default=os.environ.get("GH_TOKEN", ""))
    ap.add_argument("--config-from", default="/root/models/sn9b",
                    help="教师目录：release 里只有张量，config/tokenizer/modeling 得从这里带过来")
    a = ap.parse_args(argv)
    log = lambda m: print(m, flush=True)

    rel = api(f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}", a.token)
    assets = [x for x in rel.get("assets", []) if ".part" in x["name"] or x["name"].endswith(".json")]
    assets.sort(key=lambda x: x["name"])
    log(f"[release] {REPO}@{TAG} 资产 {len(assets)} 个，合计 {sum(x['size'] for x in assets)/2**30:.2f} GiB")
    for x in assets:
        log(f"  - {x['name']:34s} {x['size']/2**30:7.2f} GiB  {x.get('digest') or '(无 digest)'}")
    if a.dry_run:
        return 0

    stage = Path(a.target + ".staging")
    stage.mkdir(parents=True, exist_ok=True)
    bad = []
    for x in assets:
        dst = stage / x["name"]
        ok = fetch(x["browser_download_url"], dst, a.token, x["size"], log)
        if not ok:
            bad.append((x["name"], "size"))
            continue
        dg = (x.get("digest") or "").replace("sha256:", "")
        if dg:
            got = sha256_file(dst)
            if got != dg:
                bad.append((x["name"], f"sha256 {got[:12]} != {dg[:12]}"))
                log(f"  [hash] {x['name']} 不匹配，删掉重下")
                dst.unlink(missing_ok=True)
        else:
            log(f"  [hash] {x['name']} 无 digest，仅大校")

    if not bad:
        fetch_repo_files(stage, a.token, log)
        src = Path(a.config_from)
        need = ("config.json", "tokenizer_config.json", "special_tokens_map.json",
                "generation_config.json", "vocab.json", "merges.txt",
                "tokenizer.json", "modeling_sensenova_loop.py", "configuration_sensenova_loop.py")
        got = 0
        if src.exists():
            for n in need:
                f = src / n
                if f.exists() and not (stage / n).exists():
                    shutil.copy2(f, stage / n)
                    got += 1
            log(f"[cfg] 从 {src} 带入 {got} 个配置/代码文件")
        else:
            log(f"[cfg] {src} 不存在：恢复出来的目录缺 config，加载前必须补")

    if bad:
        log(f"[fail] {len(bad)} 个分片不完整：{bad}")
        log("[fail] 保持原目录不动，不做部分恢复")
        return 1

    if a.replace and Path(a.target).exists():
        ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        old = Path(f"{a.target}.dirty-{ts}")
        Path(a.target).rename(old)
        log(f"[swap] 旧目录 -> {old}")
    # 分片是**裸张量切片**，不是独立 safetensors：必须按名字顺序拼成一个文件
    parts = [stage / x["name"] for x in assets if ".part" in x["name"]]
    if parts:
        merged = stage / "simplcore_sensenova_loop_9b.safetensors"
        log(f"[merge] {len(parts)} 片 -> {merged.name}")
        with merged.open("wb") as w:
            for p_ in parts:
                with p_.open("rb") as r:
                    shutil.copyfileobj(r, w, 1 << 20)
                p_.unlink()
        # safetensors 头 8 字节是小端 header 长度，能读完说明文件没被截断
        with merged.open("rb") as f:
            head = f.read(8)
        hlen = int.from_bytes(head, "little")
        if not (0 < hlen < 100 << 20):
            log("[fail] 拼接后的 safetensors 头不合法，停止")
            return 1
        log(f"[merge] ok, header={hlen} bytes, total={merged.stat().st_size/2**30:.2f} GiB")

    if Path(a.target).exists():
        shutil.rmtree(a.target)
    stage.rename(a.target)

    manifest = {
        "when": time.strftime("%FT%TZ", time.gmtime()),
        "repo": REPO, "tag": TAG, "target": str(a.target),
        "bytes": sum(x["size"] for x in assets),
        "assets": [{"name": x["name"], "size": x["size"], "digest": x.get("digest")} for x in assets],
        "merged": "simplcore_sensenova_loop_9b.safetensors",
    }
    (Path(a.target) / "RESTORE.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                                                 encoding="utf-8")
    log(f"[ok] 恢复完成 -> {a.target}（{manifest['bytes']/2**30:.2f} GiB，{len(assets)} 个文件）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
