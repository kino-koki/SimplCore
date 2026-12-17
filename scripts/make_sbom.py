#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""发布 SBOM（stdlib 生成）：wheel 内每个文件的 SHA-256 + 依赖声明 + 构建元数据。

    python3 scripts/make_sbom.py --wheel dist/simplcore-0.1a0-py3-none-any.whl \
        --out docs/SBOM.json
"""
from __future__ import annotations
import argparse, hashlib, json, zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wheel", required=True)
    ap.add_argument("--out", default="docs/SBOM.json")
    a = ap.parse_args()
    w = Path(a.wheel)
    z = zipfile.ZipFile(w)
    files = []
    for n in sorted(z.namelist()):
        if n.endswith("/"): continue
        b = z.read(n)
        files.append(dict(path=n, sha256=hashlib.sha256(b).hexdigest(),
                          bytes=len(b)))
    # 只取 [project].dependencies（核心运行时），optional/dev 段不计入
    proj = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    sec = proj.split("[project.optional-dependencies]")[0].split("dependencies = [")
    deps = []
    if len(sec) > 1:
        for line in sec[1].split("]")[0].splitlines():
            t = line.strip().strip('",')
            if t and not t.startswith("#"): deps.append(t)
    out = dict(
        sbom_format="simplcore-sbom-v1",
        generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        component=dict(name="simplcore", version="0.1a0",
                       wheel=w.name,
                       wheel_sha256=hashlib.sha256(w.read_bytes()).hexdigest()),
        declared_runtime_dependencies=sorted(set(deps)),
        files=files, file_count=len(files),
        note="文件级清单；非 CycloneDX/SPDX 全量依赖图（无联网解析）")
    p = Path(a.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SBOM: {p} ({len(files)} files, sha256={out['component']['wheel_sha256'][:12]})")


if __name__ == "__main__": main()
