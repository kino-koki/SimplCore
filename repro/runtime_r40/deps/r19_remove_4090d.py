# -*- coding: utf-8 -*-
"""R19 — 删除对 RTX 4090D 的现行优化（可重复执行、不动历史记录）。

用户指令：「删除对 4090d 的优化等」。
本地清单 `R19_4090D_删除清单.json` 把 247 处命中分成两类：
  * 现行优化产物（6 个文件）：artifacts/4090d/、docs/RTX4090D_*、
    scripts/train_tuan_{1b,2b}_4090d.sh —— **删除**。
  * 历史记录（CHANGELOG / REVISION_LOG / .archive / README 里的历史叙述）：
    **保留**，历史不该被抹掉；只在 README 末尾 append 一节说明「已撤回」。

用法：python r19_remove_4090d.py <repo_dir> [--dry-run]
"""
from __future__ import annotations
import json, os, sys

CURRENT = (
    "artifacts/4090d/measurement_template.json",
    "docs/RTX4090D_1B_VS_MAMBA2.md",
    "docs/RTX4090D_MEASUREMENTS.md",
    "docs/RTX4090D_TRAINING.md",
    "scripts/train_tuan_1b_4090d.sh",
    "scripts/train_tuan_2b_4090d.sh",
)
# README 里把「目标硬件 = 4090D」的现行段落改成 R19 口径（只替换这几行，不改其它）
README_SWAPS = (
    ("> **单张 RTX 4090D-24GB**", "> **R19 深度循环 1B×64（云端训练，非单卡 24h 战役）**"),
    ("目标硬件 **单张 RTX 4090D-24GB**", "目标硬件 **云端集群（R19 深度循环口径）**"),
    ("2B×24h·4090D", "1B 参数 × 64 轮循环上界（自适应停机）"),
)
APPEND_NOTE = (
    "\n\n## R19：撤回 RTX 4090D 现行优化（append-only）\n\n"
    "按用户指令删除 6 个现行 4090D 战役/优化产物（`artifacts/4090d/`、"
    "`docs/RTX4090D_*`、`scripts/train_tuan_*_4090d.sh`），"
    "CHANGELOG / REVISION_LOG / `.archive` 中的历史记录保留。"
    "部署口径改为「1B 参数 × 64 轮循环上界 + 自适应停机」的云端训练；"
    "固定 64 轮 FLOPs 为 3B 单次前向的 21.3×，**不是省算力方案**，"
    "自适应 r̄≈3 才与 3B 同量级。逐字复述仍不可达。详见 repro/depth_recurrent_r19/。\n"
)


def apply(repo, dry=False):
    out = dict(repo=os.path.abspath(repo), dry_run=bool(dry),
               deleted=[], missing=[], readme_swaps=[], appended=False,
               historical_preserved=[])
    for rel in CURRENT:
        p = os.path.join(repo, rel)
        if os.path.isfile(p):
            out["deleted"].append(rel)
            if not dry:
                os.remove(p)
        else:
            out["missing"].append(rel)
    # README：替换现行口径 + append 说明节
    rp = os.path.join(repo, "README.md")
    if os.path.isfile(rp):
        t = open(rp, encoding="utf-8").read()
        for a, b in README_SWAPS:
            if a in t:
                n = t.count(a)
                out["readme_swaps"].append(dict(frm=a, to=b, count=n))
                if not dry:
                    t = t.replace(a, b)
        if "R19：撤回 RTX 4090D" not in t:
            out["appended"] = True
            if not dry:
                t = t + APPEND_NOTE
        if not dry:
            open(rp, "w", encoding="utf-8").write(t)
    # 历史记录仍在
    for rel in ("CHANGELOG.md", "REVISION_LOG.md", ".archive"):
        if os.path.exists(os.path.join(repo, rel)):
            out["historical_preserved"].append(rel)
    # 删后复核：现行文件必须全不存在
    out["postcheck_current_remaining"] = [
        rel for rel in CURRENT if os.path.isfile(os.path.join(repo, rel))]
    out["ok"] = bool(len(out["postcheck_current_remaining"]) == 0
                     and len(out["historical_preserved"]) >= 2)
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: r19_remove_4090d.py <repo_dir> [--dry-run]"); sys.exit(2)
    r = apply(sys.argv[1], dry="--dry-run" in sys.argv)
    print(json.dumps(r, ensure_ascii=False, indent=2))
    sys.exit(0 if r["ok"] else 1)
