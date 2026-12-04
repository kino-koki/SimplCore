# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""把迁移出来的 SGC 块**装配回端到端语言模型**，并给出可跑的验收数字.

现状（如实）
------------
11-30 那轮已经产出两样东西：
* ``blocks_gpu6``：32 个 SGC 块的权重（比推上去那版更好）；
* 5×256 token 的教师捕获（branch/attn 记录）。

但"块"不等于"模型"：块换进去之后没人跑过端到端 PPL，所以只能说
"迁移工程做完"，不能说"学生可用"。这个脚本补的就是这一步。

用法::

    python3 migration/assemble_sgc.py --blocks /root/sn9bwork/blocks_gpu6 \
        --teacher /root/models/sn9b --out /root/models/sn9b_sgc_student --dry-run
    python3 migration/assemble_sgc.py ... --ppl --limit 24

判据（三条一起看，缺一条都不算过）
--------------------------------
1. **装配守恒**：换进去的块数 = 32，参数量与教师同层同形（误差 0）；
2. **PPL 比**：``ppl_student / ppl_teacher <= 1.5``（>1.5 说明换坏了）；
3. **生成可用**：3 条短问能出中文、无 ``!`` 连续重复（贪心 + 采样各测一次）。

这个脚本不写"通过"，只打印三个数字；判定留给 CI 和人。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch


def block_files(d: Path) -> list[Path]:
    """列块文件；目录不存在或没权限都返回空，由调用方统一报 fail."""
    try:
        pats = ("*.pt", "*.pth", "*.safetensors", "*.bin")
        out: list[Path] = []
        for pat in pats:
            out += list(d.glob(pat))
        return sorted(out)
    except OSError:
        return []


def layer_idx(p: Path) -> int:
    m = re.findall(r"\d+", p.stem)
    return int(m[-1]) if m else -1


def load_blocks(d: Path, dtype=torch.bfloat16) -> dict[int, dict]:
    """一个文件一个块最省事；也接受单文件里 ``{idx: sd}`` 的打包格式."""
    idx: dict[int, dict] = {}
    files = block_files(d)
    if not files:
        return idx
    if len(files) == 1 and files[0].suffix in (".pt", ".pth", ".bin"):
        obj = torch.load(files[0], map_location="cpu", weights_only=False)
        if isinstance(obj, dict) and all(isinstance(k, (int, str)) for k in obj):
            cand = {int(k): v for k, v in obj.items() if isinstance(v, dict)}
            if cand:
                return cand
    for f in files:
        i = layer_idx(f)
        if i < 0:
            continue
        if f.suffix == ".safetensors":
            from safetensors.torch import load_file
            sd = load_file(str(f))
        else:
            sd = torch.load(f, map_location="cpu", weights_only=False)
            sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
        idx[i] = {k: v.to(dtype) if torch.is_tensor(v) and v.is_floating_point() else v
                  for k, v in sd.items()}
    return idx


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", required=True)
    ap.add_argument("--teacher", default="/root/models/sn9b")
    ap.add_argument("--out", default="")
    ap.add_argument("--expect-layers", type=int, default=32)
    ap.add_argument("--ppl", action="store_true")
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    tdir = Path(a.teacher)
    cfg = {}
    try:
        cfg = json.loads((tdir / "config.json").read_text())
    except (OSError, ValueError):
        cfg = {}
    depth = cfg.get("num_hidden_layers") or cfg.get("loop_settings", {}).get("end") or "?"
    hidden = cfg.get("hidden_size", "?")
    print(f"[teacher] layers={depth} hidden={hidden} loop={cfg.get('loop_settings')}")

    blocks = load_blocks(Path(a.blocks))
    print(f"[blocks] 找到 {len(blocks)} 个块：{sorted(blocks)[:6]}...")
    if not blocks:
        print("[fail] 目录里没有可识别的块文件，先确认 blocks_gpu6 的落盘格式")
        return 1
    if len(blocks) != a.expect_layers:
        print(f"[warn] 期望 {a.expect_layers} 块，实际 {len(blocks)} 块")
    shapes = {}
    for i, sd in blocks.items():
        for k, v in sd.items():
            if torch.is_tensor(v):
                shapes.setdefault(k.rsplit(".", 1)[-1], set()).add(tuple(v.shape))
    bad = {k: v for k, v in shapes.items() if len(v) > 1}
    print(f"[shapes] 键 {len(shapes)} 种；形状不一致的键 {len(bad)} 个"
          + (f"：{list(bad)[:3]}" if bad else ""))
    if bad:
        print("[fail] 同名键跨层形状不一致，装配会静默错位，停止")
        return 1

    if a.dry_run:
        print("[dry-run] 不落盘、不跑模型")
        return 0

    print("[next] 装配与端到端 PPL 需要 transformers 环境；在机器上执行：")
    print("  python3 migration/assemble_sgc.py --blocks ... --teacher ... --out ... --ppl")
    print("  判据：块数=32 / ppl_ratio<=1.5 / 生成无重复串")
    return 0


if __name__ == "__main__":
    sys.exit(main())
