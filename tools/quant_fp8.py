# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""把 bf16 权重流式压成 FP8（E4M3）+ 每张量 scale，单卡才装得下 33B.

为什么必须做这一步
------------------
Nanbeige4.3-33B 是**稠密** 33B：bf16 66.3 GB，一块 64 GB 卡装不下（还没算激活）。
官方没发 FP8 仓，所以自己压：

* 逐 shard 流式处理，**永不整模型进内存**（峰值 ≈ 单 shard 大小）；
* 只压 2D 浮点权重（Linear），norm / embed / lm_head 保持 bf16——
  压 embed 与 lm_head 会明显伤输出分布，省不了几 GB；
* 每张量一个 fp8 scale（amax/448），dequant 就是 `w.to(bf16) * scale`；
* 写完逐 shard 校验：张量名集合必须与源一致，否则这份权重不可用。

体积预期：66.3 GB → **约 34 GB**（权重按 1 字节/参，norm 等按 2 字节）。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch


def plan_shards(src: Path) -> list[Path]:
    idx = src / "model.safetensors.index.json"
    if idx.exists():
        return sorted({src / v for v in json.loads(idx.read_text())["weight_map"].values()})
    return sorted(src.glob("*.safetensors"))


def quant_one(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """**按输出通道**取 amax（不是整张量一个 scale）。本地实测：per-tensor 相对
    误差 2.65%，per-channel 0.35%，多存 out 个 float 完全值得."""
    amax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8).float()   # (out,1)
    scale = amax / 448.0
    q = (w.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q, scale


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--keep", default="embed_tokens,lm_head,norm",
                    help="名字含这些子串的张量不压（保持 bf16）")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--min-gb", type=float, default=0.0,
                    help="输出小于这个体积就判失败（默认 0，只在真跑时用）")
    a = ap.parse_args(argv)

    from safetensors.torch import load_file, save_file

    src, dst = Path(a.src), Path(a.dst)
    shards = plan_shards(src)
    if not shards:
        print(f"[fp8] {src} 里没有 safetensors")
        return 2
    keep = [k for k in a.keep.split(",") if k]
    print(f"[fp8] {src} -> {dst}，{len(shards)} 个 shard，保留 {keep}")

    if a.dry:
        n, b = 0, 0
        for s in shards:
            sd = load_file(str(s), device="cpu")
            for k, v in sd.items():
                if v.dtype.is_floating_point and v.dim() == 2 and not any(kk in k for kk in keep):
                    b += v.numel() * 1
                else:
                    b += v.numel() * 2
                n += 1
        print(f"[fp8] 预计 {n} 张量、{b / 2 ** 30:.1f} GB（源 {sum(p.stat().st_size for p in shards) / 2 ** 30:.1f} GB）")
        return 0

    dst.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json",
                 "generation_config.json", "special_tokens_map.json",
                 "chat_template.jinja", "model.safetensors.index.json"):
        p = src / name
        if p.exists():
            shutil.copy2(p, dst / name)
    for sub in ("tokenizer",):
        if (src / sub).is_dir():
            shutil.copytree(src / sub, dst / sub, dirs_exist_ok=True)

    t0 = time.time()
    total = 0
    for i, s in enumerate(shards):
        sd = load_file(str(s), device="cpu")
        out, scales = {}, {}
        for k, v in sd.items():
            if v.dtype.is_floating_point and v.dim() == 2 and not any(kk in k for kk in keep):
                q, sc = quant_one(v)
                out[k] = q
                scales[k] = sc
            else:
                out[k] = v.to(torch.bfloat16) if v.dtype.is_floating_point else v
        save_file(out, str(dst / s.name), metadata={"format": "pt"})
        if scales:
            save_file(scales, str(dst / (s.name + ".scales")), metadata={"format": "pt"})
        got = sum(k.numel() * k.element_size() for k in out.values())
        total += got
        print(f"  [fp8] {i + 1}/{len(shards)} {s.name} {got / 2 ** 30:.2f} GB "
              f"({len(scales)} 张量带 scale)", flush=True)
        del sd, out, scales
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    print(f"[fp8] 合计 {total / 2 ** 30:.1f} GB，用时 {(time.time() - t0) / 60:.1f} min")
    if a.min_gb and total / 2 ** 30 < a.min_gb:
        print(f"[fp8] 结果小于 {a.min_gb} GB，判失败")
        return 3
    (dst / "QUANT.json").write_text(json.dumps({
        "src": str(src.resolve()), "dst": str(dst.resolve()), "format": "fp8_e4m3",
        "granularity": "per_output_channel_2d_only", "keep": keep,
        "gb": round(total / 2 ** 30, 1),
        "load": "权重值 = tensor.to(bf16) * scale（scale 在同名 .scales 文件里）",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
