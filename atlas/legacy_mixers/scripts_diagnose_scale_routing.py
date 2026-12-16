# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""多尺度读门诊断：α 到底有没有被用起来，两段核到底有多像。

为什么需要它
------------
"多尺度分层记忆没跑赢单尺度"有两种完全不同的原因，必须分开：

1. **机制惰性**：读门 α 学成了常数（≈1/G），慢段权基本没被选择 → 等于把
   同一条几何 λ 栅格切成两半再平均，只多付一次 FFT。
2. **能力不足**：α 会随内容明显变化，但预算/长度不够让慢段兑现 → 需要
   更长训练或更大预算，而不是改机制。

本脚本给出三组读数把它们区分开：

* ``alpha``      —— 每层每段的 α 均值 / 熵 / 偏离均匀度（随 token 的标准差）。
* ``kernel_cos`` —— 段间核 ``K_g`` 的平均余弦相似度（越接近 1 说明"两段是同
                    一个算子"，读门学不出差别也就不奇怪）。
* ``ablate``     —— 把 α 强制成均匀 1/G 后的 val loss 变化。变化≈0 ⇒ 读门
                    完全不承担信息；变化显著 ⇒ 读门有效但净收益被开销吃掉。

用法::

    python scripts/diagnose_scale_routing.py --ckpt runs/books/ms/best.pt \\
        --data-dir data/processed/books --split val --sequence-length 256
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simplcore.core.model import SimplCoreModel
from simplcore.core.model.config import SimplCoreConfig
from simplcore.core.training.data.dataset import load_split


def _load(ckpt_path: str):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = SimplCoreConfig.from_dict(ck["config"])
    model = SimplCoreModel(cfg)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    return model, cfg


def _mixers(model) -> List[torch.nn.Module]:
    out = []
    for m in model.modules():
        if type(m).__name__ == "SpectralGlobalConv" and getattr(m, "multi_scale", False):
            out.append(m)
    return out


@torch.no_grad()
def _forward_all(model, x: torch.Tensor, batch: int = 4) -> torch.Tensor:
    return torch.cat([model(x[i:i + batch]) for i in range(0, x.shape[0], batch)], 0)


def main() -> None:
    ap = argparse.ArgumentParser(description="多尺度读门诊断")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--sequence-length", type=int, default=256)
    ap.add_argument("--windows", type=int, default=32)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    model, cfg = _load(args.ckpt)
    mixers = _mixers(model)
    if not mixers:
        raise SystemExit("该 ckpt 不是 multi_scale 模型，无需诊断（这是好事：默认关）")

    arr = load_split(args.data_dir, args.split, seq_len=args.sequence_length + 1,
                     verify_hashes=False)
    arr = arr[: args.windows]
    x = torch.from_numpy(arr[:, :-1].astype(np.int64))
    y = torch.from_numpy(arr[:, 1:].astype(np.int64))

    # ---- 1) 抓 α：hook 挂在 scale_route 上，逐层取真实输入 ----
    per_layer: List[Dict[str, float]] = []
    buffers: List[torch.Tensor] = []
    handles = []
    for m in mixers:
        def mk(m=m):
            def hook(_mod, inputs, _out):
                buffers.append(inputs[0].detach().reshape(-1, inputs[0].shape[-1]))
            return hook
        handles.append(m.scale_route.register_forward_hook(mk()))
    _forward_all(model, x)
    for h in handles:
        h.remove()

    idx = 0
    for m in mixers:
        G = int(m.scale_groups)
        a = torch.softmax(m.scale_route(buffers[idx]), dim=-1)
        idx += 1
        per_layer.append({
            "groups": G,
            "mean": [round(float(v), 4) for v in a.mean(0)],
            "per_token_std": round(float(a.std(0).mean()), 4),
            "max_prob_mean": round(float(a.max(-1).values.mean()), 4),
            "entropy": round(float((-(a * (a + 1e-12).log()).sum(-1)).mean()), 4),
            "entropy_uniform": round(math.log(G), 4),
        })

    # ---- 2) 段间核相似度（L=seq_len 处的实际核）----
    cos_rows = []
    for m in mixers:
        ks = [m._build_band_kernel(g, args.sequence_length).float() for g in range(m.scale_groups)]
        flat = [k.reshape(-1) for k in ks]
        cs = []
        for i in range(len(flat)):
            for j in range(i + 1, len(flat)):
                cs.append(float(F.cosine_similarity(flat[i], flat[j], dim=0)))
        cos_rows.append({"pairs": [round(c, 4) for c in cs]})

    # ---- 3) 消融：α 强制均匀 ----
    with torch.no_grad():
        base = _forward_all(model, x)
        base_loss = float(F.cross_entropy(base.reshape(-1, base.shape[-1]), y.reshape(-1)))
        saved = []
        for m in mixers:
            saved.append((m.scale_route.weight.detach().clone(),
                          m.scale_route.bias.detach().clone()))
            m.scale_route.weight.zero_()
            m.scale_route.bias.zero_()
        uni = _forward_all(model, x)
        uni_loss = float(F.cross_entropy(uni.reshape(-1, uni.shape[-1]), y.reshape(-1)))
        for m, (w, b) in zip(mixers, saved):
            m.scale_route.weight.copy_(w)
            m.scale_route.bias.copy_(b)

    out = {
        "ckpt": os.path.abspath(args.ckpt),
        "split": args.split,
        "sequence_length": args.sequence_length,
        "windows": int(x.shape[0]),
        "alpha": per_layer,
        "kernel_cosine": cos_rows,
        "ablation_uniform_alpha": {
            "loss_gate_on": round(base_loss, 5),
            "loss_gate_uniform": round(uni_loss, 5),
            "delta": round(uni_loss - base_loss, 5),
            "note": "delta>0 表示读门有信息量；delta≈0 表示读门等于常数",
        },
    }
    print(json.dumps(out, indent=1, ensure_ascii=False))
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
        print("写入", args.json)


if __name__ == "__main__":
    main()
