# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""按多个序列长度评测同一个 checkpoint 的 ppl / top1（长度外推扫描）。

为什么要单独一个脚本
--------------------
训练侧只在一个 ``seq_len`` 上评估；而"多尺度分层记忆"的价值假设全在
**更长的上下文**里（λ 大的通道在短窗口内不可辨识）。要验证这个假设，
必须用同一个权重、同一段 held-out 文本，在 L=128/256/512/1024 上逐点读数，
且口径固定：非重叠窗口、token 级交叉熵求和、不做任何滑窗平均。

用法::

    python scripts/eval_length_ppl.py --ckpt runs/books/ms/best.pt \\
        --data-dir data/processed/books --split test --lengths 256 512 1024
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import List

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simplcore.core.model import SimplCoreModel
from simplcore.core.model.config import SimplCoreConfig
from simplcore.core.training.data.dataset import load_split


def _load(ckpt_path: str, device: torch.device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = SimplCoreConfig.from_dict(ck["config"])
    model = SimplCoreModel(cfg)
    model.load_state_dict(ck["model"], strict=True)
    model.to(device).eval()
    return model, cfg


@torch.no_grad()
def _eval_at(model, arr: np.ndarray, length: int, batch: int) -> dict:
    """arr 是 (n, length+1) 的窗口；x=[:, :-1] / y=[:, 1:]。"""
    x = torch.from_numpy(arr[:, :-1].astype(np.int64))
    y = torch.from_numpy(arr[:, 1:].astype(np.int64))
    nll, hit, cnt = 0.0, 0.0, 0
    for i in range(0, x.shape[0], batch):
        xb, yb = x[i:i + batch], y[i:i + batch]
        lg = model(xb)
        nll += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]),
                                     yb.reshape(-1), reduction="sum"))
        hit += float((lg.argmax(-1) == yb).float().sum())
        cnt += int(yb.numel())
    mean = nll / cnt
    return {"length": length, "windows": int(x.shape[0]),
            "tokens": cnt, "nll": mean,
            "ppl": math.exp(mean), "bits_per_token": mean / math.log(2),
            "top1": hit / cnt}


def main() -> None:
    ap = argparse.ArgumentParser(description="多长度 ppl 评测")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--lengths", type=int, nargs="+", default=[128, 256, 512, 1024])
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    device = torch.device("cpu")
    model, _cfg = _load(args.ckpt, device)
    rows: List[dict] = []
    for L in args.lengths:
        arr = load_split(args.data_dir, args.split, seq_len=L + 1,
                         verify_hashes=False)
        r = _eval_at(model, arr, L, args.batch)
        rows.append(r)
        print(f"[{os.path.basename(os.path.dirname(args.ckpt))}] "
              f"L={L:5d}  ppl={r['ppl']:.4f}  bpt={r['bits_per_token']:.4f}  "
              f"top1={r['top1']:.3f}  (windows={r['windows']}, tokens={r['tokens']})")
    out = {"ckpt": os.path.abspath(args.ckpt), "split": args.split, "rows": rows}
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
        print("写入", args.json)


if __name__ == "__main__":
    main()
