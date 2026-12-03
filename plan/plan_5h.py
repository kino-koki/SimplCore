# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""5 小时预算：把"迁移 + 恢复"拆成可核算的四段，并给出**需要多少算力才够**.

为什么写成程序而不是写死一张表：本机只有 0.12 TFLOPS，云上那块 HCU 的实测
吞吐还没拿到。硬编一个"总时长 4.2 小时"就是编数。这里只做三件事：

1. 用**已知量**算固定开销：字节数 ÷ 实测带宽（本机热启 157 MB / 0.70 s ≈ 224 MB/s）；
2. 把训练段写成 ``token / tok_per_s``，而 ``tok_per_s = 有效算力 / 51 GFLOP``
   ——51 GFLOP/token 是 9B 实测出来的（0.42 s/token @ 120.6 GFLOPS）；
3. 给出 10/20/40 TFLOPS 三档，明确哪一档能在 5 小时内收工；开机第一件事是实测
   真实吞吐，然后重算并按 gate 选 epoch 数。
"""
from __future__ import annotations

import argparse
import json
from typing import Dict, List, Optional

# ---- 已实测的常数（不要改，除非重测） ----
CPU_GFLOPS = 120.6            # 本机 2 核，512×4096×11008 GEMM 前+后向
CPU_S_PER_TOKEN = 0.42        # 9B 每 token 训练（同一实测）
GFLOP_PER_TOKEN = CPU_GFLOPS * CPU_S_PER_TOKEN     # ≈ 50.7
DISK_MBPS = 224.0             # 热启 157 MB / 0.70 s

# ---- 体量（GB，bf16 权重） ----
ASSETS = {
    "loop9b_sgc": 18.8,       # 本机现有 11 分片 / 18.832 GB
    "daisyrose-27b": 54.0,    # 27B × 2 B
    "overall-8b": 16.0,
    "qwen3-vl-8b": 16.0,      # 视频理解
    "siglip-so400m": 0.4,     # 视觉塔（0.543B 实算，见 video_vlm.cost_report）
    "qwen-image": 40.0,       # 生图不变，按需拉
}
API_ONLY = ["pika-h3-flex"]    # 商用 API：不下载、不迁移

# 5 小时关键路径上必须有的一批：主干、视觉塔、快速 Agent、路由前端、视频理解。
# 生图（qwen-image 40 GB）不在关键路径上——它这轮不改，可以后拉，别让它挤掉训练窗口。
CRITICAL = ["loop9b_sgc", "siglip-so400m", "daisyrose-27b", "overall-8b",
            "qwen3-vl-8b"]

TOKENS = {"knowledge_sft": 1_720_000, "persona_sft": 652_000}


def tok_per_s(tflops: float) -> float:
    return tflops * 1e12 / (GFLOP_PER_TOKEN * 1e9)


def plan(net_mbps: float = 60.0, tflops: float = 10.0,
         epochs_knowledge: int = 1, epochs_persona: int = 1,
         eval_frac: float = 0.10, buffer_min: float = 20.0,
         assets: Optional[List[str]] = None) -> Dict[str, object]:
    names = assets or list(CRITICAL)
    gb = sum(ASSETS[n] for n in names)

    download_min = gb * 1024 / net_mbps / 60.0
    # 迁移：读一遍 + 写一遍（kept 原样搬，attn 换 SGC；写入量按 0.85× 算）
    migrate_min = gb * 1024 * 1.85 / DISK_MBPS / 60.0
    train_tokens = (TOKENS["knowledge_sft"] * epochs_knowledge +
                    TOKENS["persona_sft"] * epochs_persona)
    tps = tok_per_s(tflops)
    train_min = train_tokens / tps / 60.0
    eval_min = train_min * eval_frac
    total_h = (download_min + migrate_min + train_min + eval_min + buffer_min) / 60.0

    return {
        "assumptions": {"net_mbps": net_mbps, "effective_tflops": tflops,
                        "disk_mbps": DISK_MBPS,
                        "gflop_per_token": round(GFLOP_PER_TOKEN, 1),
                        "epochs": [epochs_knowledge, epochs_persona]},
        "assets_gb": round(gb, 1), "api_only": API_ONLY,
        "phases_min": {"download": round(download_min, 1),
                       "migrate": round(migrate_min, 1),
                       "train": round(train_min, 1),
                       "eval": round(eval_min, 1),
                       "buffer": buffer_min},
        "train_tokens": train_tokens,
        "tok_per_s": round(tps, 1),
        "total_hours": round(total_h, 2),
        "fits_5h": total_h <= 5.0,
    }


def sweep(net_mbps: float = 60.0) -> List[Dict[str, object]]:
    out = []
    for tf in (10.0, 20.0, 40.0):
        for ek, ep in ((1, 1), (2, 2)):
            r = plan(net_mbps=net_mbps, tflops=tf, epochs_knowledge=ek,
                     epochs_persona=ep)
            out.append({"tflops": tf, "epochs": f"{ek}+{ep}",
                        "tok_per_s": r["tok_per_s"], "train_h": round(r["phases_min"]["train"] / 60, 2),
                        "total_h": r["total_hours"], "fits_5h": r["fits_5h"]})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--net-mbps", type=float, default=60.0)
    ap.add_argument("--tflops", type=float, default=10.0)
    ap.add_argument("--epochs-knowledge", type=int, default=1)
    ap.add_argument("--epochs-persona", type=int, default=1)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--assets", choices=("critical", "all"), default="critical")
    a = ap.parse_args(argv)
    if a.sweep:
        print(json.dumps(sweep(a.net_mbps), ensure_ascii=False, indent=2))
        return 0
    names = CRITICAL if a.assets == "critical" else list(ASSETS)
    r = plan(a.net_mbps, a.tflops, a.epochs_knowledge, a.epochs_persona,
             assets=names)
    print(json.dumps(r, ensure_ascii=False, indent=2))
    return 0 if r["fits_5h"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
