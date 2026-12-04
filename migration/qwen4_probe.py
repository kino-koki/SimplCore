# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""Qwen4-35B-A3B 迁移前的"结构对账"：不加载权重，只算清楚要动谁、要多久.

为什么先做这一步
----------------
35B MoE 有 40 层，其中 **30 层是线性注意力（linear_attention）**、
只有 **10 层是全注意力（full_attention，每 4 层一次）**。所以"零注意力"这个目标
不是把 40 层全换掉：

* 10 层全注意力 → 换成 **SGC 因果谱卷积**（这是真正要去掉的注意力）；
* 30 层线性注意力 → **保持原样**（它们本来就是 O(L) 递推，没有 KV cache，
  换掉只会破坏它的递归状态）；
* 视觉塔（depth 27 / dim 1152 / patch 16 / out 2048）→ 整塔换 **SGCVisionEncoder**
  （我们那款能流式看动态视频的谱卷积塔）；
* MoE（256 专家 / top-8 / 每专家 512 中间维）→ **原样继承**，它不含注意力。

跑完输出一份 ``runs/qwen4_plan.json``，含每阶段耗时估算与 120 分钟预算判定。
本地就能跑（不碰权重、不占卡）。
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

HF_CFG = "https://huggingface.co/{repo}/raw/main/config.json"


def fetch_config(repo: str) -> dict:
    with urllib.request.urlopen(HF_CFG.format(repo=repo), timeout=30) as r:
        return json.loads(r.read().decode())


def census(cfg: dict) -> dict:
    t = cfg.get("text_config", cfg)
    layers = t.get("layer_types") or []
    n = t.get("num_hidden_layers") or len(layers)
    full = [i for i, k in enumerate(layers) if k == "full_attention"]
    lin = [i for i, k in enumerate(layers) if k != "full_attention"]
    h = t["hidden_size"]
    heads, kv = t["num_attention_heads"], t["num_key_value_heads"]
    hd = t["head_dim"]
    attn_dim = heads * hd
    # 每层注意力参数（q/k/v/o），o 与 q 同形
    attn_p = attn_dim * h + 2 * (kv * hd) * h + h * attn_dim
    moe_p = t["num_experts"] * 3 * h * t["moe_intermediate_size"]
    shared_p = 3 * h * t["shared_expert_intermediate_size"]
    per_layer = moe_p + shared_p + attn_p
    v = cfg.get("vision_config", {})
    vit_p = None
    if v:
        d, ffn = v["hidden_size"], v["intermediate_size"]
        depth = v["depth"]
        ps = v.get("patch_size") or v.get("patch") or 14
        vit_p = depth * (4 * d * d + 2 * d * ffn) + 3 * ps * ps * d
    return {
        "layers": n, "full_attn_layers": full, "linear_layers": lin,
        "hidden": h, "attn_dim": attn_dim, "heads": heads, "kv_heads": kv, "head_dim": hd,
        "moe": {"experts": t["num_experts"], "top_k": t["num_experts_per_tok"],
                "experts_per_layer_params": moe_p, "shared_params": shared_p},
        "attn_params_per_layer": attn_p, "params_per_layer": per_layer,
        "total_params_b": round((per_layer * n + 2 * t["vocab_size"] * h) / 1e9, 2),
        "vocab": t["vocab_size"], "tie_embeddings": cfg.get("tie_word_embeddings",
                                                           t.get("tie_word_embeddings")),
        "vision": v and {k: v[k] for k in ("depth", "hidden_size", "intermediate_size",
                                          "patch_size", "out_hidden_size", "spatial_merge_size")},
        "vision_params_m": None if vit_p is None else round(vit_p / 1e6, 1),
    }


def budget(c: dict, cfg: dict, *, net_mbps: float, disk_gbps: float,
           tokens: int, eval_samples: int) -> dict:
    """按真实结构算 2 小时表。所有假设都写出来，不藏."""
    fp8_gb = float(c.get("fp8_repo_gb") or 0)
    dl_min = fp8_gb * 1000 / net_mbps / 60 if net_mbps else 0
    # 一次全模型前向要把所有层权重从盘读到卡：总量 ≈ 总参数 × 1 字节(FP8)
    w_gb = c["total_params_b"]
    one_pass_s = w_gb / disk_gbps
    cap_min = (one_pass_s * 1) / 60                       # 一批 512 token 一次过
    fit_min = len(c["full_attn_layers"]) * 0.9 / 60       # 每层闭式谱拟合 ~54 s(含 FFT)
    vit_min = 2.5 / 60
    asm_min = (w_gb * 1.05) / disk_gbps / 60 * 1.6         # 重写一遍 + 校验
    ver_min = (eval_samples * one_pass_s * 0.6) / 60
    phases = {
        "1_下载FP8": round(dl_min, 1),
        "2_结构对账": 1.0,
        "3_教师捕获(1批×%d token)" % tokens: round(cap_min, 1),
        "4_谱块拟合(%d 层)" % len(c["full_attn_layers"]): round(fit_min, 1),
        "5_视觉塔换SMM": round(vit_min, 1),
        "6_装配写盘": round(asm_min, 1),
        "7_PPL与生成验收(%d 样本)" % eval_samples: round(ver_min, 1),
    }
    total = round(sum(phases.values()), 1)
    return {"phases_min": phases, "total_min": total,
            "budget_min": 120, "ok": total <= 120,
            "headroom_min": round(120 - total, 1),
            "assumptions": {"net_mbps": net_mbps, "disk_gbps": disk_gbps,
                            "tokens": tokens, "eval_samples": eval_samples}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--config", default="", help="本地 config.json（有就用，不去网络）")
    ap.add_argument("--fp8-gb", type=float, default=60.2, help="FP8 仓实际体积")
    ap.add_argument("--net-mbps", type=float, default=45.0)
    ap.add_argument("--disk-gbps", type=float, default=3.2)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--eval-samples", type=int, default=24)
    ap.add_argument("--out", default="runs/qwen4_plan.json")
    a = ap.parse_args(argv)

    cfg = json.loads(Path(a.config).read_text()) if a.config else fetch_config(a.repo)
    c = census(cfg)
    c["fp8_repo_gb"] = a.fp8_gb
    b = budget(c, cfg, net_mbps=a.net_mbps, disk_gbps=a.disk_gbps,
               tokens=a.tokens, eval_samples=a.eval_samples)

    print(f"[qwen4] {a.repo}")
    print(f"  层 {c['layers']}：全注意力 {len(c['full_attn_layers'])} 层 "
          f"{c['full_attn_layers']}；线性注意力 {len(c['linear_layers'])} 层（保留）")
    print(f"  hidden {c['hidden']} / attn_dim {c['attn_dim']} "
          f"({c['heads']}×{c['head_dim']}, kv {c['kv_heads']})")
    print(f"  MoE {c['moe']['experts']} 专家 top-{c['moe']['top_k']}，"
          f"每层 {c['moe']['experts_per_layer_params']/1e6:.0f}M，"
          f"共享专家 {c['moe']['shared_params']/1e6:.0f}M")
    print(f"  总参数 {c['total_params_b']}B（vocab {c['vocab']}，"
          f"tie={c['tie_embeddings']}）")
    print(f"  视觉塔 {c['vision']}  ≈ {c['vision_params_m']}M 参数 → 换 SGCVisionEncoder")
    print(f"  替换收益：每层注意力 {c['attn_params_per_layer']/1e6:.1f}M × "
          f"{len(c['full_attn_layers'])} = "
          f"{c['attn_params_per_layer']*len(c['full_attn_layers'])/1e9:.2f}B 参数被谱卷积取代")
    print("[budget] 120 分钟表：")
    for k, v in b["phases_min"].items():
        print(f"    {k:28s} {v:6.1f} min")
    print(f"    合计 {b['total_min']} min -> {'PASS' if b['ok'] else 'FAIL'}"
          f"（余量 {b['headroom_min']} min）")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"repo": a.repo, "census": c, "budget": b,
                                       "config": cfg}, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(f"[out] {a.out}")
    return 0 if b["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
