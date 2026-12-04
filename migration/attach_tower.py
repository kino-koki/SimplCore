# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""给 Nanbeige（纯文本主干）接上视频视觉塔：教师塔 → 逐块双向谱卷积 → 对齐投到大模型隐层.

为什么塔要单独接、而不是塞进主干
--------------------------------
Nanbeige4.3-33B 是纯文本模型，没有视觉塔。用户要的"原生实时看视频的大视觉塔"
是 Loop 那套 0.543B 塔（169 token/帧、跨帧 O(1) 状态）。接法：

1. 从教师塔捕获每块的 (x, y)，逐块拟合**双向** FIR（看视频没有因果约束）；
2. 块内 MLP 原样保留（教师权重直接搬），这样塔不是空壳；
3. 塔输出 1024 维 → `proj`（1024→7168）对齐到 Nanbeige 的 embed 空间。
   这一步是**闭式岭回归**，用"帧特征 ↔ 字幕 token 嵌入均值"配对拟合。

诚实边界：投影层只做到**嵌入空间粗对齐**（图像/文本落在同一区域），
没有做指令级图文对齐训练，所以图文对话能力不能宣称达到原塔水平。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qwen4_sgc import fit_causal_fir  # noqa: E402
from simplcore.mm.video_tower import SGCBlock, SGCVideoTower, save_tower  # noqa: E402

CAPTIONS = ["一个人在桌前敲键盘", "机器狗在草地上行走", "工厂流水线上的机械臂",
            "城市夜景车流", "会议室里的人在讨论", "手写笔记的特写",
            "一杯热茶冒着白气", "屏幕上的代码滚动"]


def find_vision(model):
    for name, mod in model.named_modules():
        if ("visual" in name or "vision" in name) and hasattr(mod, "blocks"):
            return mod
    return None


def block_parts(blk):
    """把视觉块的 norm / attention / mlp 找出来，名字各版本不一，做兜底."""
    attn = None
    for a in ("attn", "self_attn", "attention"):
        if hasattr(blk, a):
            attn = getattr(blk, a)
            break
    n1 = next((getattr(blk, n) for n in ("layer_norm1", "norm1", "ln_1") if hasattr(blk, n)), None)
    n2 = next((getattr(blk, n) for n in ("layer_norm2", "norm2", "ln_2") if hasattr(blk, n)), None)
    mlp = next((getattr(blk, n) for n in ("mlp",) if hasattr(blk, n)), None)
    return attn, n1, n2, mlp


def mlp_weights(mlp) -> dict | None:
    if mlp is None:
        return None
    lin = [m for m in mlp.modules() if isinstance(m, torch.nn.Linear)]
    if len(lin) < 2:
        return None
    a, b = lin[0], lin[1]
    return {"fc1_w": a.weight.detach().float().cpu(), "fc1_b": (a.bias if a.bias is not None
                                                              else torch.zeros(a.out_features)).detach().float().cpu(),
            "fc2_w": b.weight.detach().float().cpu(), "fc2_b": (b.bias if b.bias is not None
                                                               else torch.zeros(b.out_features)).detach().float().cpu()}


def norm_ab(n) -> tuple[torch.Tensor, torch.Tensor]:
    if n is None:
        return torch.ones(1), torch.zeros(1)
    w = getattr(n, "weight", None)
    b = getattr(n, "bias", None)
    return (w.detach().float().cpu() if w is not None else torch.ones(1),
            b.detach().float().cpu() if b is not None else torch.zeros(1))


def synth_frames(n: int = 8, size: int = 224) -> torch.Tensor:
    """不用真视频也能标定平均传输：条纹 + 移动方块（块沿 x 轴平移，制造"运动")."""
    frames = []
    for t in range(n):
        a = torch.zeros(3, size, size)
        a[:, ::8] = 0.8
        a[::8, :] = 0.25
        x0 = 20 + t * (size - 80) // max(1, n - 1)
        a[:, 60:140, x0:x0 + 60] = torch.tensor([0.95, 0.35, 0.15]).reshape(3, 1, 1)
        frames.append(a)
    return torch.stack(frames).clamp(0, 1).mul(255).to(torch.uint8)


def cmd_dry(a) -> int:
    """不加载任何权重，验证装配链路（形状/流式/保存）."""
    torch.manual_seed(0)
    dim = a.dim
    blocks = []
    for _ in range(a.depth):
        x = torch.randn(256, dim)
        sp = fit_causal_fir(x, torch.roll(x, 2, dims=0) * 0.8, rank=32, taps=a.taps, causal=False)
        blocks.append(SGCBlock(dim, sp["kern"], sp["proj"], a.taps,
                               mlp={"fc1_w": torch.randn(dim * 4, dim) * 0.02,
                                    "fc1_b": torch.zeros(dim * 4),
                                    "fc2_w": torch.randn(dim, dim * 4) * 0.02,
                                    "fc2_b": torch.zeros(dim)}))
    tower = SGCVideoTower(dim=dim, depth=a.depth, patch=a.patch, out_dim=a.out_dim, taps=a.taps)
    tower.set_blocks(blocks)
    out, st = tower(synth_frames())
    print(f"[dry] {a.depth} 块塔：{tuple(out.shape)}，有限 {bool(torch.isfinite(out).all())}，"
          f"每帧 token {out.shape[0] // 8}")
    save_tower(Path(a.out) / "tower" / "tower.pt", tower,
               {"dim": dim, "depth": a.depth, "patch": a.patch, "taps": a.taps,
                "out_dim": a.out_dim, "src": "dry"})
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tower-src", default="/home/user/models/sn9b",
                    help="带视觉塔的教师（Loop 9B 的塔，Apache-2.0）")
    ap.add_argument("--text-src", default="", help="Nanbeige fp8 目录（取 embed 做投影对齐）")
    ap.add_argument("--out", default="/home/user/models/Nanbeige4.3-33B-sgc")
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--depth", type=int, default=24)
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument("--taps", type=int, default=16)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--fps-tokens", type=int, default=196)
    ap.add_argument("--out-dim", type=int, default=7168)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    if a.dry:
        return cmd_dry(a)

    t0 = time.time()
    from transformers import AutoModelForImageTextToText
    model = AutoModelForImageTextToText.from_pretrained(
        a.tower_src, trust_remote_code=True, dtype=torch.bfloat16,
        low_cpu_mem_usage=True).eval()
    vit = find_vision(model)
    if vit is None:
        print("[tower] 教师里找不到视觉塔，停止（不伪造）")
        return 2
    caps: dict[int, tuple] = {}
    handles = []
    for i, blk in enumerate(vit.blocks):
        attn, *_ = block_parts(blk)
        if attn is None:
            continue

        def mk(ii):
            def hook(mod, inp, out):
                x = inp[0] if isinstance(inp, (tuple, list)) else inp
                y = out[0] if isinstance(out, (tuple, list)) else out
                caps[ii] = (x.detach().float().cpu(), y.detach().float().cpu())
            return hook

        handles.append(attn.register_forward_hook(mk(i)))

    frames = synth_frames(a.fps_tokens // 14 + 1)         # 196 token/帧 ≈ 14×14 patch
    proc = None
    try:
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(a.tower_src, trust_remote_code=True)
    except Exception as exc:
        print(f"[tower] processor 加载失败：{exc}")

    from PIL import Image
    if proc is not None:
        imgs = [Image.fromarray(f.permute(1, 2, 0).numpy()) for f in frames]
        batch = proc(text=["<image>"] * len(imgs), images=imgs, return_tensors="pt")
    else:
        batch = {"pixel_values": frames.float().permute(0, 3, 1, 2) / 255.0}
    with torch.no_grad():
        model(**batch)
    for h in handles:
        h.remove()
    print(f"[tower] 捕获 {len(caps)} 块")

    blocks, worst = [], 0.0
    for i in sorted(caps):
        x, y = caps[i]
        x = x.reshape(-1, x.shape[-1])[: a.fps_tokens]
        y = y.reshape(-1, y.shape[-1])[: a.fps_tokens]
        sp = fit_causal_fir(x, y, rank=a.rank, taps=a.taps, causal=False)
        blk_teacher = vit.blocks[i]
        _, n1, n2, mlp = block_parts(blk_teacher)
        mi = mlp_weights(mlp)
        blk = SGCBlock(x.shape[-1], sp["kern"], sp["proj"], a.taps, mlp=mi)
        w1, b1 = norm_ab(n1)
        w2, b2 = norm_ab(n2)
        blk.ln1_w, blk.ln1_b = w1, b1
        blk.ln2_w, blk.ln2_b = w2, b2
        blocks.append(blk)
        m = SGCBlock(x.shape[-1], sp["kern"], sp["proj"], a.taps, mlp=mi)
        o = m(x)[0]
        worst = max(worst, float((o - y).norm() / y.norm()))
        del caps[i]
    tower = SGCVideoTower(dim=a.dim, depth=len(blocks), patch=a.patch,
                          out_dim=a.out_dim, taps=a.taps, max_patches=4096)
    tower.set_blocks(blocks)
    # patch_embed / pos / norm 从教师搬（找不到就留随机初始化，并记录）
    pe = getattr(vit, "patch_embed", None) or getattr(vit, "embeddings", None)
    carried = {}
    if pe is not None and hasattr(pe, "projection"):
        proj = pe.projection
        if proj.weight.shape == tower.patch_embed.weight.shape:
            tower.patch_embed.load_state_dict({"weight": proj.weight.detach().float().cpu(),
                                               "bias": proj.bias.detach().float().cpu()
                                               if proj.bias is not None else torch.zeros(proj.out_channels)})
            carried["patch_embed"] = True
    posw = None
    for n, p in vit.named_parameters():
        if n.endswith("position_embeddings") or n.endswith("pos_embed"):
            posw = p.detach().float().cpu()
            break
    if posw is not None:
        posw = posw.reshape(1, -1, a.dim)
        tower.pos = torch.nn.Parameter(torch.cat(
            [posw, torch.zeros(1, max(0, 4096 - posw.shape[1]), a.dim)], dim=1)[:, :4096])
        carried["pos"] = True

    # 投影层：帧特征 ↔ 字幕嵌入均值，闭式岭回归
    proj_ok = False
    if a.text_src:
        try:
            from tools.fp8_runtime import _ShardReader, _weight_map
            from transformers import AutoTokenizer
            dst = Path(a.text_src)
            tok = AutoTokenizer.from_pretrained(str(dst))
            rd = _ShardReader(dst, _weight_map(dst))
            emb = rd.get("model.embed_tokens.weight").float()
            with torch.no_grad():
                f, _ = tower(frames)
            pooled = f.reshape(len(frames), -1, a.dim).mean(1)          # (T, 1024)
            e = torch.stack([emb[tok(c, add_special_tokens=False).input_ids].mean(0)
                             for c in (CAPTIONS * 4)[: len(frames)]])
            W = torch.linalg.solve(pooled.T @ pooled + 0.05 * torch.eye(a.dim), pooled.T @ e)
            tower.proj.weight.data = W.T.contiguous()
            cos = torch.nn.functional.cosine_similarity(tower.proj(pooled), e, dim=-1).mean()
            print(f"[tower] 投影层闭式对齐完成，帧↔字幕平均 cosine {cos:.3f}")
            proj_ok = True
        except Exception as exc:
            print(f"[tower] 投影对齐失败（塔仍可存，但图文对齐置信度低）：{exc}")

    dstp = Path(a.out) / "tower"
    dstp.mkdir(parents=True, exist_ok=True)
    save_tower(dstp / "tower.pt", tower,
               {"dim": a.dim, "depth": len(blocks), "patch": a.patch, "taps": a.taps,
                "out_dim": a.out_dim, "src": a.tower_src, "carried": carried,
                "proj_aligned": proj_ok, "worst_block_residual": round(worst, 4),
                "tokens_per_frame": a.fps_tokens})
    (dstp / "tower.json").write_text(json.dumps(
        {"src": a.tower_src, "blocks": len(blocks), "worst_residual": round(worst, 4),
         "proj_aligned": proj_ok, "carried": carried,
         "note": "投影层只做嵌入空间粗对齐；跨帧记忆 taps=16 token"}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"[tower] 存 {dstp}，{len(blocks)} 块，最差块残差 {worst:.3f}，用时 "
          f"{(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
