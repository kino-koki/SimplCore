# -*- coding: utf-8 -*-
"""训练/解码速度能力层基准（与当前主干 API 对齐）。

背景
----
`simplcore/core/arch/fastpath.py` 提供三类 opt-in 能力：融合投影
`FusedInGateProjection`、`maybe_compile` 编译封装、`FftPlanCache` 频域核缓存。
它们**默认关闭、关闭时与历史路径逐位等价**，且在 CPU / 无 torch.compile
环境自动降级为等价实现。

本脚本量的是「单 mixer 层前向+反向」的壁钟，不替代
`docs/ALL_GATES_UNIFIED.md` 里的端到端等预算真训报告。

诚实口径
--------
- CPU 上 `maybe_compile` 与 CUDA plan 缓存无收益（`compile_info()` 会降级），
  `fast_proj` 只是把两次 GEMM 合成一次，收益取决于 BLAS/形状；
- `--with-attn` 的 softmax 参照臂**只在评估基准内**，不进架构、不进注册表，
  与 `eval/mqar.py` 的「参考臂必须有位置编码」协议白名单同一定位；
- 流式 `step` 是逐 token Python 循环，作为「流式不是训练路径」的量级对照，
  **不作为加速结论**。

用法：
    python scripts/bench_train_speed.py --mode both --out runs/bench_train_speed.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from simplcore.core.arch.fastpath import compile_info
from simplcore.core.arch.sgc import SpectralGlobalConv, fft_causal_conv


def _sync(device: str) -> None:
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def _timeit(fn, warmup: int, iters: int, device: str):
    for _ in range(warmup):
        fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(device)
    return (time.perf_counter() - t0) / iters


def _make(args, **kw):
    return SpectralGlobalConv(dim=args.dim, num_bases=args.bases,
                              fft_dtype=torch.float32, init_mode="linear",
                              kernel_norm="analytic_l2", **kw).to(args.device)


def bench_train(args):
    torch.manual_seed(0)
    rows = []
    for L in args.L:
        B, D = args.batch, args.dim
        x = torch.randn(B, L, D, device=args.device, dtype=torch.float32)

        def _fwd_bwd(mixer):
            def fn():
                y = mixer(x)
                g = torch.randn_like(y)
                torch.autograd.grad(y, mixer.parameters(), grad_outputs=g,
                                    retain_graph=False)
            return fn

        mixer = _make(args)
        t_fft = _timeit(_fwd_bwd(mixer), args.warmup, args.iters, args.device)

        mixer_fp = _make(args, fast_proj=True)
        t_fp = _timeit(_fwd_bwd(mixer_fp), args.warmup, args.iters, args.device)

        mixer_cc = _make(args, compile_forward=True)
        fwd_cc = mixer_cc.get_forward()
        def cc_fwd_bwd():
            y = fwd_cc(x)
            g = torch.randn_like(y)
            torch.autograd.grad(y, mixer_cc.parameters(), grad_outputs=g)
        t_cc = _timeit(cc_fwd_bwd, args.warmup, args.iters, args.device)

        # 融合+编译同时开
        mixer_both = _make(args, fast_proj=True, compile_forward=True)
        fwd_both = mixer_both.get_forward()
        def both_fwd_bwd():
            y = fwd_both(x)
            g = torch.randn_like(y)
            torch.autograd.grad(y, mixer_both.parameters(), grad_outputs=g)
        t_both = _timeit(both_fwd_bwd, args.warmup, args.iters, args.device)

        # 分块前向（训练侧梯度窗口路径，量级对照）
        def chunk_fwd_bwd():
            out = mixer.forward_chunk(x)
            y = out[0] if isinstance(out, (tuple, list)) else out
            g = torch.randn_like(y)
            torch.autograd.grad(y, mixer.parameters(), grad_outputs=g)
        t_chunk = _timeit(chunk_fwd_bwd, args.warmup, args.iters, args.device)

        # 直接全核卷积（短序列量级对照；只测前向）
        K = mixer.build_kernel(L, device=args.device, dtype=torch.float32)
        t_conv = _timeit(lambda: F.conv1d(x.transpose(1, 2),
                         K.t().contiguous().unsqueeze(1), groups=D,
                         padding=L - 1)[:, :, :L],
                         args.warmup, args.iters, args.device)

        # attention 参照基线（评估协议内，不进架构）
        t_attn = None
        if args.with_attn:
            qkv = nn.Linear(D, 3 * D, device=args.device)
            proj = nn.Linear(D, D, device=args.device)
            def attn_fwd_bwd():
                q, k, v = qkv(x).chunk(3, dim=-1)
                a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(D), dim=-1)
                y = proj(a @ v)
                g = torch.randn_like(y)
                torch.autograd.grad(y, list(qkv.parameters()) + list(proj.parameters()),
                                    grad_outputs=g)
            t_attn = _timeit(attn_fwd_bwd, args.warmup, args.iters, args.device)

        rows.append(dict(L=L, batch=B, dim=D, bases=args.bases,
                         fft_ms=t_fft * 1e3, fft_fastproj_ms=t_fp * 1e3,
                         fft_compile_ms=t_cc * 1e3, fft_both_ms=t_both * 1e3,
                         chunk_ms=t_chunk * 1e3, conv_direct_ms=t_conv * 1e3,
                         attn_ref_ms=(t_attn * 1e3 if t_attn else None),
                         fastproj_speedup_vs_fft=(t_fft / t_fp if t_fp else None),
                         compile_speedup_vs_fft=(t_fft / t_cc if t_cc else None),
                         both_speedup_vs_fft=(t_fft / t_both if t_both else None),
                         attn_speedup_vs_fft=(t_attn / t_fft if t_attn else None)))
        print(f"L={L:5d}  fft={t_fft*1e3:8.3f}ms  fastproj={t_fp*1e3:8.3f}ms  "
              f"compile={t_cc*1e3:8.3f}ms  both={t_both*1e3:8.3f}ms  "
              f"chunk={t_chunk*1e3:8.3f}ms  conv={t_conv*1e3:8.3f}ms  "
              f"attn={(f'{t_attn*1e3:.3f}ms' if t_attn else 'n/a')}")
    return rows


def bench_decode(args):
    """解码/评估态：每次重算频域核 vs 复用已缓存的 (L,D) 核张量。"""
    torch.manual_seed(0)
    rows = []
    D = args.dim
    mixer = _make(args)
    mixer.eval()
    for L in args.L:
        x = torch.randn(args.batch, L, D, device=args.device)
        t_nocache = _timeit(lambda: fft_causal_conv(
            x, mixer.build_kernel(L, device=args.device, dtype=torch.float32),
            torch.float32), args.warmup, args.iters, args.device)
        cached_K = mixer.build_kernel(L, device=args.device, dtype=torch.float32)
        t_cache = _timeit(lambda: fft_causal_conv(x, cached_K, torch.float32),
                          args.warmup, args.iters, args.device)
        rows.append(dict(L=L, decode_nocache_ms=t_nocache * 1e3,
                         decode_cached_ms=t_cache * 1e3,
                         cache_speedup=t_nocache / t_cache if t_cache else None))
        print(f"L={L:5d}  decode nocache={t_nocache*1e3:7.3f}ms  "
              f"cached={t_cache*1e3:7.3f}ms  "
              f"speedup={t_nocache/t_cache:.2f}x")
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--L", type=int, nargs="+", default=[128, 512, 1024, 2048])
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--bases", type=int, default=32)
    p.add_argument("--mode", default="train", choices=["train", "decode", "both"])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--with-attn", action="store_true",
                   help="额外跑 softmax 注意力参照基线（仅评估基准内）")
    p.add_argument("--out", default="runs/bench_train_speed.json")
    a = p.parse_args()
    print(f"device={a.device}  torch={torch.__version__}  "
          f"cuda={torch.cuda.is_available()}")
    print(f"fastpath compile_info: {compile_info()}")
    res = {"device": a.device, "torch": torch.__version__,
           "cuda": torch.cuda.is_available(), "compile_info": compile_info(),
           "config": vars(a)}
    if a.mode in ("train", "both"):
        res["train"] = bench_train(a)
    if a.mode in ("decode", "both"):
        res["decode"] = bench_decode(a)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
