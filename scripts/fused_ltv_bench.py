#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 AB 候选：逐通道 LTV 的**分组融合** matmul（谱核线性融合的 LTV 延伸）。

`_selective_parallel_M_pc` 对 M 个极点族各做 2 次 `tri (L,L) @ X (B,L,d)`
共 2M 次 BLAS 调用。把 M 个 (B,L,d) 沿末维 concat 成 (B,L,M·d)，
只需 **2 次更宽的 GEMM**，再切片拆回。与最初「谱核线性融合」轴同构：
纯实现级重写，零新增参数、零新增算子、LTV/纯度/O(1) 状态全不破。

若能把 pc_M2_a20 每步从 0.054 压到接近标量门 0.035，
严格等成本步数就回到 ~1172，配合它已实证更强的表达力
（阶段1 探路 1172 步 bpc 2.4959 vs mamba 2.5164 = −0.0205）
⇒ 这才是「便宜+高效+基于 SGC 数学本质」的翻盘正路。
"""
from __future__ import annotations
import sys, time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
import numpy as np
from np_autograd import Tensor, concat
import perchannel_ltv_probe as X


def par_fused(u, a_m):
    Bsz, L, dd = u.shape
    M = len(a_m)
    tri = Tensor(np.tril(np.ones((L, L))))
    A = concat([a.log() for a in a_m], axis=-1)          # (B,L,M*d)
    Lam = (tri @ A).exp()
    Ucat = concat([u] * M, axis=-1)                      # (B,L,M*d)
    S = tri @ (Ucat / Lam)
    Z = Lam * S
    out = None
    for m in range(M):
        z = Z[:, :, m * dd:(m + 1) * dd].real()
        out = z if out is None else out + z
    return out * (1.0 / M)


def main():
    print("=== 对偶（分组融合 vs 原逐族 tri@）===", flush=True)
    for M in (1, 2, 4):
        rng = np.random.default_rng(0)
        B, L, d = 8, 128, 64
        ud = rng.standard_normal((B, L, d))
        ad = [0.5 + 0.35 * np.tanh(rng.standard_normal((B, L, d)) * 0.4)
              for _ in range(M)]
        u = Tensor(ud, req=True); am = [Tensor(a, req=True) for a in ad]
        o1 = X._selective_parallel_M_pc(u, am); o1.sum().backward()
        u2 = Tensor(ud, req=True); am2 = [Tensor(a, req=True) for a in ad]
        o2 = par_fused(u2, am2); o2.sum().backward()
        f = float(np.abs(o1.data - o2.data).max())
        g = max(float(np.abs(u.grad - u2.grad).max()),
                max(float(np.abs(p.grad - q.grad).max()) for p, q in zip(am, am2)))
        print(f"  M={M}  fwd={f:.3e}  grad={g:.3e}", flush=True)
    print("=== fw+bw 速度（B=8,L=128,d=64, reps=8）===", flush=True)
    for M in (1, 2, 4):
        rng = np.random.default_rng(0)
        B, L, d = 8, 128, 64
        ud = rng.standard_normal((B, L, d))
        ad = [0.5 + 0.35 * np.tanh(rng.standard_normal((B, L, d)) * 0.4)
              for _ in range(M)]
        def once(which):
            u = Tensor(ud, req=True); am = [Tensor(a, req=True) for a in ad]
            o = X._selective_parallel_M_pc(u, am) if which == "orig" else par_fused(u, am)
            o.sum().backward()
        for w in ("orig", "fused"): once(w)
        t = {}
        for w in ("orig", "fused"):
            t0 = time.time()
            for _ in range(8): once(w)
            t[w] = (time.time() - t0) / 8
        print(f"  M={M}  orig={t['orig']*1000:.2f}ms  fused={t['fused']*1000:.2f}ms"
              f"  speedup={t['orig']/t['fused']:.2f}×", flush=True)


if __name__ == "__main__":
    main()
