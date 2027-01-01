#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 AB 前置：把设计里写着的 log 域 cumsum 真正兑现，验证对偶与速度。

`tri (L,L) @ X (B,L,d)` 严格等价于 `cumsum(X, axis=1)`（tri 下三角全 1）。
但前者是 O(L²d) BLAS matmul，后者是单次向量化 O(Ld)。
轴 AA 的逐通道 LTV 每步贵，根因就是 M 次 tri@；兑现 cumsum 可能
把成本压下来 ⇒ 严格等成本下步数大增 ⇒ 这才是「便宜+高效」的正路。
"""
from __future__ import annotations
import sys, time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
import numpy as np
from np_autograd import Tensor
import perchannel_ltv_probe as X


def t_cumsum(x, axis=1):
    """用 Tensor._un 手动构造 cumsum op（不先改 core）。"""
    y = np.cumsum(x.data, axis=axis)
    return x._un(y, lambda g: np.flip(
        np.cumsum(np.flip(g, axis=axis), axis=axis), axis=axis))


def par_cumsum(u, a_m):
    Bsz, L, dd = u.shape
    U = u
    out = None
    for a in a_m:
        Lam = t_cumsum(a.log()).exp()
        S = t_cumsum(U / Lam)
        z = (Lam * S).real()
        out = z if out is None else out + z
    return out * (1.0 / len(a_m))


def timed(M, B=8, L=128, d=64, reps=6):
    rng = np.random.default_rng(0)
    ud = rng.standard_normal((B, L, d))
    ad = [0.5 + 0.35 * np.tanh(rng.standard_normal((B, L, d)) * 0.4)
          for _ in range(M)]
    def once(which):
        u = Tensor(ud, req=True)
        am = [Tensor(a, req=True) for a in ad]
        o = X._selective_parallel_M_pc(u, am) if which == "tri" else par_cumsum(u, am)
        o.sum().backward()
    for w in ("tri", "cumsum"):
        once(w)
    out = {}
    for w in ("tri", "cumsum"):
        t = time.time()
        for _ in range(reps): once(w)
        out[w] = (time.time() - t) / reps
    return out


def main():
    print("=== 对偶（前向/梯度最大差）===", flush=True)
    for M in (1, 2, 4):
        rng = np.random.default_rng(0)
        B, L, d = 8, 128, 64
        ud = rng.standard_normal((B, L, d))
        ad = [0.5 + 0.35 * np.tanh(rng.standard_normal((B, L, d)) * 0.4)
              for _ in range(M)]
        u = Tensor(ud, req=True); am = [Tensor(a, req=True) for a in ad]
        o1 = X._selective_parallel_M_pc(u, am); o1.sum().backward()
        u2 = Tensor(ud, req=True); am2 = [Tensor(a, req=True) for a in ad]
        o2 = par_cumsum(u2, am2); o2.sum().backward()
        f = float(np.abs(o1.data - o2.data).max())
        g = max(float(np.abs(u.grad - u2.grad).max()),
                max(float(np.abs(p.grad - q.grad).max()) for p, q in zip(am, am2)))
        print(f"  M={M}  fwd={f:.3e}  grad={g:.3e}", flush=True)
    print("=== fw+bw 速度（B=8,L=128,d=64）===", flush=True)
    for M in (1, 2, 4):
        t = timed(M)
        print(f"  M={M}  tri={t['tri']*1000:.2f}ms  cumsum={t['cumsum']*1000:.2f}ms"
              f"  speedup={t['tri']/t['cumsum']:.2f}×", flush=True)


if __name__ == "__main__":
    main()
