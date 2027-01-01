#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""复极点实现路径对比：tri@ zgemm vs 复数 cumsum，并修 M1 对偶设计。

微基准发现 t_cumsum 复数逐元素路径比实数 tri@ BLAS 慢 3.005×，
且 amp_th=0 时固定相位偏置 th0≠0 导致对偶失败。本脚本：
  1) θ = theta_scale·th0 + amp_th·Δθ·tanh(...)，theta_scale=0/amp_th=0 时逐位回退实数
  2) 复数 tri@ (BLAS zgemm) 与复数 cumsum 两条实现速度/对偶对比
"""
from __future__ import annotations
import time
import numpy as np
import sys
sys.path.insert(0, str(ROOT / "scripts"))
from np_autograd import Tensor
import perchannel_ltv_probe as X
from complex_pole_bench import t_cumsum, par_complex as par_cumsum


def complex_poles2(z, M, amp_r, amp_th, theta_scale=0.0,
                   delta_r=0.35, delta_th=0.6):
    base = np.linspace(-0.5, 0.5, M)
    th0 = np.linspace(-0.35, 0.35, M)
    out = []
    for br, bt in zip(base, th0):
        r = Tensor(0.5) + Tensor(delta_r) * (Tensor(float(br)) + amp_r * z).tanh()
        th = (Tensor(float(theta_scale * bt)) +
              Tensor(float(amp_th) * delta_th) *
              (Tensor(float(br)) + z * 0.0 + amp_r * z * 0.0 + amp_th * z).tanh())
        # 上式刻意保持与旧版同形；实际探路用下方 clean 版
        out.append(r * (Tensor(1j) * th).exp())
    return out


def complex_poles_clean(z, M, amp_r, amp_th, theta_scale=0.0,
                        delta_r=0.35, delta_th=0.6):
    """θ = theta_scale·th0 + amp_th·Δθ·tanh(b_r + amp_r·z)；r 与 θ 共用门 z。"""
    base = np.linspace(-0.5, 0.5, M)
    th0 = np.linspace(-0.35, 0.35, M)
    out = []
    for br, bt in zip(base, th0):
        s = (Tensor(float(br)) + amp_r * z).tanh()
        r = Tensor(0.5) + Tensor(delta_r) * s
        th = Tensor(float(theta_scale * bt)) + Tensor(amp_th * delta_th) * s
        out.append(r * (Tensor(1j) * th).exp())
    return out


def par_tri(u, a_m):
    """复数 tri@（BLAS zgemm）实现。"""
    Bsz, L, dd = u.shape
    tri = Tensor(np.tril(np.ones((L, L))))
    out = None
    for a in a_m:
        Lam = (tri @ a.log()).exp()
        S = tri @ (u / Lam)
        z = (Lam * S).real()
        out = z if out is None else out + z
    return out * (1.0 / len(a_m))


def main():
    B, L, d, M = 8, 128, 64, 2
    rng = np.random.default_rng(0)
    ud = rng.standard_normal((B, L, d)); zd = rng.standard_normal((B, L, d)) * 0.4

    # M1 修后对偶
    def real_poles(z, M, amp_r, delta_r=0.35):
        base = np.linspace(-0.5, 0.5, M)
        return [Tensor(0.5) + Tensor(delta_r) * (Tensor(float(b)) + amp_r * z).tanh()
                for b in base]
    u = Tensor(ud, req=True); z = Tensor(zd, req=True)
    am_r = real_poles(z, M, 20.0)
    o1 = X._selective_parallel_M_pc(u, am_r); o1.sum().backward()
    u2 = Tensor(ud, req=True); z2 = Tensor(zd, req=True)
    am_c = complex_poles_clean(z2, M, 20.0, 0.0, 0.0)
    o2 = par_tri(u2, am_c); o2.sum().backward()
    f = float(np.abs(o1.data - o2.data).max())
    g = max(float(np.abs(u.grad - u2.grad).max()),
            max(float(np.abs(a.grad - b.grad).max()) for a, b in zip(am_r, am_c)),
            float(np.abs(z.grad - z2.grad).max()))
    print(f"M1' dual(tri)  fwd={f:.3e}  grad={g:.3e}", flush=True)
    # tri 与 cumsum 两条复数实现互相逐位对偶
    u3 = Tensor(ud, req=True); z3 = Tensor(zd, req=True)
    am3 = complex_poles_clean(z3, M, 5.0, 1.0, 1.0)
    o3 = par_tri(u3, am3)
    u4 = Tensor(ud, req=True); z4 = Tensor(zd, req=True)
    am4 = complex_poles_clean(z4, M, 5.0, 1.0, 1.0)
    o4 = par_cumsum(u4, am4)
    print(f"tri_vs_cumsum  fwd={float(np.abs(o3.data-o4.data).max()):.3e}", flush=True)

    # 速度
    def once(which):
        uu = Tensor(ud, req=True); zz = Tensor(zd, req=True)
        if which == "real":
            o = X._selective_parallel_M_pc(uu, real_poles(zz, M, 20.0))
        elif which == "ctri":
            o = par_tri(uu, complex_poles_clean(zz, M, 20.0, 1.0, 1.0))
        else:
            o = par_cumsum(uu, complex_poles_clean(zz, M, 20.0, 1.0, 1.0))
        o.sum().backward()
    for w in ("real", "ctri", "ccum"): once(w)
    tim = {}
    for w in ("real", "ctri", "ccum"):
        t = time.time()
        for _ in range(8): once(w)
        tim[w] = (time.time() - t) / 8 * 1000
    print(f"real_tri  {tim['real']:.2f}ms", flush=True)
    print(f"complex_tri(zgemm) {tim['ctri']:.2f}ms  ratio={tim['ctri']/tim['real']:.3f}×", flush=True)
    print(f"complex_cumsum     {tim['ccum']:.2f}ms  ratio={tim['ccum']/tim['real']:.3f}×", flush=True)


if __name__ == "__main__":
    main()
