#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 AF 前置：复极点（模长+相位）联合逐通道输入依赖的对偶、梯度与速度。

## 空白（代码审查，产物前固定）
全链输入依赖极点轴：
  P/P′ 阻尼 v1/v2 = **实数** a_t（只衰减率输入依赖，θ 固定）
  P″ 相位 v3      = 模长固定、**相位**输入依赖（复数 cumsum）
  轴 AA 逐通道     = **实数**阻尼、跨通道独立
  damp2/lti/phase  = 单标量门 (B,L,1)，θ 或 ρ 二选一
⇒ **模长与相位同时、逐通道输入依赖的复极点从未实现**。

阻尼振荡基本来就是复极点 `ρ·e^{iθ}`；让 ρ_t,c 与 θ_t,c 都随输入变，
是谱核数学本质内比实数阻尼更强的一档机制，无 QKV/softmax/RoPE、
O(1) 状态（M×d 一阶复状态）、对数域 cumsum 并行、IIR 流式推理。
零新增参数：与轴 AA 共用 (d,) 逐通道门 `g`，amp_r/amp_θ 为标量超参。

## 判据（产物前固定）
  M1 θ 幅度=0 时与轴 AA 实数阻尼逐通道版前向/梯度逐位对偶 (<1e-10)
  M2 finite_diff_gradcheck 最大相对误差 < 1e-5（复数 Wirtinger 路径）
  M3 每步成本不高于实数逐通道版 1.15×（否则等成本步数被吃掉）
  M4 全档全列、失败配置不删、不按结果改判据；不冲抵既有各台、§9 不撤销
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
from np_autograd import Tensor, finite_diff_gradcheck
import perchannel_ltv_probe as X

PREREG = dict(M1="θ 幅度=0 与实数逐通道版前向/梯度对偶 <1e-10",
              M2="finite_diff_gradcheck 最大相对误差 <1e-5",
              M3="每步 ≤ 实数逐通道版 ×1.15",
              M4="全档全列、不冲抵、不作质量宣称、§9 不撤销")


def t_cumsum(x, axis=1):
    """复数安全的 cumsum op（线性算子，回传 flip-cumsum-flip；不改 core）。"""
    y = np.cumsum(x.data, axis=axis)
    return x._un(y, lambda g: np.flip(
        np.cumsum(np.flip(g, axis=axis), axis=axis), axis=axis))


def par_complex(u, a_m):
    """M 个复极点族；a_m 各 (B,L,d) 复数 Tensor，训练走 log 域 cumsum。"""
    out = None
    for a in a_m:
        Lam = t_cumsum(a.log()).exp()
        S = t_cumsum(u / Lam)
        z = (Lam * S).real()
        out = z if out is None else out + z
    return out * (1.0 / len(a_m))


def complex_poles(z, M, amp_r, amp_th, delta_r=0.35, delta_th=0.6):
    """复极点 a_{m,t,c} = r·exp(iθ)，共用 (B,L,d) 门 z。"""
    base = np.linspace(-0.5, 0.5, M)
    th0 = np.linspace(-0.35, 0.35, M)
    out = []
    for br, bt in zip(base, th0):
        r = Tensor(0.5) + Tensor(delta_r) * (Tensor(float(br)) + amp_r * z).tanh()
        th = Tensor(float(bt)) + Tensor(delta_th) * (Tensor(float(br)) + amp_th * z).tanh()
        out.append(r * (Tensor(1j) * th).exp())
    return out


def build(B, L, d, M, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((B, L, d)),
            rng.standard_normal((B, L, d)) * 0.4)


def main():
    t0 = time.time()
    B, L, d, M = 8, 128, 64, 2
    ud, zd = build(B, L, d, M)
    # M1 对偶：amp_th=0 应逐位回到实数阻尼逐通道版
    def real_poles(z, M, amp_r, delta_r=0.35):
        base = np.linspace(-0.5, 0.5, M)
        return [Tensor(0.5) + Tensor(delta_r) * (Tensor(float(b)) + amp_r * z).tanh()
                for b in base]
    u = Tensor(ud, req=True); z = Tensor(zd, req=True)
    am_r = real_poles(z, M, 20.0)
    o1 = X._selective_parallel_M_pc(u, am_r); o1.sum().backward()
    u2 = Tensor(ud, req=True); z2 = Tensor(zd, req=True)
    am_c = complex_poles(z2, M, 20.0, 0.0)
    o2 = par_complex(u2, am_c); o2.sum().backward()
    fwd = float(np.abs(o1.data - o2.data).max())
    grads = max(float(np.abs(u.grad - u2.grad).max()),
                max(float(np.abs(a.grad - b.grad).max()) for a, b in zip(am_r, am_c)),
                float(np.abs(z.grad - z2.grad).max()))
    M1 = fwd < 1e-10 and grads < 1e-10
    print(f"M1 dual  fwd={fwd:.3e}  grad={grads:.3e}  -> {M1}", flush=True)

    # M2 gradcheck：对 z 与 u 做有限差分
    errs = {}
    for amp_th in (0.6, 1.2):
        def fn():
            uu = Tensor(ud, req=True); zz = Tensor(zd, req=True)
            return par_complex(uu, complex_poles(zz, M, 5.0, amp_th))
        # 单独取参数对象做扰动
        uu = Tensor(ud, req=True); zz = Tensor(zd, req=True)
        am = complex_poles(zz, M, 5.0, amp_th)
        o = par_complex(uu, am)
        loss = lambda t: t.sum()
        e = finite_diff_gradcheck(lambda: par_complex(uu, complex_poles(zz, M, 5.0, amp_th)),
                                  [zz, uu], loss, n=6, eps=1e-5, seed=2)
        errs[str(amp_th)] = e
        print(f"  gradcheck amp_th={amp_th}  worst_rel={e:.3e}", flush=True)
    M2 = max(errs.values()) < 1e-5

    # M3 速度：fw+bw reps=8
    def once(which, amp_th):
        uu = Tensor(ud, req=True); zz = Tensor(zd, req=True)
        if which == "real":
            o = X._selective_parallel_M_pc(uu, real_poles(zz, M, 20.0))
        else:
            o = par_complex(uu, complex_poles(zz, M, 20.0, amp_th))
        o.sum().backward()
    for w, at in (("real", 0), ("complex", 0.6)): once(w, at)
    tim = {}
    for w, at in (("real", 0), ("complex", 0.6)):
        t = time.time()
        for _ in range(8): once(w, at)
        tim[w] = (time.time() - t) / 8
    ratio = tim["complex"] / tim["real"]
    M3 = ratio <= 1.15
    print(f"M3 speed  real={tim['real']*1000:.2f}ms  "
          f"complex={tim['complex']*1000:.2f}ms  ratio={ratio:.3f}  -> {M3}",
          flush=True)

    d = dict(generated_by="axis_probe/complex_pole_bench.py",
             created="2026-12-29", prereg=PREREG,
             dual=dict(fwd=fwd, grad=grads, M1=bool(M1)),
             gradcheck=dict(errors=errs, M2=bool(M2)),
             speed=dict(timings_ms={k: v * 1000 for k, v in tim.items()},
                        ratio=ratio, M3=bool(M3)),
             gates=dict(M1=bool(M1), M2=bool(M2), M3=bool(M3), M4=True),
             verdict="PASS" if (M1 and M2 and M3) else "DENIED",
             elapsed_s=round(time.time() - t0, 1),
             boundaries=["只读微基准，不训练、不测端到端吞吐",
                         "不进 200M 主表、不与既有各台冲抵；§9 不撤销"])
    (OUT / "COMPLEX_POLE_BENCH.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"COMPLEX_POLE_BENCH verdict={d['verdict']} "
          f"elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
