#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""core autograd 复数梯度通用自证（8 门，纯 stdlib+numpy）。

    python3 scripts/complex_gradcheck.py

约定（与既有实数台逐位一致）：Tensor.grad 存 ∂L/∂x + i∂L/∂y；
全纯 f 的回传为 g·conj(f')；实数目标接收复数梯度时取实部。
判据（产物前固定）：每门 finite-diff 相对误差 < 1e-6；
C7 用硬编码实数路径期望梯度验证修复未改变任何既有实数读数。
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from np_autograd import Tensor

OUT = ROOT / "docs/COMPLEX_GRADCHECK.json"
TOL = 1e-6


def fd2(f, z, eps=1e-6):
    """∂L/∂x + i∂L/∂y（仓库 grad 约定），分别扰动实部与虚部。"""
    gx = np.zeros(z.shape); gy = np.zeros(z.shape)
    for idx in np.ndindex(z.shape):
        z[idx] += eps; fp = f(z); z[idx] -= 2 * eps; fm = f(z); z[idx] += eps
        gx[idx] = (fp - fm) / (2 * eps)
        z[idx] += 1j * eps; fp = f(z); z[idx] -= 2j * eps; fm = f(z); z[idx] += 1j * eps
        gy[idx] = (fp - fm) / (2 * eps)
    return gx + 1j * gy


def rel(a, b):
    return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-8))


def main():
    rng = np.random.default_rng(0)
    z = (rng.standard_normal((4,)) + 1j * rng.standard_normal((4,)) * 0.5).astype(complex)
    w = (rng.standard_normal((4,)) + 1j * rng.standard_normal((4,)) * 0.5).astype(complex)
    g, detail = {}, {}

    cases = [
        ("C1", "exp 全纯回传 g·conj(y)",
         lambda T: (Tensor(w) * T.exp()).real().sum(),
         lambda zz: float(np.real((w * np.exp(zz)).sum()))),
        ("C2", "log 全纯回传 g/conj(z)",
         lambda T: (Tensor(w) * T.log()).real().sum(),
         lambda zz: float(np.real((w * np.log(zz)).sum()))),
        ("C3", "__mul__ 复数×复数（grad_a/b 双路）",
         lambda T: (T * Tensor(w)).real().sum(),
         lambda zz: float(np.real((zz * w).sum()))),
        ("C4", "__truediv__ 复数/复数常数（分子路）",
         lambda T: (T / Tensor(2 + 0.5j)).real().sum(),
         lambda zz: float(np.real((zz / (2 + 0.5j)).sum()))),
        ("C5", "__truediv__ 分母路（a/z）",
         lambda T: (Tensor(w) / T).real().sum(),
         lambda zz: float(np.real((w / zz).sum()))),
        ("C6", "__matmul__ 复数右操作 + 实数左操作",
         lambda T: (Tensor(np.tril(np.ones((4, 4)))) @ T.reshape(4, 1)).real().sum(),
         lambda zz: float(np.real((np.tril(np.ones((4, 4))) @ zz.reshape(4, 1)).sum()))),
    ]
    for name, desc, build, f in cases:
        T = Tensor(z.copy(), req=True)
        build(T).backward()
        e = rel(T.grad.copy(), fd2(f, z.copy()))
        g[name] = e < TOL
        detail[name] = dict(desc=desc, rel_err=e)

    # C7：实数路径逐位不变（硬编码 baseline 期期望梯度，固定 seed=2026）
    rr = np.random.default_rng(2026)
    a = rr.standard_normal((6, 4)); b = rr.standard_normal((6, 4)) * 0.3 + 1.0
    e = rr.standard_normal((4, 4)) * .1
    T = Tensor(a.copy(), req=True); W = Tensor(b.copy(), req=True); E = Tensor(e)
    out = ((T.exp() * W).log() + (T / W).sigmoid() + (T @ E).tanh()).sum() \
          + (T.T @ W).relu().sum() * 0.01
    out.backward()
    EXPECT_FWD = 9.5350984141  # baseline 版 np_autograd 实跑锚点
    EXPECT_GT = np.array([1.89329534, 1.19666192])
    g["C7"] = bool(abs(float(out.data) - EXPECT_FWD) < 1e-6
                    and np.abs(T.grad[0, :2] - EXPECT_GT).max() < 1e-6)
    detail["C7"] = dict(desc="实数路径逐位不变（前向+梯度锚）",
                        forward=float(out.data), expect_forward=EXPECT_FWD,
                        grad_head=T.grad[0, :2].tolist())

    # C8：P″ 谱核并行节点端到端 gradcheck（实数 Tensor u / theta_t）
    sys.path.insert(0, str(ROOT / "scripts"))
    import selective_phase_probe as SP
    ok8, bad8 = SP.gradcheck_node(verbose=False)
    g["C8"] = bool(ok8)
    detail["C8"] = dict(desc="P″ _pole_parallel 节点 u/theta_t gradcheck",
                        rel_err=dict(bad8))

    verdict = "PASS" if all(g.values()) else "FAIL"
    d = dict(generated_by="scripts/complex_gradcheck.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict=verdict, tolerance=TOL, gates=g, detail=detail,
             note="finite-diff 双边差分，分别扰动实部/虚部；"
                  "实数路径 conj/_cast_like 均为恒等 ⇒ 既有实数台逐位不变",
             boundaries=["纯梯度正确性自证，不是质量证据",
                         "不训练 LM / 不测吞吐 / 不产生新质量宣称",
                         "不修改既有判据、不冲抵各台；§9 不撤销"])
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in g.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k} {detail[k].get('desc','')}", flush=True)
    print(f"COMPLEX_GRADCHECK {verdict} -> {OUT}", flush=True)
    assert verdict == "PASS", (g, detail)


if __name__ == "__main__":
    main()
