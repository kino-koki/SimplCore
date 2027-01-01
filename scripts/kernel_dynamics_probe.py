#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 G 诊断：核标量（logit_rho / theta）的梯度尺度与 ρ 漂移。

仓库登记 B2「32 个 sgc 专属可训练标量」从未被消除，也从未针对它们的
**优化动态**做对称化处理；README §1.1 / §5 登记「ρ 仍被优化器拉回
0.89~0.91、前缀替换 excess 仍跨 0」，sgc_rho_ladder 判负。
先量出梯度信噪比与 ρ 轨迹，再决定 lr 缩放轴值不值得攻。
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import production_train_bench as B
from np_autograd import cross_entropy

OUT = ROOT / "runs/axis_probe"
CORPUS = B.Corpus(ROOT / "corpus.txt", 62)


def base_cfg(steps=200, lr=3e-3):
    cfg = dict(B.DEFAULT)
    cfg.update(dict(V=62, d=64, n_layers=2, seq=128, batch=8, steps=steps,
                    lr=lr, warmup=max(1, round(20 * steps / 200)),
                    b1=0.9, b2=0.999, eps=1e-8, seeds=[0], n_eval=36,
                    eval_len=128, ckpt_every=0, grad_clip=1.0,
                    log_every=10000, residual=False, arch_v4=True,
                    sgc_analytic_norm=True, sgc_norm_power=1.0,
                    sgc_gain_mode="l2", sgc_gain_power=1.0,
                    sgc_read_balance=True, sgc_gate_skip=True,
                    sgc_fft_train=True, sgc_kernel_path="toeplitz",
                    sgc_kernel_fuse=True))
    return cfg


def diag(ladder=None, steps=200, seed=3):
    cfg = base_cfg(steps)
    if ladder: cfg["sgc_rho_ladder"] = ladder
    P = B.make_params(62, cfg["d"], cfg["n_layers"], seed)
    opt = B.Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                 cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    keys = [k for k in P if "logit_rho" in k or "theta" in k]
    wkeys = [k for k in P if k.startswith("L") and ".W" in k]
    traj = []
    for step in range(1, steps + 1):
        for p in P.values(): p.zero_grad()
        tok, tgt = CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        loss = cross_entropy(B.ARM_FN["sgc"](P, tok, cfg), tgt)
        loss.backward()
        gk = math.sqrt(sum(float((P[k].grad ** 2).sum()) for k in keys))
        gw = math.sqrt(sum(float((P[k].grad ** 2).sum()) for k in wkeys))
        rho = [float(1 / (1 + np.exp(-P[f"L{l}.logit_rho"].data)).mean())
               for l in range(cfg["n_layers"])]
        if step in (1, 2, 5, 10, 20, 50, 100, 150, 200):
            traj.append(dict(step=step, g_kernel=gk, g_w=gw, ratio=gk / (gw + 1e-30),
                             rho_mean=rho, loss=float(loss.data)))
        opt.step(cfg["grad_clip"])
    return dict(ladder=ladder, seed=seed, traj=traj,
                final_rho=[[float(x) for x in 1 / (1 + np.exp(-P[f"L{l}.logit_rho"].data))]
                           for l in range(cfg["n_layers"])])


def main():
    rows = []
    for ladder in (None, "geometric", "logtime", "wide", "half"):
        r = diag(ladder)
        rows.append(r)
        print("ladder", ladder, flush=True)
        for t in r["traj"]:
            print(f"  step={t['step']:3d} g_kernel={t['g_kernel']:.3e} "
                  f"g_w={t['g_w']:.3e} ratio={t['ratio']:.3f} "
                  f"rho={[round(x,4) for x in t['rho_mean']]} loss={t['loss']:.4f}", flush=True)
        print("  final rho", [[round(x, 4) for x in a] for a in r["final_rho"]], flush=True)
    (OUT / "KERNEL_LR_DIAG.json").write_text(json.dumps(rows, indent=2))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
