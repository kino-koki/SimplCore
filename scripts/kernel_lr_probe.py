#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 G：核标量优化动态（B2 的 32 个 sgc 专属标量的 lr 缩放）。

诊断（kernel_lr_diag.py）实测：g_kernel/g_w 仅 0.003–0.1，且无论
sgc_rho_ladder 取哪档，200 步后 ρ 全部塌回 0.88–0.92 —— 精确复现
README「ρ 仍被优化器拉回 0.89~0.91」，说明 ladder 的几何时间常数阶梯
是被**优化器抹平**的，不是初值没用。

假设：让核标量用更慢（或冻结）的 lr，保留解析预置的多速率谱，能改善质量。
零新增参数 / 零新增算子 / 零新增架构改动（只是优化动态；ρ 仍是与 t
无关的常数 ⇒ LTI / O(1) 状态 / 纯度不破）。

判据产物前固定：相对基线（scale=1, ladder=None）bpc128 改善 ≥ 0.03
才值得进正式台；全档如实登记、不挑档、不冲抵既有台。
"""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import production_train_bench as B
from np_autograd import cross_entropy

OUT = ROOT / "runs/axis_probe"
CORPUS = B.Corpus(ROOT / "corpus.txt", 62)
SCALES = (0.0, 0.1, 0.3, 1.0, 3.0)
LADDERS = (None, "geometric", "wide")
STEPS = 200
SEED = 3
LR = 3e-3


def base_cfg(steps=STEPS, lr=LR):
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


class AdamKernelLR(B.Adam):
    """只改核标量的有效 lr；其余逐字照抄 B.Adam.step（含全局 grad_clip）。"""
    def __init__(self, P, lr, b1, b2, eps, warmup, steps, scale=1.0):
        super().__init__(P, lr, b1, b2, eps, warmup, steps)
        self.scale = scale
        self.kkeys = {k for k in P if "logit_rho" in k or "theta" in k}

    def step(self, grad_clip=1.0):
        self.t += 1
        if self.t <= self.warmup: lr = self.lr * self.t / max(1, self.warmup)
        else:
            f = (self.t - self.warmup) / max(1, self.steps - self.warmup)
            lr = self.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, f)))
        gn = math.sqrt(sum(float((p.grad ** 2).sum()) for p in self.P.values()))
        scale = min(1.0, grad_clip / (gn + 1e-12))
        for k, p in self.P.items():
            g = p.grad * scale
            m, v = self.m[k], self.v[k]
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * (g * g)
            mh = m / (1 - self.b1 ** self.t)
            vh = v / (1 - self.b2 ** self.t)
            eff = lr * (self.scale if k in self.kkeys else 1.0)
            p.data -= eff * mh / (np.sqrt(vh) + self.eps)
        return lr


def train(scale, ladder, seed=SEED, steps=STEPS):
    cfg = base_cfg(steps)
    if ladder: cfg["sgc_rho_ladder"] = ladder
    P = B.make_params(62, cfg["d"], cfg["n_layers"], seed)
    opt = AdamKernelLR(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                       cfg["warmup"], cfg["steps"], scale)
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time()
    for step in range(1, steps + 1):
        for p in P.values(): p.zero_grad()
        tok, tgt = CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        loss = cross_entropy(B.ARM_FN["sgc"](P, tok, cfg), tgt)
        loss.backward()
        opt.step(cfg["grad_clip"])
    wall = time.time() - t0
    tok, tgt = CORPUS.eval_windows(cfg["n_eval"], cfg["eval_len"], 12345)
    out = B.ARM_FN["sgc"](P, tok, cfg)
    z = out.data - out.data.max(-1, keepdims=True)
    e = np.exp(z); pr = e / e.sum(-1, keepdims=True)
    bi = np.arange(tok.shape[0])[:, None]; ti = np.arange(tok.shape[1])[None, :]
    nll = -(np.log(pr[bi, ti, tgt] + 1e-12))
    # ρ 终值（含 ladder 偏置的实际有效 ρ）
    rho = []
    for l in range(cfg["n_layers"]):
        rb = B._rho_logit_bias(cfg)
        rl = P[f"L{l}.logit_rho"].data + (rb if rb is not None else 0)
        rho.append([float(x) for x in 1 / (1 + np.exp(-rl))])
    return dict(scale=scale, ladder=ladder, seed=seed, steps=steps,
                wall_s=round(wall, 2),
                bpc128=float(nll.mean() / math.log(2.0)),
                per_window=[float(x) for x in nll.mean(axis=1) / math.log(2.0)],
                rho_final=rho,
                param_ledger_total=B.param_ledger(P)["total"])


def dual():
    """scale=1 必须逐位复现 B.Adam（同一优化器，零数值改动）。"""
    cfg = base_cfg(steps=5)
    rng = np.random.default_rng(9000 + SEED)
    outs = []
    for cls in (B.Adam, AdamKernelLR):
        P = B.make_params(62, cfg["d"], cfg["n_layers"], SEED)
        opt = (cls(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                   cfg["warmup"], cfg["steps"]) if cls is B.Adam else
               cls(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                   cfg["warmup"], cfg["steps"], 1.0))
        r = np.random.default_rng(9000 + SEED)
        for step in range(1, 6):
            for p in P.values(): p.zero_grad()
            tok, tgt = CORPUS.batch(r, cfg["seq"], cfg["batch"])
            loss = cross_entropy(B.ARM_FN["sgc"](P, tok, cfg), tgt)
            loss.backward()
            opt.step(cfg["grad_clip"])
        outs.append({k: p.data.copy() for k, p in P.items()})
    d = max(float(np.abs(outs[0][k] - outs[1][k]).max()) for k in outs[0])
    print(f"  Adam dual scale=1: max diff {d:.3e}", flush=True)
    assert d == 0.0
    return d


def main():
    d = dual()
    rows = []
    for ladder in LADDERS:
        for s in SCALES:
            r = train(s, ladder)
            rows.append(r)
            tag = f"ladder={str(ladder):10s} scale={s:<4g}"
            print(f"  {tag} bpc={r['bpc128']:.4f} wall={r['wall_s']:.2f}s "
                  f"rho0=[{r['rho_final'][0][0]:.3f}..{r['rho_final'][0][-1]:.3f}]", flush=True)
    base = [r for r in rows if r["scale"] == 1.0 and r["ladder"] is None][0]["bpc128"]
    best = min(rows, key=lambda r: r["bpc128"])
    improve = base - best["bpc128"]
    print(f"  BASE {base:.4f}  BEST {best['bpc128']:.4f} "
          f"(ladder={best['ladder']}, scale={best['scale']})  improve={improve:.4f}", flush=True)
    print("  GATE improve>=0.03 :", improve >= 0.03, flush=True)
    (OUT / "KERNEL_LR_GRID.json").write_text(json.dumps(dict(
        prereg=dict(gate="best bpc128 improve >= 0.03 vs baseline",
                    scales=list(SCALES), ladders=list(LADDERS),
                    steps=STEPS, seed=SEED, lr=LR,
                    note="全档如实登记、不挑档、不冲抵既有台；单 seed 探路"),
        adam_dual_max_diff=d, baseline_bpc=base,
        best=dict(ladder=best["ladder"], scale=best["scale"], bpc=best["bpc128"]),
        improve=improve, gate_pass=bool(improve >= 0.03),
        rows=[{k: v for k, v in r.items() if k != "per_window"} for r in rows]),
        ensure_ascii=False, indent=2))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
