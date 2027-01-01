#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 H：基组规模 M **向下**（轴 F 只测了 8/16/32/64 增大方向）。

`_toeplitz_conv` 成本与核数 Mh=2M+1 成正比（17/9/5 核），反向也是同一
批量 BLAS matmul ⇒ **降 M 是唯一没攻过的「便宜」方向**。
零新增参数实现沿用 bases_scale_probe 的常数插值展开（8 个可训练
logit_rho 全保留、参数账逐位一致、LTI/O(1)/纯度不破），M=8 逐位回退。

两张表（判据产物前固定）：
  H1 同步数 200 步：各 M 的 bpc 与每步壁钟（成本单调性核验）
  H2 同算力：预算 = M=8 的 387 步壁钟，各 M 步数 = round(budget/per_step(M))，
     比较 bpc；mamba / transformer 同预算作参照（同语料/同 lr/同 seeds）
  通关（轴 H 值得进正式台的条件）：H2 最佳 M<8 相对 M=8 改善 ≥ 0.03 bpc
  且成本 per_step 下降 ≥ 20%；全档如实登记、不挑档、不冲抵既有台。

注意：M_eff<8 时 8 个 logit_rho 被插值压缩到更少有效基 ⇒ 活跃自由度下降，
这是**必须如实登记的对称性口径**（类比 B2），不得当作免费收益。
"""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bases_scale_probe as BP
import kernel_lr_probe as KP
import production_train_bench as B
from np_autograd import cross_entropy

OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
CORPUS = BP.CORPUS
MS = (2, 4, 6, 8)
SEED = 3
REF_STEPS = 387          # 融合轴正式台的 sgc 同算力步数
N_EVAL = 36


def train(M, steps, seed=SEED):
    cfg = KP.base_cfg(steps)
    P = B.make_params(62, cfg["d"], cfg["n_layers"], seed)
    opt = B.Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                 cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time()
    for step in range(1, steps + 1):
        for p in P.values(): p.zero_grad()
        tok, tgt = CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        loss = cross_entropy(BP.arm_fn(P, tok, cfg, M), tgt)
        loss.backward()
        opt.step(cfg["grad_clip"])
    wall = time.time() - t0
    tok, tgt = CORPUS.eval_windows(N_EVAL, cfg["eval_len"], 12345)
    out = BP.arm_fn(P, tok, cfg, M)
    z = out.data - out.data.max(-1, keepdims=True)
    e = np.exp(z); pr = e / e.sum(-1, keepdims=True)
    bi = np.arange(tok.shape[0])[:, None]; ti = np.arange(tok.shape[1])[None, :]
    nll = -(np.log(pr[bi, ti, tgt] + 1e-12))
    per = nll.mean(axis=1) / math.log(2.0)
    return dict(M=M, steps=steps, seed=seed, wall_s=round(wall, 3),
                per_step=round(wall / steps, 5),
                bpc=float(per.mean()), per_window=[float(x) for x in per])


def train_baseline(arm, steps, seed=SEED):
    cfg = KP.base_cfg(steps)
    if arm == "mamba": cfg["mamba_parallel_scan"] = True
    if arm == "sgc": cfg.update(dict(sgc_fft_train=True, sgc_kernel_path="toeplitz",
                                    sgc_kernel_fuse=True))
    P = B.make_params(62, cfg["d"], cfg["n_layers"], seed)
    opt = B.Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                 cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time()
    for step in range(1, steps + 1):
        for p in P.values(): p.zero_grad()
        tok, tgt = CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        loss = cross_entropy(B.ARM_FN[arm](P, tok, cfg), tgt)
        loss.backward()
        opt.step(cfg["grad_clip"])
    wall = time.time() - t0
    tok, tgt = CORPUS.eval_windows(N_EVAL, cfg["eval_len"], 12345)
    out = B.ARM_FN[arm](P, tok, cfg)
    z = out.data - out.data.max(-1, keepdims=True)
    e = np.exp(z); pr = e / e.sum(-1, keepdims=True)
    bi = np.arange(tok.shape[0])[:, None]; ti = np.arange(tok.shape[1])[None, :]
    nll = -(np.log(pr[bi, ti, tgt] + 1e-12))
    per = nll.mean(axis=1) / math.log(2.0)
    return dict(arm=arm, steps=steps, seed=seed, wall_s=round(wall, 3),
                per_step=round(wall / steps, 5),
                bpc=float(per.mean()), per_window=[float(x) for x in per])


def main():
    d = BP.dual()
    assert d["pass_"], d
    h1 = []
    for M in MS:
        r = train(M, 200)
        h1.append(r)
        print(f"  H1 M={M:2d} bpc={r['bpc']:.4f} per_step={r['per_step']:.5f}s", flush=True)
    cost8 = [r for r in h1 if r["M"] == 8][0]["per_step"]
    budget = cost8 * REF_STEPS
    print(f"  budget = {budget:.2f}s (M=8 x {REF_STEPS} steps)", flush=True)
    # 参照臂每步成本（200 步测，负载波动内）
    refs = {a: train_baseline(a, 200) for a in ("mamba", "transformer")}
    for a, r in refs.items():
        print(f"  REF {a:12s} per_step={r['per_step']:.5f}s bpc200={r['bpc']:.4f}", flush=True)
    steps_map = {M: max(1, round(budget / [r for r in h1 if r['M'] == M][0]['per_step'])) for M in MS}
    steps_map.update({a: max(1, round(budget / r["per_step"])) for a, r in refs.items()})
    print("  steps_map", steps_map, flush=True)
    h2 = []
    for M in MS:
        r = train(M, steps_map[M])
        h2.append(r)
        print(f"  H2 M={M:2d} steps={steps_map[M]:4d} bpc={r['bpc']:.4f} "
              f"wall={r['wall_s']:.2f}s", flush=True)
    for a in refs:
        r = train_baseline(a, steps_map[a])
        h2.append(dict(r, M=a))
        print(f"  H2 {a:12s} steps={steps_map[a]:4d} bpc={r['bpc']:.4f} "
              f"wall={r['wall_s']:.2f}s", flush=True)
    b8 = [r for r in h2 if r["M"] == 8][0]["bpc"]
    small = [r for r in h2 if isinstance(r["M"], int) and r["M"] < 8]
    best = min(small, key=lambda r: r["bpc"])
    improve = b8 - best["bpc"]
    cost_cut = 1 - [r for r in h1 if r["M"] == best["M"]][0]["per_step"] / cost8
    mamba = [r for r in h2 if r["M"] == "mamba"][0]["bpc"]
    gate = improve >= 0.03 and cost_cut >= 0.20
    print(f"  BASE(M=8) {b8:.4f}  BEST(M={best['M']}) {best['bpc']:.4f} "
          f"improve={improve:.4f} cost_cut={cost_cut:.1%} mamba={mamba:.4f} "
          f"beat_mamba={best['bpc'] < mamba}", flush=True)
    print(f"  GATE(improve>=0.03 and cost_cut>=20%): {gate}", flush=True)
    (OUT / "BASES_DOWN.json").write_text(json.dumps(dict(
        prereg=dict(H1="同步数 200 步：bpc 与每步壁钟单调性",
                    H2="同算力：预算=M=8 的 387 步壁钟，步数按各自 per_step 折算",
                    gate="H2 最佳 M<8 相对 M=8 改善 >=0.03 bpc 且成本下降 >=20%",
                    MS=list(MS), seed=SEED, ref_steps=REF_STEPS, n_eval=N_EVAL,
                    symmetry_note="M<8 活跃自由度下降，类比 B2 如实登记，不是免费收益"),
        dual=d, budget_s=budget, h1=[{k: v for k, v in r.items() if k != 'per_window'} for r in h1],
        ref_perstep={a: r["per_step"] for a, r in refs.items()},
        steps_map=steps_map,
        h2=[{k: v for k, v in r.items() if k != 'per_window'} for r in h2],
        base_bpc=b8, best=dict(M=best["M"], bpc=best["bpc"]),
        improve=improve, cost_cut=cost_cut, mamba_bpc=mamba,
        beat_mamba=bool(best["bpc"] < mamba), gate_pass=bool(gate)),
        ensure_ascii=False, indent=2))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
