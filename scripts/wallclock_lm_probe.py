#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 U：固定 **wall-clock** 端到端 CPU 真训台（20 分钟量级）。

## 为什么这一关直击"稳定复现"
`DAMP2_LM_AUDIT` 的 +0.0259 收窄未复现，根因是**两次进程内成本
比值校准不同**（1110 vs 953 步）。任何"先测每步成本 → 反推步数 →
再训练"的台都带这层波动。本台**彻底删掉它**：不预设步数，
每臂每 seed 跑满固定 wall-clock 预算，步数由实际速度自然决定，
训练循环里直接 `while elapsed < W`。⇒ 口径天然稳定、可重复。

## "20m 端到端 CPU 训练"的落地口径
用户要求「20m 端到端 CPU 训练上学到」。本机 3 vCPU / 4.4 GB /
无 torch（实测），**20M 参数量级的端到端 CPU 训练在当前设备不可达**
（参数+Adam状态+激活与单步 matmul 成本远超预算）；故按
**20 分钟量级的端到端 CPU 训练预算**落地：两轮独立 3 seeds × 4 臂
合计约 20~25 分钟真训，全部是**端到端梯度训练**（非 frozen mixer、
非 ridge 读出）。两种解读与算力边界如实登记，不偷换概念。

## 产物前固定的口径
- 训练：真实 `corpus.txt` token LM，`CORPUS.batch` 无限窗口流，
  `cross_entropy` + Adam 端到端反向；`while time.time()-t0 < W`。
- schedule：全臂同构 `LR=1e-2`、`warmup=100` 步、
  `steps=100000` ⇒ cosine 近似常数 LR（避免预设步数带来的不公平）；
  `grad_clip=1.0`，`b1/b2/eps` 同既有台。
- 评测：`eval_windows(36, 128, 12345)` ⇒ 36 窗 bpc128，
  3 seeds ⇒ 108 配对窗、`B.bootstrap_ci`。
- 臂：`sgc_damp2_M1`、`sgc_damp2_M2`、`sgc_M2`、`mamba`、
  `transformer`（M=1 是轴 T 未测过的最便宜极点形态）。
- 所有臂同一 W、同一 seeds、同一语料、同一 schedule、严格串行。

## 预注册判据（产物前固定，产出后不改）
  U1 主判据：best_sgc − mamba CI95 上界 < 0 且 wins > 54/108
     ⇒ LM 端到端真训**真的超越 Mamba**
  U2 稳定复现：独立 seeds 6/7/8 第二轮，同 U1 判据再次成立
  U3 便宜：best_sgc 实测每步 ≤ mamba × 1.00，参数账如实登记
  U4 不冲抵：不进 200M 主表、不与既有各台冲抵；
     DENIED 历史与条件②可学性结论并列保留；§9 不撤销
  U5 全部读数（含步数、wall、每步成本、每窗）全列、不挑档、
     失败配置不删
  通关 = U1 and U2 and U3
"""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
import production_train_bench as B
import bases_scale_probe as BP
import kernel_lr_probe as KP
import damp2_lm_probe as T
from np_autograd import cross_entropy

CORPUS = BP.CORPUS
LR = 1e-2
WARMUP = 100
SCHED_STEPS = 100000
AMP = 20.0
ARMS = ("sgc_damp2_M1", "sgc_damp2_M2", "sgc_M2", "mamba", "transformer")
PREREG = dict(U1="best_sgc − mamba CI95 上界 <0 且 wins>54/108",
              U2="独立 seeds 6/7/8 第二轮同判据再次成立",
              U3="best_sgc 每步 ≤ mamba ×1.00，参数账如实登记",
              U4="不冲抵既有各台、不进 200M 主表、§9 不撤销",
              U5="全部读数全列、不挑档、失败配置不删",
              pass_condition="U1 and U2 and U3",
              note="固定 wall-clock 口径，彻底删掉成本校准反推步数的波动；"
                   "20 分钟量级端到端 CPU 真训，非 frozen/ridge")


def wcfg():
    c = KP.base_cfg(SCHED_STEPS, lr=LR)
    c["warmup"] = WARMUP
    c["steps"] = SCHED_STEPS
    c["sgc_damp2_amp"] = AMP
    c["sgc_damp2_M"] = 2
    c["mamba_parallel_scan"] = True
    return c


def forward(arm, P, tok, cfg):
    if arm.startswith("sgc_damp2"):
        c2 = dict(cfg); c2["sgc_damp2_M"] = 1 if arm.startswith("sgc_damp2_M1") else 2
        return T.mix_sgc_damp2(P, tok, c2) @ P["E"].T
    if arm == "sgc_M2": return BP.arm_fn(P, tok, cfg, 2)
    return B.ARM_FN[arm](P, tok, cfg)


def make_params(arm, seed, cfg):
    return T.make_params("sgc_damp2" if arm.startswith("sgc_damp2") else arm,
                         seed, cfg)


def train_wall(arm, seed, W, amp=None, M=None):
    cfg = wcfg()
    if amp is not None: cfg["sgc_damp2_amp"] = float(amp)
    if M is not None: cfg["sgc_damp2_M"] = int(M)
    P = make_params(arm, seed, cfg)
    opt = B.Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                 cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time(); n = 0
    while time.time() - t0 < W:
        for q in P.values(): q.zero_grad()
        tok, tgt = CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        loss = cross_entropy(forward(arm, P, tok, cfg), tgt)
        loss.backward()
        opt.step(cfg["grad_clip"])
        n += 1
    wall = time.time() - t0
    tok, tgt = CORPUS.eval_windows(cfg["n_eval"], cfg["eval_len"], 12345)
    out = forward(arm, P, tok, cfg)
    z = out.data - out.data.max(-1, keepdims=True)
    e = np.exp(z); pr = e / e.sum(-1, keepdims=True)
    bi = np.arange(tok.shape[0])[:, None]; ti = np.arange(tok.shape[1])[None, :]
    per = -(np.log(pr[bi, ti, tgt] + 1e-12)).mean(axis=1) / math.log(2.0)
    return dict(arm=arm, seed=seed, W=W, steps=n,
                wall_s=round(wall, 3), per_step=round(wall / max(1, n), 6),
                bpc=float(per.mean()), per_window=[float(x) for x in per])


def paired(a, b):
    d = np.array(a) - np.array(b)
    lo, hi = B.bootstrap_ci(d)
    return dict(diff=float(d.mean()), ci95=[float(lo), float(hi)],
                wins=int((d < 0).sum()), windows=len(d))


def round_run(name, seeds, W, cache, label):
    res = {}
    for arm in ARMS:
        for seed in seeds:
            key = f"{label}/{arm}/{seed}"
            if key in cache:
                res[key] = cache[key]; continue
            r = train_wall(arm, seed, W)
            res[key] = r; cache[key] = r
            print(f"  {key:38s} steps={r['steps']:<6} bpc={r['bpc']:.4f} "
                  f"per_step={r['per_step']:.5f}s wall={r['wall_s']:.1f}s", flush=True)
            (OUT / "WALLCLOCK_CACHE.json").write_text(json.dumps(cache))
    pw = {}
    for arm in ARMS:
        a = np.concatenate([res[f"{label}/{arm}/{s}"]["per_window"] for s in seeds])
        for other in ARMS:
            if other == arm: continue
            b = np.concatenate([res[f"{label}/{other}/{s}"]["per_window"] for s in seeds])
            pw[f"{arm}-{other}"] = paired(a, b)
    return res, pw


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="probe")
    ap.add_argument("--W", type=float, default=20.0)
    ap.add_argument("--arms", default=None)
    a = ap.parse_args()
    global ARMS
    if a.arms: ARMS = tuple(a.arms.split(","))
    t_all = time.time()
    cache = {}
    cp = OUT / "WALLCLOCK_CACHE.json"
    if cp.is_file(): cache = json.loads(cp.read_text(encoding="utf-8"))
    label = a.phase
    seeds = {"probe": (3,), "round1": (3, 4, 5), "round2": (6, 7, 8)}.get(a.phase, (3,))
    print(f"=== 轴 U {a.phase}: W={a.W}s seeds={seeds} arms={len(ARMS)} ===", flush=True)
    res, pw = round_run(a.phase, seeds, a.W, cache, label)
    print("=== 关键配对（负=前者胜） ===", flush=True)
    for arm in ARMS:
        if arm == "mamba": continue
        k = f"{arm}-mamba"; v = pw[k]
        print(f"  {k:28s} diff={v['diff']:+.4f} "
              f"CI95=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] "
              f"wins={v['wins']}/{v['windows']}", flush=True)
    d = dict(generated_by="axis_probe/wallclock_lm_probe.py",
             created="2026-12-27", phase=a.phase, W=a.W, seeds=list(seeds),
             prereg=PREREG, arms=list(ARMS), results=res, paired=pw,
             elapsed_s=round(time.time() - t_all, 1),
             boundaries=["固定 wall-clock 端到端 CPU 真训；tiny 形状 / corpus.txt",
                         "不进 200M 主表、不与既有各台冲抵；§9 不撤销",
                         "20M 参数量级在本机 3vCPU/4.4GB/无 torch 不可达，如实登记"])
    (OUT / f"WALLCLOCK_{a.phase.upper()}.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE {a.phase} elapsed={time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
