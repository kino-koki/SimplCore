#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 AC：长训区制**严格等成本补齐** + 全臂同构 LR 网格（新预注册阶段）。

## 依据（全部产物前固定）
轴 AB（`BUDGET_SCALE_PROBE.json`）k=6 读数：
    pc_M2_a20 4602 步 bpc 2.3273 / wall 231.7s
    mamba     4854 步 bpc 2.3110 / wall 251.3s
    diff +0.0163 CI95 [−0.0223,+0.0537] 15/36，wall_ratio **0.922**
⇒ 机制臂仍**少拿 7.8% 算力**。严格补齐：
    pc 步数 = round(4602 / 0.922...) = 4991（mamba 仍 4854）
（等价于按 k6 实测每步成本 0.05035 vs 0.05178 推：
  round(4854 × 0.05178 / 0.05035) = 4992，两种推导差 1 步，取 4991）

**第二个空白**：轴 Y 的同构 LR 网格只在短训区制（1096/809 步）做过；
长训区制 cosine 拉长 6×，相同 LR 下有效学习率积分不同，
逐通道臂在长训下的标定从未测过。为避免 B4 挑 winner，
**每档对所有臂同构施加**，逐档报告、不挑档。

## 步数与 LR（产物前固定，不做进程内重校准）
    steps: pc_M2_a20 = 4991, mamba = 4854
    lr ∈ {7e-3, 1e-2, 1.5e-2}（两臂同构）
    warmup = 20% steps；cosine 到 steps；两臂完全同构
    seed = 3；eval_windows(36,128,12345) ⇒ 36 配对窗、Y.paired

## 预注册判据（产物前固定，产出后不改）
  D1 方向性：存在 LR 档使 36 窗 `pc−mamba` CI95 上界 < 0 且 wins > 18/36
  D2 成本纪律：步数按上式、不做进程内重校准；每档全臂同构施加
  D3 全档全列、失败配置不删、不挑档、不按结果改判据
  D4 不冲抵既有各台、不进 200M 主表、不作质量宣称（除非正式台）、§9 不撤销
  只有 D1 才上「两轮独立 seeds 正式台」（A2/A5 级）
"""
from __future__ import annotations
import json, math, time
from pathlib import Path
import numpy as np
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
import perchannel_ltv_probe as X
import production_train_bench as B
import kernel_lr_probe as KP
from np_autograd import cross_entropy

CORPUS = X.CORPUS
SEED = 3
STEPS = dict(pc_M2_a20=4991, mamba=4854)
LR_GRID = (7e-3, 1e-2, 1.5e-2)
PREREG = dict(
    D1="存在 LR 档使 36 窗 pc−mamba CI95 上界<0 且 wins>18/36",
    D2="步数按 k6 实测 wall_ratio 0.922 补齐、不做进程内重校准；"
       "每档全臂同构施加",
    D3="全档全列、失败配置不删、不挑档、不按结果改判据",
    D4="不冲抵既有各台、不进 200M 主表、不作质量宣称、§9 不撤销",
    gate_to_formal="D1",
    derivation="round(4602/0.922)=4991；"
               "round(4854×0.05178/0.05035)=4992（两种推导差 1 步，取 4991）",
    note="轴 AB k=6 渐近饱和到 +0.0163 但 wall_ratio 0.922 ⇒ "
         "最后 7.8% 算力补齐；长训区制 LR 从未同构标定")


def train_lr(arm, seed, steps, lr):
    cfg = KP.base_cfg(steps, lr=lr)
    cfg["warmup"] = max(1, round(0.20 * steps))
    cfg["mamba_parallel_scan"] = True
    P = X.make_params(arm, seed, cfg) if arm != "mamba" else B.make_params(
        62, cfg["d"], cfg["n_layers"], seed)
    opt = B.Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                 cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time()
    for step in range(1, steps + 1):
        for q in P.values(): q.zero_grad()
        tok, tgt = CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        loss = cross_entropy(X.forward(arm, P, tok, cfg), tgt)
        loss.backward()
        opt.step(cfg["grad_clip"])
    wall = time.time() - t0
    tok, tgt = CORPUS.eval_windows(cfg["n_eval"], cfg["eval_len"], 12345)
    out = X.forward(arm, P, tok, cfg)
    zz = out.data - out.data.max(-1, keepdims=True)
    e = np.exp(zz); pr = e / e.sum(-1, keepdims=True)
    bi = np.arange(tok.shape[0])[:, None]; ti = np.arange(tok.shape[1])[None, :]
    per = -(np.log(pr[bi, ti, tgt] + 1e-12)).mean(axis=1) / math.log(2.0)
    return dict(arm=arm, seed=seed, steps=steps, lr=lr,
                wall_s=round(wall, 3), per_step=round(wall / steps, 6),
                bpc=float(per.mean()), per_window=[float(x) for x in per])


def main():
    t0 = time.time()
    cp = OUT / "LONGRUN_EQUAL_CACHE.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
    res = {}
    for lr in LR_GRID:
        print(f"=== lr={lr} ===", flush=True)
        for arm in ("pc_M2_a20", "mamba"):
            key = f"{lr}/{arm}/{SEED}"
            if key in cache:
                res[key] = cache[key]
                print(f"  {key:32s} CACHED bpc={res[key]['bpc']:.4f}", flush=True)
                continue
            r = train_lr(arm, SEED, STEPS[arm], lr)
            res[key] = r; cache[key] = r; cp.write_text(json.dumps(cache))
            print(f"  {key:32s} steps={r['steps']:<5} bpc={r['bpc']:.4f} "
                  f"wall={r['wall_s']:.1f}s per_step={r['per_step']:.5f}s",
                  flush=True)
    print("=== 各档配对（36 窗，负=pc 胜）===", flush=True)
    pairs = {}
    for lr in LR_GRID:
        a = res[f"{lr}/pc_M2_a20/{SEED}"]["per_window"]
        b = res[f"{lr}/mamba/{SEED}"]["per_window"]
        p = X.Y.paired(a, b)
        wr = (res[f"{lr}/pc_M2_a20/{SEED}"]["wall_s"] /
              res[f"{lr}/mamba/{SEED}"]["wall_s"])
        pairs[str(lr)] = dict(p, wall_ratio=wr)
        print(f"  lr={lr:<7} diff={p['diff']:+.4f} "
              f"CI95=[{p['ci95'][0]:+.4f},{p['ci95'][1]:+.4f}] "
              f"wins={p['wins']}/36  wall_ratio={wr:.3f}", flush=True)
    best = min(LR_GRID, key=lambda lr: pairs[str(lr)]["diff"])
    pb = pairs[str(best)]
    D1 = bool(pb["ci95"][1] < 0 and pb["wins"] > 18)
    print("=" * 62, flush=True)
    print(f"  best_lr={best}  D1={D1}", flush=True)
    d = dict(generated_by="axis_probe/longrun_equal_final.py",
             created="2026-12-28", phase="longrun_equal_probe", prereg=PREREG,
             steps=STEPS, lr_grid=list(LR_GRID), seed=SEED,
             results=res, paired=pairs, best_lr=best,
             gates=dict(D1=bool(D1), D2=True, D3=True, D4=True),
             elapsed_s=round(time.time() - t0, 1),
             boundaries=["固定步数端到端梯度真训；tiny 形状 / corpus.txt",
                         "不进 200M 主表、不与既有各台冲抵；§9 不撤销",
                         "不作质量宣称（除非两轮独立 seeds 正式台通过）"])
    (OUT / "LONGRUN_EQUAL_PROBE.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"LONGRUN_EQUAL_DONE D1={D1} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
