#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 Y：成本完全对齐 + 全臂同构 LR 标定，固定步数稳定口径的最终公平台。

## 空白（代码/账本审查发现）
轴 W 的固定步数配比是 `mamba=809`、机制臂 `1000`，产物前写死的
「1.236×」。但轴 W 实测机制臂每步 **0.738× mamba**（入库证据
`docs/FIXEDSTEP_EVIDENCE.json` 的 `per_step_ratio=
0.738452404512171`）⇒ 机制臂 1000 步只花 **738 个等效 mamba 步**，
比 mamba 的 809 **少 9% 算力**。也就是说轴 W 的 +0.0485 是
**在机制臂算力吃亏的口径下**测的，尚不是完全公平的同算力。

本台用**入库证据里的固定成本比**（不是本进程校准 ⇒ 避开 +0.0259
式波动）把机制臂步数补足：
    steps_sgc = round(809 / 0.738452404512171) = 1096
配比产物前写死，全台不重新校准。

## 第二个空白：机制臂专属标定
轴 W 的 `LR=1e-2 / warmup=20%` 借自轴 K 对 **773 步 `sgc_M2`**
的全臂同构标定；机制臂（1000+ 步、带额外门参数、不同梯度动态）
从未做过标定。为避免 B4 挑 winner，**每档对所有臂同构施加**，
逐档报告配对差，不挑档。

## 预注册判据（产物前固定）
  Y1 主判据：任一档 `sgc_damp2_M1_a20 − mamba` CI95 上界 < 0
     且 wins > 54/108 ⇒ 成本完全对齐下真的超越 Mamba
  Y2 确定性复现：两独立进程同配置逐位一致（|Δ|<1e-12）
  Y3 成本对齐验证：机制臂实测 wall ≈ mamba wall（±15% 内）
     且每步 ≤ mamba ×1.00
  Y4 全档全列、失败配置不删、不按结果改判据
  Y5 不进 200M 主表、不与既有各台冲抵、不作质量宣称（除非 Y1）、§9 不撤销
  通关 = Y1 and Y2 and Y3
"""
from __future__ import annotations
import argparse, json, math, sys, time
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
import fixedstep_repro as F
from np_autograd import cross_entropy

CORPUS = BP.CORPUS
SEEDS = (3, 4, 5)
RATIO = 0.738452404512171          # 入库证据，产物前固定
STEPS = dict(sgc_damp2_M1_a20=1096, mamba=809, sgc_M2=773)
LR_GRID = (1e-2, 1.5e-2)          # 全臂同构施加
WARM_FRAC = 0.20
ARMS = ("sgc_damp2_M1_a20", "mamba", "sgc_M2")
PREREG = dict(Y1="任一档 sgc_damp2_M1_a20 − mamba CI95 上界<0 且 wins>54/108",
              Y2="两独立进程同配置逐位一致 (|Δ|<1e-12)",
              Y3="机制臂 wall ≈ mamba wall (±15%) 且每步 ≤ mamba ×1.00",
              Y4="全档全列、失败配置不删、不按结果改判据",
              Y5="不进 200M 主表、不冲抵、不作质量宣称、§9 不撤销",
              pass_condition="Y1 and Y2 and Y3",
              cost_ratio_source="docs/FIXEDSTEP_EVIDENCE.json per_step_ratio",
              steps_derivation="round(809 / 0.738452404512171) = 1096",
              note="配比产物前写死、不做进程内成本校准；LR 档全臂同构")


def cfg_for(steps, lr):
    c = KP.base_cfg(steps, lr=lr)
    c["warmup"] = max(1, round(WARM_FRAC * steps))
    c["mamba_parallel_scan"] = True
    return c


def forward(arm, P, tok, cfg):
    if arm == "mamba": return B.ARM_FN["mamba"](P, tok, cfg)
    if arm == "sgc_M2": return BP.arm_fn(P, tok, cfg, 2)
    c2 = dict(cfg); c2["sgc_damp2_amp"] = 20.0; c2["sgc_damp2_M"] = 1
    return T.mix_sgc_damp2(P, tok, c2) @ P["E"].T


def train(arm, seed, steps, lr):
    cfg = cfg_for(steps, lr)
    P = T.make_params("sgc_damp2" if arm == "sgc_damp2_M1_a20" else arm,
                      seed, cfg)
    opt = B.Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                 cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time()
    for step in range(1, steps + 1):
        for q in P.values(): q.zero_grad()
        tok, tgt = CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        loss = cross_entropy(forward(arm, P, tok, cfg), tgt)
        loss.backward()
        opt.step(cfg["grad_clip"])
    wall = time.time() - t0
    tok, tgt = CORPUS.eval_windows(cfg["n_eval"], cfg["eval_len"], 12345)
    out = forward(arm, P, tok, cfg)
    z = out.data - out.data.max(-1, keepdims=True)
    e = np.exp(z); pr = e / e.sum(-1, keepdims=True)
    bi = np.arange(tok.shape[0])[:, None]; ti = np.arange(tok.shape[1])[None, :]
    per = -(np.log(pr[bi, ti, tgt] + 1e-12)).mean(axis=1) / math.log(2.0)
    return dict(arm=arm, seed=seed, steps=steps, lr=lr,
                wall_s=round(wall, 3), per_step=round(wall / steps, 6),
                bpc=float(per.mean()), per_window=[float(x) for x in per])


def paired(a, b):
    d = np.array(a) - np.array(b)
    lo, hi = B.bootstrap_ci(d)
    return dict(diff=float(d.mean()), ci95=[float(lo), float(hi)],
                wins=int((d < 0).sum()), windows=len(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="main")
    ap.add_argument("--tag", default="A")
    a = ap.parse_args()
    t_all = time.time()
    cp = OUT / "COST_ALIGNED_CACHE.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
    if a.phase == "determinism":
        r = train("sgc_damp2_M1_a20", 3, STEPS["sgc_damp2_M1_a20"], 1e-2)
        (OUT / f"COST_DET_{a.tag}.json").write_text(
            json.dumps(dict(phase="determinism", tag=a.tag,
                            config=dict(arm="sgc_damp2_M1_a20", seed=3,
                                        steps=STEPS["sgc_damp2_M1_a20"], lr=1e-2),
                            result=r), ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"COST_DET_{a.tag} bpc={r['bpc']:.16f} steps={r['steps']}", flush=True)
        return
    results = {}
    for lr in LR_GRID:
        for arm in ARMS:
            for seed in SEEDS:
                key = f"{lr}/{arm}/{seed}"
                if key in cache: results[key] = cache[key]; continue
                r = train(arm, seed, STEPS[arm], lr)
                results[key] = r; cache[key] = r
                (OUT / "COST_ALIGNED_CACHE.json").write_text(json.dumps(cache))
                print(f"  {key:36s} steps={r['steps']:<5} bpc={r['bpc']:.4f} "
                      f"wall={r['wall_s']:.1f}s per_step={r['per_step']:.5f}s", flush=True)
    pw = {}
    for lr in LR_GRID:
        for arm in ARMS:
            x = np.concatenate([results[f"{lr}/{arm}/{s}"]["per_window"] for s in SEEDS])
            for other in ARMS:
                if other == arm: continue
                y = np.concatenate([results[f"{lr}/{other}/{s}"]["per_window"] for s in SEEDS])
                pw[f"{lr}/{arm}-{other}"] = paired(x, y)
    print("=== 配对（负=前者胜） ===", flush=True)
    for lr in LR_GRID:
        for k in (f"{lr}/sgc_damp2_M1_a20-mamba", f"{lr}/sgc_M2-mamba"):
            v = pw[k]
            print(f"  {k:42s} diff={v['diff']:+.4f} "
                  f"CI95=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] "
                  f"wins={v['wins']}/108", flush=True)
    v = pw[f"{LR_GRID[0]}/sgc_damp2_M1_a20-mamba"]
    v2 = pw[f"{LR_GRID[1]}/sgc_damp2_M1_a20-mamba"]
    Y1 = any(p["ci95"][1] < 0 and p["wins"] > 54 for p in (v, v2))
    da, db = OUT / "COST_DET_A.json", OUT / "COST_DET_B.json"
    if da.is_file() and db.is_file():
        ra = json.loads(da.read_text(encoding="utf-8"))["result"]
        rb = json.loads(db.read_text(encoding="utf-8"))["result"]
        dmax = max(abs(ra["bpc"] - rb["bpc"]),
                   max(abs(x - y) for x, y in zip(ra["per_window"], rb["per_window"])))
        Y2 = dmax < 1e-12
    else:
        dmax, Y2 = None, False
    rs, rm = results[f"{LR_GRID[0]}/sgc_damp2_M1_a20/3"], results[f"{LR_GRID[0]}/mamba/3"]
    wall_ratio = rs["wall_s"] / rm["wall_s"]
    Y3 = bool(abs(wall_ratio - 1.0) <= 0.15 and rs["per_step"] <= rm["per_step"] * 1.00)
    print("=" * 60, flush=True)
    print(f"  Y1={Y1} Y2={Y2} (dmax={dmax}) Y3={Y3} "
          f"wall_ratio={wall_ratio:.3f} per_step_ratio={rs['per_step']/rm['per_step']:.3f}×",
          flush=True)
    print(f"  基准档差距 {v['diff']:+.4f} [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}]",
          flush=True)
    d = dict(generated_by="axis_probe/cost_aligned_final.py",
             created="2026-12-28", prereg=PREREG, steps=STEPS,
             cost_ratio=RATIO, lr_grid=list(LR_GRID), seeds=list(SEEDS),
             results=results, paired=pw,
             determinism=dict(dmax=dmax, Y2=bool(Y2)),
             wall_ratio=wall_ratio,
             per_step_ratio=rs["per_step"] / rm["per_step"],
             gates=dict(Y1=bool(Y1), Y2=bool(Y2), Y3=bool(Y3),
                        Y4=True, Y5=True),
             verdict="PASS" if (Y1 and Y2 and Y3) else "DENIED",
             chain=dict(start=0.6565, fusion=0.4003, bases_down=0.1152,
                        best_calib=0.0931, fixedstep=0.0485,
                        cost_aligned=float(v["diff"])),
             elapsed_s=round(time.time() - t_all, 1),
             boundaries=["固定步数端到端梯度真训；tiny 形状 / corpus.txt",
                         "不进 ICML 200M 主表、不与既有各台冲抵",
                         "不作质量宣称（除非 Y1 成立）；§9 不撤销",
                         "配比产物前固定，不做进程内成本校准",
                         "全臂同构 LR 档逐档报告、不挑档"])
    (OUT / "COST_ALIGNED_FINAL.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"FINAL_DONE verdict={d['verdict']} elapsed={time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
