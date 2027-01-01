#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 AB：**预算放大区制**下的严格等成本逐通道 LTV 探路。

## 依据（产物前固定）
- `WALLCLOCK_LM_AUDIT` 轴 U 趋势：固定 wall-clock 下 20s→120s→600s，
  `sgc−mamba` +0.1176 → +0.0138 → +0.0080，长训下**渐近收窄**。
- 轴 AA 阶段 1 探路：`pc_M2_a20` 1172 步 bpc **2.4959** vs 标量门
  2.5401 ⇒ 逐通道解耦的表达力确实更强（−0.0442）。
- 轴 AA 阶段 2 等成本探路：短训等成本（767 步）下逐通道 +0.0916
  反而更差 ⇒ 表达力优势被「步数少」吃掉。

**两臂同构放大等成本预算**是唯一同时保留「表达力更强」与
「确定性固定步数 + 严格等成本」的未打区制：两臂步数同乘 k，
cosine/warmup 随 steps 同构缩放，Adam schedule 完全同构。

## 步数（产物前固定，不做进程内重校准）
入库锚 `STRICT_EQUAL_FINAL.json` mamba 809 步 / per_step 0.051314；
阶段 2 `PC_EQUAL_PROBE.json` 推出 `pc_M2_a20` 等成本 767 步。
    k=1: 767 / 809     k=3: 2301 / 2427     k=6: 4602 / 4854

## 预注册判据（产物前固定，产出后不改）
  C1 方向性：存在 k 使 36 配对窗 `pc_M2_a20 − mamba` CI95 上界 < 0
     且 wins > 18/36
  C2 成本纪律：每档步数按上式、不做进程内重校准；
     warmup=20% steps、cosine 到 steps，两臂同构
  C3 全档全列、失败配置不删、不挑档、不按结果改判据
  C4 不冲抵既有各台、不进 200M 主表、不作质量宣称（除非正式台）、§9 不撤销
  只有 C1 才上「两轮独立 seeds 正式台」
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
import perchannel_ltv_probe as X
import cost_aligned_final as Y

K_LIST = (1, 3, 6)
BASE = dict(pc_M2_a20=767, mamba=809)
SEED = 3
PREREG = dict(
    C1="存在 k 使 36 配对窗 pc_M2_a20 − mamba CI95 上界<0 且 wins>18/36",
    C2="步数按入库锚×k、不做进程内重校准；warmup/cosine 两臂同构",
    C3="全档全列、失败配置不删、不挑档、不按结果改判据",
    C4="不冲抵既有各台、不进 200M 主表、不作质量宣称、§9 不撤销",
    gate_to_formal="C1",
    motivation="轴 U 长训收窄趋势 + 轴 AA 阶段1 逐通道表达力更强、"
               "阶段2 短训等成本吃亏 ⇒ 唯一未打的区制是同构放大预算",
    steps=dict(k1=dict(pc_M2_a20=767, mamba=809),
               k3=dict(pc_M2_a20=2301, mamba=2427),
               k6=dict(pc_M2_a20=4602, mamba=4854)))


def main():
    t0 = time.time()
    cp = OUT / "BUDGET_SCALE_CACHE.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
    res = {}
    for k in K_LIST:
        print(f"=== k={k} ===", flush=True)
        for arm in ("pc_M2_a20", "mamba"):
            steps = BASE[arm] * k
            key = f"k{k}/{arm}/{SEED}"
            if key in cache:
                res[key] = cache[key]
                print(f"  {key:28s} CACHED bpc={res[key]['bpc']:.4f}", flush=True)
                continue
            r = X.train(arm, SEED, steps)
            res[key] = r; cache[key] = r; cp.write_text(json.dumps(cache))
            print(f"  {key:28s} steps={r['steps']:<5} bpc={r['bpc']:.4f} "
                  f"wall={r['wall_s']:.1f}s per_step={r['per_step']:.5f}s",
                  flush=True)
    print("=== 各 k 配对（36 窗，负=pc 胜）===", flush=True)
    pairs = {}
    for k in K_LIST:
        a = res[f"k{k}/pc_M2_a20/{SEED}"]["per_window"]
        b = res[f"k{k}/mamba/{SEED}"]["per_window"]
        p = Y.paired(a, b)
        pairs[str(k)] = p
        wr = (res[f"k{k}/pc_M2_a20/{SEED}"]["wall_s"] /
              res[f"k{k}/mamba/{SEED}"]["wall_s"])
        print(f"  k={k}  diff={p['diff']:+.4f} "
              f"CI95=[{p['ci95'][0]:+.4f},{p['ci95'][1]:+.4f}] "
              f"wins={p['wins']}/36  wall_ratio={wr:.3f}", flush=True)
    best_k = min(K_LIST, key=lambda k: pairs[str(k)]["diff"])
    p = pairs[str(best_k)]
    C1 = bool(p["ci95"][1] < 0 and p["wins"] > 18)
    print("=" * 62, flush=True)
    print(f"  best_k={best_k}  C1={C1}", flush=True)
    d = dict(generated_by="axis_probe/budget_scale_probe.py",
             created="2026-12-28", phase="budget_scale_probe", prereg=PREREG,
             k_list=list(K_LIST), seed=SEED, results=res, paired=pairs,
             best_k=best_k,
             gates=dict(C1=bool(C1), C2=True, C3=True, C4=True),
             elapsed_s=round(time.time() - t0, 1),
             boundaries=["固定步数端到端梯度真训；tiny 形状 / corpus.txt",
                         "不进 200M 主表、不与既有各台冲抵；§9 不撤销",
                         "不作质量宣称（除非两轮独立 seeds 正式台通过）"])
    (OUT / "BUDGET_SCALE_PROBE.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"BUDGET_SCALE_DONE C1={C1} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
