#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 Z：**严格逐位等成本** + 独立 seeds 稳定复现的最终主判据台。

## 空白（账本审查发现，产物前固定）
轴 Y 宣称「成本真对齐」，但它用入库证据**轴 W** 的
`per_step_ratio=0.738452404512171` 推出 1096 步；而轴 Y **自身实测**
`per_step_ratio=0.6900304326052622`（入库
`docs/FINAL_ALIGNED_EVIDENCE.json`），`wall_ratio=0.9348126279700967`
⇒ 机制臂实际只花 **93.5% 的 mamba 算力**，仍**少拿 6.5%**。
Y3 判据允许 ±15% 所以通过，但 +0.0215 仍是在机制臂算力吃亏的
口径下测的。其 CI 下界仅 **+0.0022666306296025666**，贴着 0。

严格补齐（两种独立推导一致，见侦查）：
    round(809 / 0.6900304326052622) = 1172
    round(1096 / 0.9348126279700967) = 1172
用**入库证据的固定比值**推导、产物前写死，不做进程内校准
⇒ 避开 +0.0259 式校准波动与 wall-clock 负载波动。

## 口径（承接轴 W/Y 固定步数确定性台）
`corpus.txt` 真实 token LM、`cross_entropy` + Adam 端到端梯度训练；
全臂同构 `LR=1e-2`/`warmup=20%`/`grad_clip=1.0`（已验证最优档，不改）；
`mamba_parallel_scan=True`；`eval_windows(36,128,12345)` ⇒ 36 窗 bpc128；
严格串行。

## 预注册判据（产物前固定，产出后不改）
  Z1 主判据：`sgc_damp2_M1_a20 − mamba` CI95 上界 < 0 且 wins > 54/108
     ⇒ 稳定口径下 LM 端到端真训**真的超越 Mamba**
  Z2 确定性复现：两独立进程同配置 bpc/per_window 逐位一致 (|Δ|<1e-12)
  Z3 成本严格对齐：wall_ratio ∈ [0.97, 1.03]（比 Y3 的 ±15% 严格）
     且每步 ≤ mamba ×1.00
  Z4 **独立 seeds 第二轮稳定复现**：seeds 6/7/8 同 Z1 判据再次成立
     （用户明确要求「可稳定复现」）
  Z5 全档全列、失败配置不删、不按结果改判据；
     不进 200M 主表、不与既有各台冲抵、不作质量宣称（除非 Z1∧Z4）、
     §9 不撤销
  通关 = Z1 and Z2 and Z3 and Z4
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
import cost_aligned_final as Y
import fixedstep_repro as F

SEEDS_R1 = (3, 4, 5)
SEEDS_R2 = (6, 7, 8)
STEPS = dict(sgc_damp2_M1_a20=1172, mamba=809)
LR = 1e-2
PREREG = dict(
    Z1="sgc_damp2_M1_a20 − mamba CI95 上界<0 且 wins>54/108",
    Z2="两独立进程同配置逐位一致 (|Δ|<1e-12)",
    Z3="wall_ratio ∈ [0.97,1.03] 且每步 ≤ mamba ×1.00",
    Z4="独立 seeds 6/7/8 第二轮同 Z1 判据再次成立",
    Z5="不进 200M 主表、不冲抵、不作质量宣称、§9 不撤销；全档全列",
    pass_condition="Z1 and Z2 and Z3 and Z4",
    derivation="round(809/0.6900304326052622)=1172；"
               "round(1096/0.9348126279700967)=1172（两种独立推导一致）",
    cost_source="docs/FINAL_ALIGNED_EVIDENCE.json axis_Y.per_step_ratio "
                "= 0.6900304326052622（入库证据，产物前固定）",
    note="轴 Y 仍让机制臂少拿 6.5% 算力（wall_ratio 0.9348）；"
         "本台严格补齐至逐位等成本",
    honest_scope="tiny 形状 / corpus.txt / 固定步数稳定口径；"
                 "即便 Z1 成立也不外推到规模化 LM 或 200M 主表")


def pair_of(res, arm, seeds):
    a = np.concatenate([res[f"{arm}/{s}"]["per_window"] for s in seeds])
    b = np.concatenate([res[f"mamba/{s}"]["per_window"] for s in seeds])
    return Y.paired(a, b)


def run(seeds, cache, cp):
    res = {}
    for arm in ("sgc_damp2_M1_a20", "mamba"):
        for seed in seeds:
            key = f"{arm}/{seed}"
            if key in cache:
                res[key] = cache[key]
                print(f"  {key:30s} CACHED bpc={res[key]['bpc']:.4f}", flush=True)
                continue
            r = Y.train(arm, seed, STEPS[arm], LR)
            res[key] = r; cache[key] = r
            cp.write_text(json.dumps(cache))
            print(f"  {key:30s} steps={r['steps']:<5} bpc={r['bpc']:.4f} "
                  f"wall={r['wall_s']:.1f}s per_step={r['per_step']:.5f}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="main")
    ap.add_argument("--tag", default="A")
    a = ap.parse_args()
    t_all = time.time()
    cp = OUT / "STRICT_EQUAL_CACHE.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
    if a.phase == "determinism":
        r = Y.train("sgc_damp2_M1_a20", 3, STEPS["sgc_damp2_M1_a20"], LR)
        (OUT / f"STRICT_DET_{a.tag}.json").write_text(
            json.dumps(dict(phase="determinism", tag=a.tag,
                            config=dict(arm="sgc_damp2_M1_a20", seed=3,
                                        steps=STEPS["sgc_damp2_M1_a20"], lr=LR),
                            result=r), ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"STRICT_DET_{a.tag} bpc={r['bpc']:.16f} steps={r['steps']}", flush=True)
        return
    print(f"=== 轴 Z 第一轮 seeds={SEEDS_R1} ===", flush=True)
    r1 = run(SEEDS_R1, cache, cp)
    p1 = pair_of(r1, "sgc_damp2_M1_a20", SEEDS_R1)
    Z1 = bool(p1["ci95"][1] < 0 and p1["wins"] > 54)
    print(f"  R1 diff={p1['diff']:+.4f} CI95=[{p1['ci95'][0]:+.4f},"
          f"{p1['ci95'][1]:+.4f}] wins={p1['wins']}/108  Z1={Z1}", flush=True)

    print(f"=== 轴 Z 第二轮独立 seeds={SEEDS_R2} ===", flush=True)
    r2 = run(SEEDS_R2, cache, cp)
    p2 = pair_of(r2, "sgc_damp2_M1_a20", SEEDS_R2)
    Z4 = bool(p2["ci95"][1] < 0 and p2["wins"] > 54)
    print(f"  R2 diff={p2['diff']:+.4f} CI95=[{p2['ci95'][0]:+.4f},"
          f"{p2['ci95'][1]:+.4f}] wins={p2['wins']}/108  Z4={Z4}", flush=True)

    da, db = OUT / "STRICT_DET_A.json", OUT / "STRICT_DET_B.json"
    if da.is_file() and db.is_file():
        ra = json.loads(da.read_text(encoding="utf-8"))["result"]
        rb = json.loads(db.read_text(encoding="utf-8"))["result"]
        dmax = max(abs(ra["bpc"] - rb["bpc"]),
                   max(abs(x - y) for x, y in zip(ra["per_window"], rb["per_window"])))
        Z2 = dmax < 1e-12
    else:
        dmax, Z2 = None, False
    rs, rm = r1["sgc_damp2_M1_a20/3"], r1["mamba/3"]
    wr = rs["wall_s"] / rm["wall_s"]
    pr = rs["per_step"] / rm["per_step"]
    Z3 = bool(0.97 <= wr <= 1.03 and pr <= 1.00)
    print("=" * 62, flush=True)
    print(f"  Z1={Z1} Z2={Z2} (dmax={dmax}) Z3={Z3} Z4={Z4}", flush=True)
    print(f"  wall_ratio={wr:.4f} per_step_ratio={pr:.4f}", flush=True)

    all_res = dict(r1); all_res.update({f"R2/{k}": v for k, v in r2.items()})
    d = dict(generated_by="axis_probe/strict_equal_final.py",
             created="2026-12-28", prereg=PREREG, steps=STEPS, lr=LR,
             seeds_r1=list(SEEDS_R1), seeds_r2=list(SEEDS_R2),
             results=all_res,
             paired=dict(round1=p1, round2=p2),
             determinism=dict(dmax=dmax, Z2=bool(Z2)),
             wall_ratio=wr, per_step_ratio=pr,
             gates=dict(Z1=bool(Z1), Z2=bool(Z2), Z3=bool(Z3),
                        Z4=bool(Z4), Z5=True),
             verdict="PASS" if (Z1 and Z2 and Z3 and Z4) else "DENIED",
             chain=dict(start=0.6565, fusion=0.4003, bases_down=0.1152,
                        best_calib=0.0931, fixedstep=0.0485,
                        cost_aligned=0.02151100063756237,
                        strict_equal=float(p1["diff"])),
             elapsed_s=round(time.time() - t_all, 1),
             boundaries=["固定步数端到端梯度真训；tiny 形状 d=64/2 层/V=62/corpus.txt",
                         "不进 ICML 200M 主表、不与既有各台冲抵",
                         "不作质量宣称（除非 Z1∧Z4 成立且注明 tiny 口径）；§9 不撤销",
                         "配比产物前固定，不做进程内成本校准",
                         "两轮独立 seeds 全档全列、不挑档、不按结果改判据"])
    (OUT / "STRICT_EQUAL_FINAL.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"FINAL_DONE verdict={d['verdict']} elapsed={time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
