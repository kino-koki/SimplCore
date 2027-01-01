#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 V 长训探路：W=600s（20 分钟量级端到端 CPU 真训）上最优档 M2_a5。

## 新预注册探路（不是把筛选台倒升格为正式台）
轴 V 筛选 `V2=False` ⇒ 按预注册**不上 3 seeds 正式复核**，判负保留。
但筛选给出一个明确的、尚未在长训下评估过的机制点：
`sgc_damp2_M2_a5`（M=2 极点族、amp=5）在 W=120s 是机制档最优
（+0.0553 vs mamba、0.831× 成本），**表达力更强、门不饱和**；
而轴 U 的 W=600s 长训用的是欠训台选的 `M1_a20`（+0.0080）。
长训下表达力比步数更关键 ⇒ 本探路量化这最后一个空白点。

判据（产物前固定，探路性）：
  X1 报告 `M2_a5 − mamba` 的配对差 / CI95 / wins（36 窗）
  X2 若 CI95 上界 < 0 且 wins > 18/36 ⇒ 方向性成立，
     才考虑后续 3 seeds 稳定复现台；否则如实判负
  X3 成本账与步数账全列
  X4 边界：探路、不进 200M 主表、不与既有各台冲抵、
     轴 V 的 V2=False 判负保留、不作质量宣称、§9 不撤销
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
import wallclock_lm_probe as U

W = 600.0
SEED = 3
ARMS = dict(sgc_damp2_M2_a5=(2, 5.0), mamba=(None, None))
PREREG = dict(X1="报告 M2_a5 − mamba 配对差/CI95/wins（36 窗）",
              X2="CI95 上界 <0 且 wins>18/36 才考虑 3 seeds 复现台，否则判负",
              X3="成本账与步数账全列",
              X4="探路、不冲抵、轴 V 判负保留、不作质量宣称、§9 不撤销")


def main():
    t = time.time()
    print(f"=== 轴 V 长训探路 W={W}s seed={SEED} ===", flush=True)
    cp = OUT / "WALLCLOCK_LONG_M2A5_CACHE.json"
    res = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
    for arm, (M, amp) in ARMS.items():
        if arm in res:
            r = res[arm]
            print(f"  {arm:<20s} CACHED steps={r['steps']:<7} bpc={r['bpc']:.4f}", flush=True)
            continue
        r = U.train_wall(arm, SEED, W, amp=amp, M=M)
        res[arm] = r
        print(f"  {arm:<20s} steps={r['steps']:<7} bpc={r['bpc']:.4f} "
              f"per_step={r['per_step']:.5f}s wall={r['wall_s']:.1f}s", flush=True)
        (OUT / "WALLCLOCK_LONG_M2A5_CACHE.json").write_text(json.dumps(res))
    a = np.array(res["sgc_damp2_M2_a5"]["per_window"])
    b = np.array(res["mamba"]["per_window"])
    v = U.paired(a, b)
    X2 = bool(v["ci95"][1] < 0 and v["wins"] > 18)
    print("=" * 60, flush=True)
    print(f"  M2_a5 − mamba diff={v['diff']:+.4f} "
          f"CI95=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] "
          f"wins={v['wins']}/36", flush=True)
    print(f"  X2={X2}", flush=True)
    d = dict(generated_by="axis_probe/wallclock_long_m2a5.py",
             created="2026-12-27", prereg=PREREG, W=W, seed=SEED,
             results=res, paired=v, gates=dict(X1=True, X2=X2,
                                              X3=True, X4=True),
             comparison=dict(axis_U_W600_M1a20=0.0080,
                             axis_V_W120_M2a5=0.0553),
             elapsed_s=round(time.time() - t, 1),
             verdict="DIRECTIONAL_PASS" if X2 else "NEGATIVE",
             boundaries=["20 分钟量级固定 wall-clock 端到端 CPU 真训探路",
                         "tiny 形状 / corpus.txt / 纯 numpy 2 线程 CPU",
                         "不进 200M 主表、不与既有各台冲抵；轴 V 判负保留",
                         "不作质量宣称；§9 不撤销"])
    (OUT / "WALLCLOCK_LONG_M2A5.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE verdict={d['verdict']} elapsed={time.time()-t:.1f}s", flush=True)


if __name__ == "__main__":
    main()
