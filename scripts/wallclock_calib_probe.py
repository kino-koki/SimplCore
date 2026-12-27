#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 V：充分训练 wall-clock 台上的**机制标定**筛选（新预注册）。

## 为什么这一关
轴 U 固定 wall-clock 端到端 CPU 真训显示：
W=20s +0.1176 → W=120s +0.0138 → W=600s +0.0080（每臂），
`sgc_damp2_M1` 靠便宜（1.56× 步数）把差距从 0.12 压到 0.008，
但充分训练后两者都贴近语料地板、收窄渐近饱和。
**此前所有机制档（amp / M）都是在欠训 200 步 tiny 台选的**
（轴 T 探路 amp=20,M=2 最优；M=1 从未在 LM 上测过，轴 U 直接
沿用了 amp=20）。充分训练下最优档很可能不同：大 amp 让门饱和、
丢失精细时间尺度；M=2 极点族表达力更强但每步更贵。

## 预注册判据（产物前固定）
  V1 筛选口径：固定 wall-clock W=120s、seed=3、7 档全列；
    选档规则 = 同 W 表 mean bpc 最小档（全档列出、不挑档），
    与 `best_calib_formal.py` 的 best_small 选档规则一致
  V2 候选优势：best 档 − mamba 的 mean bpc 差 < 0（筛选阶段只作
    方向性读数，**不宣称质量优势**，需 3 seeds 正式复核）
  V3 便宜：best 档每步 ≤ mamba × 1.00
  V4 边界：不进 200M 主表、不与既有各台冲抵、轴 U 读数并列保留、
     不作质量宣称；§9 不撤销
  V5 全部读数（步数/wall/每步成本/每窗）全列、失败配置不删
  筛选通关（V2∧V3）才上 3 seeds 正式复核 + 独立 seeds 稳定复现

口径与 `wallclock_lm_probe.py` 完全一致（同一 wcfg / 同一语料 /
同一 schedule / 同一评测），只改 `sgc_damp2_amp` 与 `sgc_damp2_M`。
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

# arm 名 → (M, amp)；None 表示非机制臂
GRID = {
    "sgc_damp2_M1_a5": (1, 5.0),
    "sgc_damp2_M1_a10": (1, 10.0),
    "sgc_damp2_M1_a20": (1, 20.0),
    "sgc_damp2_M2_a5": (2, 5.0),
    "sgc_damp2_M2_a20": (2, 20.0),
    "sgc_M2": None,
    "mamba": None,
}
W = 120.0
SEED = 3
PREREG = dict(V1="W=120s seed=3 七档全列，选 mean bpc 最小档（不挑档）",
              V2="best 档 − mamba mean bpc 差 < 0（仅方向性读数）",
              V3="best 档每步 ≤ mamba ×1.00",
              V4="不冲抵既有各台、不进 200M 主表、不作质量宣称、§9 不撤销",
              V5="全部读数全列、失败配置不删",
              pass_condition="V2 and V3 后才上 3 seeds 正式复核",
              note="欠训 tiny 台选的 amp/M 在充分训练下重新标定；"
                   "沿用轴 U 的固定 wall-clock 口径，无成本校准波动")


def main():
    t_all = time.time()
    print(f"=== 轴 V 筛选: W={W}s seed={SEED} 七档 ===", flush=True)
    results = {}
    for arm, spec in GRID.items():
        M, amp = spec if spec else (None, None)
        r = U.train_wall(arm, SEED, W, amp=amp, M=M)
        results[arm] = r
        print(f"  {arm:<22s} steps={r['steps']:<6} bpc={r['bpc']:.4f} "
              f"per_step={r['per_step']:.5f}s", flush=True)
        (OUT / "WALLCLOCK_CALIB_CACHE.json").write_text(json.dumps(results))
    mamba = results["mamba"]
    cand = [a for a in GRID if GRID[a]]
    best = min(cand, key=lambda a: results[a]["bpc"])
    delta = results[best]["bpc"] - mamba["bpc"]
    V2 = delta < 0
    V3 = results[best]["per_step"] <= mamba["per_step"] * 1.00
    print("=== 相对 mamba（负=胜） ===", flush=True)
    for a in GRID:
        if a == "mamba": continue
        print(f"  {a:<22s} {results[a]['bpc']-mamba['bpc']:+.4f} "
              f"steps={results[a]['steps']:<6}", flush=True)
    print("=" * 60, flush=True)
    print(f"  best={best}  delta={delta:+.4f}  "
          f"cost_ratio={results[best]['per_step']/mamba['per_step']:.3f}×", flush=True)
    print(f"  V2={V2} V3={V3}", flush=True)
    d = dict(generated_by="axis_probe/wallclock_calib_probe.py",
             created="2026-12-27", prereg=PREREG, W=W, seed=SEED,
             grid={k: (list(v) if v else None) for k, v in GRID.items()},
             results=results, best=best, delta_vs_mamba=delta,
             cost_ratio=results[best]["per_step"] / mamba["per_step"],
             gates=dict(V1=True, V2=bool(V2), V3=bool(V3), V4=True, V5=True),
             elapsed_s=round(time.time() - t_all, 1),
             axis_U_reference=dict(W20=0.1176, W120=0.0138, W600=0.0080),
             boundaries=["固定 wall-clock 端到端 CPU 真训；tiny 形状 / corpus.txt",
                         "不进 200M 主表、不与既有各台冲抵、轴 U 读数并列保留",
                         "筛选阶段方向性读数，不是质量宣称；§9 不撤销"])
    (OUT / "WALLCLOCK_CALIB.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE V2={V2} V3={V3} elapsed={time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
