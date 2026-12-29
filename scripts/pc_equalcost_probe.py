#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 AA 阶段 2：**成本感知探路**（新预注册，产物前固定）。

## 为什么要这一阶段
阶段 1 探路（PERCHANNEL_PROBE.json）的 1172 步是沿用轴 Z 的
标量门成本比，**对逐通道各档都不是等成本**（有的多拿、有的少拿）。
要做到「便宜 + 等成本 + 超 Mamba」，必须按各档**自身实测每步成本**
重推步数。

## 等成本锚（入库证据，产物前固定）
`docs/STRICT_EQUAL_EVIDENCE.json` / `STRICT_EQUAL_FINAL.json` 的
`results["mamba/3"]`：`wall_s=41.513`、`per_step=0.051314`、
`steps=809`。
各档 `per_step` 取**阶段 1 已落盘产物** `PERCHANNEL_PROBE.json`，
故步数在阶段 2 产物前即可完全确定：

    equal_steps(arm) = round(809 / (per_step_arm / 0.051314))

| 档 | per_step | ratio | equal_steps |
|---|---|---|---|
| pc_M1_a20 | 0.04353 | 0.8483 | 954 |
| pc_M2_a5 | 0.05026 | 0.9796 | 826 |
| pc_M2_a10 | 0.05105 | 0.9948 | 813 |
| pc_M2_a20 | 0.05410 | 1.0543 | 767 |
| pc_M4_a5 | 0.07386 | 1.4393 | 562 |
| scalar_M1_a20 | 0.03514 | 0.6847 | 1181 |

`scalar_M1_a20` 推出 1181 ≈ 轴 Z 的 1172 ⇒ 锚自洽。

## 阶段 2 预注册判据（产物前固定，产出后不改）
  B1 方向性：seed=3 下存在 pc 档 mean bpc < 同进程 mamba
  B2 逐通道增量：同算力预算下 best_pc 优于 `scalar_M1_a20`
  B3 成本纪律：每档等成本步数按上式、不做进程内重校准
  B4 全档全列、失败配置不删、不按结果改判据；不冲抵轴 Z
     （本轮 `w_gate` 形状 (64,) 与轴 Z (64,1) 不同，训练轨迹已实证
      差 0.026672957106824047）
  B5 不进 200M 主表、不作质量宣称（除非正式台 A2∧A5）、§9 不撤销
  只有 B1∧B2 才上阶段 3 两轮独立 seeds 正式台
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

ANCHOR_PER_STEP = 0.051314
ANCHOR_STEPS = 809
SEED = 3
PREREG = dict(
    B1="seed=3 下存在 pc 档 mean bpc < 同进程 mamba",
    B2="同算力预算下 best_pc 优于 scalar_M1_a20",
    B3="每档等成本步数按入库锚与阶段1落盘 per_step 推导，不做进程内重校准",
    B4="全档全列、失败配置不删、不按结果改判据；不冲抵轴 Z",
    B5="不进 200M 主表、不作质量宣称、§9 不撤销",
    gate_to_formal="B1 and B2",
    anchor=dict(per_step=ANCHOR_PER_STEP, steps=ANCHOR_STEPS,
                source="STRICT_EQUAL_FINAL.json results['mamba/3']"),
    shape_caveat="本轮 w_gate (64,) 与轴 Z (64,1) 不同；同 cfg/同参数"
                 "展平逐位相等下训练差 0.026672957106824047 ⇒ 不冲抵")


def main():
    t0 = time.time()
    probe = json.loads((OUT / "PERCHANNEL_PROBE.json").read_text(encoding="utf-8"))
    arms = [k.split("/")[0] for k in probe["results"]
            if k.startswith("pc_") or k.startswith("scalar_")]
    steps = {}
    for arm in arms:
        ps = probe["results"][f"{arm}/{SEED}"]["per_step"]
        steps[arm] = int(round(ANCHOR_STEPS / (ps / ANCHOR_PER_STEP)))
    steps["mamba"] = ANCHOR_STEPS
    print("=== 等成本步数（产物前确定）===", flush=True)
    for k, v in steps.items(): print(f"  {k:22s} {v}", flush=True)
    assert steps["scalar_M1_a20"] == 1181
    assert steps["pc_M2_a20"] == 767

    cp = OUT / "PC_EQUAL_CACHE.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
    res = {}
    for arm in arms + ["mamba"]:
        key = f"{arm}/{SEED}"
        if key in cache:
            res[key] = cache[key]
            print(f"  {key:28s} CACHED bpc={res[key]['bpc']:.4f}", flush=True)
            continue
        r = X.train(arm, SEED, steps[arm])
        res[key] = r; cache[key] = r; cp.write_text(json.dumps(cache))
        print(f"  {key:28s} steps={r['steps']:<5} bpc={r['bpc']:.4f} "
              f"wall={r['wall_s']:.1f}s per_step={r['per_step']:.5f}s", flush=True)
    mb = res["mamba/3"]["bpc"]
    print("=== 相对同进程 mamba（负=胜）===", flush=True)
    for arm in arms:
        d = res[f"{arm}/3"]["bpc"] - mb
        print(f"  {arm:22s} {d:+.4f}  wall={res[f'{arm}/3']['wall_s']:.1f}s"
              f" (mamba {res['mamba/3']['wall_s']:.1f}s)", flush=True)
    pc = [a for a in arms if a.startswith("pc_")]
    best = min(pc, key=lambda a: res[f"{a}/3"]["bpc"])
    delta = res[f"{best}/3"]["bpc"] - mb
    B1 = delta < 0
    B2 = res[f"{best}/3"]["bpc"] < res["scalar_M1_a20/3"]["bpc"]
    print(f"  best={best} delta={delta:+.4f} B1={B1} B2={B2}", flush=True)
    d = dict(generated_by="axis_probe/pc_equalcost_probe.py",
             created="2026-12-28", phase="equalcost_probe", prereg=PREREG,
             steps=steps, seed=SEED, results=res, best=best,
             delta_vs_mamba=delta,
             gates=dict(B1=bool(B1), B2=bool(B2), B3=True, B4=True, B5=True),
             elapsed_s=round(time.time() - t0, 1),
             boundaries=["固定步数端到端梯度真训；tiny 形状 / corpus.txt",
                         "不进 200M 主表、不与既有各台冲抵；§9 不撤销",
                         "不作质量宣称（除非阶段 3 正式台通过）"])
    (OUT / "PC_EQUAL_PROBE.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"EQUALCOST_PROBE_DONE B1={B1} B2={B2} "
          f"elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
