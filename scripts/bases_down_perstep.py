#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 H 正式台的 per_step 标定（**串行、无并行负载**）。

细扫描 `m1_probe.py` 与轴 I 全档并行运行，壁钟被严重污染
（mamba 826 步 53.60s，正常应 26.76s；transformer 1203 步 77.69s，
正常 ~32s）⇒ 那轮的 per_step 折算出的步数**全部作废**，如实登记。

本脚本单独串行跑，产出 `BASES_DOWN_PERSTEP.json`，作为正式仲裁脚本
`bases_down_formal.py` 的**产物前固定输入**（步数折算唯一依据）。
"""
from __future__ import annotations
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bases_down_probe as D

OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
MS = (1, 2, 4, 8)
REFS = ("mamba", "transformer")
STEPS = 200


def main():
    rows = {}
    for M in MS:
        r = D.train(M, STEPS)
        rows[f"sgc_M{M}"] = r
        print(f"  sgc_M{M:<6} per_step={r['per_step']:.5f}s bpc200={r['bpc']:.4f} "
              f"wall={r['wall_s']:.2f}s", flush=True)
    for a in REFS:
        r = D.train_baseline(a, STEPS)
        rows[a] = r
        print(f"  {a:<12s} per_step={r['per_step']:.5f}s bpc200={r['bpc']:.4f} "
              f"wall={r['wall_s']:.2f}s", flush=True)
    BUDGET = 26.76   # 与 SPECTRAL_KERNEL_FUSION_ARBITRATION 的正式台预算一致
    steps = {k: max(1, round(BUDGET / r["per_step"])) for k, r in rows.items()}
    print("  steps@", BUDGET, "s =", steps, flush=True)
    # 参照正式台已知读数做 sanity（不作判据）：mamba 826 / transformer 1203
    print(f"  sanity: mamba {steps['mamba']} vs 826, "
          f"transformer {steps['transformer']} vs 1203", flush=True)
    (OUT / "BASES_DOWN_PERSTEP.json").write_text(json.dumps(dict(
        generated_by="axis_probe/bases_down_perstep.py",
        note="串行标定，无并行负载；细扫描 m1_probe.py 的壁钟因并行污染作废",
        budget_s=BUDGET, calibration_steps=STEPS,
        per_step={k: r["per_step"] for k, r in rows.items()},
        steps=steps,
        bpc200={k: r["bpc"] for k, r in rows.items()}),
        ensure_ascii=False, indent=2))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
