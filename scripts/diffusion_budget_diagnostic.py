#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""诊断（**不是**新预注册判据）：扩散臂判负是否由「AR 预算跑扩散」造成。

设计 §7.1 自认掩码扩散在单 epoch 口径下需最多 16× 算力才匹配 AR 验证
NLL；而正式台把 sgc_diff 与 sgc 配成同步数（564）。本诊断只回答一个
有限问题：在**同一份实现**上把扩散臂训练步数放大，bpc 是否离开基线。

口径声明：
* 单 seed=3、只改步数（cfg_for 的 warmup / Adam schedule 随 steps 自洽拉长），
  其余与正式台逐字一致；
* 这是**诊断读数**，不进门槛表、不改预注册、不冲抵正式台 DENIED；
* 即便放大预算后改善，也只能证明「正式台预算不足」，不能反过来
  证明扩散-SGC 架构成立（台 C 等预算仲裁仍 NOT_EXECUTED）。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import diffusion_assoc_train as D

OUT = ROOT / "runs" / "diffusion" / "SGC_DIFFUSION_BUDGET_DIAGNOSTIC.json"
GRID = [("sgc_diff", 564), ("sgc_diff", 2256), ("sgc", 2256)]


def main():
    out = dict(generated_by="scripts/diffusion_budget_diagnostic.py",
               note="诊断读数，不是新预注册判据；不改正式台结论",
               seed=3, T=D.denoise_eval.__defaults__[0], grid=[])
    t0 = time.time()
    for arm, steps in GRID:
        t = time.time()
        r = D.train(arm, 3, steps)
        rec = dict(arm=arm, steps=steps, bpc=r["bpc"],
                   per_step=r["per_step"], wall_s=r["wall_s"],
                   bpc_per_window_mean=float(np.mean(r["per_window"])))
        out["grid"].append(rec)
        print(f"  {arm:10s} steps={steps:<5} bpc={r['bpc']:.4f} "
              f"wall={r['wall_s']:.1f}s per_step={r['per_step']:.5f}s",
              flush=True)
        OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    out["elapsed_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DIAG_DONE elapsed={out['elapsed_s']}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
