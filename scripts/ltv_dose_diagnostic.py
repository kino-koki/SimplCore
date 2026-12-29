#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""§31 诊断性预注册：主台 C2/C3 判负的高端非单调归因。

## 主台发生了什么（不删、不改阈值）
`docs/LTV_DOSE_EVIDENCE.json` 主判定 `NOT_ALL_GATES`：
C1 端点对偶 True、C4 成本前沿 True，但 C2（bpc 随 λ 单调不增）与
C3（gap 随 λ 单调不减）判负——**λ=0.75 的 mean_bpc 2.4937 优于
λ=1.0 的 2.5078**，`sgc−mamba(0.75)` 的 +0.0377 也大于 λ=1.0 的 +0.0236。
即"部分 LTV 化"可能是比原生 Mamba 更强的剂量，剂量响应在高端非单调。

主判据按仓库纪律**保持 NOT_ALL_GATES 不变**，不按结果改单调阈值、
不挑档。本诊断轮只回答两个可证伪问题：

  D1 非单调是显著还是 seed 噪声：
     `mamba(0.75) − mamba(1.0)` 配对 CI；上界<0 ⇒ 部分 LTV 峰值显著，
     CI 跨 0 ⇒ 统计不可分辨，如实登记（不预设结论）
  D2 是单点异常还是平滑高端：新增 λ=0.625 / 0.875 两档 × 3 seeds，
     检查是否分别落在相邻主台档之间（±0.02 容差）
  D3 追平剂量区间：`sgc−mamba(λ)` CI 跨 0 的 λ 集合（统计不可分），
     给出可预注册的连续前沿；不宣称"超越"

## 口径
与主台逐位相同（承接 §30 / 轴 Z）：LR=1e-2、warmup 20%、809 步、
`mamba_parallel_scan=True`、eval_windows(36,128,12345)、seeds 3/4/5、
108 配对窗、严格串行。sgc 基线取 `docs/LTV_ABLATION_EVIDENCE.json`
入库 per_window（产物前固定、不重跑）。新增档不改动主台缓存与产物。
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
import ltv_dose_probe as D

EVID = ROOT / "docs/LTV_DOSE_EVIDENCE.json"
OUTJ = ROOT / "docs/LTV_DOSE_DIAGNOSTIC.json"
NEW = (0.625, 0.875)
SEEDS = D.SEEDS
PREREG = dict(
    D1="mamba(0.75)−mamba(1.0) 配对 CI：上界<0 判显著峰，跨 0 判统计不可分辨",
    D2="λ=0.625/0.875 各档 mean_bpc 落在相邻主台档之间（±0.02 容差）",
    D3="sgc−mamba(λ) CI 跨 0 的 λ 集合（追平/统计不可分剂量区间）",
    discipline="主台 NOT_ALL_GATES 不改写；不挑档、不改阈值、不改缓存",
    honest_scope="诊断性预注册，不作超越 Mamba 宣称；DENIED 主判据不变")


def main():
    main_ev = json.loads(EVID.read_text(encoding="utf-8"))
    prior = json.loads(D.PRIOR.read_text(encoding="utf-8"))["results"]
    sgc_windows = np.concatenate(
        [prior[f"sgc_damp2_M1_a20/{s}"]["per_window"] for s in SEEDS])
    cache = json.loads((OUT / "LTV_DOSE_CACHE.json").read_text(encoding="utf-8"))
    cp = OUT / "LTV_DOSE_DIAGNOSTIC_CACHE.json"
    dcache = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}

    res = dict(cache)
    for lam in NEW:
        for seed in SEEDS:
            key = f"{lam}/{seed}"
            if key in dcache:
                res[key] = dcache[key]
                print(f"  {key:16s} CACHED bpc={res[key]['bpc']:.4f}", flush=True)
                continue
            r = D.train(lam, seed)
            res[key] = dcache[key] = r
            cp.write_text(json.dumps(dcache))
            print(f"  {key:16s} bpc={r['bpc']:.4f} wall={r['wall_s']:.1f}s "
                  f"per_step={r['per_step']:.5f}s", flush=True)

    lams = sorted(set(D.LAMBDAS) | set(NEW))
    mean_bpc = {lam: float(np.mean([res[f"{lam}/{s}"]["bpc"] for s in SEEDS]))
                for lam in lams}
    ps = {lam: res[f"{lam}/{SEEDS[0]}"]["per_step"] for lam in lams}

    def pair_lams(a, b):
        x = np.concatenate([res[f"{a}/{s}"]["per_window"] for s in SEEDS])
        y = np.concatenate([res[f"{b}/{s}"]["per_window"] for s in SEEDS])
        return D.Y.paired(x, y)

    def gap(lam):
        x = np.concatenate([res[f"{lam}/{s}"]["per_window"] for s in SEEDS])
        return D.Y.paired(sgc_windows, x)

    p_peak = pair_lams(0.75, 1.0)
    if p_peak["ci95"][1] < 0:
        peak = "PARTIAL_LTV_PEAK_SIGNIFICANT"
    elif p_peak["ci95"][0] > 0:
        peak = "FULL_LTV_BETTER"
    else:
        peak = "NOT_DISTINGUISHABLE"
    D1 = peak in ("PARTIAL_LTV_PEAK_SIGNIFICANT", "NOT_DISTINGUISHABLE")

    tol = 0.02
    def between(v, lo, hi):
        return min(lo, hi) - tol <= v <= max(lo, hi) + tol
    d2 = dict(l0625=between(mean_bpc[0.625], mean_bpc[0.5], mean_bpc[0.75]),
              l0875=between(mean_bpc[0.875], mean_bpc[0.75], mean_bpc[1.0]))
    D2 = all(d2.values())

    gaps = {lam: gap(lam) for lam in lams}
    plateau = [lam for lam in lams
               if gaps[lam]["ci95"][0] < 0 < gaps[lam]["ci95"][1]]
    D3 = bool(plateau)
    print("=== 诊断前沿 ===", flush=True)
    for lam in lams:
        v = gaps[lam]
        print(f"  λ={lam:<6} bpc={mean_bpc[lam]:.4f} gap={v['diff']:+.4f} "
              f"CI95=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] "
              f"wins={v['wins']}/108 per_step={ps[lam]:.5f}s", flush=True)
    print("  peak test", peak, p_peak, flush=True)
    print("  plateau λ", plateau, "D2", d2, flush=True)

    checks = dict(D1_peak_attributed=D1, D2_smooth_high_end=D2,
                  D3_plateau_located=D3)
    out = dict(
        generated_by="scripts/ltv_dose_diagnostic.py",
        created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        topic="§31 诊断性预注册：主台高端非单调归因与追平剂量区间",
        prereg=PREREG, new_lambdas=list(NEW), lambdas=lams,
        steps=D.STEPS, lr=D.LR, seeds=list(SEEDS),
        mean_bpc={str(k): v for k, v in mean_bpc.items()},
        per_step={str(k): v for k, v in ps.items()},
        gaps={str(k): v for k, v in gaps.items()},
        peak_test=dict(verdict=peak, paired=p_peak),
        smooth_high_end=d2, plateau_lambdas=plateau,
        plateau_definition="sgc−mamba(λ) CI95 跨 0 ⇒ 统计不可分/追平区间",
        main_verdict_unchanged=main_ev["verdict"],
        checks=checks,
        verdict=("DOSE_HIGHEND_DIAGNOSED" if all(checks.values())
                 else "DIAGNOSTIC_NOT_ALL_GATES"),
        honest_conclusion=(
            "主台 C2/C3 判负原样保留；本诊断轮定位高端非单调是"
            + peak + "，并给出 sgc 与 mamba 统计不可分的 λ 区间。"
            "不作超越 Mamba 宣称、不改主判据、不冲抵既有台。"),
        boundaries=[
            "tiny 形状 d=64/2 层/V=62/corpus.txt/纯 numpy 2 线程 CPU；"
            "不进 ICML 200M 主表、不冲抵、不作质量宣称",
            "诊断不改写主台 NOT_ALL_GATES 与 DENIED 主判据；失败读数全列不删",
            "README §9 不撤销；本机 wall 受 §24 共模负载影响",
        ])
    OUTJ.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print("checks", checks, "verdict", out["verdict"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
