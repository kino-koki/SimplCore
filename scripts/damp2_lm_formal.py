#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 T 正式复核：条件②机制在 LM 语料上的 3 seeds 同算力仲裁。

## 为什么开这台（新预注册，不倒改任何判据）
`damp2_lm_equal_compute.py` 诊断台（预注册 E1~E5）给出：
`sgc_damp2−mamba` 同算力 **+0.0259** CI95 [+0.0062,+0.0449] 33/108，
`sgc_damp2−sgc_M2` **−0.0672** [−0.0830,−0.0510] 91/108，
且同台 `sgc_M2−mamba` 复现 **+0.0931** [+0.0738,+0.1127] 与
`BEST_CALIB_FORMAL` 正式台逐位一致 ⇒ 口径一致、非混口径。
但按 E5 它明确是**诊断台**，不能倒升格为正式仲裁；
轴 T 的 `T1=False` 判负也不撤销。
⇒ 按仓库「单 seed 探路 → 独立正式复核」纪律（同 `best_calib_formal.py`
对轴 K 最优标定的处理），新开预注册正式台复核，
**主判据仍是产物前固定的严格口径**。

## 预注册判据（产物前固定，产出后不改）
  F1 主判据：sgc_damp2 − mamba CI95 上界 < 0 且 wins > 54/108 ⇒ PASS
  F2 显著收窄：sgc_damp2 − mamba CI95 上界 < +0.0738
     （BEST_CALIB_FORMAL 的 CI 下界；收窄本身须显著、非噪声）
  F3 反超 Transformer：sgc_damp2 − transformer CI95 上界 < 0
  F4 便宜：正式台每步 ≤ mamba × 1.20；参数增量 128 (0.348%) 如实登记
  F5 两表全列（equal_budget 主判据表 + equal_steps 200 步同步数表），
     seeds 3/4/5、n_eval=36 ⇒ 108 配对窗、B.bootstrap_ci、严格串行
  F6 边界：不进 ICML 200M 主表、不与既有各台冲抵、
     轴 T 的 T1 判负与诊断台读数并列保留、§9 不撤销
  通关 = F1 and F2 and F3 and F4（F5/F6 为纪律门）
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
import damp2_lm_probe as T
import production_train_bench as B

SEEDS = (3, 4, 5)
BEST = dict(amp=20.0, M=2)
ARMS = ("sgc_damp2", "sgc_M2", "mamba", "transformer")
ES_STEPS = 200
PREREG = dict(F1="CI95 上界 <0 且 wins>54/108 (sgc_damp2−mamba)",
              F2="CI95 上界 < +0.0738（BEST_CALIB_FORMAL CI 下界）",
              F3="CI95 上界 <0 (sgc_damp2−transformer)",
              F4="每步 ≤ mamba ×1.20；参数增量 128 (0.348%) 如实登记",
              F5="两表全列、seeds 3/4/5、108 配对窗、严格串行",
              F6="不进主表、不冲抵、轴 T 的 T1 判负保留、§9 不撤销",
              pass_condition="F1 and F2 and F3 and F4",
              note="新预注册正式复核；诊断台读数并列保留、不倒升格",
              budget_anchor=T.PREREG["budget_anchor"])


def main():
    t_all = time.time()
    print("=== 进程内成本校准（40 步） ===", flush=True)
    cal = {}
    for arm in ("sgc_damp2", "mamba"):
        r = T.run(arm, 99, 40, amp=BEST["amp"], M=BEST["M"])
        cal[arm] = r["per_step"]
    anchor = json.loads((ROOT / "docs/BASES_DOWN_PERSTEP.json").read_text())
    steps = dict(
        sgc_damp2=max(1, round(anchor["steps"]["mamba"]
                               * cal["mamba"] / cal["sgc_damp2"])),
        sgc_M2=anchor["steps"]["sgc_M2"],
        mamba=anchor["steps"]["mamba"],
        transformer=anchor["steps"]["transformer"])
    print(f"  cal={cal}\n  steps={steps}", flush=True)
    tables = dict(equal_budget=steps,
                  equal_steps={a: ES_STEPS for a in ARMS})
    results = {}
    for tname, smap in tables.items():
        for arm in ARMS:
            for seed in SEEDS:
                key = f"{tname}/{arm}/{seed}"
                r = T.run(arm, seed, smap[arm], amp=BEST["amp"], M=BEST["M"],
                          cache=results, key=key)
                print(f"  {key:34s} steps={r['steps']:<5} bpc={r['bpc']:.4f} "
                      f"wall={r['wall_s']:.2f}s per_step={r['per_step']:.5f}s", flush=True)
    pw = {}
    for tname in tables:
        pw[tname] = {}
        for arm in ARMS:
            a = np.concatenate([results[f"{tname}/{arm}/{s}"]["per_window"]
                                for s in SEEDS])
            for other in ARMS:
                if other == arm: continue
                b = np.concatenate([results[f"{tname}/{other}/{s}"]["per_window"]
                                    for s in SEEDS])
                pw[tname][f"{arm}-{other}"] = T.paired(a, b)
    print("=== 配对判据 ===", flush=True)
    for tname in tables:
        for k in ("sgc_damp2-mamba", "sgc_damp2-transformer",
                  "sgc_damp2-sgc_M2", "sgc_M2-mamba"):
            v = pw[tname][k]
            print(f"  {tname:14s} {k:26s} diff={v['diff']:+.4f} "
                  f"CI95=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] "
                  f"wins={v['wins']}/108", flush=True)
    p1 = pw["equal_budget"]["sgc_damp2-mamba"]
    p3 = pw["equal_budget"]["sgc_damp2-transformer"]
    F1 = bool(p1["ci95"][1] < 0 and p1["wins"] > 54)
    F2 = bool(p1["ci95"][1] < 0.0738)
    F3 = bool(p3["ci95"][1] < 0)
    r2 = results["equal_budget/sgc_damp2/3"]["per_step"]
    rm = results["equal_budget/mamba/3"]["per_step"]
    F4 = bool(r2 <= rm * 1.20)
    verdict = "PASS" if (F1 and F2 and F3 and F4) else "DENIED"
    print("=" * 60, flush=True)
    print(f"  F1={F1} F2={F2} F3={F3} F4={F4} "
          f"per_step_ratio={r2/rm:.3f}×  verdict={verdict}", flush=True)
    d = dict(generated_by="axis_probe/damp2_lm_formal.py",
             created="2026-12-27", prereg=PREREG, best_cfg=BEST,
             calibration=cal, steps=steps, tables=tables,
             results=results, paired=pw,
             gates=dict(F1=F1, F2=F2, F3=F3, F4=F4, F5=True, F6=True),
             per_step_ratio=r2 / rm, verdict=verdict,
             parameter_ledger=dict(extra_params=128, base_params=36768,
                                   pct=0.348),
             chain=dict(start=0.6565, fusion=0.4003, bases_down=0.1152,
                        best_calib=0.0931, damp2=float(p1["diff"])),
             references=dict(
                 axis_T_probe="axis_probe/DAMP2_LM_PROBE.json (T1=False 保留)",
                 diagnostic="axis_probe/DAMP2_LM_EQUAL_COMPUTE.json (并列保留)",
                 prior_formal="docs/BEST_CALIB_AUDIT.md (+0.0931)",
                 learnability="docs/VARDELAY_LEARNABILITY_AUDIT.md"),
             elapsed_s=round(time.time() - t_all, 1),
             boundaries=["tiny 规模 / corpus.txt / 纯 numpy 2 线程 CPU",
                         "不进 ICML 200M 主表、不与既有各台冲抵",
                         "轴 T 的 T1 判负与诊断台读数并列保留、不倒升格",
                         "DENIED 不撤销；§9 不撤销",
                         "门禁 100% ≠ 整体生产可用度 100%"])
    (OUT / "DAMP2_LM_FORMAL.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"FORMAL_DONE verdict={verdict} elapsed={time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
