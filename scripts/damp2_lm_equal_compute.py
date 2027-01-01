#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 T 同算力**诊断台**：条件②机制的最便宜形态，便宜能否在 LM 上换质量。

## 背景（新预注册，不按轴 T 结果改判据）
`damp2_lm_probe.py` 轴 T 探路 `T1=False`（200 步同步数 best 3.1770
vs `sgc_M2` 3.1541 ⇒ −0.0230 更差）、`T2=True`（0.704× mamba）。
按预注册**不上正式 3 seeds 仲裁**，判负保留。
但轴 T 同时暴露一个尚未量化的维度：该机制每步 0.03910s，
比 mamba 0.05552s（0.704×）和既有便宜轴 `sgc_M2` 0.05958s
（0.656×）**都便宜** ⇒ 同算力能多拿大量步数。既有轴的成功路径正是
「更便宜 → 更多步 → 质量追上」，故本台量化最后一问：
**把便宜拉到 0.704× 之后，同算力质量差距是否收窄。**

## 预注册判据（产物前固定，诊断性）
  E1 报告 `sgc_damp2−mamba` 的 CI95 与 wins，与既有最优 +0.0931 并列登记
  E2 报告 `sgc_damp2−sgc_M2`（同算力），判定相对既有便宜轴有无增益
  E3 成本账与参数账如实登记（128 参数 0.348%）
  E4 两表全列（equal_budget / equal_steps），不挑档、不删失败配置
  E5 明确标注「诊断、不进 200M 主表、不与既有各台冲抵、
     不构成质量宣称、轴 T 的 T1 判负不撤销」

口径与 `best_calib_formal.py` 一致：LR=1e-2 / warm=0.20 全臂同构、
seeds 3/4/5、n_eval=36 ⇒ 108 配对窗、B.bootstrap_ci、严格串行。
步数用**本进程内**实测 mamba/damp2 成本比值锚定既有
`BASES_DOWN_PERSTEP.json` 的 mamba=809 步（BUDGET=26.76s），
不用绝对 per_step 配预算（避免 mechanism_equal_compute_probe 的
2× 负载波动混口径问题）。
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
ARMS = ("sgc_damp2", "sgc_M2", "mamba")
ES_STEPS = 200
PREREG = dict(E1="报告 sgc_damp2−mamba CI95/wins，与既有 +0.0931 并列登记",
              E2="报告 sgc_damp2−sgc_M2（同算力），判定相对既有便宜轴有无增益",
              E3="成本账与参数账如实登记（128 参数 0.348%）",
              E4="两表全列、不挑档、不删失败配置",
              E5="诊断、不进主表、不冲抵、不作质量宣称；轴 T 的 T1 判负不撤销",
              note="新预注册诊断台，不是按轴 T 结果改判据",
              budget_anchor=T.PREREG["budget_anchor"])


def main():
    t_all = time.time()
    print("=== 进程内成本校准（40 步） ===", flush=True)
    cal = {}
    for arm in ("sgc_damp2", "mamba", "sgc_M2"):
        r = T.run(arm, 99, 40, amp=BEST["amp"], M=BEST["M"])
        cal[arm] = r["per_step"]
        print(f"  {arm:<12} per_step={r['per_step']:.5f}s", flush=True)
    anchor = json.loads((ROOT / "docs/BASES_DOWN_PERSTEP.json").read_text())
    msteps = anchor["steps"]["mamba"]
    steps = dict(
        sgc_damp2=max(1, round(msteps * cal["mamba"] / cal["sgc_damp2"])),
        sgc_M2=anchor["steps"]["sgc_M2"], mamba=msteps)
    print("=== 同算力步数（比值锚定既有标定） ===", steps, flush=True)
    tables = dict(equal_budget=steps, equal_steps={a: ES_STEPS for a in ARMS})
    results = {}
    for tname, smap in tables.items():
        for arm in ARMS:
            for seed in SEEDS:
                key = f"{tname}/{arm}/{seed}"
                r = T.run(arm, seed, smap[arm], amp=BEST["amp"], M=BEST["M"],
                          cache=results, key=key)
                print(f"  {key:32s} steps={r['steps']:<5} bpc={r['bpc']:.4f} "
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
    print("=== 配对判据（诊断） ===", flush=True)
    for tname in tables:
        for k in ("sgc_damp2-mamba", "sgc_damp2-sgc_M2", "sgc_M2-mamba"):
            v = pw[tname][k]
            print(f"  {tname:14s} {k:22s} diff={v['diff']:+.4f} "
                  f"CI95=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] "
                  f"wins={v['wins']}/108", flush=True)
    eb = pw["equal_budget"]["sgc_damp2-mamba"]
    d = dict(generated_by="axis_probe/damp2_lm_equal_compute.py",
             created="2026-12-27", prereg=PREREG, best_cfg=BEST,
             calibration=cal, steps=steps, tables=tables,
             results=results, paired=pw,
             parameter_ledger=dict(sgc_damp2_extra_params=128,
                                   base_params=36768, pct=0.348),
             prior=dict(axis_T=dict(T1=False, T2=True,
                                    improvement=-0.0230, cost_ratio=0.704),
                        formal_best=dict(small_minus_mamba=0.0931,
                                         ci95=[0.0738, 0.1127],
                                         verdict="DENIED"),
                        phase_equal_compute=dict(phase_minus_mamba=0.1986)),
             verdict=dict(
                 cheaper_than_mamba=cal["sgc_damp2"] / cal["mamba"],
                 cheaper_than_sgc_M2=cal["sgc_damp2"] / cal["sgc_M2"],
                 equal_budget_gap=eb,
                 conclusion="待按实跑读数填写（不预设立场）"),
             elapsed_s=round(time.time() - t_all, 1),
             boundaries=["诊断台，不进 ICML 200M 主表",
                         "不与 TOTAL_FAIR/融合轴/基组向下/最优标定正式台/"
                         "机制天花板各台/同算力诊断台/条件②诊断台冲抵",
                         "tiny 规模 / corpus.txt / 纯 numpy 2 线程 CPU",
                         "不新增质量宣称；轴 T 的 T1 判负保留；§9 不撤销"])
    (OUT / "DAMP2_LM_EQUAL_COMPUTE.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE elapsed={time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
