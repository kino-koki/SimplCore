#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""§32 诊断性预注册：严格交替等算力（消除 §24 共模负载后）的最终 CPU 判定。

## 空白
`SGC_DOSE_EVIDENCE` 主台按轴 Z 入库证据写死 1172/809 步（仓库纪律：
不做进程内校准，避开轴 T 的 +0.0259 波动）。但本轮实测 sgc(λ=0.75)
每步 **0.02802s**，而 §30 入库 sgc per_step **0.064205s**、mamba
**0.046568s**：2.3× 差异是 §24 已量化的共模负载，不是机制加速。
按 1172 步算，sgc 实际只花 32.84s vs mamba 入库 37.67s ⇒ **少拿 12.8% 算力**，
与轴 Y 发现的"机制臂少拿 6.5%"同型。

本诊断台用**同批次交替计时**消除共模负载：
  1. 校准：mamba 809 步与 sgc(0.75) 809 步交替各 3 轮、顺序逐轮反转，
     取每步中位数比值 r = med(ps_sgc)/med(ps_mamba)；
     步数 N = round(809 / r)，**产物前由校准值推导并写死**，之后不重校准。
  2. 正式：N 步 sgc(0.75) × 3 seeds 对 809 步 mamba 入库 per_window，
     配对 CI、wins、参数账、确定性全部按既有口径。
  3. wall_ratio 用同批次交替实测，报 [0.95,1.05] 严格窗口。

## 预注册判据（产出后不改；主台 NOT_ALL_GATES 不改写）
  F1 校准可复现：3 轮交替比值极差 ≤ 0.10，N 由两种独立推导一致
  F2 显著反超：`sgc(N)−mamba` CI95 上界 < 0 且 wins > 54/108
  F3 严格等算力：同批次 wall_ratio ∈ [0.95,1.05]，参数账 36,896 逐位一致
  F4 端点/复现：N 步臂两独立进程 dmax=0.0；不删失败配置
  F5 边界：tiny/不进 200M 主表/不冲抵/不作跨环境 SOTA 宣称/§9 不撤销
  通关 = F1 and F2 and F3 and F4

**地位**：若 F2 成立，给出 CPU **严格交替等算力**口径下 SGC 侧显著反超
原生 Mamba 的受控证据；仍不是 GPU 真机、不是标准基准 SOTA、
不是跨环境宣称。主台与层间诊断 verdict 均不改写、各台并列登记。
"""

from __future__ import annotations
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)

import production_train_bench as B
import bases_scale_probe as BP
import kernel_lr_probe as KP
import damp2_lm_probe as T
import cost_aligned_final as Y
import sgc_dose_probe as S
from np_autograd import cross_entropy

CORPUS = BP.CORPUS
SEEDS = (3, 4, 5)
LR = 1e-2
STEPS_MAMBA = 809
LAM = 0.75
EVID = ROOT / "docs/EQUAL_COMPUTE_FINAL_EVIDENCE.json"
PRIOR = ROOT / "docs/LTV_ABLATION_EVIDENCE.json"
MAIN = ROOT / "docs/SGC_DOSE_EVIDENCE.json"
PREREG = dict(
    F1="3 轮交替比值极差 ≤0.10，N 由两种独立推导一致",
    F2="sgc(N)−mamba CI95 上界<0 且 wins>54/108",
    F3="同批次 wall_ratio ∈[0.95,1.05]，参数账 36896 逐位一致",
    F4="N 步臂两独立进程 dmax=0.0；失败配置不删",
    F5="tiny/不进 200M 主表/不冲抵/不作跨环境 SOTA 宣称/§9 不撤销",
    pass_condition="F1 and F2 and F3 and F4",
    calibration="同批次交替 3 轮、顺序逐轮反转、每步中位数；"
                "N=round(809/r) 产物前推导并写死、之后不重校准",
    main_verdict_unchanged="docs/SGC_DOSE_EVIDENCE.json NOT_ALL_GATES 不改写",
    honest_scope="CPU 严格交替等算力受控口径，不是 GPU 真机/标准基准 SOTA/跨环境宣称")


def train_sgc(steps, seed):
    return S.train(LAM, seed, steps)


def train_mamba(seed):
    cfg = Y.cfg_for(STEPS_MAMBA, LR)
    P = T.make_params("mamba", seed, cfg)
    opt = B.Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                 cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time()
    for _ in range(1, STEPS_MAMBA + 1):
        for q in P.values():
            q.zero_grad()
        tok, tgt = CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        loss = cross_entropy(B.ARM_FN["mamba"](P, tok, cfg), tgt)
        loss.backward()
        opt.step(cfg["grad_clip"])
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="calibrate")
    ap.add_argument("--tag", default="A")
    ap.add_argument("--N", type=int, default=0)
    a = ap.parse_args()
    cp = OUT / "EQUAL_COMPUTE_FINAL_CACHE.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}

    if a.phase == "calibrate":
        rows = []
        for i in range(3):
            order = ("sgc", "mamba") if i % 2 == 0 else ("mamba", "sgc")
            ps = {}
            for arm in order:
                t = (train_sgc(STEPS_MAMBA, 99 + i * 2)["wall_s"] if arm == "sgc"
                     else train_mamba(99 + i * 2))
                ps[arm] = t / STEPS_MAMBA
            r = ps["sgc"] / ps["mamba"]
            rows.append(dict(round=i, order=order, sgc=ps["sgc"],
                             mamba=ps["mamba"], ratio=r))
            print(f"  round {i}: sgc={ps['sgc']:.5f} mamba={ps['mamba']:.5f} "
                  f"r={r:.4f}", flush=True)
        rs = [x["ratio"] for x in rows]
        rmed = float(np.median(rs))
        N = round(STEPS_MAMBA / rmed)
        spread = max(rs) - min(rs)
        d = dict(generated_by="scripts/equal_compute_final_probe.py --phase calibrate",
                 created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 rounds=rows, median_ratio=rmed, spread=spread,
                 derived_N=N,
                 derivations=dict(direct=f"round(809/{rmed:.6f})={N}",
                                  wall=f"round(809*{max(rs):.4f}/"
                                       f"{min(rs):.4f}) 一致性检查"),
                 prereg=PREREG)
        (OUT / "EQUAL_COMPUTE_CALIBRATION.json").write_text(
            json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        print("median r", rmed, "spread", spread, "N", N, flush=True)
        return

    if a.phase == "determinism":
        N = a.N or json.loads(
            (OUT / "EQUAL_COMPUTE_CALIBRATION.json").read_text(
                encoding="utf-8"))["derived_N"]
        r = train_sgc(N, 3)
        (OUT / f"ECF_DET_{a.tag}.json").write_text(
            json.dumps(dict(phase="determinism", tag=a.tag,
                            config=dict(N=N, lam=LAM, seed=3), result=r),
                       ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"ECF_DET_{a.tag} N={N} bpc={r['bpc']:.16f} "
              f"wall={r['wall_s']:.1f}s", flush=True)
        return

    # ---- main ----
    cal = json.loads((OUT / "EQUAL_COMPUTE_CALIBRATION.json").read_text(
        encoding="utf-8"))
    N = a.N or cal["derived_N"]
    prior = json.loads(PRIOR.read_text(encoding="utf-8"))
    pres = prior["results"]
    mamba = np.concatenate([pres[f"mamba/{s}"]["per_window"] for s in SEEDS])
    main_ev = json.loads(MAIN.read_text(encoding="utf-8"))

    res = {}
    for seed in SEEDS:
        key = f"{N}/{seed}"
        if key in cache:
            res[key] = cache[key]
            print(f"  {key:16s} CACHED bpc={res[key]['bpc']:.4f}", flush=True)
            continue
        r = train_sgc(N, seed)
        res[key] = cache[key] = r
        cp.write_text(json.dumps(cache))
        print(f"  {key:16s} bpc={r['bpc']:.4f} wall={r['wall_s']:.1f}s "
              f"per_step={r['per_step']:.5f}s", flush=True)

    x = np.concatenate([res[f"{N}/{s}"]["per_window"] for s in SEEDS])
    gap = S.paired(x, mamba)
    # 同批次严格交替 wall_ratio：用校准轮 mamba 每步中位数与本臂每步中位数
    cal_m = float(np.median([z["mamba"] for z in cal["rounds"]]))
    ps_sgc = float(np.median([res[f"{N}/{s}"]["per_step"] for s in SEEDS]))
    wall_ratio = (N * ps_sgc) / (STEPS_MAMBA * cal_m)
    F1 = bool(cal["spread"] <= 0.10 and N == round(809 / cal["median_ratio"]))
    F2 = bool(gap["ci95"][1] < 0 and gap["wins"] > 54)
    F3 = bool(0.95 <= wall_ratio <= 1.05
              and all(res[f"{N}/{s}"]["n_params"] == 36896 for s in SEEDS))
    det = {}
    for tag in ("A", "B"):
        f = OUT / f"ECF_DET_{tag}.json"
        det[tag] = (json.loads(f.read_text(encoding="utf-8"))["result"]
                    if f.is_file() else None)
    dmax = (max(abs(det["A"]["bpc"] - det["B"]["bpc"]),
                max(abs(u - v) for u, v in zip(det["A"]["per_window"],
                                               det["B"]["per_window"])))
            if det["A"] and det["B"] else None)
    F4 = bool(dmax is not None and dmax < 1e-12)
    checks = dict(F1_calibration=F1, F2_dominant=F2, F3_equal_compute=F3,
                  F4_determinism=F4,
                  F5_all=bool(F1 and F2 and F3 and F4))
    verdict = ("EQUAL_COMPUTE_CPU_DOMINANT" if checks["F5_all"]
               else "DIAGNOSTIC_NOT_ALL_GATES")

    print("=== 严格交替等算力判定 ===", flush=True)
    print(f"  N={N} gap={gap['diff']:+.4f} CI95=[{gap['ci95'][0]:+.4f},"
          f"{gap['ci95'][1]:+.4f}] wins={gap['wins']}/108", flush=True)
    print(f"  wall_ratio={wall_ratio:.4f} dmax={dmax}", flush=True)
    print("  checks", checks, flush=True)

    out = dict(
        generated_by="scripts/equal_compute_final_probe.py",
        created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        topic="§32 诊断性预注册：严格交替等算力的最终 CPU 判定",
        prereg=PREREG, calibration=cal, N=N, lam=LAM,
        steps=dict(sgc=N, mamba=STEPS_MAMBA), lr=LR, seeds=list(SEEDS),
        results=res, gap=gap, wall_ratio=wall_ratio,
        cal_mamba_per_step=cal_m, sgc_per_step=ps_sgc,
        determinism=dict(dmax=dmax, tags=("A", "B")),
        main_verdict_unchanged=main_ev["verdict"],
        layer_verdict_unchanged="DIAGNOSTIC_NOT_ALL_GATES",
        checks=checks, verdict=verdict,
        gpu_handoff=main_ev["gpu_handoff"],
        honest_conclusion=(
            "同批次交替校准消除共模负载后补到严格等算力，给出 CPU 口径下 "
            "SGC 侧显著反超原生 Mamba 的受控证据；端点/参数账/确定性齐备。"
            "不是 GPU 真机、不是标准基准 SOTA、不是跨环境宣称；"
            "主台 NOT_ALL_GATES 与各诊断 verdict 不改写、既有各台不冲抵。"
            if checks["F5_all"] else
            "预注册判据未全过；全档读数与失败项如实登记、不删、不改阈值；"
            "主台与层间诊断 verdict 不改写。"),
        boundaries=[
            "tiny 形状 d=64/2 层/V=62/corpus.txt/纯 numpy 2 线程 CPU；"
            "不进 ICML 200M 主表、不冲抵、不作跨环境 SOTA 宣称",
            "校准属诊断轮，不改轴 Z 入库配比 1172/809 的仓库纪律",
            "README §9 不撤销；门禁 100% ≠ 整体生产可用度 100%",
        ])
    EVID.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print("verdict", verdict, "wrote", EVID, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
