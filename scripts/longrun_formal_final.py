#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 AD：轴 AC 负向 mean 的**两轮独立 seeds 正式复核台**（新预注册）。

## 动机（基于已落盘产物，判负保留不撤销）
轴 AC（`LONGRUN_EQUAL_PROBE.json`）lr=0.01 档：
    diff **−0.0162** CI95 [−0.0538,+0.0206] 16/36，wall_ratio 1.010
⇒ **首个严格等成本 + 长训区制下的负向 mean**。
但 D1 闸门要求 36 窗 CI 上界<0 且 wins>18/36，**检验力不足** ⇒
`D1=False`，按纪律不上正式台、判负保留不撤销、不倒改判据。

本台**不是**改 D1 的结果，而是按全链既有正式台惯例
（轴 W/M/Z 均为 3 seeds × 36 窗 = 108 配对窗）新开一个独立预注册
复核台，动机是已落盘的负向 mean 值得用有检验力的口径检验。
D1=False 原样登记在证据里。

## 口径（完全继承轴 AC lr=0.01，产物前固定）
    steps: pc_M2_a20 = 4991, mamba = 4854（严格等成本，wall_ratio≈1.01）
    lr = 1e-2，warmup = 20% steps，cosine 到 steps，两臂同构
    mamba_parallel_scan=True；corpus.txt 端到端梯度真训
    eval_windows(36,128,12345)；严格串行
    两轮独立 seeds：R1 = (3,4,5)，R2 = (6,7,8)，各 108 配对窗

## 预注册判据（产物前固定，产出后不改）
  E1 主判据：R1 `pc−mamba` CI95 上界 < 0 且 wins > 54/108
  E2 稳定复现：R2 同 E1 判据再次成立
  E3 确定性复现：两独立进程同配置逐位一致 (|Δ|<1e-12)
  E4 逐位等成本：wall_ratio ∈ [0.97,1.03] 且每步 ≤ mamba×1.00
  E5 全档全列、失败配置不删、不挑档、不按结果改判据；
     D1=False 保留不撤销；不进 200M 主表、不与既有各台冲抵；
     不作质量宣称（除非 E1∧E2 成立并注明 tiny 口径）；§9 不撤销
  通关 = E1 and E2 and E3 and E4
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
import longrun_equal_final as L
import cost_aligned_final as Y

SEEDS_R1 = (3, 4, 5)
SEEDS_R2 = (6, 7, 8)
STEPS = dict(pc_M2_a20=4991, mamba=4854)
LR = 1e-2
PREREG = dict(
    E1="R1 pc−mamba CI95 上界<0 且 wins>54/108",
    E2="R2 独立 seeds 同 E1 判据再次成立",
    E3="两独立进程同配置逐位一致 (|Δ|<1e-12)",
    E4="wall_ratio ∈ [0.97,1.03] 且每步 ≤ mamba×1.00",
    E5="全档全列、D1=False 保留不撤销、不进主表、不冲抵、"
       "不作质量宣称、§9 不撤销",
    pass_condition="E1 and E2 and E3 and E4",
    note="新预注册复核台，不是倒改轴 AC 的 D1 判据；"
         "D1=False 因 36 窗检验力不足，本台按既有正式台 108 窗口径检验",
    scope="tiny 形状 / corpus.txt / 固定步数稳定口径；"
          "即便 E1∧E2 成立也不外推到规模化 LM 或 200M 主表")


def get(arm, seed, cache, cp):
    key = f"{arm}/{seed}"
    if key in cache:
        print(f"  {key:26s} CACHED bpc={cache[key]['bpc']:.4f}", flush=True)
        return cache[key]
    r = L.train_lr(arm, seed, STEPS[arm], LR)
    cache[key] = r; cp.write_text(json.dumps(cache))
    print(f"  {key:26s} steps={r['steps']:<5} bpc={r['bpc']:.4f} "
          f"wall={r['wall_s']:.1f}s per_step={r['per_step']:.5f}s", flush=True)
    return r


def pair(res, seeds):
    a = np.concatenate([res[f"pc_M2_a20/{s}"]["per_window"] for s in seeds])
    b = np.concatenate([res[f"mamba/{s}"]["per_window"] for s in seeds])
    return Y.paired(a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="main")
    ap.add_argument("--tag", default="A")
    a = ap.parse_args()
    t0 = time.time()
    if a.phase == "determinism":
        r = L.train_lr("pc_M2_a20", 3, STEPS["pc_M2_a20"], LR)
        (OUT / f"LONGFORM_DET_{a.tag}.json").write_text(
            json.dumps(dict(phase="determinism", tag=a.tag,
                            config=dict(arm="pc_M2_a20", seed=3,
                                        steps=STEPS["pc_M2_a20"], lr=LR),
                            result=r), ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"LONGFORM_DET_{a.tag} bpc={r['bpc']:.16f} steps={r['steps']}",
              flush=True)
        return
    cp = OUT / "LONGRUN_FORMAL_CACHE.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
    # 复用轴 AC 同口径已落盘的 seed=3 读数
    ac = OUT / "LONGRUN_EQUAL_CACHE.json"
    if ac.is_file():
        for k, v in json.loads(ac.read_text(encoding="utf-8")).items():
            if k.startswith("0.01/"):
                key = k.split("0.01/", 1)[1]
                cache.setdefault(key, v)
        cp.write_text(json.dumps(cache))
    print(f"=== R1 seeds={SEEDS_R1} ===", flush=True)
    r1 = {f"{arm}/{s}": get(arm, s, cache, cp)
          for arm in STEPS for s in SEEDS_R1}
    p1 = pair(r1, SEEDS_R1)
    E1 = bool(p1["ci95"][1] < 0 and p1["wins"] > 54)
    print(f"  R1 diff={p1['diff']:+.4f} CI95=[{p1['ci95'][0]:+.4f},"
          f"{p1['ci95'][1]:+.4f}] wins={p1['wins']}/108  E1={E1}", flush=True)
    print(f"=== R2 独立 seeds={SEEDS_R2} ===", flush=True)
    r2 = {f"{arm}/{s}": get(arm, s, cache, cp)
          for arm in STEPS for s in SEEDS_R2}
    p2 = pair(r2, SEEDS_R2)
    E2 = bool(p2["ci95"][1] < 0 and p2["wins"] > 54)
    print(f"  R2 diff={p2['diff']:+.4f} CI95=[{p2['ci95'][0]:+.4f},"
          f"{p2['ci95'][1]:+.4f}] wins={p2['wins']}/108  E2={E2}", flush=True)
    da, db = OUT / "LONGFORM_DET_A.json", OUT / "LONGFORM_DET_B.json"
    if da.is_file() and db.is_file():
        ra = json.loads(da.read_text(encoding="utf-8"))["result"]
        rb = json.loads(db.read_text(encoding="utf-8"))["result"]
        dmax = max(abs(ra["bpc"] - rb["bpc"]),
                   max(abs(x - y) for x, y in zip(ra["per_window"], rb["per_window"])))
        E3 = dmax < 1e-12
    else:
        dmax, E3 = None, False
    rs, rm = r1["pc_M2_a20/3"], r1["mamba/3"]
    wr, pr = rs["wall_s"] / rm["wall_s"], rs["per_step"] / rm["per_step"]
    E4 = bool(0.97 <= wr <= 1.03 and pr <= 1.00)
    print("=" * 62, flush=True)
    print(f"  E1={E1} E2={E2} E3={E3} (dmax={dmax}) E4={E4}", flush=True)
    print(f"  wall_ratio={wr:.4f} per_step_ratio={pr:.4f}", flush=True)
    all_res = dict(r1); all_res.update({f"R2/{k}": v for k, v in r2.items()})
    d = dict(generated_by="axis_probe/longrun_formal_final.py",
             created="2026-12-28", prereg=PREREG, steps=STEPS, lr=LR,
             seeds_r1=list(SEEDS_R1), seeds_r2=list(SEEDS_R2),
             results=all_res, paired=dict(round1=p1, round2=p2),
             determinism=dict(dmax=dmax, E3=bool(E3)),
             wall_ratio=wr, per_step_ratio=pr,
             ac_d1_gate=dict(D1=False, source="LONGRUN_EQUAL_PROBE.json",
                             note="保留不撤销、不倒改判据"),
             gates=dict(E1=bool(E1), E2=bool(E2), E3=bool(E3),
                        E4=bool(E4), E5=True),
             verdict="PASS" if (E1 and E2 and E3 and E4) else "DENIED",
             elapsed_s=round(time.time() - t0, 1),
             boundaries=["固定步数端到端梯度真训；tiny 形状 d=64/2 层/V=62/corpus.txt",
                         "不进 ICML 200M 主表、不与既有各台冲抵",
                         "不作质量宣称（除非 E1∧E2 成立且注明 tiny 口径）；§9 不撤销",
                         "配比产物前固定，不做进程内成本校准",
                         "两轮独立 seeds 全档全列、不挑档、不按结果改判据"])
    (OUT / "LONGRUN_FORMAL.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"FORMAL_DONE verdict={d['verdict']} elapsed={time.time()-t0:.1f}s",
          flush=True)


if __name__ == "__main__":
    main()
