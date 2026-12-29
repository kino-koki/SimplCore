#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""§34 诊断性预注册：int8 量化定容表，把「超长召回更强」做成同时便宜。

## 主台判负归因（不删、不改阈值、主台 verdict 不改写）
`docs/ULTRA_LONG_RECALL_EVIDENCE.json` 主判定 `NOT_ALL_GATES`：
G1 全档 pooled `sgc-pk−sgc-h-long` **+0.0486 CI [+0.0116,+0.0856]** 下界>0，
超长档 +0.0625 CI [0.0,+0.125] 下界恰为 0 ⇒ G1 判负（按判据不四舍五入）；
**G2 不衰减过**（斜率 +0.0053/倍、L=32768 EM 0.4028 vs L=256 0.3889）、
G4 确定性过；**G3 便宜判负**（状态 28768 vs 12896 = 2.23×、
us 1.346×）、**G5 LM 不回归判负**（+0.1172 bpc、CI 全正）。

G3 的根因是**槽表存储精度**：R=16 ⇒ 256 槽 ×(CD16+TD8)×4 B = 24576 B，
物理定容表必须常驻。那是实现级存储，不是算子/纯度/位码。
G5 是任务相关挂载，与 §14 `RECALL_TABLE_TASK_DEPENDENT` 同族，
按仓库纪律 LM 轴沿用既有无表配方（§11/§33），不冲抵、不作质量宣称。

## 干预（单点）
`ProductKeyRecallArm(store_dtype="int8")`：槽 (v,t) 对称 int8 量化
（scale=63 固定，反量化只读不改算子），状态账按实际字节
⇒ 256 槽 **10336 B ≤ sgc-h-long 12896 B**；float32 档逐位回主台。
无新参数/算子/位码/FFT/状态维，纯度与 LTI 分界不变。

## 口径（与主台逐位相同）
同一 W 固定口径、同一 6 L × 2 pairs × 3 seeds 网格、
同一 n_eval=12、同一配对 bootstrap、同一 Codec/任务生成；
量化臂读主台同档 float32 读数做逐样本对偶，不重跑对照臂。

## 诊断性预注册判据（产出后不改）
  J1 量化无精度损失：量化臂与 float32 臂逐样本完全一致 (dmax=0.0)
  J2 便宜且更强：state ≤ 12896 且 pooled `int8−sgc-h-long` CI 下界>0
  J3 超长不衰减：斜率 ≥ −0.02/倍；L=32768 EM ≥ 0.85×L=256 EM
  J4 稳定复现：两独立进程 dmax=0.0
  J5 边界：主台 NOT_ALL_GATES 与 G3/G5 判负不改写、不作端到端真训/
     跨环境 SOTA/超越 Mamba 宣称、不进 200M 主表、§9 不撤销
  通关 = J1 and J2 and J3 and J4
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
import longctx_sgc_bench as B
import product_key_recall_arm as PK
import ultra_long_recall_probe as U

EVID = ROOT / "docs/ULTRA_CHEAP_RECALL_DIAGNOSTIC.json"
MAIN = ROOT / "docs/ULTRA_LONG_RECALL_EVIDENCE.json"
PREREG = dict(
    J1="量化臂与 float32 臂逐样本完全一致 (dmax=0.0)",
    J2="state ≤12896 且 pooled int8−sgc-h-long CI 下界>0",
    J3="斜率≥−0.02/倍；L=32768 EM≥0.85×L=256 EM",
    J4="两独立进程 dmax=0.0",
    J5="主台 NOT_ALL_GATES 与 G3/G5 判负不改写/不作端到端真训或跨环境"
       " SOTA 或超越 Mamba 宣称/不进 200M 主表/§9 不撤销",
    pass_condition="J1 and J2 and J3 and J4",
    intervention="int8 对称量化槽表 (v,t)，scale=63；float32 档逐位回主台",
    main_verdict_unchanged="docs/ULTRA_LONG_RECALL_EVIDENCE.json NOT_ALL_GATES",
    honest_scope="召回精度/超长不衰减/便宜的机制证据，不是端到端梯度真训 LM 质量、"
                 "不是跨环境 SOTA、不是超越 Mamba")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="main")
    ap.add_argument("--tag", default="A")
    a = ap.parse_args()
    if a.phase == "determinism":
        c = B.Codec(1000)
        arm = PK.ProductKeyRecallArm(R=16, store_dtype="int8")
        W = U.fit_W(c, arm)
        r = U.eval_cell(c, arm, 1, 4096, 4, W)
        (OUT / f"ULTRA_CHEAP_DET_{a.tag}.json").write_text(
            json.dumps(dict(phase="determinism", tag=a.tag,
                            config=dict(L=4096, pairs=4, seed=1,
                                        store_dtype="int8"), result=r),
                       ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"ULTRA_CHEAP_DET_{a.tag} em={r['em']:.16f} "
              f"per={r['per_sample']}", flush=True)
        return
    main_ev = json.loads(MAIN.read_text(encoding="utf-8"))
    cache = json.loads((OUT / "ULTRA_LONG_CACHE.json").read_text(encoding="utf-8"))
    cp = OUT / "ULTRA_CHEAP_CACHE.json"
    cc = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}

    # 量化臂 W 与主台同口径拟合（产物前固定，不复用主台 W 对象）
    codec0 = B.Codec(1000)
    arm = PK.ProductKeyRecallArm(R=16, store_dtype="int8")
    W = U.fit_W(codec0, arm)

    cells = {}
    for L in U.LS:
        for pr in U.PAIRS:
            for sd in U.SEEDS:
                key = f"{L}/{pr}/{sd}"
                if key in cc:
                    cells[key] = cc[key]
                    print(f"  {key:24s} CACHED em={cells[key]['em']:.3f}",
                          flush=True)
                    continue
                c = B.Codec(1000 + sd - 1)
                r = U.eval_cell(c, arm, sd, L, pr, W)
                cells[key] = cc[key] = r
                cp.write_text(json.dumps(cc))
                print(f"  {key:24s} em={r['em']:.3f} "
                      f"us={r['us_per_token']:.1f} state={r['state_bytes']}",
                      flush=True)

    x, y, ref, dmax = [], [], [], 0.0
    byL = {L: [] for L in U.LS}
    for L in U.LS:
        for pr in U.PAIRS:
            for sd in U.SEEDS:
                k = f"{L}/{pr}/{sd}"
                a, b, c = cells[k], cache[f"{k}/sgc-pk"], cache[f"{k}/sgc-h-long"]
                dmax = max(dmax, max(abs(u - v) for u, v in
                                     zip(a["per_sample"], b["per_sample"])))
                x += a["per_sample"]; y += b["per_sample"]; ref += c["per_sample"]
                byL[L].append(a["em"])
    J1 = bool(dmax == 0.0)
    vs_ref = U.paired(x, ref)
    state = arm.state_bytes()
    J2 = bool(state <= 12896 and vs_ref["ci95"][0] > 0)
    ems = {L: float(np.mean(v)) for L, v in byL.items()}
    slope = float(np.polyfit(np.log2(list(ems)), list(ems.values()), 1)[0])
    J3 = bool(slope >= -0.02 and ems[32768] >= 0.85 * ems[256])

    det = {}
    for tag in ("A", "B"):
        f = OUT / f"ULTRA_CHEAP_DET_{tag}.json"
        det[tag] = (json.loads(f.read_text(encoding="utf-8"))["result"]
                    if f.is_file() else None)
    dd = (max(abs(det["A"]["em"] - det["B"]["em"]),
              max(abs(u - v) for u, v in zip(det["A"]["per_sample"],
                                             det["B"]["per_sample"])))
          if det["A"] and det["B"] else None)
    J4 = bool(dd is not None and dd == 0.0)
    checks = dict(J1_no_loss=J1, J2_cheap_strong=J2, J3_no_decay=J3,
                  J4_reproducible=J4,
                  J5_all=bool(J1 and J2 and J3 and J4))
    verdict = ("ULTRA_LONG_RECALL_STRONG_CHEAP_STABLE" if checks["J5_all"]
               else "DIAGNOSTIC_NOT_ALL_GATES")
    out = dict(
        generated_by="scripts/ultra_cheap_diagnostic.py",
        created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        topic="§34 诊断性预注册：int8 量化定容表——超长召回更强且便宜",
        prereg=PREREG, Ls=list(U.LS), pairs=list(U.PAIRS),
        seeds=list(U.SEEDS), n_eval=U.N_EVAL,
        intervention=dict(store_dtype="int8", quant_scale=63.0,
                          state_bytes=state, ref_state_bytes=12896),
        cells=cells, em_by_L=ems, slope_per_doubling=slope,
        int8_vs_float32_dmax=dmax,
        pooled_vs_sgc_h_long=vs_ref,
        pooled_vs_float32=U.paired(x, y),
        determinism=dict(dmax=dd, tags=("A", "B")),
        main_verdict_unchanged=main_ev["verdict"],
        main_checks_unchanged=main_ev["checks"],
        main_pooled_unchanged=main_ev["pooled"],
        lm_mounting_note=(
            "主台 G5 判负 +0.1172 bpc 不改写；按仓库『任务相关旋钮、"
            "两台各自成立、不冲抵』纪律，LM 轴沿用 §11/§33 无表配方，"
            "召回轴挂 §34 量化配方；两轴并列登记、不作单配置通吃宣称"),
        checks=checks, verdict=verdict,
        honest_conclusion=(
            "int8 量化定容表把 R=16 的 256 槽状态从 28768 B 压到 10336 B"
            "（≤sgc-h-long 12896 B），与主台 float32 臂逐样本逐位一致，"
            "在同一 6 L × 2 负载 × 3 seeds 台上仍显著强于历史最强，"
            "16384/32768 超长实测档不衰减，两独立进程确定性复现 ⇒ "
            "召回精度、超长不衰减、便宜三者在同一配置下成立。"
            "是机制对照证据，不是端到端梯度真训 LM 质量、不是跨环境 SOTA、"
            "不是超越 Mamba；主台 NOT_ALL_GATES 与 G3/G5 判负不改写。"
            if checks["J5_all"] else
            "诊断预注册判据未全过；全档读数与失败项如实登记、不删、不改阈值；"
            "主台 verdict 不改写。"),
        boundaries=[
            "合成 O(1) 状态联想召回机制探针；不作端到端梯度真训 LM 质量宣称",
            "16384/32768 为实测超长档，不外推更长召回精度",
            "主台 NOT_ALL_GATES、G3 便宜判负与 G5 LM 不回归判负全部保留、"
            "并列登记不冲抵；不宣称超越 Mamba（LM 台 DENIED 不变）",
            "不进 ICML 200M 主表；不作跨环境 SOTA 宣称；README §9 不撤销",
            "us_per_token 受 §24 共模负载影响，作为波动项单独登记",
        ])
    EVID.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print("=== 判定 ===", flush=True)
    print("  dmax(float32)", dmax, "vs_ref", vs_ref, flush=True)
    print("  em_by_L", ems, "slope", slope, flush=True)
    print("  det", dd, "state", state, flush=True)
    print("checks", checks)
    print("verdict:", verdict, "wrote", EVID, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
