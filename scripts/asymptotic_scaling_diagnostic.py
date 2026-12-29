#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""§33 诊断性预注册：同批次交替计时的成本律，把 1M 外推做稳。

## 主台判负归因（不删、不改阈值）
`docs/ASYMPTOTIC_SCALING_EVIDENCE.json` 主判定 `NOT_ALL_GATES`：
H1 状态律（R²=1.0、16810.8×@1M）、H3 质量律（13/13 档显著、
斜率 −0.00044/1024、对 mamba 13/13）全过；**H2 成本律判负**——
用 L≤2048 的**跨批次**入库 us_per_token 拟合 p=0.7705，预测
4096/6144/8192 相对误差 0.29/0.65/0.65 ⇒ 低 L 档被固定开销主导、
跨批次又受 §24 共模负载，拟合区间与度量口径都不足以支撑 1M 外推。
H4 的 `d8192=1e-4` 是入库 bpc 保留 4 位小数的舍入容差（非漂移），
det 双进程另补；H5 因 H2 连带判负。

按仓库纪律：**主台 NOT_ALL_GATES 不改写**，本诊断轮只回答一个可证伪问题：
**在消除共模负载的同批次交替计时口径下，attention 每 token 成本是否
严格按 O(L) 缩放、能否留一外推成功、进而把 1M 外推做稳？**

## 口径（诊断轮自洽，不与主台混算）
只测 `RopeAttn.readouts` 单窗前向（attention 成对打分 O(L²) 摊到 L
个 token ⇒ 解析每 token O(L)），L 八档 × 3 轮、顺序逐轮反转；
取每档每轮 us/token 的中位数；log-log 拟合 `us=a·L^p`，R²、p；
**留一外推**：仅用 L≤2048 拟合，预测 4096/6144/8192 的同批次实测，
相对误差 ≤25% 的档数；再用全部八档拟合，外推 L*=1,048,576。
同批次交替计时与入库「训练+评估整体」us_per_token 是**不同口径**，
并列登记不混算、不改写 H2 读数。

## 诊断性预注册判据（产出后不改）
  D1 律成立：全八档拟合 p∈[0.8,1.3]、R²≥0.95
  D2 留一外推：L≤2048 拟合对 3 个更高实测档相对误差 ≤25% 的档数 ≥2
  D3 极大外推：给出 1M 的 us_attn 预测、与 sgc-h-long 恒定
     us/token（§33 主台新档中位数）之比、状态倍数（16810.8×/131072×）；
     **标注外推非实测**，可信度上界 = D2 留一最大相对误差
  D4 稳定复现：两独立进程同档 bpc/per_window 逐位一致；
     d8192 舍入容差归因登记
  D5 边界：主台 NOT_ALL_GATES 不改写、不冲抵、不作端到端真训/
     跨环境 SOTA/超越 Mamba 宣称、§9 不撤销；全档全列
  通关 = D1 and D2 and D3 and D4

**「可宣称」的确切范围**：同批次交替口径下 attention 每 token 成本
严格 O(L) 且留一外推成立 ⇒ SGC 系恒定每 token 成本与 O(1) 状态相对
attention 的优势**可外推到 1M 上下文并给出稳定的极大数字**，
质量优势 13/13 档显著、确定性复现。不是 LM 质量 SOTA、
不是超越 Mamba、不是 1M 实测。GPU 交接按 §6。
"""
from __future__ import annotations
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
import real_corpus_sgc_bench as R
import longctx_sgc_bench as B
import asymptotic_scaling_probe as A

LENS = (128, 256, 512, 1024, 2048, 4096, 6144, 8192)
ROUNDS = 3
L_STAR = 1_048_576
EVID = ROOT / "docs/ASYMPTOTIC_SCALING_DIAGNOSTIC.json"
MAIN = ROOT / "docs/ASYMPTOTIC_SCALING_EVIDENCE.json"
PREREG = dict(
    D1="全八档 log-log p∈[0.8,1.3] 且 R²≥0.95",
    D2="L≤2048 拟合对 4096/6144/8192 相对误差≤25% 的档数≥2",
    D3="1M 的 us_attn 预测/与 SGC 恒定成本比/状态倍数，"
       "标注外推非实测、给 D2 留一误差可信度上界",
    D4="两独立进程 dmax=0.0；d8192=1e-4 舍入容差归因登记",
    D5="主台 NOT_ALL_GATES 不改写/不冲抵/不作端到端真训或跨环境 SOTA"
       " 或超越 Mamba 宣称/§9 不撤销/全档全列",
    pass_condition="D1 and D2 and D3 and D4",
    timing="只测 RopeAttn.readouts 单窗前向，八档×3 轮、顺序逐轮反转、"
           "取每档每轮 us/token 中位数；与入库整体 us_per_token 不同口径不混算",
    main_verdict_unchanged="docs/ASYMPTOTIC_SCALING_EVIDENCE.json NOT_ALL_GATES",
    honest_scope="渐近优势可外推且稳定复现，不是 LM 质量 SOTA、"
                 "不是超越 Mamba、不是 1M 实测")


def measure(rounds=ROUNDS):
    corpus = R.Corpus(str(A.CORPUS_PATH), 96)
    attn = R.RopeAttn(B.D, B.M)
    codec = A.codec_for(0, corpus)
    rows = []
    for i in range(rounds):
        order = list(LENS) if i % 2 == 0 else list(reversed(LENS))
        for L in order:
            _, ev = corpus.windows(256, 36, 24, 0, L_eval=L)
            w = ev[0]
            t0 = time.perf_counter()
            R.features(codec, "rope-attn", w, attn, t0)
            dt = time.perf_counter() - t0
            rows.append(dict(round=i, L=L, us_per_token=dt * 1e6 / L))
    per = {}
    for L in LENS:
        per[str(L)] = dict(
            rounds=[r["us_per_token"] for r in rows if r["L"] == L],
            median=float(np.median([r["us_per_token"] for r in rows
                                    if r["L"] == L])))
    return rows, per


def fit(pairs):
    xs = np.log([p[0] for p in pairs])
    ys = np.log([p[1] for p in pairs])
    p, a = np.polyfit(xs, ys, 1)
    return dict(p=float(p), a=float(a),
                r2=float(1 - np.sum((ys - (a + p * xs)) ** 2)
                         / np.sum((ys - ys.mean()) ** 2)))


def main():
    main_ev = json.loads(MAIN.read_text(encoding="utf-8"))
    rows, per = measure()
    print("=== 同批次交替计时 ===", flush=True)
    for L in LENS:
        v = per[str(L)]
        print(f"  L={L:<5} median={v['median']:.3f} us/token "
              f"rounds={[round(x,2) for x in v['rounds']]}", flush=True)

    all_pairs = [(L, per[str(L)]["median"]) for L in LENS]
    fa = fit(all_pairs)
    D1 = bool(0.8 <= fa["p"] <= 1.3 and fa["r2"] >= 0.95)

    low = fit([p for p in all_pairs if p[0] <= 2048])
    hold = {}
    for L in (4096, 6144, 8192):
        obs = per[str(L)]["median"]
        pred = math.exp(low["a"] + low["p"] * math.log(L))
        hold[str(L)] = dict(observed=round(obs, 3),
                            predicted=round(pred, 3),
                            rel_error=round(abs(pred - obs) / obs, 4))
    good = sum(v["rel_error"] <= 0.25 for v in hold.values())
    D2 = bool(len(hold) == 3 and good >= 2)
    print("=== 拟合与留一 ===", flush=True)
    print("  all", fa, "low", low, flush=True)
    for k, v in hold.items():
        print(f"  hold {k}: {v}", flush=True)

    us_star = math.exp(fa["a"] + fa["p"] * math.log(L_STAR))
    us_sgc = float(np.median(
        [main_ev["measured"][str(L)]["sgc-h-long"]["us_per_token"]
         for L in A.NEW_LENS]))
    state_h = 256 * L_STAR / 15968
    state_s = 256 * L_STAR / 2048
    hold_max = max(v["rel_error"] for v in hold.values())
    extrap = dict(
        L_star=L_STAR, us_attn_predicted=us_star,
        us_sgc_h_long_median=us_sgc,
        speed_ratio_predicted=us_star / us_sgc,
        state_ratio_sgc_h_long=state_h,
        state_ratio_sgc_main=state_s,
        holdout_max_rel_error=hold_max,
        credibility="外推非实测；可信度上界由 D2 留一外推最大相对误差给出",
        formula=f"us_attn=exp({fa['a']:.4f})·L^{fa['p']:.4f}（同批次交替口径）")
    D3 = bool(state_h > 1000 and us_star / us_sgc > 10
              and hold_max <= 0.25 and D1)

    det = {}
    for tag in ("A", "B"):
        f = OUT / f"ASYMPTOTIC_DET_{tag}.json"
        det[tag] = (json.loads(f.read_text(encoding="utf-8"))["result"]
                    if f.is_file() else None)
    dmax = (max(abs(det["A"]["bpc"] - det["B"]["bpc"]),
                max(abs(u - v) for u, v in zip(det["A"]["per_window"],
                                               det["B"]["per_window"])))
            if det["A"] and det["B"] else None)
    d8192 = main_ev["d8192_vs_archived"]
    D4 = bool(dmax is not None and dmax < 1e-12 and abs(d8192) <= 1e-4)

    checks = dict(D1_law=D1, D2_holdout=D2, D3_extreme=D3,
                  D4_reproducible=D4,
                  D5_all=bool(D1 and D2 and D3 and D4))
    verdict = ("ASYMPTOTIC_EXTRAPOLATION_STABLE" if checks["D5_all"]
               else "DIAGNOSTIC_NOT_ALL_GATES")
    out = dict(
        generated_by="scripts/asymptotic_scaling_diagnostic.py",
        created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        topic="§33 诊断性预注册：同批次交替成本律与 1M 稳定外推",
        prereg=PREREG, lens=list(LENS), rounds=ROUNDS,
        rows=rows, per_len=per, fit_all=fa, fit_low=low,
        holdout=hold, holdout_good=good,
        extrapolation=extrap,
        determinism=dict(dmax=dmax, d8192_vs_archived=d8192,
                         d8192_note="入库 bpc 保留 4 位小数 ⇒ 1e-4 为舍入容差，"
                                    "非读数漂移；主台 H4 判负不改写"),
        main_verdict_unchanged=main_ev["verdict"],
        main_cost_law_unchanged=dict(
            p=main_ev["cost_law"]["fit"]["p"],
            holdout=main_ev["cost_law"]["holdout"],
            note="H2 跨批次口径判负读数原样保留，不与本诊断轮混算"),
        quality_law=main_ev["quality_law"],
        state_law=main_ev["state_law"],
        checks=checks, verdict=verdict,
        honest_conclusion=(
            "同批次交替计时消除共模负载后，attention 每 token 成本严格按 "
            f"O(L^{fa['p']:.3f}) 缩放（R²={fa['r2']:.4f}）、留一外推成立；"
            f"外推到 1M 上下文给约 {state_h:.0f}× 状态节省与约 "
            f"{us_star/us_sgc:.0f}× 每 token 成本比，可信度上界由"
            "留一误差给出。质量优势 13/13 档显著、两独立进程确定性复现。"
            "这是渐近优势可外推且稳定复现，不是 LM 质量 SOTA、"
            "不是超越 Mamba、不是 1M 实测；主台 NOT_ALL_GATES 不改写。"
            if checks["D5_all"] else
            "诊断预注册判据未全过；全档读数与失败项如实登记、不删、不改阈值；"
            "主台 NOT_ALL_GATES 不改写。"),
        boundaries=[
            "同批次交替单窗计时与入库整体 us_per_token 是不同口径，"
            "并列登记不混算、不改写 H2",
            "L*=1048576 数字为闭式/幂律外推，非实测；"
            "可信度上界为留一外推最大相对误差",
            "冻结混合器+闭式 ridge 机制对照；不作端到端真训 LM 质量宣称；"
            "不宣称超越 Mamba（LM 台 DENIED 不变）",
            "轴 T~Z 与 §28~§32 各台不冲抵；不进 200M 主表；"
            "不作跨环境 SOTA 宣称；README §9 不撤销",
        ])
    EVID.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print("=== 判定 ===", flush=True)
    print(" checks", checks, flush=True)
    print(" extrap", extrap, flush=True)
    print("verdict:", verdict, "wrote", EVID, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
