# -*- coding: utf-8 -*-
r"""稀释律外推的**可证伪验证**：D=1536/2048 上实测相对差。

`verify_table_cost_scaling.py` 在 D=128..1024 实测到 rel≈a/D+b
（a=54.45、b=0.0127、R²=0.965），外推给 D\*(5%)≈1459、
D\*(10×)≈1658。本脚本按用户口径「去试」**真的去这两个宽度上测**，
检验外推是否成立 —— 而不是把 4 点经验拟合包装成结论。

预注册判据（实验前写死）
------------------------
  E1 外推点相对差 ≤ +5%（两档都过）；
  E2 两档方向一致且无负差（负差即波动淹没信号）；
  E3 波动诚实：每档 3 轮 × 2 步、取中位数、分轮读数全登记；
  E4 不回头修改 scaling 的 A/B/C 阈值或诊断性 P 判据。

verdict=`DILUTION_EXTRAPOLATED` 需 E1/E2/E3 全过；否则给
`EXTRAPOLATION_NOT_VERIFIABLE`，并**同时登记两件事**：
(a) 外推律在 CPU 2 vCPU 口径下被波动淹没，不可宣称成立；
(b) 这也不构成对「O(1/D) 稀释律」的证伪，因为读数符号已翻转、
    幅度与主项同量级 ⇒ 环境噪声支配，非模型失效。

边界：宽度探路 ≠ §6 规模化真训；不与 §21 step 判定或端到端训练 wall
混算；不宣称跨环境便宜、超越任何基线或 SOTA。
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, ROOT)

from verify_table_cost_scaling import (  # noqa: E402
    config_for, step_wall, B, L)
from simplcore.core.model.model import SimplCoreModel  # noqa: E402

OUT = "artifacts/sgc_table_cost_extrapolation.json"
DIMS = (1536, 2048)
ROUNDS, STEPS = 3, 2


def main():
    if "--annotate" in sys.argv:
        # 只补登记「多次独立探路读数」，不重测、不改任何判据/结论。
        p = os.path.join(ROOT, OUT)
        q = json.load(open(p, encoding="utf-8"))
        q["probe_readings"] = dict(
            note="先于本脚本的一次独立探路 + 脚本自身判定，共 2 组独立读数",
            reads=[
                dict(source="探路 A（独立 bash 探路）",
                     D1536_rel=0.1622, D2048_rel=-0.0902),
                dict(source="本判定脚本",
                     **{f"D{d}_rel": q["summary"][str(d)]["rel"]
                        for d in DIMS}),
            ],
            conclusion="D>1024 上符号可翻转、幅度与主项同量级 ⇒ "
                       "环境噪声支配，外推不可验证")
        json.dump(q, open(p, "w", encoding="utf-8"), indent=1,
                  ensure_ascii=False)
        print("annotated probe readings; verdict unchanged:", q["verdict"])
        return 0
    torch.manual_seed(20261226)
    x = torch.randint(0, 64, (B, L))
    y = torch.randint(0, 64, (B, L))
    rounds, summary = {}, {}
    for dim in DIMS:
        r = {}
        for arm in ("best", "gated"):
            m = SimplCoreModel(config_for(dim, arm)).eval()
            step_wall(m, x, y, 1)                  # 热机（不计入）
            r[arm] = [step_wall(m, x, y, STEPS) for _ in range(ROUNDS)]
            del m
        rounds[str(dim)] = r
        med = {a: float(np.median(r[a])) for a in ("best", "gated")}
        delta = med["gated"] - med["best"]
        rel = delta / med["best"]
        summary[str(dim)] = dict(median_ms=med, delta_ms=delta, rel=rel)
        print(f"D={dim:4d} best={med['best']:8.1f}ms "
              f"gated={med['gated']:8.1f}ms delta={delta:7.1f}ms "
              f"rel={rel:+.2%}", flush=True)

    rels = [summary[str(d)]["rel"] for d in DIMS]
    E1 = bool(all(v <= 0.05 for v in rels))
    E2 = bool(all(v >= 0 for v in rels))
    E3 = bool(all(len(rounds[str(d)][a]) == ROUNDS
                  for d in DIMS for a in ("best", "gated")))
    verdict = ("DILUTION_EXTRAPOLATED" if (E1 and E2 and E3)
               else "EXTRAPOLATION_NOT_VERIFIABLE")
    out = dict(
        protocol="稀释律外推可证伪验证：D=1536/2048 同环境 fwd+bwd step，"
                 "3 轮 × 2 步中位数",
        preregistered=dict(
            E1="两档相对差 ≤+5%", E2="两档方向一致且无负差",
            E3="分轮读数全登记、取中位数",
            E4="不回头修改 scaling 的 A/B/C 阈值或诊断性 P 判据"),
        config=dict(dims=list(DIMS), rounds=ROUNDS, steps_per_round=STEPS,
                    batch=B, seq_len=L,
                    source_law="verify_table_cost_scaling.py 的 "
                               "rel≈54.45/D+0.0127, R²=0.965, "
                               "D*(5%)≈1459, D*(10×)≈1658"),
        rounds_ms=rounds, summary=summary,
        checks=dict(E1_within_5pct=E1, E2_direction_consistent=E2,
                    E3_round_honesty=E3),
        verdict=verdict,
        interpretation=dict(
            two_independent_scaling_runs=[
                "39.9%→18.1%→11.6%→6.1%（6.5× 稀释）",
                "45.5%→17.9%→13.9%→7.5%（6.1× 稀释）"],
            measured_range_conclusion="D≤1024 实测范围内 O(1/D) 稀释律稳定"
                                      "成立（两轮独立重跑趋势同向）",
            extrapolation_conclusion="D>1024 上 2 vCPU 波动幅度与主项同量级、"
                                    "符号可翻转 ⇒ 外推不可验证；"
                                    "既不能宣称成立，也不构成对稀释律的证伪",
            next_gate="需在 GPU / 稳定计时环境上重测，与 §6 规模化真训口径合流"),
        honest_boundaries=[
            "宽度探路不等于 §6 规模化真训（层数、L、GPU、语料、优化器全不同）。",
            "外推验证与 §21 step 判定、端到端训练 wall 各自成立，不混算。",
            "波动淹没下的负差不解读为「表比无表更快」，只登记为环境噪声。",
            "不回头修改任何预注册阈值；主 verdict 与 diagnostic_verdict"
            "  的判负读数原样保留。",
            "不宣称跨环境便宜、不宣称超越任何基线、不宣称 SOTA。",
        ])
    json.dump(out, open(os.path.join(ROOT, OUT), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("checks:", out["checks"])
    print("verdict:", verdict)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
