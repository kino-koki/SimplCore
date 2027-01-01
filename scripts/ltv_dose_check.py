#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""§31 剂量-响应证据的 8 门轻量自证（CI 只读复跑，秒级）。

    python3 scripts/ltv_dose_check.py

  Q1 主台 + 诊断证据与预注册/产物/边界段落齐备
  Q2 口径承接：λ 五档、809 步、seeds 3/4/5、LR=1e-2、15+6 组全档
  Q3 端点逐位对偶：λ=1 vs 原生 mamba、λ=0 vs mamba_lti_ch 均 dmax=0
  Q4 主判据诚实：NOT_ALL_GATES、C2/C3 判负、C1/C4/C5 成立，未改阈值
  Q5 追平剂量：λ=0.5 为唯一 CI 跨 0 档、threshold_lambda=0.5
  Q6 成本前沿：LTI 端每步省 ≥15%、参数账各档逐位一致、dmax=0
  Q7 诊断：D1/D2/D3 全过、peak=NOT_DISTINGUISHABLE、主 verdict 未改写
  Q8 边界：不进主表/不冲抵/不作质量宣称/§9 不撤销 齐备
"""
from __future__ import annotations
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "docs/LTV_DOSE_EVIDENCE.json"
DIAG = ROOT / "docs/LTV_DOSE_DIAGNOSTIC.json"
OUT = ROOT / "docs/LTV_DOSE_CHECK.json"


def main():
    g, det = {}, {}
    ev = json.loads(EVID.read_text(encoding="utf-8")) if EVID.is_file() else {}
    dg = json.loads(DIAG.read_text(encoding="utf-8")) if DIAG.is_file() else {}

    g["Q1"] = bool(ev.get("topic") and ev.get("prereg") and ev.get("results")
                   and ev.get("honest_conclusion") and ev.get("boundaries")
                   and dg.get("prereg") and dg.get("checks"))
    det["Q1"] = dict(main=bool(ev.get("results")), diag=bool(dg.get("checks")))

    lams = ev.get("lambdas", [])
    g["Q2"] = (lams == [0.0, 0.25, 0.5, 0.75, 1.0]
               and ev.get("steps") == 809 and ev.get("lr") == 1e-2
               and ev.get("seeds") == [3, 4, 5]
               and len(ev.get("results", {})) >= 15
               and "轴 Z" in ev.get("prereg", {}).get("cost_source", ""))
    det["Q2"] = dict(lambdas=lams, steps=ev.get("steps"),
                     n_main=len(ev.get("results", {})),
                     n_diag=len(dg.get("new_lambdas", [])) * 2)

    ed = ev.get("endpoint_duality", {})
    g["Q3"] = (ed.get("lam1_vs_mamba") == 0.0 and ed.get("lam0_vs_lti_ch") == 0.0
               and ev.get("checks", {}).get("C1_endpoint_duality") is True)
    det["Q3"] = ed

    ck = ev.get("checks", {})
    g["Q4"] = (ev.get("verdict") == "NOT_ALL_GATES"
               and ck.get("C2_dose_monotone") is False
               and ck.get("C3_threshold") is False
               and ck.get("C1_endpoint_duality") is True
               and ck.get("C4_cost_frontier") is True
               and ck.get("C5_determinism") is True
               and ev.get("monotonicity", {}).get("bpc_steps") == 3)
    det["Q4"] = dict(verdict=ev.get("verdict"), checks=ck,
                     monotonicity=ev.get("monotonicity"))

    plateau = dg.get("plateau_lambdas", [])
    g["Q5"] = (ev.get("threshold_lambda") == 0.5
               and plateau == [0.5]
               and dg.get("checks", {}).get("D3_plateau_located") is True
               and ev.get("gaps", {}).get("0.5", {}).get("ci95", [1, -1])[0] < 0
               < ev.get("gaps", {}).get("0.5", {}).get("ci95", [1, -1])[1])
    det["Q5"] = dict(threshold=ev.get("threshold_lambda"), plateau=plateau,
                     gap05=ev.get("gaps", {}).get("0.5"))

    ps, nps = ev.get("per_step", {}), ev.get("n_params", {})
    save = ev.get("lti_cost_saving", 0)
    g["Q6"] = (save >= 0.15 and len(set(nps.values())) == 1
               and ps.get("0.0", 9) < ps.get("1.0", 0)
               and ev.get("determinism", {}).get("dmax") == 0.0
               and ck.get("C4_cost_frontier") is True)
    det["Q6"] = dict(saving=save, per_step=ps, n_params=nps,
                     dmax=ev.get("determinism", {}).get("dmax"))

    dck = dg.get("checks", {})
    g["Q7"] = (all(dck.values())
               and dg.get("verdict") == "DOSE_HIGHEND_DIAGNOSED"
               and dg.get("peak_test", {}).get("verdict") == "NOT_DISTINGUISHABLE"
               and dg.get("main_verdict_unchanged") == "NOT_ALL_GATES"
               and all(dg.get("smooth_high_end", {}).values()))
    det["Q7"] = dict(checks=dck, peak=dg.get("peak_test", {}).get("verdict"),
                     smooth=dg.get("smooth_high_end"))

    bd = ev.get("boundaries", []) + dg.get("boundaries", [])
    g["Q8"] = all(any(k in b for b in bd) for k in
                  ("不进", "不冲抵", "不作质量宣称", "§9 不撤销"))
    det["Q8"] = dict(boundaries=len(bd))

    verdict = "PASS" if all(g.values()) else "FAIL"
    d = dict(generated_by="scripts/ltv_dose_check.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict=verdict, gates=g, detail=det,
             note="只读核验入库证据；不重跑训练、不测吞吐；"
                  "主台判负不改写、不作超越宣称",
             boundaries=["自证不是质量宣称",
                         "不进 200M 主表、不与既有各台冲抵；§9 不撤销"])
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in g.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f"LTV_DOSE_CHECK {verdict} -> {OUT}", flush=True)
    assert verdict == "PASS", (g, det)


if __name__ == "__main__":
    main()
