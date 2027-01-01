#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""§32 全套证据的 8 门轻量自证（CI 只读复跑，秒级）。

    python3 scripts/sgc_dose_check.py

  Q1 主台 + 层间诊断 + 严格等算力诊断 三份证据齐备
  Q2 口径承接：1172/809 步、seeds 3/4/5、LR=1e-2、全档全列
  Q3 端点逐位对偶：λ=1 与 §30 sgc 基线、(1,1) 与基线均 dmax=0
  Q4 主判据诚实：NOT_ALL_GATES、S1/S4/S5 判负、S2/S3/S6 成立，未改阈值
  Q5 可外推数据齐备：长度三档、步数三档、IIR/并行对偶、nan 事故登记
  Q6 三诊断 verdict 如实：层间/等算力 DIAGNOSTIC_NOT_ALL_GATES、
      主台 verdict 未被改写、E2/F2 判负
  Q7 稳定复现：主台/层间/等算力三台 dmax=0.0；参数账 36896
  Q8 边界：不进主表/不冲抵/不作跨环境宣称/§9 不撤销/纯度放宽写死 齐备
"""
from __future__ import annotations
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "docs/SGC_DOSE_EVIDENCE.json"
LAYER = ROOT / "docs/SGC_LAYER_DOSE_EVIDENCE.json"
ECF = ROOT / "docs/EQUAL_COMPUTE_FINAL_EVIDENCE.json"
EXTRAP = ROOT / "runs/axis_probe/SGC_DOSE_EXTRAP.json"
OUT = ROOT / "docs/SGC_DOSE_CHECK.json"
PRIOR = ROOT / "docs/LTV_ABLATION_EVIDENCE.json"


def main():
    g, det = {}, {}
    ev = json.loads(EVID.read_text(encoding="utf-8")) if EVID.is_file() else {}
    ly = json.loads(LAYER.read_text(encoding="utf-8")) if LAYER.is_file() else {}
    ec = json.loads(ECF.read_text(encoding="utf-8")) if ECF.is_file() else {}
    ex = json.loads(EXTRAP.read_text(encoding="utf-8")) if EXTRAP.is_file() else {}
    prior = json.loads(PRIOR.read_text(encoding="utf-8")) if PRIOR.is_file() else {}

    g["Q1"] = all(x.get("prereg") and x.get("results") and x.get("boundaries")
                  for x in (ev, ly, ec))
    det["Q1"] = dict(main=bool(ev.get("results")),
                     layer=bool(ly.get("results")), ecf=bool(ec.get("results")))

    pr = ev.get("prereg", {})
    g["Q2"] = (ev.get("steps") == {"sgc": 1172, "mamba": 809}
               and ev.get("lr") == 1e-2 and ev.get("seeds") == [3, 4, 5]
               and "轴 Z" in pr.get("cost_source", "")
               and len(ev.get("results", {})) >= 12
               and len(ly.get("results", {})) >= 18
               and len(ec.get("results", {})) >= 3)
    det["Q2"] = dict(steps=ev.get("steps"), n_main=len(ev.get("results", {})),
                     n_layer=len(ly.get("results", {})),
                     n_ecf=len(ec.get("results", {})))

    ed = ev.get("endpoint_duality", {})
    g["Q3"] = (ed.get("lam1_vs_sgc_baseline") == 0.0
               and ly.get("endpoint_duality", {}).get("d11_vs_sgc_baseline") == 0.0
               and ev.get("checks", {}).get("S2_endpoint_duality") is True)
    det["Q3"] = dict(main=ed, layer=ly.get("endpoint_duality"))

    ck = ev.get("checks", {})
    g["Q4"] = (ev.get("verdict") == "NOT_ALL_GATES"
               and ck.get("S1_dominant") is False
               and ck.get("S2_endpoint_duality") is True
               and ck.get("S3_cheap") is True
               and ck.get("S4_length_extrapolation") is False
               and ck.get("S5_step_scaling") is False
               and ck.get("S6_determinism") is True
               and ck.get("S7_all") is False
               and ev.get("winners") == []
               and abs(ev.get("gaps", {}).get("0.75", {}).get("diff", 9)
                       - 0.014639333880094182) < 1e-9)
    det["Q4"] = dict(verdict=ev.get("verdict"), checks=ck,
                     best=ev.get("best_lambda"))

    lens, sts = ex.get("length", {}), ex.get("steps", {})
    g["Q5"] = (len(lens) == 3 and len(sts) == 3
               and ex.get("cumsum_parallel_L512_nan") is True
               and ex.get("iir_vs_parallel_L128_dmax", 9) < 1e-10
               and all(isinstance(v["bpc"], float) and np_finite(v["bpc"])
                       for v in lens.values()))
    det["Q5"] = dict(length={k: v["bpc"] for k, v in lens.items()},
                     step_diffs={k: v["diff"] for k, v in sts.items()},
                     iir_dmax=ex.get("iir_vs_parallel_L128_dmax"))

    g["Q6"] = (ly.get("verdict") == "DIAGNOSTIC_NOT_ALL_GATES"
               and ec.get("verdict") == "DIAGNOSTIC_NOT_ALL_GATES"
               and ly.get("checks", {}).get("E2_dominant") is False
               and ec.get("checks", {}).get("F2_dominant") is False
               and ly.get("main_verdict_unchanged") == "NOT_ALL_GATES"
               and ec.get("main_verdict_unchanged") == "NOT_ALL_GATES"
               and abs(ec.get("gap", {}).get("diff", 9)
                       - 0.0703) < 0.005
               and 0.95 <= ec.get("wall_ratio", 9) <= 1.05)
    det["Q6"] = dict(layer_best=ly.get("best"),
                     layer_gap=ly.get("gaps", {}).get(ly.get("best")),
                     ecf_gap=ec.get("gap"), ecf_wall_ratio=ec.get("wall_ratio"))

    dm = [ev.get("determinism", {}).get("dmax"),
          ly.get("determinism", {}).get("dmax"),
          ec.get("determinism", {}).get("dmax")]
    g["Q7"] = (all(x == 0.0 for x in dm)
               and len(set(ev.get("n_params", {}).values())) == 1
               and set(ev.get("n_params", {}).values()) == {36896})
    det["Q7"] = dict(dmax=dm, n_params=ev.get("n_params"))

    bd = ev.get("boundaries", []) + ly.get("boundaries", []) + ec.get("boundaries", [])
    g["Q8"] = (all(any(k in b for b in bd) for k in
                   ("不进", "不冲抵", "不作跨环境", "§9 不撤销"))
               and "纯度契约放宽范围" in pr.get("purity_contract", "") + " ".join(bd)
               and ("不作跨环境" in pr.get("honest_scope", "")
                    or "不是跨环境宣称" in pr.get("honest_scope", "")))
    det["Q8"] = dict(boundaries=len(bd))

    verdict = "PASS" if all(g.values()) else "FAIL"
    d = dict(generated_by="scripts/sgc_dose_check.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict=verdict, gates=g, detail=det,
             note="只读核验入库证据；不重跑训练、不测吞吐；"
                  "三台判负如实登记，CPU 受控口径不是 GPU 或标准基准 SOTA 宣称",
             boundaries=["自证不是质量宣称",
                         "不进 200M 主表、不与既有各台冲抵；§9 不撤销"])
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in g.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f"SGC_DOSE_CHECK {verdict} -> {OUT}", flush=True)
    assert verdict == "PASS", (g, det)


def np_finite(x):
    import math
    return math.isfinite(x)


if __name__ == "__main__":
    main()
