#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 Z 证据的 8 门轻量自证（CI 只读复跑，秒级）。

    python3 scripts/strict_equal_check.py

  Q1 证据文件存在且关键段落齐备
  Q2 两种独立推导一致 → 1172 步，用入库比值产物前固定
  Q3 两轮独立 seeds 全档全列（3/4/5 与 6/7/8）
  Q4 主判据 Z1=False 且 Z4=False，两轮 CI 上界均 > 0
  Q5 确定性复现 Z2：两独立进程 dmax=0.0 逐位一致
  Q6 逐位等成本 Z3：wall_ratio=1.0020 ∈ [0.97,1.03]
  Q7 关键归因：+0.02 稳定真实差距登记、与轴 Y 不冲抵
  Q8 边界：不进主表/不冲抵/不作质量宣称/§9 不撤销 齐备
"""
from __future__ import annotations
import json, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "docs/STRICT_EQUAL_EVIDENCE.json"
OUT = ROOT / "docs/STRICT_EQUAL_CHECK.json"


def main():
    g, det = {}, {}
    ev = json.loads(EVID.read_text(encoding="utf-8")) if EVID.is_file() else {}
    pr, hc, gates = ev.get("prereg", {}), ev.get("honest_conclusion", {}), ev.get("gates", {})
    pa, detm = ev.get("paired", {}), ev.get("determinism", {})
    p1, p2 = pa.get("round1", {}), pa.get("round2", {})

    g["Q1"] = bool(ev.get("topic") and pr and hc and pa and ev.get("results"))
    det["Q1"] = dict(sections=[bool(x) for x in (pr, hc, pa, ev.get("results"))])

    der = pr.get("derivation", "")
    g["Q2"] = ("0.6900304326052622" in der and "0.9348126279700967" in der
               and "1172" in der and "两种独立推导一致" in pr.get("note", "") + der
               and ev.get("steps", {}).get("sgc_damp2_M1_a20") == 1172
               and ev.get("steps", {}).get("mamba") == 809)
    det["Q2"] = dict(steps=ev.get("steps"))

    res = ev.get("results", {})
    r1 = [f"sgc_damp2_M1_a20/{s}" for s in (3, 4, 5)] + [f"mamba/{s}" for s in (3, 4, 5)]
    r2 = [f"R2/sgc_damp2_M1_a20/{s}" for s in (6, 7, 8)] + [f"R2/mamba/{s}" for s in (6, 7, 8)]
    g["Q3"] = (all(k in res for k in r1 + r2)
               and ev.get("seeds_r1") == [3, 4, 5]
               and ev.get("seeds_r2") == [6, 7, 8])
    det["Q3"] = dict(results=len(res))

    g["Q4"] = (gates.get("Z1") is False and gates.get("Z4") is False
               and p1.get("ci95", [-1, -1])[1] > 0 and p2.get("ci95", [-1, -1])[1] > 0
               and p1.get("wins", 99) < 54 and p2.get("wins", 99) < 54
               and ev.get("verdict") == "DENIED")
    det["Q4"] = dict(round1=p1, round2=p2)

    ra, rb = detm.get("process_A", {}), detm.get("process_B", {})
    g["Q5"] = (gates.get("Z2") is True and detm.get("dmax") == 0.0
               and ra.get("bpc") == rb.get("bpc")
               and ra.get("per_window") == rb.get("per_window"))
    det["Q5"] = dict(bpc=ra.get("bpc"), dmax=detm.get("dmax"))

    wr, pstep = ev.get("wall_ratio", 9), ev.get("per_step_ratio", 9)
    g["Q6"] = (gates.get("Z3") is True and 0.97 <= wr <= 1.03 and pstep <= 1.00)
    det["Q6"] = dict(wall_ratio=wr, per_step_ratio=pstep)

    g["Q7"] = ("稳定真实" in hc.get("key_interpretation", "")
               and "LTV" in hc.get("key_interpretation", "")
               and "不冲抵" in hc.get("vs_axis_Y", ""))
    det["Q7"] = dict(note=hc.get("key_interpretation", "")[:80])

    bd = ev.get("boundaries", [])
    g["Q8"] = all(any(k in b for b in bd) for k in
                  ("不进", "不冲抵", "不作质量宣称", "§9 不撤销"))
    det["Q8"] = dict(boundaries=len(bd))

    verdict = "PASS" if all(g.values()) else "FAIL"
    d = dict(generated_by="scripts/strict_equal_check.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict=verdict, gates=g, detail=det,
             note="只读核验入库证据；不重跑训练、不测吞吐",
             boundaries=["自证不是质量宣称",
                         "不进 200M 主表、不与既有各台冲抵；§9 不撤销"])
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in g.items(): print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f"STRICT_EQUAL_CHECK {verdict} -> {OUT}", flush=True)
    assert verdict == "PASS", (g, det)


if __name__ == "__main__":
    main()
