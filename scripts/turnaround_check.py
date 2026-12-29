#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""「必须翻盘」全链证据的 8 门轻量自证（CI 只读复跑，秒级）。

    python3 scripts/turnaround_check.py

  T1 证据与五轴+效应量段齐备
  T2 轴 AA~AE 全部判负/留痕登记（A1/B1/C1/D1/E1/E2/F1 状态）
  T3 轴 AD 两轮独立 seeds 稳定证伪（E1=E2=False、CI 下界>0）
  T4 效应量门槛 ≥0.0484 且两轮独立吻合
  T5 已观测上限 0.0205、门槛/上限 ≥2.3 倍
  T6 确定性复现与逐位等成本保持（dmax=0.0、wall_ratio≈1.01）
  T7 用户条件逐条状态与「仅剩路径」齐备
  T8 边界：不进主表/不冲抵/不作质量宣称/§9 不撤销 齐备
"""
from __future__ import annotations
import json, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "docs/TURNAROUND_EVIDENCE.json"
OUT = ROOT / "docs/TURNAROUND_CHECK.json"


def main():
    g, det = {}, {}
    ev = json.loads(EVID.read_text(encoding="utf-8")) if EVID.is_file() else {}
    ax, pa, hc = ev.get("axes", {}), ev.get("power_analysis", {}), ev.get("honest_conclusion", {})
    uc = ev.get("user_conditions", {})

    g["T1"] = bool(ev.get("topic") and len(ax) == 6 and pa and hc and uc)
    det["T1"] = dict(axes=list(ax))

    ad, ac, ae = ax.get("AD", {}), ax.get("AC", {}), ax.get("AE", {})
    aa2, ab = ax.get("AA_2", {}), ax.get("AB", {})
    gates_ad = ad.get("gates", {})
    g["T2"] = (aa2.get("gates", {}).get("B1") is False
               and ab.get("gates", {}).get("C1") is False
               and ac.get("gates", {}).get("D1") is False
               and ae.get("gates", {}).get("F1") is False
               and ax.get("AA_1", {}).get("verdict", "").startswith("A1=True"))
    det["T2"] = dict(AA1=ax.get("AA_1", {}).get("verdict"),
                     AA2=aa2.get("verdict"), AB=ab.get("verdict"),
                     AC=ac.get("verdict"), AE=ae.get("verdict"))

    p = ad.get("paired", {})
    p1, p2 = p.get("round1", {}), p.get("round2", {})
    g["T3"] = (gates_ad.get("E1") is False and gates_ad.get("E2") is False
               and p1.get("ci95", [0, 0])[0] > 0 and p2.get("ci95", [0, 0])[0] > 0
               and p1.get("wins", 99) < 54 and p2.get("wins", 99) < 54
               and ad.get("verdict", "").startswith("DENIED"))
    det["T3"] = dict(R1=p1, R2=p2)

    req = pa.get("required_improvement", {})
    g["T4"] = (req.get("R1", {}).get("required_improvement", 0) >= 0.0484
               and req.get("R2", {}).get("required_improvement", 0) >= 0.0484
               and abs(req["R1"]["required_improvement"] -
                       req["R2"]["required_improvement"]) < 0.001)
    det["T4"] = req

    ob = pa.get("observed_upper_bound", {})
    ratio = pa.get("ratio_min_required_over_observed", 0)
    g["T5"] = (abs(ob.get("best_mechanism_gain", 0) + 0.0205) < 0.001
               and ob.get("wall_ratio", 0) > 1.6 and ratio >= 2.3
               and "2.36" in pa.get("conclusion", ""))
    det["T5"] = dict(best=ob.get("best_mechanism_gain"),
                     wall_ratio=ob.get("wall_ratio"), ratio=ratio)

    g["T6"] = (gates_ad.get("E3") is True and gates_ad.get("E4") is True
               and ad.get("determinism", {}).get("dmax") == 0.0
               and 0.97 <= ad.get("wall_ratio", 9) <= 1.03)
    det["T6"] = dict(dmax=ad.get("determinism", {}).get("dmax"),
                     wall_ratio=ad.get("wall_ratio"))

    g["T7"] = (len(uc) >= 5 and len(hc.get("only_remaining_paths", [])) == 4
               and "稳定证伪" in uc.get("lm_beat_mamba", "")
               and "已达成" in uc.get("stable_repro", ""))
    det["T7"] = dict(conditions=list(uc), paths=len(hc.get("only_remaining_paths", [])))

    bd = ev.get("boundaries", [])
    g["T8"] = all(any(k in b for b in bd) for k in
                  ("不进", "不冲抵", "不作质量宣称", "§9 不撤销"))
    det["T8"] = dict(boundaries=len(bd))

    verdict = "PASS" if all(g.values()) else "FAIL"
    d = dict(generated_by="scripts/turnaround_check.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict=verdict, gates=g, detail=det,
             note="只读核验入库证据；不重跑训练、不测吞吐；自证不是质量宣称",
             boundaries=["不进 200M 主表、不与既有各台冲抵；§9 不撤销"])
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in g.items(): print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f"TURNAROUND_CHECK {verdict} -> {OUT}", flush=True)
    assert verdict == "PASS", (g, det)


if __name__ == "__main__":
    main()
