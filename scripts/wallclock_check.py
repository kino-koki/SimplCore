#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 U/V 证据的 8 门轻量自证（CI 只读复跑，秒级）。

    python3 scripts/wallclock_check.py

  C1 证据文件存在且轴 U/V/长训三段齐备
  C2 口径：固定 wall-clock、while elapsed < W、端到端 cross_entropy+Adam
  C3 轴 U 趋势全列（W20/W120/W600）与渐近饱和登记
  C4 轴 V 七档全列、best=M2_a5、V2=False 判负保留
  C5 长训探路 X2=False / NEGATIVE，最好读数 CI 跨 0
  C6 稳定复现硬约束：11347 vs 19908 步差 75% 如实登记
  C7 U1 未进入正式复核（不倒升格）、不作质量宣称
  C8 边界：不进主表/不冲抵/不作质量宣称/§9 不撤销 齐备
"""
from __future__ import annotations
import json, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "docs/WALLCLOCK_EVIDENCE.json"
OUT = ROOT / "docs/WALLCLOCK_CHECK.json"


def main():
    g, det = {}, {}
    ev = json.loads(EVID.read_text(encoding="utf-8")) if EVID.is_file() else {}
    U, V, L = ev.get("axis_U", {}), ev.get("axis_V", {}), ev.get("long_M2_a5", {})
    hc = ev.get("honest_conclusion", {})

    g["C1"] = bool(U and V and L and ev.get("topic"))
    det["C1"] = dict(sections=[bool(U), bool(V), bool(L)])

    method = U.get("method", "")
    g["C2"] = ("while elapsed < W" in method and "cross_entropy" in method
               and "Adam" in method and "eval_windows" in method)
    det["C2"] = dict(method=method[:90])

    tr = U.get("trend", {})
    g["C3"] = (all(abs(tr.get(k, 99) - v) < 1e-6
                   for k, v in (("W20", 0.1176), ("W120", 0.0138), ("W600", 0.008)))
               and "饱和" in tr.get("note", "")
               and all(k in U for k in ("W20", "W120", "W600")))
    det["C3"] = dict(trend=tr.get("note", "")[:60])

    res = V.get("results", {})
    g["C4"] = (len(res) == 7 and V.get("best") == "sgc_damp2_M2_a5"
               and V.get("gates", {}).get("V2") is False
               and "mamba" in res)
    det["C4"] = dict(best=V.get("best"), delta=V.get("delta_vs_mamba"))

    p = L.get("paired", {})
    g["C5"] = (L.get("verdict") == "NEGATIVE"
               and L.get("gates", {}).get("X2") is False
               and p.get("ci95", [1, 1])[0] < 0 < p.get("ci95", [-1, -1])[1]
               and p.get("wins", 99) <= 18)
    det["C5"] = dict(paired=p)

    sf = hc.get("stability_finding", "")
    g["C6"] = ("11347" in sf and "19908" in sf and "75%" in sf
               and "不可复现" in sf)
    det["C6"] = dict(note=sf[:90])

    g["C7"] = ("从未进入" in hc.get("U1_status", "")
               and "不倒升格" in hc.get("U1_status", "")
               and "未达成" in hc.get("headline", ""))
    det["C7"] = dict(U1=hc.get("U1_status", "")[:60])

    bd = ev.get("boundaries", [])
    g["C8"] = all(any(k in b for b in bd) for k in
                  ("不进", "不冲抵", "不作质量宣称", "§9 不撤销"))
    det["C8"] = dict(boundaries=len(bd))

    verdict = "PASS" if all(g.values()) else "FAIL"
    d = dict(generated_by="scripts/wallclock_check.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict=verdict, gates=g, detail=det,
             note="只读核验入库证据；不重跑训练、不测吞吐",
             boundaries=["自证不是质量宣称",
                         "不进 200M 主表、不与既有各台冲抵；§9 不撤销"])
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in g.items(): print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f"WALLCLOCK_CHECK {verdict} -> {OUT}", flush=True)
    assert verdict == "PASS", (g, det)


if __name__ == "__main__":
    main()
