#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 AF 证据的 8 门轻量自证（CI 只读复跑，秒级）。

    python3 scripts/complex_pole_check.py

  H1 证据段齐备（空白/微基准/探路/全档/结论/边界）
  H2 微基准两次并列登记、方法学发现（共享 CPU 不可靠）
  H3 梯度正确性：gradcheck 最大相对误差 < 1e-5
  H4 逐位对偶 G2：AF1 ↔ 轴 AD (bpc_diff<1e-10、per_window<1e-10)
  H5 主判据 G1=False、不上正式台、E1/E2/F1 保留不撤销
  H6 严格等成本档为空、四档 wall_ratio 全 > 1.8
  H7 相位调制单调变差（AF1→AF4 bpc 递增）与成本归因登记
  H8 边界：不进主表/不冲抵/不作质量宣称/§9 不撤销 齐备
"""
from __future__ import annotations
import json, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "docs/COMPLEX_POLE_EVIDENCE.json"
OUT = ROOT / "docs/COMPLEX_POLE_CHECK.json"


def main():
    g, det = {}, {}
    ev = json.loads(EVID.read_text(encoding="utf-8")) if EVID.is_file() else {}
    mb, fp, hc = ev.get("microbench", {}), ev.get("formal_probe", {}), ev.get("honest_conclusion", {})
    rows, gates = ev.get("full_readings", {}).get("rows", []), fp.get("gates", {})

    g["H1"] = all(bool(ev.get(k)) for k in
                  ("blank", "microbench", "formal_probe", "full_readings",
                   "honest_conclusion", "boundaries", "only_remaining_paths"))
    det["H1"] = dict(sections=[bool(ev.get(k)) for k in
                               ("blank", "microbench", "formal_probe",
                                "full_readings", "honest_conclusion", "boundaries")])

    g["H2"] = (bool(mb.get("first_pass")) and bool(mb.get("corrected"))
               and "共享 CPU 微基准不可靠" in mb.get("methodological_finding", "")
               and "两次并列登记" in mb.get("methodological_finding", ""))
    det["H2"] = dict(first=mb.get("first_pass", {}).get("speed", {}).get("ratio"),
                     corrected=mb.get("corrected", {}).get("ratio"))

    errs = mb.get("corrected", {}).get("gradcheck_worst", [9])
    g["H3"] = max(errs) < 1e-5 and bool(mb.get("first_pass", {}).get("gradcheck"))
    det["H3"] = dict(worst=errs)

    dual = fp.get("dual", {})
    g["H4"] = (gates.get("G2") is True
               and dual.get("bpc_diff", 9) < 1e-10
               and dual.get("per_window_max", 9) < 1e-10)
    det["H4"] = dual

    g["H5"] = (gates.get("G1") is False
               and "不上正式台" in hc.get("G1", "")
               and "保留不撤销" in hc.get("relation_to_prior", ""))
    det["H5"] = dict(G1=gates.get("G1"), G2=gates.get("G2"))

    wrs = fp.get("wall_ratios", {})
    g["H6"] = (fp.get("eligible_equal_cost") == []
               and len(wrs) == 4 and all(v > 1.8 for v in wrs.values()))
    det["H6"] = dict(wall_ratios=wrs, eligible=fp.get("eligible_equal_cost"))

    bpc = [r["bpc"] for r in rows]
    g["H7"] = (len(bpc) == 4 and all(bpc[i] < bpc[i + 1] for i in range(3))
               and "GPU 内核" in hc.get("cost_interpretation", "")
               and "优化负担" in hc.get("mechanism_interpretation", ""))
    det["H7"] = dict(bpc=bpc)

    bd = ev.get("boundaries", [])
    g["H8"] = all(any(k in b for b in bd) for k in
                  ("不进", "不冲抵", "不作质量宣称", "§9 不撤销"))
    det["H8"] = dict(boundaries=len(bd))

    verdict = "PASS" if all(g.values()) else "FAIL"
    d = dict(generated_by="scripts/complex_pole_check.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict=verdict, gates=g, detail=det,
             note="只读核验入库证据；不重跑训练、不测吞吐；自证不是质量宣称",
             boundaries=["不进 200M 主表、不与既有各台冲抵；§9 不撤销"])
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in g.items(): print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f"COMPLEX_POLE_CHECK {verdict} -> {OUT}", flush=True)
    assert verdict == "PASS", (g, det)


if __name__ == "__main__":
    main()
