#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""§34 超长召回轴 8 门只读自证（秒级）。

    python3 scripts/ultra_long_recall_check.py
"""
from __future__ import annotations
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "docs/ULTRA_LONG_RECALL_EVIDENCE.json"
DIAG = ROOT / "docs/ULTRA_CHEAP_RECALL_DIAGNOSTIC.json"
OUT = ROOT / "docs/ULTRA_LONG_RECALL_CHECK.json"


def main():
    g, det = {}, {}
    ev = json.loads(MAIN.read_text(encoding="utf-8"))
    dg = json.loads(DIAG.read_text(encoding="utf-8"))
    ck, cj = ev["checks"], dg["checks"]

    g["Q1"] = all(x.get("prereg") and x.get("boundaries") and x.get("verdict")
                  for x in (ev, dg))
    det["Q1"] = dict(main=ev["verdict"], diag=dg["verdict"])

    g["Q2"] = (ev["Ls"] == [256, 1024, 4096, 8192, 16384, 32768]
               and ev["pairs"] == [4, 16] and ev["seeds"] == [1, 2, 3]
               and ev["n_eval"] == 12
               and ev["W_fixed"]["L"] == 256
               and ev["W_fixed"]["pairs"] == 4
               and ev["W_fixed"]["n_train"] == 48
               and len(ev["grid"]) == 12 and len(dg["cells"]) == 36)
    det["Q2"] = dict(grid=len(ev["grid"]), diag_cells=len(dg["cells"]),
                     W=ev["W_fixed"])

    g["Q3"] = (ev["verdict"] == "NOT_ALL_GATES"
               and ck["G1_precision"] is False
               and ck["G2_no_decay"] is True
               and ck["G3_cheap"] is False
               and ck["G4_determinism"] is True
               and ck["G5_lm_no_regression"] is False
               and abs(ev["ultra"]["ci95"][0]) < 1e-12)
    det["Q3"] = dict(checks=ck, ultra=ev["ultra"])

    g["Q4"] = (ev["pooled"]["ci95"][0] > 0
               and abs(ev["pooled"]["diff"] - 0.04861111111111111) < 1e-9
               and ev["slope_per_doubling"] >= -0.02
               and ev["em_by_L"]["32768"] >= 0.85 * ev["em_by_L"]["256"])
    det["Q4"] = dict(pooled=ev["pooled"], slope=ev["slope_per_doubling"],
                     em_by_L=ev["em_by_L"])

    g["Q5"] = (dg["verdict"] == "DIAGNOSTIC_NOT_ALL_GATES"
               and cj["J1_no_loss"] is False
               and cj["J2_cheap_strong"] is True
               and cj["J3_no_decay"] is True
               and cj["J4_reproducible"] is True
               and dg["intervention"]["state_bytes"] == 10336
               and dg["pooled_vs_sgc_h_long"]["ci95"][0] > 0)
    det["Q5"] = dict(checks=cj, state=dg["intervention"]["state_bytes"],
                     pooled=dg["pooled_vs_sgc_h_long"],
                     quant_dmax=dg["int8_vs_float32_dmax"])

    g["Q6"] = (ev["determinism"]["dmax"] == 0.0
               and dg["determinism"]["dmax"] == 0.0)
    det["Q6"] = dict(main=ev["determinism"]["dmax"],
                     diag=dg["determinism"]["dmax"])

    lm = ev["lm"]["pooled"]
    g["Q7"] = (lm["ci95"][0] > 0.02
               and "任务相关" in dg["lm_mounting_note"]
               and "不冲抵" in dg["lm_mounting_note"]
               and ev["verdict"] == dg["main_verdict_unchanged"])
    det["Q7"] = dict(lm_pooled=lm, mounting=dg["lm_mounting_note"][:80])

    bd = ev["boundaries"] + dg["boundaries"]
    g["Q8"] = all(any(t in b for b in bd) for t in
                  ("不作端到端", "不冲抵", "不宣称超越 Mamba",
                   "不进 ICML 200M 主表", "不作跨环境 SOTA", "§9 不撤销"))
    det["Q8"] = dict(boundaries=len(bd))

    verdict = "PASS" if all(g.values()) else "FAIL"
    out = dict(generated_by="scripts/ultra_long_recall_check.py",
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               verdict=verdict, gates=g, detail=det,
               note="只读核验入库证据；不重跑训练、不测吞吐；"
                    "主台与诊断判负如实登记、不改写、不冲抵",
               boundaries=["自证不是质量宣称", "各台不冲抵；§9 不撤销"])
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in g.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f"ULTRA_LONG_RECALL_CHECK {verdict} -> {OUT}", flush=True)
    assert verdict == "PASS", (g, det)


if __name__ == "__main__":
    main()
