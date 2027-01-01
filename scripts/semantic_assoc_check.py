#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""语义联想轴证据的 8 门轻量自证（CI 只读复跑，秒级）。

    python3 scripts/semantic_assoc_check.py

  M1 证据文件存在且 v1/v2/结论/进程读数四段齐备
  M2 任务定义：任意联想置换、干扰 cue、只在 TRIG 位置预测
  M3 v1 天花板效应如实登记（S3/S5 False、读数保留）
  M4 v2 新预注册产生分辨力（R1/R2/R4 过）
  M5 主判据两轮均 False，配对差 CI 下界 > 0、wins 6/108
  M6 机制缺口归因：第三种缺口、Mamba 不稳定性如实登记
  M7 确定性两代 dmax=0.0、跨进程逐位一致
  M8 边界：不进主表/不冲抵/不改 DENIED/不作质量宣称/§9 不撤销 齐备
"""
from __future__ import annotations
import json, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "docs/SEMANTIC_ASSOC_EVIDENCE.json"
OUT = ROOT / "docs/SEMANTIC_ASSOC_CHECK.json"


def main():
    g, det = {}, {}
    ev = json.loads(EVID.read_text(encoding="utf-8")) if EVID.is_file() else {}
    v1, v2 = ev.get("v1", {}), ev.get("v2", {})
    hc, dp = ev.get("honest_conclusion", {}), ev.get("determinism_processes", {})

    g["M1"] = bool(v1 and v2 and hc and dp and ev.get("finding"))
    det["M1"] = dict(sections=[bool(x) for x in (v1, v2, hc, dp)])

    fd = ev.get("finding", "")
    g["M2"] = ("任意联想" in fd and "干扰 cue" in fd
               and "bpc128" in fd
               and v1.get("diag", {}).get("assoc_nonidentity") == 12
               and v2.get("diag", {}).get("assoc_nonidentity") >= 16)
    det["M2"] = dict(v1_assoc=v1.get("diag", {}).get("assoc_nonidentity"),
                     v2_assoc=v2.get("diag", {}).get("assoc_nonidentity"))

    g1 = v1.get("gates", {})
    g["M3"] = (g1.get("S3") is False and g1.get("S5") is False
               and v1.get("verdict") == "DENIED"
               and bool(v1.get("results")) and bool(v1.get("paired"))
               and "天花板" in hc.get("v1_ceiling", ""))
    det["M3"] = dict(gates=g1, readouts=len(v1.get("results", {})))

    g2 = v2.get("gates", {})
    g["M4"] = (g2.get("R1") is True and g2.get("R2") is True
               and g2.get("R4") is True and "新预注册" in v2.get("prereg", {}).get("note", "")
               and "离开天花板" in hc.get("v2_design", ""))
    det["M4"] = dict(gates=g2)

    p1, p2 = v2.get("paired", {}).get("round1", {}), v2.get("paired", {}).get("round2", {})
    g["M5"] = (g2.get("R3") is False
               and p1.get("ci95", [-1, -1])[0] > 0.9
               and p2.get("ci95", [-1, -1])[0] > 1.0
               and p1.get("wins") == 6 and p2.get("wins") == 6
               and v2.get("verdict") == "DENIED")
    det["M5"] = dict(round1=p1, round2=p2)

    g["M6"] = ("第三种机制缺口" in hc.get("third_gap", "")
               and "内容寻址" in hc.get("mechanism_gap", "")
               and "并非全赢" in hc.get("mamba_instability", ""))
    det["M6"] = dict(note=hc.get("mechanism_gap", "")[:80])

    dm1, dm2 = v1.get("determinism", {}), v2.get("determinism", {})
    g["M7"] = (dm1.get("dmax") == 0.0 and dm2.get("dmax") == 0.0
               and dp.get("v1_A", {}).get("bpc") == dp.get("v1_B", {}).get("bpc")
               and dp.get("v2_A", {}).get("bpc") == dp.get("v2_B", {}).get("bpc")
               and dp.get("v1_A", {}).get("per_window") == dp.get("v1_B", {}).get("per_window")
               and dp.get("v2_A", {}).get("per_window") == dp.get("v2_B", {}).get("per_window"))
    det["M7"] = dict(dmax=[dm1.get("dmax"), dm2.get("dmax")])

    bd = ev.get("boundaries", [])
    g["M8"] = all(any(k in b for b in bd) for k in
                  ("不进", "不冲抵", "不改 LM 主表 DENIED", "不作质量宣称", "§9 不撤销"))
    det["M8"] = dict(boundaries=len(bd))

    verdict = "PASS" if all(g.values()) else "FAIL"
    d = dict(generated_by="scripts/semantic_assoc_check.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict=verdict, gates=g, detail=det,
             note="只读核验入库证据；不重跑训练、不测吞吐",
             boundaries=["自证不是质量宣称",
                         "不进 200M 主表、不与既有各台冲抵；§9 不撤销"])
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in g.items(): print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f"SEMANTIC_ASSOC_CHECK {verdict} -> {OUT}", flush=True)
    assert verdict == "PASS", (g, det)


if __name__ == "__main__":
    main()
