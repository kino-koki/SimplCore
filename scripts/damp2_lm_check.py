#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 T 三代证据的 8 门轻量自证（CI 只读复跑，秒级）。

    python3 scripts/damp2_lm_check.py

  Z1 证据文件存在且三代齐备
  Z2 探路 T1=False 判负保留（不倒改判据）
  Z3 正式复核 verdict=DENIED、F1/F2 False、F3/F4 True
  Z4 正式台 sgc_M2−mamba 复现 +0.0931 口径一致
  Z5 诊断/正式步数差异登记（1110 vs 953）与敏感归因齐备
  Z6 参数账 128 (0.348%) 与性质账（放弃/保留）齐备
  Z7 两表全列、失败配置全登记、不挑档
  Z8 边界：不进主表/不冲抵/不作质量宣称/§9 不撤销 齐备
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "docs/DAMP2_LM_EVIDENCE.json"
OUT = ROOT / "docs/DAMP2_LM_CHECK.json"


def main():
    g, det = {}, {}
    ev = json.loads(EVID.read_text(encoding="utf-8")) if EVID.is_file() else {}
    gens = ev.get("generations", [])
    by = {x["name"].split("（")[0].strip(): x for x in gens}
    g["Z1"] = len(gens) == 3 and all("prereg" in x for x in gens)
    det["Z1"] = dict(generations=[x["name"] for x in gens])

    probe = by.get("轴 T 探路", {})
    g["Z2"] = (probe.get("verdict", "").startswith("T1=False")
               and probe.get("gates", {}).get("T1") is False
               and probe.get("gates", {}).get("T2") is True)
    det["Z2"] = dict(gates=probe.get("gates"), improvement=probe.get("improvement"))

    formal = by.get("轴 T 正式 3 seeds 复核", {})
    F = formal.get("gates", {})
    g["Z3"] = (formal.get("verdict") == "DENIED"
               and F.get("F1") is False and F.get("F2") is False
               and F.get("F3") is True and F.get("F4") is True)
    det["Z3"] = dict(verdict=formal.get("verdict"), gates=F)

    p = formal.get("paired", {}).get("equal_budget", {})
    v = p.get("sgc_M2-mamba", {})
    g["Z4"] = abs(v.get("diff", 0) - 0.0931) < 1e-4
    det["Z4"] = v

    hc = ev.get("honest_conclusion", {})
    dv = hc.get("diagnostic_vs_formal", {})
    g["Z5"] = (dv.get("diagnostic_steps") == 1110
               and dv.get("formal_steps") == 953
               and "敏感" in dv.get("cause", "")
               and "并列登记" in dv.get("discipline", ""))
    det["Z5"] = dict(diag=dv.get("diagnostic_gap"), formal=dv.get("formal_gap"),
                     steps=[dv.get("diagnostic_steps"), dv.get("formal_steps")])

    mech = ev.get("mechanism", {})
    g["Z6"] = (mech.get("parameter_ledger", {}).get("extra_params") == 128
               and "ρ 常数" in mech.get("abandoned", [])
               and len(mech.get("preserved", [])) >= 4)
    det["Z6"] = dict(ledger=mech.get("parameter_ledger"))

    g["Z7"] = (len(formal.get("paired", {})) == 2
               and len(formal.get("results_summary", {})) >= 20
               and "equal_budget" in formal.get("paired", {})
               and "equal_steps" in formal.get("paired", {}))
    det["Z7"] = dict(results=len(formal.get("results_summary", {})),
                     tables=list(formal.get("paired", {}).keys()))

    bd = ev.get("boundaries", [])
    g["Z8"] = all(any(k in b for b in bd) for k in
                  ("不进", "不冲抵", "不作质量宣称", "§9 不撤销"))
    det["Z8"] = dict(boundaries=len(bd))

    verdict = "PASS" if all(g.values()) else "FAIL"
    d = dict(generated_by="scripts/damp2_lm_check.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict=verdict, gates=g, detail=det,
             note="只读核验入库证据；不重跑训练、不测吞吐",
             boundaries=["自证不是质量宣称",
                         "不进 200M 主表、不与既有各台冲抵；§9 不撤销"])
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in g.items(): print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f"DAMP2_LM_CHECK {verdict} -> {OUT}", flush=True)
    assert verdict == "PASS", (g, det)


if __name__ == "__main__":
    main()
