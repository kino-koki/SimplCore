#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 W 证据的 8 门轻量自证（CI 只读复跑，秒级）。

    python3 scripts/fixedstep_check.py

  K1 证据文件存在且关键段落齐备
  K2 固定步数口径：配比产物前固定、无进程内成本校准
  K3 可稳定复现：两独立并行进程 dmax=0.0、bpc 逐位一致
  K4 主判据 W2=False，稳定口径差距 CI 下界 > 0（稳定地未超越）
  K5 便宜 W3：0.738× 与参数账 128 (0.348%) 齐备
  K6 训练上学到 W4：可学版优于 frozen、gate 变化范数 > 0、
     frozen 梯度恒零对照登记
  K7 不冲抵：与 +0.0931 口径差异登记、主判据 DENIED 不变
  K8 边界：不进主表/不冲抵/不作质量宣称/§9 不撤销 齐备
"""
from __future__ import annotations
import json, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "docs/FIXEDSTEP_EVIDENCE.json"
OUT = ROOT / "docs/FIXEDSTEP_CHECK.json"


def main():
    g, det = {}, {}
    ev = json.loads(EVID.read_text(encoding="utf-8")) if EVID.is_file() else {}
    me, de, hc = ev.get("method", {}), ev.get("determinism", {}), ev.get("honest_conclusion", {})
    pw, gates = ev.get("paired", {}), ev.get("gates", {})

    g["K1"] = bool(ev.get("topic") and me and de and pw and hc)
    det["K1"] = dict(sections=[bool(x) for x in (me, de, pw, hc)])

    note = me.get("fixed_ratio_note", "")
    g["K2"] = ("产物前固定" in note and "不重新校准" in note
               and me.get("steps", {}).get("mamba") == 809
               and me.get("steps", {}).get("sgc_damp2_M1_a20") == 1000)
    det["K2"] = dict(steps=me.get("steps"))

    ra, rb = de.get("process_A", {}), de.get("process_B", {})
    g["K3"] = (de.get("W1") is True and de.get("dmax") == 0.0
               and ra.get("bpc") == rb.get("bpc")
               and ra.get("per_window") == rb.get("per_window")
               and "两个独立进程" in de.get("design", ""))
    det["K3"] = dict(bpc=ra.get("bpc"), dmax=de.get("dmax"))

    p = pw.get("sgc_damp2_M1_a20-mamba", {})
    g["K4"] = (gates.get("W2") is False and p.get("ci95", [0, 0])[0] > 0
               and p.get("wins", 99) < 54 and ev.get("verdict") == "DENIED")
    det["K4"] = p

    ratio = ev.get("per_step_ratio", 9)
    g["K5"] = (gates.get("W3") is True and ratio <= 1.00
               and ev.get("parameter_ledger", {}).get("extra_params") == 128)
    det["K5"] = dict(ratio=ratio, ledger=ev.get("parameter_ledger"))

    pf = pw.get("sgc_damp2_M2_a5-sgc_damp2_frozen", {})
    gd = ev.get("main_results", {}).get("sgc_damp2_M2_a5/3", {}).get("w_gate_delta_norm", 0)
    g["K6"] = (gates.get("W4") is True and pf.get("ci95", [0, 1])[1] < 0
               and pf.get("wins", 0) > 54 and gd > 0
               and "梯度恒零" in hc.get("W4", ""))
    det["K6"] = dict(paired=pf, gate_delta=gd)

    g["K7"] = ("口径不同" in hc.get("comparison_note", "")
               and "不冲抵" in hc.get("comparison_note", "")
               and "DENIED" in hc.get("main_verdict", ""))
    det["K7"] = dict(note=hc.get("comparison_note", "")[:70])

    bd = ev.get("boundaries", [])
    g["K8"] = all(any(k in b for b in bd) for k in
                  ("不进", "不冲抵", "不作质量宣称", "§9 不撤销"))
    det["K8"] = dict(boundaries=len(bd))

    verdict = "PASS" if all(g.values()) else "FAIL"
    d = dict(generated_by="scripts/fixedstep_check.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict=verdict, gates=g, detail=det,
             note="只读核验入库证据；不重跑训练、不测吞吐",
             boundaries=["自证不是质量宣称",
                         "不进 200M 主表、不与既有各台冲抵；§9 不撤销"])
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in g.items(): print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f"FIXEDSTEP_CHECK {verdict} -> {OUT}", flush=True)
    assert verdict == "PASS", (g, det)


if __name__ == "__main__":
    main()
