#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""§30 LTV 消融归因证据的 8 门轻量自证（CI 只读复跑，秒级）。

    python3 scripts/ltv_ablation_check.py

  Q1 证据文件与预注册/产物/边界段落齐备
  Q2 口径承接轴 Z：steps 1172/809、seeds 3/4/5、LR=1e-2
  Q3 四臂 × 3 seeds 全档全列（12 组）
  Q4 基台复现：`sgc−mamba` 与轴 Z R1 的 +0.023587850671312357 逐位一致
  Q5 归因成立：LTI 化后 `sgc−mamba_lti_*` CI 上界 < 0 且 wins > 54/108
  Q6 LTV 有用：两档消融 −mamba 的 CI 下界 > 0；两档之间 CI 跨 0
  Q7 参数/成本/确定性：参数账逐位一致、每步 ≤ mamba×1.05、dmax=0.0
  Q8 边界：不进主表/不冲抵/不作质量宣称/§9 不撤销 齐备
"""
from __future__ import annotations
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "docs/LTV_ABLATION_EVIDENCE.json"
OUT = ROOT / "docs/LTV_ABLATION_CHECK.json"
Z_EVID = ROOT / "docs/STRICT_EQUAL_EVIDENCE.json"


def main():
    g, det = {}, {}
    ev = json.loads(EVID.read_text(encoding="utf-8")) if EVID.is_file() else {}
    z = json.loads(Z_EVID.read_text(encoding="utf-8")) if Z_EVID.is_file() else {}
    pr = ev.get("prereg", {})
    pa = ev.get("paired", {})
    res = ev.get("results", {})
    kr = ev.get("key_readings", {})
    checks = ev.get("checks", {})
    detm = ev.get("determinism", {})

    g["Q1"] = bool(ev.get("topic") and pr and pa and res
                   and ev.get("honest_conclusion") and ev.get("boundaries"))
    det["Q1"] = dict(sections=dict(prereg=bool(pr), paired=bool(pa),
                                   results=len(res),
                                   conclusion=bool(ev.get("honest_conclusion"))))

    g["Q2"] = (ev.get("steps", {}).get("sgc_damp2_M1_a20") == 1172
               and all(ev.get("steps", {}).get(a) == 809 for a in
                       ("mamba", "mamba_lti_ch", "mamba_lti_c05"))
               and ev.get("seeds") == [3, 4, 5]
               and ev.get("lr") == 1e-2
               and "轴 Z" in pr.get("cost_source", ""))
    det["Q2"] = dict(steps=ev.get("steps"), seeds=ev.get("seeds"), lr=ev.get("lr"))

    arms = ("sgc_damp2_M1_a20", "mamba", "mamba_lti_ch", "mamba_lti_c05")
    want = [f"{a}/{s}" for a in arms for s in (3, 4, 5)]
    g["Q3"] = all(k in res for k in want) and len(res) >= 12
    det["Q3"] = dict(n_results=len(res), missing=[k for k in want if k not in res])

    base = pa.get("sgc_damp2_M1_a20-mamba", {})
    zr1 = z.get("paired", {}).get("round1", {})
    g["Q4"] = (abs(base.get("diff", 9) - 0.023587850671312357) < 1e-12
               and base.get("ci95", [0, 0])[0] > 0
               and bool(zr1) and abs(zr1.get("diff", 9) - base["diff"]) < 1e-12)
    det["Q4"] = dict(local=base, axis_Z_R1=zr1)

    p_ch = pa.get("sgc_damp2_M1_a20-mamba_lti_ch", {})
    p_c05 = pa.get("sgc_damp2_M1_a20-mamba_lti_c05", {})
    g["Q5"] = (p_ch.get("ci95", [0, 1])[1] < 0 and p_ch.get("wins", 0) > 54
               and p_c05.get("ci95", [0, 1])[1] < 0 and p_c05.get("wins", 0) > 54
               and checks.get("AA1_attribution") is True)
    det["Q5"] = dict(ch=p_ch, c05=p_c05, shrink=kr.get("shrink"))

    c_m = pa.get("mamba_lti_ch-mamba", {})
    z_m = pa.get("mamba_lti_c05-mamba", {})
    between = pa.get("mamba_lti_c05-mamba_lti_ch", {})
    g["Q6"] = (c_m.get("ci95", [-1, 0])[0] > 0 and z_m.get("ci95", [-1, 0])[0] > 0
               and between.get("ci95", [1, -1])[0] < 0 < between.get("ci95", [1, -1])[1]
               and checks.get("AA2_ltv_useful") is True)
    det["Q6"] = dict(ch_minus_mamba=c_m, c05_minus_mamba=z_m, between=between)

    ps, nps = ev.get("per_step", {}), ev.get("n_params", {})
    g["Q7"] = (nps.get("mamba_lti_ch") == nps.get("mamba")
               and nps.get("mamba_lti_c05") == nps.get("mamba")
               and ps.get("mamba_lti_ch", 9) <= ps.get("mamba", 0) * 1.05
               and ps.get("mamba_lti_c05", 9) <= ps.get("mamba", 0) * 1.05
               and detm.get("dmax") == 0.0
               and checks.get("AA3_param_cost") is True
               and checks.get("AA4_determinism") is True)
    det["Q7"] = dict(per_step=ps, n_params=nps, dmax=detm.get("dmax"))

    bd = ev.get("boundaries", [])
    g["Q8"] = (all(any(k in b for b in bd) for k in
                   ("不进", "不冲抵", "不作质量宣称", "§9 不撤销"))
               and ev.get("verdict") == "LTV_ABLATION_ATTRIBUTION_CONFIRMED"
               and all(checks.values()))
    det["Q8"] = dict(boundaries=len(bd), verdict=ev.get("verdict"))

    verdict = "PASS" if all(g.values()) else "FAIL"
    d = dict(generated_by="scripts/ltv_ablation_check.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict=verdict, gates=g, detail=det,
             note="只读核验入库证据；不重跑训练、不测吞吐；归因实验不是超越宣称",
             boundaries=["自证不是质量宣称",
                         "不进 200M 主表、不与既有各台冲抵；§9 不撤销"])
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in g.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f"LTV_ABLATION_CHECK {verdict} -> {OUT}", flush=True)
    assert verdict == "PASS", (g, det)


if __name__ == "__main__":
    main()
