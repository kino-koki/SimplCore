#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 X/Y 最终对齐证据的 8 门轻量自证（CI 只读复跑，秒级）。

    python3 scripts/final_aligned_check.py

  N1 证据文件存在且轴 X/轴 Y/结论三段齐备
  N2 轴 X 空白来自代码审查、独立门判负保留（X1=False）
  N3 轴 Y 成本对齐修复：入库成本比、1096 步、不做进程内校准
  N4 主判据 Y1=False，最终差距 CI 下界 > 0、43/108
  N5 可稳定复现 Y2：两独立进程 dmax=0.0 逐位一致
  N6 成本真对齐 Y3：wall_ratio 0.935、每步 0.690×；同构 LR 档全列
  N7 累计收窄 96.7% 与轴收敛登记、不冲抵
  N8 边界：不进主表/不冲抵/不作质量宣称/§9 不撤销 齐备
"""
from __future__ import annotations
import json, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "docs/FINAL_ALIGNED_EVIDENCE.json"
OUT = ROOT / "docs/FINAL_ALIGNED_CHECK.json"


def main():
    g, det = {}, {}
    ev = json.loads(EVID.read_text(encoding="utf-8")) if EVID.is_file() else {}
    X, Y = ev.get("axis_X", {}), ev.get("axis_Y", {})
    hc = ev.get("honest_conclusion", {})
    gates = Y.get("gates", {})

    g["N1"] = bool(X and Y and hc and ev.get("topic"))
    det["N1"] = dict(sections=[bool(x) for x in (X, Y, hc)])

    g["N2"] = ("共享同一个 z" in X.get("finding", "")
               and "从未实现" in X.get("finding", "")
               and X.get("gates", {}).get("X1") is False
               and "不上 3 seeds" in X.get("verdict", ""))
    det["N2"] = dict(best=X.get("best"), delta=X.get("delta_vs_mamba"))

    fix = Y.get("fix", "")
    g["N3"] = ("0.738452404512171" in fix and "1096" in fix
               and "不做进程内成本校准" in fix
               and Y.get("steps", {}).get("sgc_damp2_M1_a20") == 1096
               and "产物前写死" in Y.get("prereg", {}).get("note", "") + fix)
    det["N3"] = dict(steps=Y.get("steps"), cost_ratio=Y.get("cost_ratio"))

    p = Y.get("paired", {}).get("0.01/sgc_damp2_M1_a20-mamba", {})
    g["N4"] = (gates.get("Y1") is False and p.get("ci95", [0, 0])[0] > 0
               and p.get("wins") == 43 and Y.get("verdict") == "DENIED")
    det["N4"] = p

    dm = Y.get("determinism", {})
    ra, rb = dm.get("process_A", {}), dm.get("process_B", {})
    g["N5"] = (gates.get("Y2") is True and dm.get("dmax") == 0.0
               and ra.get("bpc") == rb.get("bpc")
               and ra.get("per_window") == rb.get("per_window"))
    det["N5"] = dict(bpc=ra.get("bpc"), dmax=dm.get("dmax"))

    wr, pr = Y.get("wall_ratio", 9), Y.get("per_step_ratio", 9)
    g["N6"] = (gates.get("Y3") is True and abs(wr - 1) <= 0.15 and pr <= 1.00
               and len(Y.get("lr_grid", [])) == 2
               and any(k.startswith("0.015/") for k in Y.get("paired", {})))
    det["N6"] = dict(wall_ratio=wr, per_step_ratio=pr, lr=Y.get("lr_grid"))

    cum = hc.get("cumulative", {})
    g["N7"] = (abs(cum.get("reduction_pct", 0) - 96.7) < 0.1
               and "已穷尽" in hc.get("convergence", "")
               and "不冲抵" in hc.get("main_verdict", "") + str(ev.get("boundaries", [])))
    det["N7"] = dict(chain=cum)

    bd = ev.get("boundaries", [])
    g["N8"] = all(any(k in b for b in bd) for k in
                  ("不进", "不冲抵", "不作质量宣称", "§9 不撤销"))
    det["N8"] = dict(boundaries=len(bd))

    verdict = "PASS" if all(g.values()) else "FAIL"
    d = dict(generated_by="scripts/final_aligned_check.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict=verdict, gates=g, detail=det,
             note="只读核验入库证据；不重跑训练、不测吞吐",
             boundaries=["自证不是质量宣称",
                         "不进 200M 主表、不与既有各台冲抵；§9 不撤销"])
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in g.items(): print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f"FINAL_ALIGNED_CHECK {verdict} -> {OUT}", flush=True)
    assert verdict == "PASS", (g, det)


if __name__ == "__main__":
    main()
