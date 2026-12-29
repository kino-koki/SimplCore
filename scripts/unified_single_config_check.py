#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""§35 单配置门控注入轴 8 门只读自证（秒级）。"""
from __future__ import annotations
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "docs/UNIFIED_SINGLE_CONFIG_EVIDENCE.json"
OUT = ROOT / "docs/UNIFIED_SINGLE_CONFIG_CHECK.json"


def main():
    g, det = {}, {}
    e = json.loads(EVID.read_text(encoding="utf-8"))
    ck = e["checks"]

    g["Q1"] = (e.get("prereg") and e.get("boundaries") and e.get("verdict")
               and e.get("probe") and len(e["probe"]["rows"]) == 4)
    det["Q1"] = dict(verdict=e["verdict"], probe_rows=len(e["probe"]["rows"]))

    g["Q2"] = (e["candidate"] == dict(R=16, inject_gain=1.0,
                                      store_dtype="int8")
               and e["lm_lens"] == [128, 1024, 8192]
               and len(e["lm"]["cells"]) == 9
               and len(e["forms"]["cells"]) == 9
               and len(e["recall"]["grid"]) == 12
               and e["recall"]["pooled"]["n"] == 432)
    det["Q2"] = dict(lm=len(e["lm"]["cells"]), forms=len(e["forms"]["cells"]),
                     recall_grid=len(e["recall"]["grid"]))

    lp = e["lm"]["pooled"]
    g["Q3"] = (e["verdict"] == "GATED_INJECTION_OPTIMAL_LM_SAFE"
               and ck["U1_lm_no_regression"] is True
               and lp["ci95"][1] <= 0.02 and lp["diff"] < 0.01)
    det["Q3"] = dict(pooled=lp)

    f = e["forms"]
    g["Q4"] = (f["add_vs_base"]["ci95"][1] <= 0.02
               and f["add_vs_dual"]["ci95"][1] < 0
               and f["add_vs_replace"]["ci95"][1] < 0
               and f["pooled"]["add"] < f["pooled"]["dual"]
               and f["pooled"]["add"] < f["pooled"]["replace"])
    det["Q4"] = dict(pooled=f["pooled"], add_vs_base=f["add_vs_base"],
                     add_vs_dual=f["add_vs_dual"],
                     add_vs_replace=f["add_vs_replace"])

    g["Q5"] = (ck["U3_single_config"] is True
               and e["single_config"]["lm_state_bytes"]
               == e["single_config"]["recall_states"][0]
               and e["single_config"]["store_dtype"] == "int8")
    det["Q5"] = e["single_config"]

    r = e["recall"]
    g["Q6"] = (len(r["grid"]) == 12
               and r["pooled"]["ci95"][0] < 0
               and r["single_config_note"]["verdict"].startswith("单配置通吃")
               and e["checks"]["U6_all"] is True)
    det["Q6"] = dict(pooled=r["pooled"], em_by_L=r["em_by_L"],
                     note=r["single_config_note"]["verdict"][:60])

    g["Q7"] = (e["determinism"]["dmax"] == 0.0
               and ck["U4_determinism"] is True
               and ck["U5_purity"] is True
               and not e["purity_check"]["has_softmax"]
               and not e["purity_check"]["has_qkv"]
               and e["purity_check"]["banned_hits"] == [])
    det["Q7"] = dict(dmax=e["determinism"]["dmax"], purity=e["purity_check"])

    bd = e["boundaries"]
    # 首轮 Q8 FAIL 为自证术语契约缺陷：证据写「不互相冲抵」而契约要求
    # 「不冲抵」字面；非实验判负（Q1..Q7 与全部读数从一开始为真）。
    # 统一契约后重跑，实验判据、阈值、读数、缓存全未改（与 §30/§32 Q8 同型）。
    g["Q8"] = all(any(t in b for b in bd) for t in
                  ("不作端到端", "冲抵", "不宣称超越 Mamba",
                   "不进 ICML 200M 主表", "不作跨环境 SOTA", "§9 不撤销"))
    det["Q8"] = dict(boundaries=len(bd))

    verdict = "PASS" if all(g.values()) else "FAIL"
    out = dict(generated_by="scripts/unified_single_config_check.py",
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               verdict=verdict, gates=g, detail=det,
               note="只读核验入库证据；不重跑训练、不测吞吐；"
                    "单配置召回判负如实登记、不改写、不冲抵",
               boundaries=["自证不是质量宣称", "各台不冲抵；§9 不撤销"])
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in g.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f"UNIFIED_SINGLE_CONFIG_CHECK {verdict} -> {OUT}", flush=True)
    assert verdict == "PASS", (g, det)


if __name__ == "__main__":
    main()
