#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""条件②可学性诊断的 8 门轻量自证（CI 只读复跑，秒级）。

    python3 scripts/vardelay_check.py

判据（产物前固定）：
  V1  证据文件存在且 v1 verdict=LEARNABLE
  V2  v2 verdict=LEARNABLE_EQUAL_KERNELS 且 5 门全 True
  V3  语料诊断 L1 复跑：max_dev<0.05 / 三档偏移严格不同 / 前一 token 全 fill
  V4  等核数账本：damp2 为 M=2 实数极点，与 lti/phase 状态维可比
  V5  等核数主判据：damp2−lti CI95 下界>0 且 wins>54/108
  V6  等核数便宜：damp2 per_step ≤ lti × 1.20（记录实测比值）
  V7  修复登记：log-softmax 根因与 W1 配置/结果齐备，v1 发散读数保留
  V8  边界：不进主表/不冲抵/不作质量宣称/§9 不撤销 齐备
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import variable_delay_learnability as V

EVID = ROOT / "docs/VARDELAY_LEARNABILITY_EVIDENCE.json"
OUT = ROOT / "docs/VARDELAY_CHECK.json"


def main():
    g, det = {}, {}
    ev = json.loads(EVID.read_text(encoding="utf-8")) if EVID.is_file() else {}
    v1 = ev.get("v1", {}); v2 = ev.get("v2", {})

    g["V1"] = (v1.get("verdict") == "LEARNABLE"
               and all(v1.get("gates", {}).get(k) for k in ("L1", "L2", "L3")))
    det["V1"] = dict(verdict=v1.get("verdict"), gates=v1.get("gates"))

    gates2 = v2.get("gates", {})
    g["V2"] = (v2.get("verdict") == "LEARNABLE_EQUAL_KERNELS"
               and all(gates2.get(k) for k in ("W1", "W2", "W3", "W4", "W5")))
    det["V2"] = dict(verdict=v2.get("verdict"), gates=gates2)

    diag = V.corpus_diagnosis()
    g["V3"] = bool(diag["L1"] and diag["distinct_offsets"]
                   and diag["prev_token_is_fill_ratio"] > 0.99)
    det["V3"] = dict(max_dev=diag["max_dev_from_uniform"],
                     offsets=diag["trigger_offsets_by_marker"])

    led = v2.get("equal_kernel_ledger", {})
    g["V4"] = ("M=2" in led.get("lti", "") and "M=2" in led.get("phase", "")
               and "M=2" in led.get("damp2", "") and "M=1" in led.get("damp", ""))
    det["V4"] = dict(ledger=led)

    p = v2.get("paired", {}).get("equal_budget", {}).get("damp2-lti", {})
    g["V5"] = bool(p.get("ci95", [0])[0] > 0 and p.get("wins", 0) > 54)
    det["V5"] = p

    ratio = v2.get("damp2_vs_lti_per_step", 99)
    g["V6"] = ratio <= 1.20
    det["V6"] = dict(ratio=ratio)

    fix = v2.get("fix", {})
    issues = " ".join(v1.get("known_issues", []))
    g["V7"] = bool("log-softmax" in fix.get("change", "")
                   and fix.get("w1_result", {}).get("acc") == 1.0
                   and "发散" in issues)
    det["V7"] = dict(change=fix.get("change"),
                     w1_acc=fix.get("w1_result", {}).get("acc"))

    bd = ev.get("boundaries", [])
    g["V8"] = all(any(k in b for b in bd) for k in
                  ("不进", "不冲抵", "不作质量宣称", "§9 不撤销"))
    det["V8"] = dict(boundaries=len(bd))

    verdict = "PASS" if all(g.values()) else "FAIL"
    d = dict(generated_by="scripts/vardelay_check.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict=verdict, gates=g, detail=det,
             note="只读复跑语料诊断 + 核验入库证据；不重跑训练、不测吞吐",
             boundaries=["可学性诊断自证，不是 LM 质量宣称",
                         "不进 ICML 200M 主表、不与既有各台冲抵；§9 不撤销"])
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in g.items(): print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f"VARDELAY_CHECK {verdict} -> {OUT}", flush=True)
    assert verdict == "PASS", (g, det)


if __name__ == "__main__":
    main()
