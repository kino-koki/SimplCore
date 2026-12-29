#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""并发流式服务回路证据的 8 门轻量自证（CI 只读复跑，秒级）。

    python3 scripts/concurrent_serving_check.py

  Y1 证据段齐备（判据/对偶/并发/吞吐/长爆流/迁移/KV 对照/结论/边界）
  Y2 R1 通路等价 <1e-10（LTI/LTV 双模式）
  Y3 R2 并发无交叉污染 <1e-12（状态+logits）
  Y4 R3 向量化爆流：B=1→64 每会话每 token 成本下降 ≥5×
  Y5 R4 长爆流 64×4096 状态恒定、finite、吞吐稳定
  Y6 R5 热迁移 512 token 逐位一致；blob 10240/4096 B
  Y7 R6 KV cache 线性对照；7 门全 PASS、两轮并列登记判据原样未改
  Y8 边界：不作 LM 质量宣称 / 不进主表 / 不冲抵 / §9 不撤销
"""
from __future__ import annotations
import json, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "docs/CONCURRENT_SERVING.json"
OUT = ROOT / "docs/CONCURRENT_SERVING_CHECK.json"


def main():
    g, det = {}, {}
    d = json.loads(EVID.read_text(encoding="utf-8")) if EVID.is_file() else {}
    r1, r2 = d.get("r1_dual", {}), d.get("r2_no_cross_talk", {})
    rows, first = d.get("throughput", []), d.get("throughput_first_pass_no_warmup", [])
    lb, mig, kv = d.get("long_burst", {}), d.get("migration", {}), d.get("kv_cache_analytic", {})
    gates = d.get("gates", {})

    g["Y1"] = all(bool(d.get(k)) for k in
                  ("prereg", "r1_dual", "r2_no_cross_talk", "throughput",
                   "long_burst", "migration", "kv_cache_analytic", "achieved",
                   "boundaries", "concurrency"))
    det["Y1"] = dict(sections=[bool(d.get(k)) for k in
                               ("prereg", "r1_dual", "throughput", "long_burst",
                                "migration", "kv_cache_analytic", "achieved")])

    g["Y2"] = len(r1) == 2 and max(r1.values()) < 1e-10
    det["Y2"] = r1

    g["Y3"] = len(r2) == 2 and max(r2.values()) < 1e-12
    det["Y3"] = r2

    cost = {m: [r["ms_per_token_per_session"] for r in rows if r["mode"] == m]
            for m in ("lti", "ltv")}
    ratios = {m: cost[m][0] / cost[m][-1] for m in cost}
    g["Y4"] = (len(rows) == 8 and d.get("concurrency") == [1, 8, 32, 64]
               and all(v >= 5.0 for v in ratios.values())
               and all(cost[m][-1] <= cost[m][0] * 1.05 for m in cost))
    det["Y4"] = dict(ratios=ratios, lti=cost.get("lti"), ltv=cost.get("ltv"))

    li, lv = lb.get("lti", {}), lb.get("ltv", {})
    g["Y5"] = (li.get("B") == 64 and li.get("T") == 4096
               and li.get("finite") and lv.get("finite")
               and li.get("state_bytes") == li.get("state_bytes_end")
               and lv.get("state_bytes") == lv.get("state_bytes_end")
               and li.get("max_logit", 9e9) < 1e3
               and li.get("ms_per_token", 9) < 0.3)
    det["Y5"] = dict(lti_ms=li.get("ms_per_token"), ltv_ms=lv.get("ms_per_token"),
                     state=[li.get("state_bytes"), lv.get("state_bytes")])

    g["Y6"] = (len(mig) == 2 and all(v["worst"] < 1e-12 for v in mig.values())
               and mig["lti"]["blob_bytes"] == 10240
               and mig["ltv"]["blob_bytes"] == 4096
               and all(v["replay_tokens"] == 512 for v in mig.values()))
    det["Y6"] = {k: v["worst"] for k, v in mig.items()}

    g["Y7"] = (kv.get("65536", 0) // kv.get("128", 1) == 512
               and all(kv[str(L)] > li.get("state_bytes", 0) for L in kv)
               and d.get("verdict") == "PASS"
               and all(gates.get(f"R{i}") for i in range(1, 8))
               and len(first) == 8
               and "判据原样未改" in d.get("methodology_note", "")
               and "不挑好看的档" in d.get("methodology_note", ""))
    det["Y7"] = gates

    bd = d.get("boundaries", [])
    g["Y8"] = all(any(k in b for b in bd) for k in
                  ("不作 LM 质量宣称", "不进", "不冲抵", "§9 不撤销"))
    det["Y8"] = dict(boundaries=len(bd))

    verdict = "PASS" if all(g.values()) else "FAIL"
    out = dict(generated_by="scripts/concurrent_serving_check.py",
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               verdict=verdict, gates=g, detail=det,
               note="只读核验入库证据；不训练、不测 GPU 吞吐；自证不是 LM 质量宣称",
               boundaries=["不进 200M 主表、不与既有各台冲抵；§9 不撤销"])
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in g.items(): print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f"CONCURRENT_SERVING_CHECK {verdict} -> {OUT}", flush=True)
    assert verdict == "PASS", (g, det)


if __name__ == "__main__":
    main()
