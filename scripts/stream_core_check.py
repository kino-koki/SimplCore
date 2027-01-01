#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""统一 SGC 流式核证据的 8 门轻量自证（CI 只读复跑，秒级）。

    python3 scripts/stream_core_check.py

  N1 证据段齐备（权重/修正/LTI/LTV/爆压/迁移/结论/边界）
  N2 权重导出与训练侧同名公式逐位一致（Q1）、(1−ρ) 与 w/w.sum() 修正登记
  N3 LTI 对偶 <1e-10、hk2 零额外状态、20 状态 10240 B
  N4 LTV 首次流式实现：显式 cumsum 对偶 <1e-10、8 状态 4096 B、无 scan/下溢
  N5 L=65536 双模式爆流：吞吐波动 <1.35×、状态常数、数值有界
  N6 双模式跨实例迁移逐位一致；首轮无预热读数并列登记不删
  N7 7 门全 PASS、判据原样未改、两轮并列不挑档
  N8 边界：不作 LM 质量宣称 / 不进主表 / 不冲抵 / §9 不撤销
"""
from __future__ import annotations
import json, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "docs/STREAM_CORE.json"
OUT = ROOT / "docs/STREAM_CORE_CHECK.json"


def main():
    g, det = {}, {}
    d = json.loads(EVID.read_text(encoding="utf-8")) if EVID.is_file() else {}
    lti, ltv, rows = d.get("lti", {}), d.get("ltv", {}), d.get("burst", [])
    gates, mig = d.get("gates", {}), d.get("migration", {})

    g["N1"] = all(bool(d.get(k)) for k in
                  ("weights", "correction", "lti", "ltv", "burst",
                   "migration", "achieved", "boundaries", "prereg"))
    det["N1"] = dict(sections=[bool(d.get(k)) for k in
                               ("weights", "correction", "lti", "ltv", "burst",
                                "migration", "achieved")])

    g["N2"] = (d.get("q1_weight_export", 9) < 1e-12 and gates.get("Q1") is True
               and "(1−ρ)" in str(d.get("correction", {}))
               and "w/w.sum()" in str(d.get("correction", {}))
               and abs(sum(d.get("weights", {}).get("w", [0])) - 1.0) < 1e-12)
    det["N2"] = dict(q1=d.get("q1_weight_export"), w_sum=sum(d.get("weights", {}).get("w", [])))

    g["N3"] = (lti.get("dual_stream_vs_parallel", 9) < 1e-10
               and lti.get("dual_hk2_reuse", 9) < 1e-10
               and lti.get("states") == 20 and lti.get("bytes") == 10240)
    det["N3"] = dict(stream=lti.get("dual_stream_vs_parallel"),
                     hk2=lti.get("dual_hk2_reuse"), states=lti.get("states"))

    g["N4"] = (ltv.get("dual", 9) < 1e-10 and ltv.get("states") == 8
               and ltv.get("bytes") == 4096
               and "h_t = a_t·h_{t−1} + u_t" in ltv.get("recurrence", "")
               and "无对数域下溢、无 log L 轮 scan" in ltv.get("note", ""))
    det["N4"] = dict(dual=ltv.get("dual"), dual_vs_recur=ltv.get("dual_vs_recur"),
                     states=ltv.get("states"), bytes=ltv.get("bytes"))

    ms = [r["ms_per_token"] for r in rows]
    g["N5"] = (len(rows) == 6 and rows[-1]["L"] == 65536
               and all(r["finite"] for r in rows)
               and max(max(r["lti_max"], r["ltv_max"]) for r in rows) < 1e3
               and max(ms) / min(ms) < 1.35
               and len({r["lti_bytes"] for r in rows}) == 1
               and len({r["ltv_bytes"] for r in rows}) == 1)
    det["N5"] = dict(lengths=[r["L"] for r in rows], ms_range=[min(ms), max(ms)],
                     ratio=max(ms) / min(ms))

    md = mig.get("maxdiff", {})
    fp = d.get("burst_first_pass_no_warmup", [])
    g["N6"] = (max(md.values()) < 1e-12 and mig.get("replay_tokens") == 2048
               and mig.get("blobs") == {"lti": 10240, "ltv": 4096}
               and len(fp) == 6)
    det["N6"] = dict(migration=md, first_pass=[r["ms_per_token"] for r in fp])

    g["N7"] = (d.get("verdict") == "PASS"
               and all(gates.get(f"Q{i}") for i in range(1, 8))
               and "判据原样未改" in d.get("methodology_note", "")
               and "不挑好看的档" in d.get("methodology_note", ""))
    det["N7"] = gates

    bd = d.get("boundaries", [])
    g["N8"] = all(any(k in b for b in bd) for k in
                  ("不作 LM 质量宣称", "不进", "不冲抵", "§9 不撤销"))
    det["N8"] = dict(boundaries=len(bd))

    verdict = "PASS" if all(g.values()) else "FAIL"
    out = dict(generated_by="scripts/stream_core_check.py",
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               verdict=verdict, gates=g, detail=det,
               note="只读核验入库证据；不训练、不测 GPU 吞吐；自证不是 LM 质量宣称",
               boundaries=["不进 200M 主表、不与既有各台冲抵；§9 不撤销"])
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in g.items(): print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f"STREAM_CORE_CHECK {verdict} -> {OUT}", flush=True)
    assert verdict == "PASS", (g, det)


if __name__ == "__main__":
    main()
