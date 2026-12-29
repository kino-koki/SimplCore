#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""融合 IIR 流式解码器补丁的 7+1 门轻量自证（CI 只读复跑，秒级）。

    python3 scripts/burst_stream_check.py

  B1 证据段齐备（数学/对偶/爆压/迁移/KV 对照/结论/边界）
  B2 便宜：状态 36→20（−44%）、10240 B 对 L 常数
  B3 强：并行↔流式对偶 <1e-10、hk2 零额外状态复用成立
  B4 稳定爆流：L=65536 有限、|state| 有界、ms/token 波动 <1.35×
  B5 跨实例状态迁移 2048 token 逐位一致（<1e-12）
  B6 KV cache 对照：状态不随 L 线性增长，128→65536 比值 = 512
  B7 PASS 判定与七门齐备
  B8 边界：不作 LM 质量宣称 / 不进主表 / 不冲抵 / §9 不撤销
"""
from __future__ import annotations
import json, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "docs/BURST_STREAM.json"
OUT = ROOT / "docs/BURST_STREAM_CHECK.json"


def main():
    g, det = {}, {}
    d = json.loads(EVID.read_text(encoding="utf-8")) if EVID.is_file() else {}
    math_, dual, burst, mig, kv = (d.get("math", {}), d.get("dual", {}),
                                   d.get("burst", []), d.get("migration", {}),
                                   d.get("kv_cache_analytic", {}))
    gates = d.get("gates", {})

    g["B1"] = all(bool(d.get(k)) for k in
                  ("math", "dual", "burst", "migration",
                   "kv_cache_analytic", "achieved", "boundaries"))
    det["B1"] = dict(sections=[bool(d.get(k)) for k in
                               ("math", "dual", "burst", "migration",
                                "kv_cache_analytic", "achieved")])

    g["B2"] = (math_.get("fused_states") == 20 and math_.get("naive_states") == 36
               and dual.get("fused_bytes") == 10240 and dual.get("naive_bytes") == 18432
               and len({r["state_bytes"] for r in burst}) == 1)
    det["B2"] = dict(states=[math_.get("naive_states"), math_.get("fused_states")],
                     bytes=[dual.get("naive_bytes"), dual.get("fused_bytes")],
                     reduction_pct=math_.get("state_reduction_pct"))

    g["B3"] = (dual.get("S1_parallel_vs_stream", 9) < 1e-10
               and dual.get("S2_hk2_reuse", 9) < 1e-10
               and gates.get("S1") is True and gates.get("S2") is True)
    det["B3"] = dict(S1=dual.get("S1_parallel_vs_stream"),
                     S2=dual.get("S2_hk2_reuse"))

    ms = [r["ms_per_token"] for r in burst]
    g["B4"] = (len(burst) == 6 and burst[-1]["L"] == 65536
               and all(r["finite"] for r in burst)
               and max(r["max_state_abs"] for r in burst) < 1e3
               and max(ms) / min(ms) < 1.35)
    det["B4"] = dict(lengths=[r["L"] for r in burst],
                     ms_range=[min(ms), max(ms)],
                     max_state_abs=max(r["max_state_abs"] for r in burst))

    g["B5"] = (mig.get("blob_bytes") == 10240 and mig.get("replay_tokens") == 2048
               and mig.get("maxdiff", 9) < 1e-12)
    det["B5"] = mig

    g["B6"] = (kv.get(str(burst[-1]["L"]), 0) / kv.get(str(burst[0]["L"]), 1) == 512
               and all(kv[str(r["L"])] > r["state_bytes"] for r in burst))
    det["B6"] = dict(kv_128=kv.get("128"), kv_65536=kv.get("65536"))

    g["B7"] = d.get("verdict") == "PASS" and all(gates.get(f"S{i}") for i in range(1, 8))
    det["B7"] = gates

    bd = d.get("boundaries", [])
    g["B8"] = all(any(k in b for b in bd) for k in
                  ("不作 LM 质量宣称", "不进", "不冲抵", "§9 不撤销"))
    det["B8"] = dict(boundaries=len(bd))

    verdict = "PASS" if all(g.values()) else "FAIL"
    d = dict(generated_by="scripts/burst_stream_check.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict=verdict, gates=g, detail=det,
             note="只读核验入库证据；不训练、不测 GPU 吞吐；自证不是 LM 质量宣称",
             boundaries=["不进 200M 主表、不与既有各台冲抵；§9 不撤销"])
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in g.items(): print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f"BURST_STREAM_CHECK {verdict} -> {OUT}", flush=True)
    assert verdict == "PASS", (g, det)


if __name__ == "__main__":
    main()
