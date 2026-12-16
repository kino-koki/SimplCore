#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""预注册对照：sgc-h 定容表 最早写入 vs 最近一次出现 覆写。

判据见同目录 PREREG.md（跑前写死）。只调用官方 X-mqar harness，
不自写训练循环；两臂唯一差异是 --hash-last-write。
"""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from simplcore.core.eval import mqar

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

SEEDS = 3
TASKS = {
    "T1": dict(pairs=4, filler=0, vocab=32, steps=120),
    "T2": dict(pairs=4, filler=0, vocab=32, steps=300),
    "T3": dict(pairs=8, filler=128, vocab=128, steps=300),
}
# 每档每臂的复现命令（冻结口径）
CMD = ("python -m simplcore.core.eval.mqar --arms sgc-h "
       "--pairs {pairs} --filler {filler} --vocab {vocab} --steps {steps} "
       "--batch 32 --dim 64 --layers 2 --seeds 3 "
       "[--hash-last-write] --out <results>/<tag>_<arm>.json")


def one(tag, first_write):
    kw = dict(TASKS[tag])
    steps = kw.pop("steps")
    out = OUT / f"{tag}_{'first' if first_write else 'last'}.json"
    t0 = time.time()
    rep = mqar.run(
        ["sgc-h"], pairs=kw["pairs"], filler=kw["filler"], vocab=kw["vocab"],
        dim=64, layers=2, heads=4, steps=steps, batch=32, lr=1e-3,
        seeds=SEEDS, device="cpu", hash_first_write=first_write, out=str(out))
    return {"task": tag, "arm": "first" if first_write else "last",
            "wall_s": time.time() - t0, "report": rep}


def main():
    all_runs = []
    for tag in TASKS:
        for fw in (True, False):
            print(f"\n=== {tag} {'first-write' if fw else 'last-occurrence'} ===",
                  flush=True)
            all_runs.append(one(tag, fw))
    summary = {"protocol": "last-occurrence prereg",
               "config": {"seeds": SEEDS, "tasks": TASKS, "cmd": CMD},
               "runs": all_runs,
               "aggregate": {}}
    for tag in TASKS:
        a = {r["arm"]: r["report"]["results"]["sgc-h"] for r in all_runs
             if r["task"] == tag}
        f = [x["acc"] for x in a["first"]]
        l = [x["acc"] for x in a["last"]]
        import statistics as st
        summary["aggregate"][tag] = {
            "first": f, "last": l,
            "first_mean": sum(f) / len(f), "last_mean": sum(l) / len(l),
            "delta": [round(y - x, 6) for x, y in zip(f, l)],
            "mean_delta": sum(l) / len(l) - sum(f) / len(f),
            "first_std": st.pstdev(f), "last_std": st.pstdev(l),
            "first_wall_s": [r["wall_s"] for r in all_runs
                             if r["task"] == tag and r["arm"] == "first"],
            "last_wall_s": [r["wall_s"] for r in all_runs
                            if r["task"] == tag and r["arm"] == "last"],
        }
    # 判据（与 PREREG.md 逐条对应）
    ag = summary["aggregate"]
    g2 = all(ag[t]["mean_delta"] >= -0.05 for t in TASKS)
    g3 = (sum(ag[t]["mean_delta"] >= 0.02 for t in TASKS) >= 2
          and all(min(ag[t]["delta"]) >= -0.20 for t in TASKS))
    summary["gates"] = {"G2_not_killed": g2, "G3_adopt": g3}
    summary["verdict"] = ("adopt last-write default" if (g2 and g3)
                          else "default unchanged (comparison registered)")
    with open(OUT / "aggregate.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=1)
    print("\n=== AGGREGATE ===")
    for t, v in ag.items():
        print(f"  {t}: first={v['first_mean']:.4f} last={v['last_mean']:.4f} "
              f"delta={v['mean_delta']:+.4f} per-seed={v['delta']}")
    print("  G2", g2, "G3", g3, "->", summary["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
