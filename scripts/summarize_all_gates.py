# -*- coding: utf-8 -*-
"""汇总等预算对照报告为一张「是否优于 attention」矩阵。

用法：
    python scripts/summarize_all_gates.py runs/*.json

只读报告、不改任何数字；输出可直接贴进 docs/ALL_GATES_UNIFIED.md 的结果矩阵。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def one(p: Path) -> dict:
    d = json.loads(p.read_text(encoding="utf-8"))
    agg = d.get("aggregate") or {}
    g = d.get("gates") or {}
    runs = d.get("runs") or []
    if agg:
        diff = agg.get("mean_logloss_diff_sc_minus_baseline")
        ci = agg.get("ci95_logloss_diff")
        ratio = agg.get("mean_ppl_ratio_sc_over_baseline")
        seeds = d.get("seeds")
        paired = [(r.get("seed"), (r.get("paired") or {}).get("sc_wins"),
                   (r.get("paired") or {}).get("ts_wins")) for r in runs]
    else:
        pr = d.get("paired") or {}
        diff = pr.get("mean_loss_diff_sc_minus_baseline")
        ci = pr.get("ci95_diff")
        ratio = pr.get("ppl_ratio_sc_over_baseline")
        seeds = [d.get("seed")]
        paired = [(d.get("seed"), pr.get("sc_wins"), pr.get("ts_wins"))]
    heldout = g.get("X-heldout-ppl", {})
    real = (d.get("data") or {}).get("real_corpus")
    gates_pass = all(v.get("passed", False) for v in g.values() if isinstance(v, dict))
    honest = (d.get("honesty") or {}).get("unqualified_claim_permitted", False)
    direction = (ci is not None and len(ci) == 2 and ci[1] < 0)
    return {
        "file": p.name, "seeds": seeds, "diff": diff, "ci": ci, "ratio": ratio,
        "gates_pass": gates_pass, "heldout_pass": heldout.get("passed"),
        "real": real, "honest": honest, "direction": direction,
        "paired": paired,
        "param_dev": ((d.get("param_alignment") or {}).get("deviation")
                      if not runs else (runs[0].get("param_alignment") or {}).get("deviation")),
        "val_windows": (d.get("data") or {}).get("validation_windows"),
    }


def fmt(v, n=4):
    return "—" if v is None else (f"{v:.{n}f}" if isinstance(v, float) else str(v))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+")
    a = ap.parse_args()
    rows = [one(Path(p)) for p in a.reports]
    print("| 报告 | diff | CI95 | ppl比 | 五闸门 | X-heldout | real | unqualified | 方向 | 逐窗 (sc:ts) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        pw = " / ".join(f"{x[1]}:{x[2]}" for x in r["paired"] if x[1] is not None)
        ci = f"[{fmt(r['ci'][0])}, {fmt(r['ci'][1])}]" if r["ci"] else "—"
        print(f"| `{r['file']}` | {fmt(r['diff'])} | {ci} | {fmt(r['ratio'])} "
              f"| {'PASS' if r['gates_pass'] else 'FAIL'} "
              f"| {'PASS' if r['heldout_pass'] else 'FAIL'} "
              f"| {r['real']} | {r['honest']} "
              f"| {'优于' if r['direction'] else '未优于'} | {pw or '—'} |")
    print()
    for r in rows:
        print(f"# {r['file']}: seeds={r['seeds']} param_dev={fmt(r['param_dev'], 6)} "
              f"val_windows={r['val_windows']}")


if __name__ == "__main__":
    main()
