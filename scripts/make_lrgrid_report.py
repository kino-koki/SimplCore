#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""共同 lr 网格汇总：把所有档位如实列出，不挑档、不与主表冲抵。

    python3 scripts/make_lrgrid_report.py \
      --inputs /tmp/grid_lr0.001.json docs/PRODUCTION_TRAIN_RESULTS.json /tmp/grid_lr0.006.json \
      --out docs/PRODUCTION_TRAIN_LRGRID.json --md docs/PRODUCTION_TRAIN_LRGRID.md
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", default="docs/PRODUCTION_TRAIN_LRGRID.json")
    ap.add_argument("--md", default="docs/PRODUCTION_TRAIN_LRGRID.md")
    ap.add_argument("--extra", default=None, help="可选追加段落（Markdown 文件）")
    a = ap.parse_args()
    rows = []
    for f in a.inputs:
        p = Path(f)
        d = json.loads((ROOT / p if not p.is_absolute() else p).read_text(encoding="utf-8"))
        cfg, ev, m = d["meta"]["cfg"], d["eval"], d["meta"]
        assert m["order"] == ["sgc", "mamba", "transformer"]
        leds = {k: m["param_ledger"][k]["non_embed"] for k in m["param_ledger"]}
        assert len(set(leds.values())) == 1
        rec = dict(lr=cfg["lr"], steps=cfg["steps"], seeds=list(cfg["seeds"]),
                   non_embed=leds["sgc"], corpus=m["corpus"],
                   mean_bpc={k: ev["mean_bpc_"+k] for k in ("sgc", "mamba", "transformer")})
        for arm in ("mamba", "transformer"):
            e = ev["sgc_vs_"+arm]
            rec["sgc_vs_"+arm] = dict(diff=e["mean_diff_bpc"], ci=e["ci95"],
                                       sgc_better_windows=e["sgc_wins"],
                                       n_windows=e["n_windows"],
                                       verdict=("sgc_better" if e["ci95"][1] < 0 else
                                                "mamba_or_ref_better" if e["ci95"][0] > 0 else
                                                "not_significant"))
        rows.append(rec)
    rows.sort(key=lambda r: r["lr"])
    L = [r["lr"] for r in rows]
    assert len(set(L)) == len(L), "lr 档位重复"
    # 判读：跨档是否一致（不挑档）
    vm = [r["sgc_vs_mamba"]["verdict"] for r in rows]
    vt = [r["sgc_vs_transformer"]["verdict"] for r in rows]
    out = dict(protocol="共同 lr 网格（三臂同 lr / 同 seed / 同数据 / 同优化器 / 串联）",
               lrs=L, rows=rows,
               consistent_vs_mamba=len(set(vm)) == 1,
               consistent_vs_transformer=len(set(vt)) == 1,
               verdicts_vs_mamba=vm, verdicts_vs_transformer=vt,
               note="全部档位如实列出，不得挑档报；不与主表或机制对照台冲抵")
    (ROOT / a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 共同 lr 网格（公平性加强，2026-12-17）", "",
             "> **全部档位如实列出，不得挑档报。** 三臂在每一档共用同一个 lr、"
             "同一 seed 初始化、同一语料划分、同一 Adam/warmup/cosine、同串联顺序"
             "（sgc → mamba → transformer）。网格只改变共同 lr 这一个变量。", "",
             "| 共同 lr | sgc bpc | mamba bpc | transformer bpc | sgc−mamba (95% CI) | sgc−transformer (95% CI) |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        a1, a2 = r["sgc_vs_mamba"], r["sgc_vs_transformer"]
        lines.append(f"| {r['lr']:.0e} | {r['mean_bpc']['sgc']:.4f} | "
                     f"{r['mean_bpc']['mamba']:.4f} | {r['mean_bpc']['transformer']:.4f} | "
                     f"{a1['diff']:+.4f} [{a1['ci'][0]:+.4f}, {a1['ci'][1]:+.4f}] | "
                     f"{a2['diff']:+.4f} [{a2['ci'][0]:+.4f}, {a2['ci'][1]:+.4f}] |")
    lines += ["", "## 判读", "",
              f"- vs transformer：{', '.join(vt)}（跨档一致：{out['consistent_vs_transformer']}）",
              f"- vs mamba：{', '.join(vm)}（跨档一致：{out['consistent_vs_mamba']}）",
              ""]
    if not out["consistent_vs_mamba"]:
        lines.append("**mamba 轴的结论随共同 lr 变化 ⇒ 属 lr 依赖，不得宣称"
                     "「端到端真训下全面超越 mamba」；也不得只引用有利档位。**")
        lines.append("")
    lines += ["## 边界", "",
              f"- 每档 {rows[0]['steps']} 步 × {len(rows[0]['seeds'])} seeds、"
              f"non-embed {rows[0]['non_embed']} 参数，仍是 tiny 规模，不是 350m/1b/3b 真训。",
              "- 网格是**共同 lr**（不是给任何单臂单独调参）；lr 之外的所有变量与"
              "`docs/PRODUCTION_TRAIN_REPORT.md` 主表逐位相同。",
              "- 与冻结混合器机制对照台、联想召回台各自成立，不得互相冲抵；§9 不撤销。", ""]
    if a.extra:
        ep = Path(a.extra)
        lines += ["", (ROOT / ep if not ep.is_absolute() else ep).read_text(
            encoding="utf-8").strip(), ""]
    (ROOT / a.md).write_text("\n".join(lines), encoding="utf-8")
    print("written", a.out, a.md)
    print("verdicts mamba", vm, "transformer", vt)


if __name__ == "__main__": main()
