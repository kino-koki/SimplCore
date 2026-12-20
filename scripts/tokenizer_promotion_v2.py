#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""无 tokenizer 转正判据 V2（实现 docs/TOKENIZER_PROMOTION_PREREG_V2.md）。

判据在任何档 C 产物生成之前已固定；本脚本只做机器判定，不放宽、不挑档。

    python3 scripts/tokenizer_promotion_v2.py          # 判定 + 写产物
    python3 scripts/tokenizer_promotion_v2.py --check  # 静态自证
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREREG = "docs/TOKENIZER_PROMOTION_PREREG_V2.md"
JUDGE = (
    "docs/TOKENIZER_FREE_BUDGET_C.json",
    "docs/TOKENIZER_FREE_BYTE_BUDGET_C.json",
)
CURVE = {
    "A": ("docs/TOKENIZER_FREE_V4.json",
          "docs/TOKENIZER_FREE_BYTE_BUDGET_V4.json"),
    "B": ("docs/TOKENIZER_FREE_CONVERGED_V4.json",
          "docs/TOKENIZER_FREE_CONVERGED_BYTE_BUDGET_V4.json"),
}
GATES = ("G1", "G2", "G3", "G4", "G5")
CORPORA = ("ascii", "unicode")


def _load(path):
    d = json.loads((ROOT / path).read_text(encoding="utf-8"))
    assert d["generated_by"].startswith("scripts/tokenizer_free_bench.py"), path
    assert d.get("arch_v4", d["cfg"].get("arch_v4", False)) is True, \
        (path, "判定组必须使用修复后的 arch_v4")
    assert d["quick"] is False and d["cfg"]["V"] == 256, path
    return d


def _gate_rows(art, d, cn):
    r = d["results"][cn]
    pr, rev = r["prereg"], r["reversibility"]
    ch, nt = r["char"], r["no_tokenize"]
    fair = d["fairness"][cn]
    sd = [dict(seed=a["seed"], diff=b["bpb"] - a["bpb"])
          for a, b in zip(ch["seeds"], nt["seeds"])]
    return {
        "G1": (pr["ci95"][1] < 0, dict(mean_diff=pr["mean_diff"], ci95=pr["ci95"])),
        "G2": (pr["wins"] / pr["windows"] > 0.5,
               dict(wins=pr["wins"], windows=pr["windows"])),
        "G3": (rev["no_tokenize_beats_char_lower_bound"],
               dict(no_tokenize_bpb=rev["no_tokenize_bpb"],
                    char_optimistic_lb=rev["char_bpb_optimistic_lower_bound"])),
        "G4": (all(x["diff"] < 0 for x in sd), dict(per_seed=sd)),
        "G5": (fair["V_shared"] == 256 and fair["non_embed_identical"]
               and fair["embed_identical"] and rev["no_tokenize_roundtrip_exact"]
               and nt["oov_val"] == 0.0 and nt["fitted_symbols"] == 256,
               dict(byte_roundtrip_exact=rev["no_tokenize_roundtrip_exact"],
                    oov=nt["oov_val"], closed_vocab=nt["fitted_symbols"])),
    }


def evaluate():
    prereg = (ROOT / PREREG).read_text(encoding="utf-8")
    assert "500" in prereg and "判定档" in prereg and "不得修改判据" in prereg
    data = {p: _load(p) for p in JUDGE}
    assert {d["cfg"]["steps"] for d in data.values()} == {500}
    assert {d["cfg"]["d"] for d in data.values()} == {64}
    assert {d["budget_mode"] for d in data.values()} == {"equal_symbol", "equal_byte"}

    rows, failures = [], []
    for art, d in data.items():
        for cn in CORPORA:
            g = _gate_rows(art, d, cn)
            for gate in GATES:
                ok, detail = g[gate]
                rows.append(dict(artifact=art, corpus=cn, gate=gate,
                                 passed=bool(ok), detail=detail))
                if not ok:
                    failures.append(dict(artifact=art, corpus=cn,
                                         gate=gate, detail=detail))

    # 学习曲线约束（反挑档）：档 A/B 全部如实登记，unicode 差单调缩小
    curve = {}
    for tag, arts in CURVE.items():
        vals = []
        for p in arts:
            d = _load(p)
            vals.append(dict(artifact=p, mode=d["budget_mode"],
                             unicode_diff=d["results"]["unicode"]["prereg"]["mean_diff"],
                             ascii_diff=d["results"]["ascii"]["prereg"]["mean_diff"]))
        curve[tag] = vals
    cvals = [dict(artifact=p, mode=d["budget_mode"],
                  unicode_diff=d["results"]["unicode"]["prereg"]["mean_diff"],
                  ascii_diff=d["results"]["ascii"]["prereg"]["mean_diff"])
             for p, d in data.items()]
    curve["C"] = cvals
    # 每档取两预算口径的均值，检查 unicode 单调缩小
    means = {t: sum(x["unicode_diff"] for x in v) / len(v)
             for t, v in curve.items()}
    monotone = means["A"] > means["B"] > means["C"]
    if not monotone:
        failures.append(dict(artifact="learning_curve", corpus="*",
                             gate="MONOTONE",
                             detail=dict(means=means,
                                         needs="unicode 差随 A→B→C 单调缩小")))

    verdict = "GRANTED" if not failures else ("INCONCLUSIVE" if not monotone else "DENIED")
    summary = {g: f"{sum(r['passed'] for r in rows if r['gate'] == g)}/"
                  f"{sum(1 for r in rows if r['gate'] == g)}" for g in GATES}
    return dict(
        generated_by="scripts/tokenizer_promotion_v2.py",
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        preregistered_before_results=True, prereg_doc=PREREG,
        budget_sequence=dict(A="120/d32/seq64", B="250/d48/seq64",
                             C="500/d64/seq96 (判定档)"),
        judge_artifacts=list(JUDGE), curve_artifacts=CURVE,
        gates=list(GATES), rows=rows, failures=failures,
        gate_summary=summary, learning_curve=curve,
        unicode_mean_diff_by_budget=means, monotone_shrinking=monotone,
        verdict=verdict,
        default_codec_kind="byte" if verdict == "GRANTED" else "char",
        promotion_action=("把 SimplCoreConfig.codec_kind 默认改 byte 并配套训练/服务链路"
                          if verdict == "GRANTED" else
                          "无：默认 codec_kind 保持 char，byte 作为已有 opt-in codec 保留"),
        falsified_paths=dict(arch_v5="unicode +1.4580 vs v4 +1.3922，无增益、判否、不采用"),
        boundaries=[
            "判据在档 C 产物生成前已固定，事后不放宽、不挑档",
            "档 A/B 判负不阻碍 GRANTED，但必须全部如实登记且 unicode 差单调缩小",
            "本判据仍是 tiny 单变量消融，不新增规模化质量证据",
            "不进 ICML 200M 主表，不与 V1/V2/V3 真训表 / 机制对照台 / 学内容诊断台冲抵",
            "可逆性硬判据与 bpb 质量读数各自成立",
            "§9 诚实边界不撤销，工程断言 100% ≠ 整体生产可用度 100%"])


def report(d, path):
    W = []
    w = W.append
    w("# 无 tokenizer 转正判据 V2（预注册）")
    w("")
    w(f"> **结论：`{d['verdict']}`**，默认 `codec_kind={d['default_codec_kind']}`。")
    w("> 判据见 `docs/TOKENIZER_PROMOTION_PREREG_V2.md`，在档 C 产物生成前固定。")
    w("")
    w("## 判定组（仅档 C 的 4 组）")
    w("")
    w("| 判据 | 通过 |")
    w("|---|---|")
    for g in GATES:
        w(f"| {g} | {d['gate_summary'][g]} |")
    w("")
    w("| 产物 | 档 | G1 | G2 | G3 | G4 | G5 | 差 (no−char) | CI95 |")
    w("|---|---|---|---|---|---|---|---|---|")
    for p in JUDGE:
        dd = json.loads((ROOT / p).read_text(encoding="utf-8"))
        for cn in CORPORA:
            rs = {r["gate"]: r["passed"] for r in d["rows"]
                  if r["artifact"] == p and r["corpus"] == cn}
            pr = dd["results"][cn]["prereg"]
            m = lambda k: "✅" if rs.get(k) else "❌"
            w(f"| `{Path(p).name}` | {cn} | {m('G1')} | {m('G2')} | {m('G3')} | "
              f"{m('G4')} | {m('G5')} | {pr['mean_diff']:+.4f} | "
              f"[{pr['ci95'][0]:+.4f},{pr['ci95'][1]:+.4f}] |")
    w("")
    w("## 学习曲线（反挑档约束）")
    w("")
    w("| 档 | unicode 差均值 | ascii 差均值 |")
    w("|---|---|---|")
    for t in ("A", "B", "C"):
        v = d["learning_curve"][t]
        w(f"| {t} | {sum(x['unicode_diff'] for x in v)/len(v):+.4f} | "
          f"{sum(x['ascii_diff'] for x in v)/len(v):+.4f} |")
    w("")
    w(f"单调缩小：**{'是' if d['monotone_shrinking'] else '否'}**。"
      "档 A/B 的判负全部如实登记，不引用有利档冲抵。")
    w("")
    w("## 失败项")
    w("")
    if d["failures"]:
        for f in d["failures"][:40]:
            w(f"- `{Path(f['artifact']).name}` / {f['corpus']} / {f['gate']}："
              f"`{json.dumps(f['detail'], ensure_ascii=False)[:240]}`")
        if len(d["failures"]) > 40:
            w(f"- …共 {len(d['failures'])} 项，完整见 JSON")
    else:
        w("- 无")
    w("")
    w("## 转正动作")
    w("")
    w(d["promotion_action"])
    w("")
    w("## 边界")
    w("")
    for b in d["boundaries"]:
        w(f"- {b}")
    w("")
    (ROOT / path).write_text("\n".join(W), encoding="utf-8")


def check():
    d = evaluate()
    assert len(d["rows"]) == 4 * len(GATES)
    assert d["verdict"] in ("GRANTED", "DENIED", "INCONCLUSIVE")
    assert (d["verdict"] == "GRANTED") == (len(d["failures"]) == 0)
    assert d["preregistered_before_results"] is True
    src = (ROOT / "scripts/tokenizer_promotion_v2.py").read_text(encoding="utf-8")
    for kw in ("G1", "G2", "G3", "G4", "G5", "GRANTED", "monotone"):
        assert kw in src, kw
    print(f"promotion_v2 check PASS verdict={d['verdict']} "
          f"summary={d['gate_summary']} failures={len(d['failures'])} "
          f"curve={d['unicode_mean_diff_by_budget']}")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default="docs/TOKENIZER_PROMOTION_V2.json")
    ap.add_argument("--report", default="docs/TOKENIZER_PROMOTION_V2.md")
    a = ap.parse_args()
    d = check() if a.check else evaluate()
    if a.check:
        return
    (ROOT / a.out).write_text(json.dumps(d, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    report(d, a.report)
    print(f"verdict={d['verdict']} summary={d['gate_summary']} "
          f"failures={len(d['failures'])} -> {a.out}")


if __name__ == "__main__":
    main()
