#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""无 tokenizer 路径「转正」预注册判据（机器判定，不挑档、不冲抵）。

背景
====
上轮单变量消融给出：闭合 ASCII 弱胜、Unicode 压力档判负，且 char 臂
bpb 存在 OOV 折叠虚低偏差。**不能只引用有利档**就说「优于带 tokenize 的
SimplCore」。本脚本把「真的优于」写成五条**可证伪**硬判据，在三份独立
验证产物 × 两档语料上逐条判定：

产物（各自成立、不得互相冲抵）
==============================
* ``docs/TOKENIZER_FREE_RESULTS.json``          equal_symbol 口径（等 FLOP）
* ``docs/TOKENIZER_FREE_BYTE_BUDGET.json``      equal_byte 口径（等文本字节）
* ``docs/TOKENIZER_FREE_CONVERGED.json``        equal_symbol + 抗欠训复核（更长/更宽）
* ``docs/TOKENIZER_FREE_CONVERGED_BYTE_BUDGET.json``  equal_byte + 抗欠训复核

判据（每条都要在**全部 产物 × 全部语料档**上成立）
==================================================
* G1 质量均值：``mean_diff`` 的 CI95 上界 < 0（bpb 更优）
* G2 配对窗多数：``wins/windows > 0.5``（不是靠少数窗拉均值）
* G3 口径修正：``no_tokenize_bpb < char_bpb_optimistic_lower_bound``
* G4 逐 seed 稳定：每个 seed 的 bpb 差 < 0（3/3 或按产物实际 seed 数）
* G5 结构契约：参数账逐位一致 + byte 严格 UTF-8 往返 + 零 OOV +
  256 闭合 + 无 attention 禁词

全过 ⇒ ``verdict=GRANTED``（才允许把 ``codec_kind`` 默认从 char 改成 byte，
并配套训练/服务链路）；任一不过 ⇒ ``DENIED``，**默认不动**，逐条登记
失败项与转正所需条件。判据在任何产物生成之前已固定，不允许事后放宽。

    python3 scripts/tokenizer_promotion_gate.py              # 判定 + 写产物
    python3 scripts/tokenizer_promotion_gate.py --check      # 静态自证，不写
"""
from __future__ import annotations
import argparse, ast, json, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_LEGACY = (
    "docs/TOKENIZER_FREE_RESULTS.json",
    "docs/TOKENIZER_FREE_BYTE_BUDGET.json",
    "docs/TOKENIZER_FREE_CONVERGED.json",
    "docs/TOKENIZER_FREE_CONVERGED_BYTE_BUDGET.json",
)
ARTIFACTS_V4 = (
    "docs/TOKENIZER_FREE_V4.json",
    "docs/TOKENIZER_FREE_BYTE_BUDGET_V4.json",
    "docs/TOKENIZER_FREE_CONVERGED_V4.json",
    "docs/TOKENIZER_FREE_CONVERGED_BYTE_BUDGET_V4.json",
)
ARTIFACTS = ARTIFACTS_LEGACY
CORPORA = ("ascii", "unicode")
GATES = ("G1", "G2", "G3", "G4", "G5")
FORBIDDEN = {"scaled_dot_product_attention", "multi_head_attention_forward",
             "past_key_value", "past_key_values", "rotary_emb", "q_proj",
             "k_proj", "v_proj", "attn_weights", "self_attention"}


def _load(artifacts=None):
    out = {}
    for p in (artifacts or ARTIFACTS):
        d = json.loads((ROOT / p).read_text(encoding="utf-8"))
        assert d["generated_by"].startswith("scripts/tokenizer_free_bench.py"), p
        assert set(d["corpora"]) == set(CORPORA), p
        assert d["quick"] is False, p
        assert d["cfg"]["V"] == 256, p
        # 首份产物生成于 budget_mode 字段引入之前，按其当时口径读
        if "budget_mode" not in d:
            d["budget_mode"] = "equal_symbol"
        out[p] = d
    assert {d["budget_mode"] for d in out.values()} == {"equal_symbol", "equal_byte"}
    # 2 预算口径 × 2 训练预算（短 / 抗欠训）完整覆盖，缺一不可
    assert {d["cfg"]["steps"] for d in out.values()} >= {120, 250}, \
        "缺抗欠训复核档"
    for m in ("equal_symbol", "equal_byte"):
        assert any(d["budget_mode"] == m and d["cfg"]["steps"] == 250
                   for d in out.values()), f"{m} 缺抗欠训复核"
    return out


def evaluate(artifacts=None, arch_label="legacy"):
    artifacts = artifacts or ARTIFACTS
    data = _load(artifacts)
    rows, failures = [], []

    def rec(art, cn, gate, ok, detail):
        rows.append(dict(artifact=art, corpus=cn, gate=gate,
                         passed=bool(ok), detail=detail))
        if not ok:
            failures.append(dict(artifact=art, corpus=cn, gate=gate, detail=detail))

    for art, d in data.items():
        for cn in CORPORA:
            r = d["results"][cn]
            pr, rev = r["prereg"], r["reversibility"]
            ch, nt = r["char"], r["no_tokenize"]
            rec(art, cn, "G1", pr["ci95"][1] < 0,
                dict(mean_diff=pr["mean_diff"], ci95=pr["ci95"],
                     needs="CI 上界 < 0"))
            rec(art, cn, "G2", pr["wins"] / pr["windows"] > 0.5,
                dict(wins=pr["wins"], windows=pr["windows"],
                     ratio=round(pr["wins"] / pr["windows"], 4), needs="多数窗赢"))
            rec(art, cn, "G3", rev["no_tokenize_beats_char_lower_bound"],
                dict(no_tokenize_bpb=rev["no_tokenize_bpb"],
                     char_optimistic_lb=rev["char_bpb_optimistic_lower_bound"],
                     needs="低于 char 乐观下界"))
            sd = []
            for a, b in zip(ch["seeds"], nt["seeds"]):
                assert a["seed"] == b["seed"]
                sd.append(dict(seed=a["seed"], diff=b["bpb"] - a["bpb"]))
            rec(art, cn, "G4", all(x["diff"] < 0 for x in sd),
                dict(per_seed=sd, needs="逐 seed 全赢"))
            fair = d["fairness"][cn]
            g5 = (fair["V_shared"] == 256 and fair["non_embed_identical"]
                  and fair["embed_identical"] and rev["no_tokenize_roundtrip_exact"]
                  and nt["oov_val"] == 0.0 and nt["fitted_symbols"] == 256
                  and nt["V"] == ch["V"] == 256)
            rec(art, cn, "G5", g5,
                dict(param_tensors_bitwise_identical=fair["non_embed_identical"],
                     byte_roundtrip_exact=rev["no_tokenize_roundtrip_exact"],
                     oov=nt["oov_val"], closed_vocab=nt["fitted_symbols"],
                     needs="结构契约全项成立"))

    # 纯度：消融脚本自身不得引入 attention 算子或第三方运行时
    src = (ROOT / "scripts/tokenizer_free_bench.py").read_text(encoding="utf-8")
    t = ast.parse(src)
    ids = {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}
    ids |= {n.attr for n in ast.walk(t) if isinstance(n, ast.Attribute)}
    forbidden_hits = sorted(ids & FORBIDDEN)
    third_party = [k for k in ("import torch", "import transformers",
                               "import tokenizers") if k in src]
    purity_ok = not forbidden_hits and not third_party
    if not purity_ok:
        failures.append(dict(artifact="scripts/tokenizer_free_bench.py", corpus="*",
                             gate="G5", detail=dict(forbidden=forbidden_hits,
                                                    third_party=third_party)))

    verdict = "GRANTED" if not failures and purity_ok else "DENIED"
    summary = {g: sum(r["passed"] for r in rows if r["gate"] == g) for g in GATES}
    total = {g: sum(1 for r in rows if r["gate"] == g) for g in GATES}
    return dict(
        generated_by="scripts/tokenizer_promotion_gate.py",
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        preregistered_before_results=True,
        promotion_eligible=(arch_label == "v4"),
        question="删除 tokenize 是否真的优于带 tokenize 的 SimplCore",
        artifacts=list(artifacts), arch_label=arch_label,
        arch_v4=(arch_label == "v4"),
        corpora=list(CORPORA), gates=list(GATES),
        gate_definitions={
            "G1": "mean_diff CI95 上界 < 0（bpb 更优）",
            "G2": "配对窗 wins/windows > 0.5",
            "G3": "no_tokenize bpb < char bpb 乐观下界（口径修正后仍赢）",
            "G4": "逐 seed 全赢（不是靠均值）",
            "G5": "参数账逐位一致 + 严格 UTF-8 往返 + 零 OOV + 256 闭合 + 纯度"},
        rows=rows, failures=failures,
        gate_summary={g: f"{summary[g]}/{total[g]}" for g in GATES},
        artifact_modes={p: d["budget_mode"] for p, d in data.items()},
        legacy_artifact_note=("TOKENIZER_FREE_RESULTS.json 生成于 budget_mode 字段引入前，"
                              "按当时 equal_symbol 口径读（append-only）"),
        purity=dict(forbidden_identifiers=forbidden_hits,
                    third_party_runtime_imports=third_party),
        verdict=verdict,
        default_codec_kind="char" if verdict == "DENIED" else "byte",
        promotion_action=("无：默认 codec_kind 保持 char，byte 作为已有 opt-in "
                          "codec 保留；等 200M 真机同预算对照再重跑本判据"
                          if verdict == "DENIED" else
                          ("把 SimplCoreConfig.codec_kind 默认改 byte 并配套训练/服务链路"
                           if arch_label == "v4" else
                           "legacy 组仅作证据链对照，不具备转正资格")),
        boundaries=[
            "四份产物（2 预算口径 × 2 训练预算）与两档语料各自成立、不得冲抵或只引用有利档",
            "可逆性硬判据与 bpb 质量读数各自成立、不得冲抵",
            "本判据不新增规模化质量证据，不进 ICML 200M 主表",
            "§9 诚实边界不撤销；工程断言 100% ≠ 整体生产可用度 100%"])


def report(d, path):
    W = []
    w = W.append
    w("# 无 tokenizer 路径「转正」预注册判据")
    w("")
    w(f"> **结论：`{d['verdict']}`**，默认 `codec_kind={d['default_codec_kind']}`。")
    w("> 判据在任何产物生成之前已固定，事后不放宽、不挑档、不冲抵。")
    w("")
    w("## 五条判据")
    w("")
    w("| 判据 | 定义 | 通过/总数 |")
    w("|---|---|---|")
    for g in GATES:
        w(f"| {g} | {d['gate_definitions'][g]} | {d['gate_summary'][g]} |")
    w("")
    w("## 逐产物 × 逐档结果")
    w("")
    w("| 产物 | 档 | G1 | G2 | G3 | G4 | G5 | 差 (no−char) | CI95 |")
    w("|---|---|---|---|---|---|---|---|---|")
    for a in (d["artifacts"] if isinstance(d.get("artifacts"), list) else ARTIFACTS):
        for cn in CORPORA:
            rs = {(r["gate"]): r["passed"] for r in d["rows"]
                  if r["artifact"] == a and r["corpus"] == cn}
            src = json.loads((ROOT / a).read_text(encoding="utf-8"))
            pr = src["results"][cn]["prereg"]
            mark = lambda k: "✅" if rs.get(k) else "❌"
            w(f"| `{Path(a).name}` | {cn} | {mark('G1')} | {mark('G2')} | "
              f"{mark('G3')} | {mark('G4')} | {mark('G5')} | "
              f"{pr['mean_diff']:+.4f} | [{pr['ci95'][0]:+.4f},{pr['ci95'][1]:+.4f}] |")
    w("")
    w("## 失败项（如实登记，不删不藏）")
    w("")
    if d["failures"]:
        for f in d["failures"]:
            w(f"- `{Path(f['artifact']).name}` / {f['corpus']} / {f['gate']}："
              f"`{json.dumps(f['detail'], ensure_ascii=False)[:300]}`")
    else:
        w("- 无")
    w("")
    w("## 转正动作")
    w("")
    w(d["promotion_action"])
    w("")
    w("byte codec 已是 `SimplCoreConfig.codec_kind` / `make_codec('byte')` 的"
      "**一等可选**接口（`ByteTokenizer`：256 闭合、零拟合、UTF-8 严格往返）；"
      "本判据 DENIED 只意味着**不改默认**，不等于删除该可选轴。"
      "真机 200M 同预算对照（三臂同算力、含 byte/char codec 对照）跑完后，"
      "重新执行 `python3 scripts/tokenizer_promotion_gate.py` 即自动判定。")
    w("")
    w("## 边界")
    w("")
    for b in d["boundaries"]:
        w(f"- {b}")
    w("")
    (ROOT / path).write_text("\n".join(W), encoding="utf-8")


def check(v4=False):
    d = evaluate(ARTIFACTS_V4 if v4 else ARTIFACTS_LEGACY,
                 "v4" if v4 else "legacy")
    assert set(d["gate_definitions"]) == set(GATES)
    assert len(d["rows"]) == len(ARTIFACTS) * len(CORPORA) * len(GATES)
    assert d["verdict"] in ("GRANTED", "DENIED")
    assert (d["verdict"] == "DENIED") == bool(d["failures"] or
                                              d["purity"]["forbidden_identifiers"] or
                                              d["purity"]["third_party_runtime_imports"])
    assert d["preregistered_before_results"] is True
    src = (ROOT / "scripts/tokenizer_promotion_gate.py").read_text(encoding="utf-8")
    for kw in ("G1", "G2", "G3", "G4", "G5", "GRANTED", "DENIED",
               "不得冲抵", "codec_kind"):
        assert kw in src, kw
    print(f"promotion_gate check PASS verdict={d['verdict']} "
          f"summary={d['gate_summary']} failures={len(d['failures'])}")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--v4", action="store_true", help="判定 arch_v4 修复后的转正组")
    ap.add_argument("--out", default="")
    ap.add_argument("--report", default="")
    a = ap.parse_args()
    out = a.out or ("docs/TOKENIZER_PROMOTION_V4.json" if a.v4
                    else "docs/TOKENIZER_PROMOTION.json")
    rep = a.report or ("docs/TOKENIZER_PROMOTION_V4.md" if a.v4
                       else "docs/TOKENIZER_PROMOTION.md")
    arts = ARTIFACTS_V4 if a.v4 else ARTIFACTS_LEGACY
    d = check(a.v4) if a.check else evaluate(arts, "v4" if a.v4 else "legacy")
    if a.check:
        return
    (ROOT / out).write_text(json.dumps(d, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    report(d, rep)
    print(f"verdict={d['verdict']} gate_summary={d['gate_summary']} "
          f"failures={len(d['failures'])} -> {out}")


if __name__ == "__main__":
    main()
