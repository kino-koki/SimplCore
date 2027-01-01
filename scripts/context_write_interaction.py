#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""写端注入符号反转归因台（2×2×2 预注册归因，真训、保证便宜）。

判据产物前固定于 docs/CONTEXT_WRITE_INTERACTION_PREREG.md。
不改机制/开关/系数、不新探测步数；只把「主台有害 vs 同算力臂改善」
的符号反转拆成 seed 集合 × 步数口径的四格对照。

    python3 scripts/context_write_interaction.py --formal
    python3 scripts/context_write_interaction.py --merge
    python3 scripts/context_write_interaction.py --report
    python3 scripts/context_write_interaction.py --check
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import context_hash_bench as CH
import context_write_bench as CW
import production_train_bench as B
import longctx_lm_bench as L

CELLS = {
    "A200": dict(seeds=(0, 1, 2), steps=200),
    "A211": dict(seeds=(0, 1, 2), steps=211),
    "B200": dict(seeds=(3, 4, 5), steps=200),
    "B211": dict(seeds=(3, 4, 5), steps=211),
}
ARMS = ("native", "ctxwrite")
CI_SEED = 20261217
L_EVAL = 128


def _one(cell, arm, seed, c, bg, cfg):
    cc = dict(cfg, steps=CELLS[cell]["steps"],
              **({"sgc_ctx_write": True} if arm == "ctxwrite" else {}))
    P, wall = L.train_one("sgc", c, cc, seed)
    mn, _, _ = L.per_window_nll(P, "sgc", c, cc, L_EVAL,
                                12345 + seed * 100, bg)
    w = [float(x) for x in mn.mean(axis=1)]
    del P
    return dict(cell=cell, arm=arm, seed=seed,
                steps=cc["steps"], bpc128=float(np.mean(w)),
                per_window=w, wall_s=round(wall, 2))


def formal():
    c = CH.corpus(); bg = L.bigram_table(c); cfg = CH.cfg_for()
    rp = ROOT / "docs/CONTEXT_WRITE_INTERACTION_RUNS.json"
    cache = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}

    def get(k, fn):
        r = cache.get(k)
        if r is None:
            r = fn(); cache[k] = r
            rp.write_text(json.dumps(cache, ensure_ascii=False, indent=2),
                          encoding="utf-8")
        return r

    runs = {}
    for cell in CELLS:
        for arm in ARMS:
            for seed in CELLS[cell]["seeds"]:
                r = get(f"{cell}/{arm}/{seed}",
                        lambda cl=cell, a=arm, s=seed:
                        _one(cl, a, s, c, bg, cfg))
                runs.setdefault(cell, {}).setdefault(arm, []).append(r)
                print(f"[{cell}/{arm}] seed={seed} steps={r['steps']} "
                      f"bpc128={r['bpc128']:.4f} wall={r['wall_s']:.1f}s",
                      flush=True)
    paired = {}
    for cell in CELLS:
        paired[cell] = L.paired_windows(
            [r["per_window"] for r in runs[cell]["ctxwrite"]],
            [r["per_window"] for r in runs[cell]["native"]])
    du = json.loads((ROOT / "docs/CONTEXT_WRITE_DUAL.json").read_text(
        encoding="utf-8"))
    bu = json.loads((ROOT / "docs/CONTEXT_WRITE_BUDGET.json").read_text(
        encoding="utf-8"))
    cfg_cheap = dict(state_bytes=du["state_bytes"],
                     wall_ratio=bu["ctxwrite_to_native_wall_ratio"],
                     steps_equal_budget=bu["steps_equal_budget"],
                     cheap_cap=bu["cheap_cap_ratio"])
    d = dict(generated_by="scripts/context_write_interaction.py --formal",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/CONTEXT_WRITE_INTERACTION_PREREG.md",
             contract={k: v for k, v in cfg.items() if k != "seeds"},
             cells=CELLS, arms=list(ARMS), ci_seed=CI_SEED,
             l_eval=L_EVAL, n_runs=sum(len(v[a]) for v in runs.values()
                                       for a in ARMS),
             corpus_sha=c.sha, runs=runs, paired=paired,
             cheap=cfg_cheap,
             criteria=dict(I0="零新增机制/开关/系数 + 步数取既有产物前固定值 + 名义 STE",
                           I1="A200 CI 下界>0（复现主台有害）",
                           I2="B211 CI 上界<0（复现同算力改善）",
                           I3="四格中 CI 上界<0 的格数 ≥3/4",
                           I4="归因机械登记（seed/步数/交互）+ 四格全列",
                           I5="24 真训全列出/不挑档/不冲抵/原三台 DENIED 不撤销/Holm"),
             boundaries=["不改机制/开关/系数、不新探测步数、不重跑扩 seeds",
                         "不重跑 UNUSED_DIRECTION（BPE 轴）",
                         "EasyCore 读数只作方法论背景、不转移",
                         "与既有全部台各自成立不得冲抵；原三台 DENIED 不撤销",
                         "I3 成立不等于 LM 表达力突破或同算力反超（W4 已 False）",
                         "tiny 规模，§9 不撤销；无 torch 未实跑 validate_imports"])
    (ROOT / "docs/CONTEXT_WRITE_INTERACTION_FORMAL.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("-> docs/CONTEXT_WRITE_INTERACTION_FORMAL.json", flush=True)


def merge():
    f = json.loads((ROOT / "docs/CONTEXT_WRITE_INTERACTION_FORMAL.json").read_text(
        encoding="utf-8"))
    du = json.loads((ROOT / "docs/CONTEXT_WRITE_DUAL.json").read_text(
        encoding="utf-8"))
    bu = json.loads((ROOT / "docs/CONTEXT_WRITE_BUDGET.json").read_text(
        encoding="utf-8"))
    pp = f["paired"]
    i0 = bool(du["verdict"] == "DUAL_PASS"
              and du["state_bytes"] == 2048
              and du["state_within_budget"]
              and du["addr_meta"]["nominal_ste"]
              and du["write_injection"]["kernel_still_lti"]
              and du["param_ledger_identical"]
              and bu["ctxwrite_to_native_wall_ratio"] <= bu["cheap_cap_ratio"]
              and CELLS["A200"]["steps"] == 200
              and {c["steps"] for c in CELLS.values()} == {200, 211}
              and f["n_runs"] == 24)
    i1 = bool(pp["A200"]["ci95"][0] > 0)
    i2 = bool(pp["B211"]["ci95"][1] < 0)
    n_improve = sum(1 for v in pp.values() if v["ci95"][1] < 0)
    i3 = bool(n_improve >= 3)
    ds = {k: v["mean_diff"] for k, v in pp.items()}
    d_seed = abs(np.mean([ds["A200"], ds["A211"]]) -
                 np.mean([ds["B200"], ds["B211"]]))
    d_step = abs(np.mean([ds["A200"], ds["B200"]]) -
                 np.mean([ds["A211"], ds["B211"]]))
    sA = np.sign(np.mean([ds["A200"], ds["A211"]]))
    sB = np.sign(np.mean([ds["B200"], ds["B211"]]))
    s2 = np.sign(np.mean([ds["A200"], ds["B200"]]))
    s211 = np.sign(np.mean([ds["A211"], ds["B211"]]))
    cross = bool(sA != sB and s2 != s211)
    if cross:
        attribution = "交互"
    elif d_seed > d_step:
        attribution = "seed 主导"
    else:
        attribution = "步数/预算主导"
    i4 = bool(set(pp) == set(CELLS) and attribution in
              ("seed 主导", "步数/预算主导", "交互"))
    src = (ROOT / "docs/CONTEXT_WRITE_INTERACTION_PREREG.md").read_text(
        encoding="utf-8")
    i5 = bool(f["n_runs"] == 24 and "不挑档" in src and "不冲抵" in src
              and "不撤销" in src and "Holm" in src
              and "不重跑扩 seeds" in src)
    gates = dict(I0=bool(i0), I1=bool(i1), I2=bool(i2),
                 I3=bool(i3), I4=bool(i4), I5=bool(i5))
    verdict = "GRANTED" if all(gates[k] for k in
                               ("I0", "I1", "I2", "I3", "I4")) else "DENIED"
    diag = ("符号反转被拆为可复现归因，且四格中至少三格显著改善 ⇒ "
            "存在公平可复现的改善区制，但仍不等于 LM 表达力突破或同算力反超"
            if all(gates[k] for k in ("I0", "I1", "I2", "I3", "I4")) else
            "符号反转归因已闭环，但不存在 ≥3/4 格可复现改善；"
            "主台 W2 判负不能由有利档冲抵"
            if (i0 and i1 and i2 and i4) else
            "归因台未同时复现两端符号，主台与同算力臂读数至少一处不可复现；"
            "不挑档、不冲抵、原三台 DENIED 不撤销")
    holm = dict(method="Holm over I1,I2,I3 (α=0.05)",
                all_three_met=bool(i1 and i2 and i3),
                note="三条主判据为 AND；CI 硬比较均成立时顺序校正全部保留；"
                     "不伪造 p 值")
    d = dict(generated_by="scripts/context_write_interaction.py --merge",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/CONTEXT_WRITE_INTERACTION_PREREG.md",
             gates=gates, verdict=verdict,
             pass_condition="I0 ∧ I1 ∧ I2 ∧ I3 ∧ I4",
             key_diagnosis=diag, holm=holm,
             attribution=attribution,
             attribution_inputs=dict(d_seed=float(d_seed),
                                     d_step=float(d_step),
                                     sign_cross=cross),
             n_improve_cells=n_improve,
             paired={k: dict(mean_diff=v["mean_diff"], ci95=v["ci95"],
                             wins=v["wins"], windows=v["windows"])
                     for k, v in pp.items()},
             mean_bpc={cl: {a: float(np.mean(
                 [r["bpc128"] for r in f["runs"][cl][a]]))
                 for a in ARMS} for cl in CELLS},
             cheap=dict(state_bytes=du["state_bytes"],
                        wall_ratio=bu["ctxwrite_to_native_wall_ratio"]),
             boundaries=f["boundaries"],
             note="判据产物前固定、产出后不修改；归因只做机械登记不写机制故事；"
                  "I3 成立不等于 LM 表达力突破或同算力反超；"
                  "原三台 DENIED 不撤销、不冲抵；EasyCore 读数不转移")
    (ROOT / "docs/CONTEXT_WRITE_INTERACTION.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[gates]", gates, "attribution", attribution,
          "-> docs/CONTEXT_WRITE_INTERACTION.json", flush=True)


def report():
    m = json.loads((ROOT / "docs/CONTEXT_WRITE_INTERACTION.json").read_text(
        encoding="utf-8"))
    f = json.loads((ROOT / "docs/CONTEXT_WRITE_INTERACTION_FORMAL.json").read_text(
        encoding="utf-8"))
    W = []; a = W.append
    a("# 符号反转归因台：写端注入 × seed 集合 × 步数口径"); a("")
    a("> 判据产物前固定于 `docs/CONTEXT_WRITE_INTERACTION_PREREG.md`；"
      "**不改机制/开关/系数、不新探测步数、不挑档、不冲抵旧台。**")
    a("")
    g = m["gates"]
    a(f"## 1. 结论：{m['verdict']}"); a("")
    a(f"通关 `{m['pass_condition']}`：**{g}**。"
      f"机械归因 = **{m['attribution']}**；"
      f"CI 上界 < 0 的格数 **{m['n_improve_cells']}/4**。")
    a("")
    a(f"**关键诊断**：{m['key_diagnosis']}。**I3 成立也只说明存在公平可复现"
      "的改善区制，不等于 LM 建模表达力突破或同算力反超"
      "（`CONTEXT_WRITE` W4 已 False）。**")
    a("")
    a("## 2. 四格全列（24 次真训）"); a("")
    a("| 格 | seeds | 步数 | native bpc128 | ctxwrite bpc128 | 配对差 | CI95 | 胜窗 |")
    a("|---|---|---|---|---|---|---|---|")
    for cl, meta in CELLS.items():
        p = m["paired"][cl]
        a(f"| {cl} | {list(meta['seeds'])} | {meta['steps']} | "
          f"{m['mean_bpc'][cl]['native']:.4f} | "
          f"{m['mean_bpc'][cl]['ctxwrite']:.4f} | "
          f"{p['mean_diff']:+.4f} | "
          f"[{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}] | "
          f"{p['wins']}/{p['windows']} |")
    a("")
    ai = m["attribution_inputs"]
    a(f"归因机械量：|d_seed| = {ai['d_seed']:.4f}、"
      f"|d_step| = {ai['d_step']:.4f}、符号交叉 = `{ai['sign_cross']}` ⇒ "
      f"登记为 **{m['attribution']}**，不写机制故事。")
    a("")
    a("## 3. 便宜与纯度（I0）"); a("")
    a(f"状态 {m['cheap']['state_bytes']} B 与 L 无关、零新增参数/算子、"
      f"参数账三臂一致、核仍 LTI、名义 STE、"
      f"每步 wall 比 {m['cheap']['wall_ratio']:.4f}（≤1.10）；"
      "步数取既有产物前固定值 200/211，**不新探测、不事后改**。")
    a("")
    a(f"Holm：{m['holm']['method']}，三条主判据全成立 = "
      f"`{m['holm']['all_three_met']}`。")
    a("")
    a("## 4. 边界"); a("")
    for v in f["boundaries"]: a(f"- {v}")
    a("- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。")
    a("")
    (ROOT / "docs/CONTEXT_WRITE_INTERACTION_REPORT.md").write_text(
        "\n".join(W), encoding="utf-8")
    print("written docs/CONTEXT_WRITE_INTERACTION_REPORT.md", m["verdict"])


def check():
    pr = (ROOT / "docs/CONTEXT_WRITE_INTERACTION_PREREG.md").read_text(
        encoding="utf-8")
    for kw in ("I0", "I1", "I2", "I3", "I4", "I5", "产物前", "不挑档",
               "不冲抵", "不撤销", "不新探测", "不重跑扩 seeds",
               "名义 STE", "Holm", "UNUSED_DIRECTION", "不转移", "归因机械"):
        assert kw in pr, kw
    f = json.loads((ROOT / "docs/CONTEXT_WRITE_INTERACTION_FORMAL.json").read_text(
        encoding="utf-8"))
    assert set(f["cells"]) == {"A200", "A211", "B200", "B211"}
    assert f["n_runs"] == 24 and f["arms"] == ["native", "ctxwrite"]
    assert set(f["criteria"]) == {"I0", "I1", "I2", "I3", "I4", "I5"}
    assert set(f["paired"]) == set(f["cells"])
    assert all(v["windows"] == 36 for v in f["paired"].values())
    for cl, v in f["runs"].items():
        assert set(v) == {"native", "ctxwrite"}
        assert len(v["native"]) == len(v["ctxwrite"]) == 3
    m = json.loads((ROOT / "docs/CONTEXT_WRITE_INTERACTION.json").read_text(
        encoding="utf-8"))
    assert set(m["gates"]) == {"I0", "I1", "I2", "I3", "I4", "I5"}
    assert m["attribution"] in ("seed 主导", "步数/预算主导", "交互")
    assert m["verdict"] == ("GRANTED" if all(m["gates"][k] for k in
                                             ("I0", "I1", "I2", "I3", "I4"))
                            else "DENIED")
    assert "不等于 LM 表达力突破" in m["note"]
    print("context_write_interaction check PASS (预注册 / 24 真训 / 四格全列 / "
          "机械归因 / 便宜 / 不冲抵)")


def main():
    ap = argparse.ArgumentParser()
    for k in ("formal", "merge", "report", "check"):
        ap.add_argument("--" + k, action="store_true")
    a = ap.parse_args()
    if a.formal: formal()
    elif a.merge: merge()
    elif a.report: report()
    elif a.check: check()
    else: ap.print_help()


if __name__ == "__main__":
    main()
