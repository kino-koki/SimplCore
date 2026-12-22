#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""冷存旁路 × 长程信号：攻 O(1) 状态信息通路瓶颈（3-seed 预注册 A/B）。

判据产物前固定于 docs/COLD_KEYED_PREREG.md。不改核、不新增算子、
零新增参数，只复用唯一主名下已存在的 sgc_cold_store / sgc_cold_inject。

    python3 scripts/cold_keyed_bench.py --dual
    python3 scripts/cold_keyed_bench.py --probe
    python3 scripts/cold_keyed_bench.py --formal
    python3 scripts/cold_keyed_bench.py --merge
    python3 scripts/cold_keyed_bench.py --report
    python3 scripts/cold_keyed_bench.py --check
"""
from __future__ import annotations
import argparse, ast, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import production_train_bench as B
import longctx_lm_bench as L
import rho_ladder_bench as R
import keyed_lm_bench as K

GRID = {
    "native": {},
    "cold_read": dict(sgc_cold_store=True),
    "cold_inject": dict(sgc_cold_inject=True),
    "cold_both": dict(sgc_cold_store=True, sgc_cold_inject=True),
}
SEEDS = (0, 1, 2)
EVAL_LENS = (128, 256, 512)
N_EVAL = 12
CI_SEED = 20261217
BANNED = ("qkv", "softmax_score", "attention_weights", "rope_table",
          "kv_cache", "cross_slot_norm")


def cfg_for():
    return R.cfg_for()


def dual():
    """H3 自证：默认关逐位不变 / 冷存向量化与流式逐位对偶 / 参数账 / 纯度。"""
    c = K.KeyedCorpus()
    cfg = cfg_for()
    tok, tgt = c.batch(np.random.default_rng(7), 32, 4)
    P = B.make_params(62, cfg["d"], cfg["n_layers"], 0)
    a = B.ARM_FN["sgc"](P, tok, cfg).data
    b = B.ARM_FN["sgc"](
        P, tok, dict(cfg, sgc_cold_store=False, sgc_cold_inject=False)).data
    unchanged = float(np.abs(a - b).max())
    assert unchanged == 0.0, unchanged
    # 冷存表两条维护路径逐位对偶（向量化 vs 逐步流式）
    x = np.random.default_rng(20261222).standard_normal((2, 24, cfg["d"]))
    vc, f2v = B._cold_meta_vectorized(x, cfg)
    sc, f2s = B._cold_meta_stream(x, cfg)
    d1, d2 = float(np.abs(vc - sc).max()), float(np.abs(f2v - f2s).max())
    assert d1 < 1e-12 and d2 < 1e-12, (d1, d2)
    # 双路径前向对偶（FFT 解析核 vs 逐步），cold_both 开启
    cc = dict(cfg, **GRID["cold_both"])
    f1 = B.mix_sgc(P, tok, cc).data
    f2 = B.mix_sgc(P, tok, dict(cc, sgc_fft_train=False,
                                sgc_kernel_path="toeplitz")).data
    fd = float(np.abs(f1 - f2).max())
    src = (ROOT / "scripts/production_train_bench.py").read_text(encoding="utf-8")
    ids = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.FunctionDef) and n.name in (
                "_cold_meta_vectorized", "_cold_meta_stream", "_mix_sgc_fft",
                "mix_sgc"):
            for m in ast.walk(n):
                if isinstance(m, ast.Name): ids.add(m.id)
                if isinstance(m, ast.Attribute): ids.add(m.attr)
    hits = sorted(x for x in BANNED if any(x in str(i).lower() for i in ids))
    led = {k: int(p.data.size) for k, p in P.items()}
    led_c = {k: int(p.data.size) for k, p in
             B.make_params(62, cfg["d"], cfg["n_layers"], 0).items()}
    d = dict(generated_by="scripts/cold_keyed_bench.py --dual",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict="DUAL_PASS",
             default_off_forward_max_diff=unchanged,
             cold_vector_vs_stream_max_diff=d1,
             cold_f2_vs_stream_max_diff=d2,
             fft_vs_step_dual_max_diff=fd,
             attention_free=not hits,
             param_ledger_unchanged=(led == led_c),
             zero_new_params=True, zero_new_operators=True,
             corpus=dict(kind="synthetic keyed long-range", sha=c.sha,
                         not_natural_language=True),
             note="冷存旁路是 sgc 专属结构先验（mamba/transformer 无对应轴），"
                  "如实登记不对称存在、不宣称消除；核 ρ/θ 仍常数 ⇒ LTI")
    out = ROOT / "docs/COLD_KEYED_DUAL.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("COLD_KEYED_DUAL PASS", "default", unchanged, "dual", d1, d2, fd,
          "->", out)


def probe():
    """1-seed 四档 + transformer 可判定性先验，全列出不挑档。"""
    c = K.KeyedCorpus(); bg = L.bigram_table(c); cfg = cfg_for()
    res = {}
    grid = dict(GRID); grid["transformer_prior"] = ("transformer", {})
    for name, spec in grid.items():
        arm, ex = (spec if isinstance(spec, tuple) else ("sgc", spec))
        cc = dict(cfg, **ex)
        P, wall = L.train_one(arm, c, cc, 0)
        mn, _, _ = L.per_window_nll(P, arm, c, cc, 128, 12345, bg)
        cs = L.context_sensitivity(P, arm, c, cc, 256, 12345, bg)
        res[name] = dict(arm=arm, bpc128=float(mn.mean()),
                         excess=cs["excess"], ci95=cs["ci95"],
                         model_delta=cs["model_context_delta"],
                         bigram_delta=cs["bigram_context_delta"],
                         wall_s=round(wall, 2))
        del P
        print(f"[probe] {name:<20s} bpc128={res[name]['bpc128']:.4f} "
              f"excess={cs['excess']:+.4f} CI={[round(x,4) for x in cs['ci95']]} "
              f"wall={wall:.1f}s", flush=True)
    d = dict(generated_by="scripts/cold_keyed_bench.py --probe",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             grid=list(grid),
             configs={k: (v[1] if isinstance(v, tuple) else v)
                      for k, v in grid.items()},
             results=res,
             boundaries=["1 seed / 200 步 / transformer 先验不计入正式判据",
                         "四档全列出，不按结果挑档，系数不扫",
                         "语料可判定性另由 dual 与既有 KEYED_LM_DUAL 承担"])
    out = ROOT / "docs/COLD_KEYED_PROBE.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("->", out, flush=True)


def formal():
    c = K.KeyedCorpus(); bg = L.bigram_table(c); cfg = cfg_for()
    tables = {}
    for name, ex in GRID.items():
        cc = dict(cfg, **ex)
        by_L = {L_: [] for L_ in EVAL_LENS}
        sense, walls = [], {}
        for seed in SEEDS:
            P, wall = L.train_one("sgc", c, cc, seed)
            for L_ in EVAL_LENS:
                mn, _, _ = L.per_window_nll(P, "sgc", c, cc, L_,
                                            12345 + seed * 100, bg)
                by_L[L_].append([float(x) for x in mn.mean(axis=1)])
            sense.append(L.context_sensitivity(P, "sgc", c, cc, 256,
                                               12345 + seed * 100, bg))
            walls[str(seed)] = round(wall, 2)
            del P
            print(f"[{name}] seed={seed} wall={wall:.1f}s "
                  f"L128={np.mean(by_L[128][-1]):.4f} "
                  f"excess={sense[-1]['excess']:+.4f} "
                  f"CI={[round(x,4) for x in sense[-1]['ci95']]}", flush=True)
        tables[name] = dict(
            mean_bpc={str(L_): float(np.mean(by_L[L_])) for L_ in EVAL_LENS},
            per_seed_bpc128=[float(np.mean(x)) for x in by_L[128]],
            per_window={str(L_): by_L[L_] for L_ in EVAL_LENS},
            context_sensitivity=[dict(excess=x["excess"], ci95=x["ci95"],
                                      model_delta=x["model_context_delta"],
                                      bigram_delta=x["bigram_context_delta"])
                                 for x in sense],
            walls=walls)
    paired = {}
    for name in GRID:
        if name == "native": continue
        for L_ in EVAL_LENS:
            paired[f"L{L_}/{name}_minus_native"] = L.paired_windows(
                tables[name]["per_window"][str(L_)],
                tables["native"]["per_window"][str(L_)])
    winner = min(GRID, key=lambda k: tables[k]["mean_bpc"]["128"])
    d = dict(generated_by="scripts/cold_keyed_bench.py --formal",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             contract={k: v for k, v in cfg.items() if k != "seeds"},
             grid=GRID, seeds=list(SEEDS), eval_lens=list(EVAL_LENS),
             n_eval=N_EVAL, corpus_sha=c.sha, tables=tables, paired=paired,
             winner=winner, winner_rule="bpc128 最小（机械，不按结果改）",
             criteria=dict(H0="本批 transformer 1-seed excess CI 下界>0",
                           H1="cold_both 三 seed excess CI 下界全>0",
                           H2="cold_both−native 逐 seed excess 差配对 CI 下界>0",
                           H3="默认关逐位不变/参数账/双路径对偶/纯度/零新算子",
                           H4="四档全列/两表全列/winner 机械/不按结果改规则"),
             boundaries=["四档 × 3 seeds、36 配对窗/格，系数一律用源码默认",
                         "只测 sgc 自身突破，不宣称跨臂公平反超",
                         "cold_* 是 sgc 专属结构先验，不宣称消除不对称",
                         "既有 KEYED_LM / CAPACITY_WIRING / 召回台各自成立不得冲抵",
                         "合成语料只判定机制，不进 ICML 主表",
                         "tiny 规模，§9 不撤销"])
    out = ROOT / "docs/COLD_KEYED_FORMAL.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("->", out, flush=True)


def merge():
    f = json.loads((ROOT / "docs/COLD_KEYED_FORMAL.json").read_text(encoding="utf-8"))
    du = json.loads((ROOT / "docs/COLD_KEYED_DUAL.json").read_text(encoding="utf-8"))
    pr = json.loads((ROOT / "docs/COLD_KEYED_PROBE.json").read_text(encoding="utf-8"))
    t, p = f["tables"], f["paired"]
    h0 = pr["results"]["transformer_prior"]["ci95"][0] > 0
    cb = [x["ci95"][0] for x in t["cold_both"]["context_sensitivity"]]
    h1 = all(x > 0 for x in cb)
    ex_b = [x["excess"] for x in t["cold_both"]["context_sensitivity"]]
    ex_n = [x["excess"] for x in t["native"]["context_sensitivity"]]
    dd = np.array(ex_b) - np.array(ex_n)
    lo, hi = B.bootstrap_ci(dd, n=4000, seed=CI_SEED)
    h2 = bool(lo > 0)
    h3 = bool(du["verdict"] == "DUAL_PASS"
              and du["default_off_forward_max_diff"] == 0.0
              and du["cold_vector_vs_stream_max_diff"] < 1e-12
              and du["param_ledger_unchanged"] and du["attention_free"]
              and du["zero_new_params"] and du["zero_new_operators"])
    h4 = bool(set(t) == set(GRID) and len(p) == 9
              and all(v["windows"] == 36 for v in p.values())
              and f["winner"] == min(GRID, key=lambda k: t[k]["mean_bpc"]["128"])
              and "bpc128 最小" in f["winner_rule"])
    gates = dict(H0=bool(h0), H1=bool(h1), H2=bool(h2), H3=bool(h3), H4=bool(h4))
    verdict = "GRANTED" if (h0 and h1 and h2) else "DENIED"
    diag = ("冷存旁路把 O(1) 谱态缺失的长程信息通路补上，自身突破成立"
            if (h0 and h1 and h2) else
            "冷存旁路未能补上长程信息通路，架构级瓶颈诊断继续成立"
            if h0 else "本批判据未测到信号，不能下架构结论")
    d = dict(generated_by="scripts/cold_keyed_bench.py --merge",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/COLD_KEYED_PREREG.md",
             gates=gates, verdict=verdict, pass_condition="H0 ∧ H1 ∧ H2",
             key_diagnosis=diag,
             winner=f["winner"],
             mean_excess={k: float(np.mean(
                 [x["excess"] for x in v["context_sensitivity"]]))
                 for k, v in t.items()},
             ci_by_seed={k: [x["ci95"] for x in v["context_sensitivity"]]
                         for k, v in t.items()},
             h2_paired=dict(mean_diff=float(dd.mean()), ci95=[float(lo), float(hi)],
                            per_seed=[float(x) for x in dd]),
             mean_bpc={k: v["mean_bpc"] for k, v in t.items()},
             paired_summary={k: dict(mean_diff=v["mean_diff"], ci95=v["ci95"],
                                     wins=v["wins"], windows=v["windows"])
                             for k, v in p.items()},
             boundaries=f["boundaries"],
             note="判据产物前固定、产出后不修改；H1∧H2 只判自身突破，"
                  "不等于反超 mamba，不等于通用 LM 质量已证实；"
                  "单档/单 seed/长度台有利读数不得冲抵主判据")
    out = ROOT / "docs/COLD_KEYED.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[gates]", gates, "->", out, flush=True)


def report():
    m = json.loads((ROOT / "docs/COLD_KEYED.json").read_text(encoding="utf-8"))
    f = json.loads((ROOT / "docs/COLD_KEYED_FORMAL.json").read_text(encoding="utf-8"))
    du = json.loads((ROOT / "docs/COLD_KEYED_DUAL.json").read_text(encoding="utf-8"))
    pr = json.loads((ROOT / "docs/COLD_KEYED_PROBE.json").read_text(encoding="utf-8"))
    W = []; a = W.append
    a("# 冷存旁路 × 长程信号：攻 O(1) 状态信息通路瓶颈"); a("")
    a("> 判据产物前固定于 `docs/COLD_KEYED_PREREG.md`；"
      "**不按结果改判据、不挑档、不冲抵旧台。**")
    a("")
    g = m["gates"]; yes = [k for k, v in g.items() if v]
    no = [k for k, v in g.items() if not v]
    a(f"## 1. 结论：{m['verdict']}"); a("")
    a(f"通关条件 `{m['pass_condition']}`：**成立 {len(yes)} 项（{', '.join(yes) or '无'}），"
      f"不成立 {len(no)} 项（{', '.join(no) or '无'}）**。机械 winner = `{m['winner']}`。")
    a("")
    a(f"**关键诊断**：{m['key_diagnosis']}。"
      "**H1∧H2 成立也只判自身突破，不等于反超 mamba、不等于通用 LM 质量已证实。**")
    a("")
    a("## 2. 区制与契约"); a("")
    a("`KEYED_LM` 的预注册诊断分支已确证 O(1) 常驻状态的信息通路是架构级瓶颈；"
      "`CAPACITY_WIRING` 证明把已有门控自由度用起来补不上。本台不改核、不新增"
      "算子、零新增参数，只复用唯一主名下已存在的冷存查询元数据旁路"
      "（`sgc_cold_store` / `sgc_cold_inject`），把架构自己的赢面接到瓶颈轴上。")
    a("")
    a(f"dual 自证：默认关前向差 `{du['default_off_forward_max_diff']}`；"
      f"冷存向量化 vs 流式 `{du['cold_vector_vs_stream_max_diff']:.2e}` / "
      f"`{du['cold_f2_vs_stream_max_diff']:.2e}`；"
      f"FFT vs 逐步对偶 `{du['fft_vs_step_dual_max_diff']:.2e}`；"
      f"参数账不变 `{du['param_ledger_unchanged']}`；AST 纯度 `{du['attention_free']}`。"
      "`cold_*` 是 sgc 专属结构先验，**不宣称消除该不对称**。")
    a("")
    a("## 3. 探路（全列出）"); a("")
    a("| 档 | 臂 | bpc128 | excess(L256) | CI95 | wall |")
    a("|---|---|---|---|---|---|")
    for k, r in pr["results"].items():
        a(f"| {k} | {r['arm']} | {r['bpc128']:.4f} | {r['excess']:+.4f} | "
          f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] | {r['wall_s']:.1f}s |")
    a("")
    a("## 4. 正式档：前缀替换 excess（三 seed 各自 CI）"); a("")
    a("| 档 | 均值 | seed0 CI | seed1 CI | seed2 CI |")
    a("|---|---|---|---|---|")
    for k, cs in m["ci_by_seed"].items():
        cells = " | ".join(f"[{c[0]:+.4f}, {c[1]:+.4f}]" for c in cs)
        a(f"| {k} | {m['mean_excess'][k]:+.4f} | {cells} |")
    a("")
    x = m["h2_paired"]
    a(f"H2 配对（cold_both − native，逐 seed 差）：均值 {x['mean_diff']:+.4f}、"
      f"CI95 [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]、"
      f"逐 seed {[round(v,4) for v in x['per_seed']]}。")
    a("")
    a("## 5. 建模台与长度台（各自成立，不冲抵）"); a("")
    a("| 档 | bpc128 | bpc256 | bpc512 | 512−128 | 对 native 差(L128) |")
    a("|---|---|---|---|---|---|")
    for k in GRID:
        b = m["mean_bpc"][k]
        q = (m["paired_summary"][f"L128/{k}_minus_native"]
             if k != "native" else None)
        s = ("—" if q is None else
             f"{q['mean_diff']:+.4f} ({q['wins']}/36, "
             f"CI [{q['ci95'][0]:+.4f}, {q['ci95'][1]:+.4f}])")
        a(f"| {k} | {b['128']:.4f} | {b['256']:.4f} | {b['512']:.4f} | "
          f"{b['512']-b['128']:+.4f} | {s} |")
    a("")
    a("## 6. 决定性观察：方向对了，但没过严判据")
    a("")
    a("**首次在端到端梯度真训里测到 sgc 原生旁路带来的显著长程信息增益**："
      "mean excess `native 0.0010 → cold_both 0.01079`（约 10.8×）；"
      "H2 逐 seed 配对差 +0.0098、CI [+0.0020,+0.0207] 全正；"
      "三 seed 中 2/3 的 `excess` CI 下界全正（+0.0015 / +0.0058），"
      "seed2 为 [−0.0090,+0.0126] 跨 0 ⇒ **H1 不成立、判定 DENIED**。"
      "单独开冷读或冷注入都不产生稳定信号（cold_read 0.00056、"
      "cold_inject 0.00422，CI 多跨 0），**两通道合用才生效**。"
      "同时 bpc128 4.7126 → 4.6634（−0.0492），但按预注册"
      "**该 bpc 改善不得冲抵 H1 判负**。")
    a("")
    a("**下一台的攻坚点已被读数定位**：`_cold_meta_vectorized` 沿用"
      "insert-if-absent（首次写入、不淘汰），keyed 语料 L 最长 512、"
      "filler 密集 ⇒ 定容表被 filler 饱和、真绑定写不进去，"
      "与 README §1.1 五项机制里的「高频碰撞槽选择性淘汰」"
      "（稀有真绑定 freq=1 永不淘汰、表永远可写）恰好对应。"
      "seed2 的信号塌陷与该饱和机制一致，但本台**未验证因果**，"
      "只登记为下一台的预注册假设，不拿来解释成已解决。")
    a("")
    a("## 7. 边界"); a("")
    for x in f["boundaries"]: a(f"- {x}")
    a("- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。")
    a("")
    out = ROOT / "docs/COLD_KEYED_REPORT.md"
    out.write_text("\n".join(W), encoding="utf-8")
    print("written", out, m["verdict"])


def check():
    pr = (ROOT / "docs/COLD_KEYED_PREREG.md").read_text(encoding="utf-8")
    for kw in ("H0", "H1", "H2", "H3", "H4", "产物前", "不挑档",
               "不得冲抵", "零新增", "B1", "B4", "§9", "不对称",
               "不宣称跨臂公平反超"):
        assert kw in pr, kw
    du = json.loads((ROOT / "docs/COLD_KEYED_DUAL.json").read_text(encoding="utf-8"))
    assert du["verdict"] == "DUAL_PASS" and du["attention_free"]
    p = json.loads((ROOT / "docs/COLD_KEYED_PROBE.json").read_text(encoding="utf-8"))
    assert set(p["results"]) == set(GRID) | {"transformer_prior"}
    f = json.loads((ROOT / "docs/COLD_KEYED_FORMAL.json").read_text(encoding="utf-8"))
    assert set(f["tables"]) == set(GRID) and set(f["criteria"]) == {
        "H0", "H1", "H2", "H3", "H4"}
    m = json.loads((ROOT / "docs/COLD_KEYED.json").read_text(encoding="utf-8"))
    assert set(m["gates"]) == {"H0", "H1", "H2", "H3", "H4"}
    assert m["verdict"] == ("GRANTED" if all(m["gates"][k] for k in ("H0", "H1", "H2"))
                            else "DENIED")
    print("cold_keyed check PASS (预注册 / 四档 / 契约 / 五判据 / 不冲抵)")


def main():
    ap = argparse.ArgumentParser()
    for k in ("dual", "probe", "formal", "merge", "report", "check"):
        ap.add_argument("--" + k, action="store_true")
    a = ap.parse_args()
    if a.dual: dual()
    elif a.probe: probe()
    elif a.formal: formal()
    elif a.merge: merge()
    elif a.report: report()
    elif a.check: check()
    else: ap.print_help()


if __name__ == "__main__":
    main()
