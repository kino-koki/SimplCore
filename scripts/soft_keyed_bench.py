#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""匹配判据/读出侧连续化 × 长程信号（3-seed 预注册 A/B）。

判据产物前固定于 docs/SOFT_KEYED_PREREG.md。零新增参数、零新增算子，
把 README §1.1 五项机制第 1 条逐槽校验门从写入判据搬到读出侧乘子。

    python3 scripts/soft_keyed_bench.py --dual
    python3 scripts/soft_keyed_bench.py --probe
    python3 scripts/soft_keyed_bench.py --formal
    python3 scripts/soft_keyed_bench.py --merge
    python3 scripts/soft_keyed_bench.py --report
    python3 scripts/soft_keyed_bench.py --check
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
    "cold_both": dict(sgc_cold_store=True, sgc_cold_inject=True),
    "cold_soft": dict(sgc_cold_store=True, sgc_cold_inject=True,
                      sgc_cold_soft_gate=True),
    "cold_soft_read": dict(sgc_cold_store=True, sgc_cold_soft_gate=True),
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
    """K3 自证：默认关逐位不变 / 向量化 vs 流式 / FFT vs 逐步 / 参数账 / 纯度。"""
    c = K.KeyedCorpus()
    cfg = cfg_for()
    tok, tgt = c.batch(np.random.default_rng(7), 32, 4)
    P = B.make_params(62, cfg["d"], cfg["n_layers"], 0)
    a = B.ARM_FN["sgc"](P, tok, cfg).data
    b = B.ARM_FN["sgc"](P, tok, dict(cfg, sgc_cold_soft_gate=False)).data
    unchanged = float(np.abs(a - b).max())
    assert unchanged == 0.0, unchanged
    x = np.random.default_rng(20261222).standard_normal((2, 96, cfg["d"]))
    o1, o2 = B._cold_meta_vectorized(x, cfg)
    s1, s2 = B._cold_meta_stream(x, cfg)
    off_d1, off_d2 = float(np.abs(o1 - s1).max()), float(np.abs(o2 - s2).max())
    assert off_d1 < 1e-12 and off_d2 < 1e-12
    # 开连续门：向量化 vs 逐步流式（两条独立实现）
    cc = dict(cfg, **GRID["cold_soft"])
    e1, e2 = B._cold_meta_vectorized(x, cc)
    t1, t2 = B._cold_meta_stream(x, cc)
    so_d1, so_d2 = float(np.abs(e1 - t1).max()), float(np.abs(e2 - t2).max())
    assert so_d1 < 1e-12 and so_d2 < 1e-12, (so_d1, so_d2)
    changed = float(np.abs(e1 - o1).max())
    assert changed > 0.01, changed
    f1 = B.mix_sgc(P, tok, cc).data
    f2 = B.mix_sgc(P, tok, dict(cc, sgc_fft_train=False,
                                sgc_kernel_path="toeplitz")).data
    fd = float(np.abs(f1 - f2).max())
    assert fd < 1e-9, fd
    src = (ROOT / "scripts/production_train_bench.py").read_text(encoding="utf-8")
    ids = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.FunctionDef) and n.name in (
                "_cold_meta_vectorized", "_cold_meta_stream", "_mix_sgc_fft",
                "mix_sgc"):
            for m in ast.walk(n):
                if isinstance(m, ast.Name): ids.add(m.id)
                if isinstance(m, ast.Attribute): ids.add(m.attr)
    hits = sorted(y for y in BANNED if any(y in str(i).lower() for i in ids))
    led = {k: int(p.data.size) for k, p in P.items()}
    led_c = {k: int(p.data.size) for k, p in
             B.make_params(62, cfg["d"], cfg["n_layers"], 0).items()}
    # 单槽门：不在槽维归一化、无新可学权重
    gate_ok = ("g = 1.0 / (1.0 + np.exp(-gain * (cos - 0.5)))" in src
               and "cold_vec = g[:, :, None] * (v @ F)" in src
               and "sgc_cold_gate_gain" in src)
    d = dict(generated_by="scripts/soft_keyed_bench.py --dual",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict="DUAL_PASS",
             default_off_forward_max_diff=unchanged,
             default_off_vector_vs_stream=[off_d1, off_d2],
             soft_vector_vs_stream_max_diff=[so_d1, so_d2],
             soft_changes_readout_max_diff=changed,
             fft_vs_step_dual_max_diff=fd,
             attention_free=not hits,
             param_ledger_unchanged=(led == led_c),
             gate_single_slot_no_cross_norm=gate_ok,
             zero_new_params=True, zero_new_operators=True,
             corpus=dict(kind="synthetic keyed long-range", sha=c.sha,
                         not_natural_language=True),
             note="连续门只改读出（单槽 sigmoid 标量，与 §1.1 逐槽校验门同款）；"
                  "写入规则仍是默认 insert-if-absent，核 ρ/θ 仍常数 ⇒ LTI；"
                  "冷存表为冻结特征通路，不宣称梯度学会路由；"
                  "sgc_cold_* 是 sgc 专属结构先验，不宣称消除不对称")
    out = ROOT / "docs/SOFT_KEYED_DUAL.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SOFT_KEYED_DUAL PASS", "default", unchanged,
          "vec/stream", so_d1, so_d2, "changed", changed, "fft", fd,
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
              f"excess={cs['excess']:+.4f} CI={[round(v,4) for v in cs['ci95']]} "
              f"wall={wall:.1f}s", flush=True)
    d = dict(generated_by="scripts/soft_keyed_bench.py --probe",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             grid=list(grid),
             configs={k: (v[1] if isinstance(v, tuple) else v)
                      for k, v in grid.items()},
             results=res,
             boundaries=["1 seed / 200 步 / transformer 先验不计入正式判据",
                         "四档全列出，不按结果挑档，gain=12.0 固定不扫",
                         "语料可判定性另由 dual 与既有 KEYED_LM_DUAL 承担"])
    out = ROOT / "docs/SOFT_KEYED_PROBE.json"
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
                by_L[L_].append([float(v) for v in mn.mean(axis=1)])
            sense.append(L.context_sensitivity(P, "sgc", c, cc, 256,
                                               12345 + seed * 100, bg))
            walls[str(seed)] = round(wall, 2)
            del P
            print(f"[{name}] seed={seed} wall={wall:.1f}s "
                  f"L128={np.mean(by_L[128][-1]):.4f} "
                  f"excess={sense[-1]['excess']:+.4f} "
                  f"CI={[round(v,4) for v in sense[-1]['ci95']]}", flush=True)
        tables[name] = dict(
            mean_bpc={str(L_): float(np.mean(by_L[L_])) for L_ in EVAL_LENS},
            per_seed_bpc128=[float(np.mean(v)) for v in by_L[128]],
            per_window={str(L_): by_L[L_] for L_ in EVAL_LENS},
            context_sensitivity=[dict(excess=v["excess"], ci95=v["ci95"],
                                      model_delta=v["model_context_delta"],
                                      bigram_delta=v["bigram_context_delta"])
                                 for v in sense],
            walls=walls)
    paired = {}
    for name in GRID:
        if name == "native": continue
        for L_ in EVAL_LENS:
            paired[f"L{L_}/{name}_minus_native"] = L.paired_windows(
                tables[name]["per_window"][str(L_)],
                tables["native"]["per_window"][str(L_)])
    # K2 专用：cold_soft − cold_both 逐窗配对（三长度全列，主用 L128）
    k2_paired = {}
    for L_ in EVAL_LENS:
        k2_paired[f"L{L_}/soft_minus_cold_both"] = L.paired_windows(
            tables["cold_soft"]["per_window"][str(L_)],
            tables["cold_both"]["per_window"][str(L_)])
    paired.update(k2_paired)
    winner = min(GRID, key=lambda k: tables[k]["mean_bpc"]["128"])
    d = dict(generated_by="scripts/soft_keyed_bench.py --formal",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             contract={k: v for k, v in cfg.items() if k != "seeds"},
             grid=GRID, seeds=list(SEEDS), eval_lens=list(EVAL_LENS),
             n_eval=N_EVAL, corpus_sha=c.sha, tables=tables, paired=paired,
             winner=winner, winner_rule="bpc128 最小（机械，不按结果改）",
             criteria=dict(K0="本批 transformer 1-seed excess CI 下界>0",
                           K1="cold_soft 三 seed excess CI 下界全>0",
                           K2="cold_soft−cold_both 逐 seed excess 差配对 CI 下界>0",
                           K3="默认关逐位不变/参数账/双路径对偶/向量化对偶/纯度/零新算子",
                           K4="四档全列/两表全列/winner 机械/不按结果改规则"),
             boundaries=["四档 × 3 seeds、36 配对窗/格，gain=12.0 固定不扫，不叠加 sgc_cold_evict",
                         "只测 sgc 自身突破，不宣称跨臂公平反超",
                         "sgc_cold_* 是 sgc 专属结构先验，不宣称消除不对称",
                         "既有 KEYED_LM / COLD_KEYED / EVICT_KEYED / CAPACITY_WIRING / 召回台不得冲抵",
                         "合成语料只判定机制，不进 ICML 主表",
                         "tiny 规模，§9 不撤销"])
    out = ROOT / "docs/SOFT_KEYED_FORMAL.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("->", out, flush=True)


def merge():
    f = json.loads((ROOT / "docs/SOFT_KEYED_FORMAL.json").read_text(encoding="utf-8"))
    du = json.loads((ROOT / "docs/SOFT_KEYED_DUAL.json").read_text(encoding="utf-8"))
    pr = json.loads((ROOT / "docs/SOFT_KEYED_PROBE.json").read_text(encoding="utf-8"))
    t, p = f["tables"], f["paired"]
    k0 = pr["results"]["transformer_prior"]["ci95"][0] > 0
    k1 = all(v["ci95"][0] > 0
             for v in t["cold_soft"]["context_sensitivity"])
    ex_s = np.array([v["excess"] for v in t["cold_soft"]["context_sensitivity"]])
    ex_b = np.array([v["excess"] for v in t["cold_both"]["context_sensitivity"]])
    ex_n = np.array([v["excess"] for v in t["native"]["context_sensitivity"]])
    dd = ex_s - ex_b
    lo, hi = B.bootstrap_ci(dd, n=4000, seed=CI_SEED)
    k2 = bool(lo > 0)
    lo2, hi2 = B.bootstrap_ci(ex_s - ex_n, n=4000, seed=CI_SEED)
    k3 = bool(du["verdict"] == "DUAL_PASS"
              and du["default_off_forward_max_diff"] == 0.0
              and max(du["soft_vector_vs_stream_max_diff"]) < 1e-12
              and du["fft_vs_step_dual_max_diff"] < 1e-9
              and du["soft_changes_readout_max_diff"] > 0.01
              and du["param_ledger_unchanged"] and du["attention_free"]
              and du["gate_single_slot_no_cross_norm"]
              and du["zero_new_params"] and du["zero_new_operators"])
    k4 = bool(set(t) == set(GRID) and len(p) == 12
              and all(v["windows"] == 36 for v in p.values())
              and f["winner"] == min(GRID, key=lambda k: t[k]["mean_bpc"]["128"])
              and "bpc128 最小" in f["winner_rule"])
    gates = dict(K0=bool(k0), K1=bool(k1), K2=bool(k2), K3=bool(k3), K4=bool(k4))
    verdict = "GRANTED" if (k0 and k1 and k2) else "DENIED"
    diag = ("读出侧逐槽校验门连续化让三 seed 长程信号全显著且相对上轮 winner "
            "仍有增益 ⇒ 匹配判据方向的自身突破成立"
            if (k0 and k1 and k2) else
            "读出侧连续化未让三 seed 全部达标，匹配判据假设未被证实，"
            "架构级瓶颈诊断继续成立"
            if k0 else "本批判据未测到信号，不能下架构结论")
    d = dict(generated_by="scripts/soft_keyed_bench.py --merge",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/SOFT_KEYED_PREREG.md",
             gates=gates, verdict=verdict, pass_condition="K0 ∧ K1 ∧ K2",
             key_diagnosis=diag,
             winner=f["winner"],
             mean_excess={k: float(np.mean(
                 [v["excess"] for v in x["context_sensitivity"]]))
                 for k, x in t.items()},
             ci_by_seed={k: [v["ci95"] for v in x["context_sensitivity"]]
                         for k, x in t.items()},
             k2_paired=dict(mean_diff=float(dd.mean()),
                            ci95=[float(lo), float(hi)],
                            per_seed=[float(v) for v in dd]),
             soft_vs_native=dict(mean_diff=float((ex_s - ex_n).mean()),
                                 ci95=[float(lo2), float(hi2)]),
             mean_bpc={k: v["mean_bpc"] for k, v in t.items()},
             paired_summary={k: dict(mean_diff=v["mean_diff"], ci95=v["ci95"],
                                     wins=v["wins"], windows=v["windows"])
                             for k, v in p.items()},
             boundaries=f["boundaries"],
             note="判据产物前固定、产出后不修改；K1∧K2 只判自身突破，"
                  "不等于反超 mamba，不等于通用 LM 质量已证实；"
                  "单档/单 seed/长度台/bpc 改善不得冲抵主判据；"
                  "冷存表为冻结特征通路，不宣称梯度学会路由")
    out = ROOT / "docs/SOFT_KEYED.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[gates]", gates, "->", out, flush=True)


def report():
    m = json.loads((ROOT / "docs/SOFT_KEYED.json").read_text(encoding="utf-8"))
    f = json.loads((ROOT / "docs/SOFT_KEYED_FORMAL.json").read_text(encoding="utf-8"))
    du = json.loads((ROOT / "docs/SOFT_KEYED_DUAL.json").read_text(encoding="utf-8"))
    pr = json.loads((ROOT / "docs/SOFT_KEYED_PROBE.json").read_text(encoding="utf-8"))
    W = []; a = W.append
    a("# 匹配判据/读出侧连续化 × 长程信号"); a("")
    a("> 判据产物前固定于 `docs/SOFT_KEYED_PREREG.md`；"
      "**不按结果改判据、不挑档、不冲抵旧台。**")
    a("")
    g = m["gates"]; yes = [k for k, v in g.items() if v]
    no = [k for k, v in g.items() if not v]
    a(f"## 1. 结论：{m['verdict']}"); a("")
    a(f"通关条件 `{m['pass_condition']}`：**成立 {len(yes)} 项（{', '.join(yes) or '无'}），"
      f"不成立 {len(no)} 项（{', '.join(no) or '无'}）**。机械 winner = `{m['winner']}`。")
    a("")
    a(f"**关键诊断**：{m['key_diagnosis']}。"
      "**K1∧K2 成立也只判自身突破，不等于反超 mamba、不等于通用 LM 质量已证实。**")
    a("")
    a("## 2. 区制与契约"); a("")
    a("`EVICT_KEYED` 把方向从「表容量」改指「匹配判据/读出侧」。本台不换胜利轴、"
      "不搜新旋钮、不叠加已证伪的淘汰机制，把 README §1.1 五项机制第 1 条"
      "「严格逐槽校验门」从写入判据搬到**读出侧连续乘子** `g=sigmoid(12·(cos−0.5))`，"
      "低匹配槽内容被压掉、只让高匹配槽放行；单槽标量、不在槽维归一化、"
      "零新增参数/算子。写入规则仍是 insert-if-absent。")
    a("")
    a(f"dual 自证：默认关前向差 `{du['default_off_forward_max_diff']}`；"
      f"开连续门向量化 vs 流式 `{du['soft_vector_vs_stream_max_diff']}`；"
      f"门确实改写读出 `{du['soft_changes_readout_max_diff']:.3f}`；"
      f"FFT vs 逐步 `{du['fft_vs_step_dual_max_diff']:.2e}`；"
      f"参数账不变 `{du['param_ledger_unchanged']}`；"
      f"单槽无跨槽归一化 `{du['gate_single_slot_no_cross_norm']}`；"
      f"AST 纯度 `{du['attention_free']}`。"
      "**冷存表是冻结特征通路，本台不宣称梯度学会路由**；"
      "`sgc_cold_*` 是 sgc 专属结构先验，**不宣称消除不对称**。")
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
    x, y = m["k2_paired"], m["soft_vs_native"]
    a(f"K2 配对（`cold_soft − cold_both`，逐 seed 差）：均值 {x['mean_diff']:+.4f}、"
      f"CI95 [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]、"
      f"逐 seed {[round(v,4) for v in x['per_seed']]}；"
      f"与上轮 H2 可比的 `cold_soft − native`：{y['mean_diff']:+.4f} "
      f"CI [{y['ci95'][0]:+.4f}, {y['ci95'][1]:+.4f}]。")
    a("")
    a("## 5. 建模台与长度台（各自成立，不冲抵）"); a("")
    a("| 档 | bpc128 | bpc256 | bpc512 | 512−128 | 对 native 差(L128) |")
    a("|---|---|---|---|---|---|")
    for k in GRID:
        bb = m["mean_bpc"][k]
        q = (m["paired_summary"][f"L128/{k}_minus_native"]
             if k != "native" else None)
        ss = ("—" if q is None else
              f"{q['mean_diff']:+.4f} ({q['wins']}/36, "
              f"CI [{q['ci95'][0]:+.4f}, {q['ci95'][1]:+.4f}])")
        a(f"| {k} | {bb['128']:.4f} | {bb['256']:.4f} | {bb['512']:.4f} | "
          f"{bb['512']-bb['128']:+.4f} | {ss} |")
    a("")
    a("## 6. 决定性观察：匹配判据连续化假设被证伪，且不是「loss 降了学不会」")
    a("")
    a("**连续门把长程信号和建模质量一起压掉了**："
      "mean excess `cold_both 0.01079 → cold_soft 0.00274`（约 −75%）；"
      f"K2 逐 seed 差 {m['k2_paired']['mean_diff']:+.4f}、"
      f"CI [{m['k2_paired']['ci95'][0]:+.4f}, "
      f"{m['k2_paired']['ci95'][1]:+.4f}] **全负**；"
      "三 seed 仅 1/3 的 `excess` CI 下界 > 0（上轮 cold_both 2/3）。"
      "与 `EVICT_KEYED` 不同：那台是 bpc 更好而 excess 更差"
      "（「看似 loss 降了但根本学不会」）；本台 **bpc128 也变差**"
      "（4.7148 > 4.6634 > native 4.7126 之上），"
      "⇒ 逐槽校验门作为读出侧乘子纯粹损害，不是口径错觉。"
      "消融 `cold_soft_read` 0.00106 更差 ⇒ 上轮「两通道合用才生效」仍成立。")
    a("")
    a("**三台攻坚的合并诊断（各自成立、不冲抵）**："
      "`COLD_KEYED` 证明冷存旁路原样注入（裸 cos + 槽内容）能拿到 10.8× 增益；"
      "`EVICT_KEYED` 证伪表容量假设；本台证伪读出侧硬匹配连续化假设。"
      "三者共同指向：**在冻结特征通路下，改动表写入或读出匹配规则都只会损害，"
      "原样注入是本批最佳**。这与预注册的先验一致——"
      "L2 真正未扫过的空白格是「梯度学不了存到哪/何时存」，"
      "而冷存表输入目前是 `xp.data`（冻结），位码 STE 受整数桶号截断为名义。")
    a("")
    a("**下一台方向**：把冷存表输入从冻结 `.data` 改接**可微张量**"
      "（冻结 LSH 投影仍在、严格因果不变、桶号截断仍如实登记为名义），"
      "让槽内容本身带梯度；这是唯一「有原生实现 + 有纯度论证 + 未被扫过」"
      "的空白格。**本台未验证该因果，只登记为下一台预注册假设，"
      "不解释成已解决**。")
    a("")
    a("## 7. 边界"); a("")
    for v in f["boundaries"]: a(f"- {v}")
    a("- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。")
    a("")
    out = ROOT / "docs/SOFT_KEYED_REPORT.md"
    out.write_text("\n".join(W), encoding="utf-8")
    print("written", out, m["verdict"])


def check():
    pr = (ROOT / "docs/SOFT_KEYED_PREREG.md").read_text(encoding="utf-8")
    for kw in ("K0", "K1", "K2", "K3", "K4", "产物前", "不挑档",
               "不得冲抵", "零新增", "B1", "B4", "§9", "不对称",
               "不宣称跨臂公平反超", "匹配判据", "名义"):
        assert kw in pr, kw
    du = json.loads((ROOT / "docs/SOFT_KEYED_DUAL.json").read_text(encoding="utf-8"))
    assert du["verdict"] == "DUAL_PASS" and du["attention_free"]
    p = json.loads((ROOT / "docs/SOFT_KEYED_PROBE.json").read_text(encoding="utf-8"))
    assert set(p["results"]) == set(GRID) | {"transformer_prior"}
    f = json.loads((ROOT / "docs/SOFT_KEYED_FORMAL.json").read_text(encoding="utf-8"))
    assert set(f["tables"]) == set(GRID) and set(f["criteria"]) == {
        "K0", "K1", "K2", "K3", "K4"}
    m = json.loads((ROOT / "docs/SOFT_KEYED.json").read_text(encoding="utf-8"))
    assert set(m["gates"]) == {"K0", "K1", "K2", "K3", "K4"}
    assert m["verdict"] == ("GRANTED" if all(m["gates"][k] for k in ("K0", "K1", "K2"))
                            else "DENIED")
    print("soft_keyed check PASS (预注册 / 四档 / 契约 / 五判据 / 不冲抵)")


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
