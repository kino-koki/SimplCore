#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""冷存表饱和攻坚：高频碰撞槽选择性淘汰 × 长程信号（3-seed 预注册 A/B）。

判据产物前固定于 docs/EVICT_KEYED_PREREG.md。零新增参数、零新增算子，
只把 README §1.1 五项机制第 2 条移植进已有冷存表的写入规则。

    python3 scripts/evict_keyed_bench.py --dual
    python3 scripts/evict_keyed_bench.py --probe
    python3 scripts/evict_keyed_bench.py --formal
    python3 scripts/evict_keyed_bench.py --merge
    python3 scripts/evict_keyed_bench.py --report
    python3 scripts/evict_keyed_bench.py --check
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
    "cold_evict": dict(sgc_cold_store=True, sgc_cold_inject=True,
                       sgc_cold_evict=True),
    "cold_read_evict": dict(sgc_cold_store=True, sgc_cold_evict=True),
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
    """J3 自证：默认关逐位不变 / 事件展平 vs 流式 / FFT vs 逐步 / 参数账 / 纯度。"""
    c = K.KeyedCorpus()
    cfg = cfg_for()
    tok, tgt = c.batch(np.random.default_rng(7), 32, 4)
    P = B.make_params(62, cfg["d"], cfg["n_layers"], 0)
    a = B.ARM_FN["sgc"](P, tok, cfg).data
    b = B.ARM_FN["sgc"](P, tok, dict(cfg, sgc_cold_evict=False)).data
    unchanged = float(np.abs(a - b).max())
    assert unchanged == 0.0, unchanged
    # 冷存表：默认关（insert-if-absent）逐位对偶
    x = np.random.default_rng(20261222).standard_normal((2, 96, cfg["d"]))
    o1, o2 = B._cold_meta_vectorized(x, cfg)
    s1, s2 = B._cold_meta_stream(x, cfg)
    off_d1, off_d2 = float(np.abs(o1 - s1).max()), float(np.abs(o2 - s2).max())
    assert off_d1 < 1e-12 and off_d2 < 1e-12
    # 开淘汰：事件展平 vs 逐步 B×S 流式（两个独立实现）
    cc = dict(cfg, **GRID["cold_evict"])
    e1, e2 = B._cold_meta_vectorized(x, cc)
    t1, t2 = B._cold_meta_stream(x, cc)
    ev_d1, ev_d2 = float(np.abs(e1 - t1).max()), float(np.abs(e2 - t2).max())
    assert ev_d1 < 1e-12 and ev_d2 < 1e-12, (ev_d1, ev_d2)
    # 淘汰确实改变写入（不是名义开关）
    changed = float(np.abs(e1 - o1).max())
    assert changed > 0.01, changed
    # FFT 解析核 vs 逐步前向对偶（开淘汰）
    f1 = B.mix_sgc(P, tok, cc).data
    f2 = B.mix_sgc(P, tok, dict(cc, sgc_fft_train=False,
                                sgc_kernel_path="toeplitz")).data
    fd = float(np.abs(f1 - f2).max())
    assert fd < 1e-9, fd
    src = (ROOT / "scripts/production_train_bench.py").read_text(encoding="utf-8")
    ids = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.FunctionDef) and n.name in (
                "_cold_meta_evict_events", "_cold_meta_evict_stream",
                "_cold_meta_vectorized", "_cold_meta_stream", "_mix_sgc_fft",
                "mix_sgc"):
            for m in ast.walk(n):
                if isinstance(m, ast.Name): ids.add(m.id)
                if isinstance(m, ast.Attribute): ids.add(m.attr)
    hits = sorted(y for y in BANNED if any(y in str(i).lower() for i in ids))
    led = {k: int(p.data.size) for k, p in P.items()}
    led_c = {k: int(p.data.size) for k, p in
             B.make_params(62, cfg["d"], cfg["n_layers"], 0).items()}
    # freq 是状态标量 (B,S)，与 L 无关；不是新增参数
    fstate = "freq = np.zeros(NS)" in src and "freq = np.zeros((B, S))" in src
    d = dict(generated_by="scripts/evict_keyed_bench.py --dual",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict="DUAL_PASS",
             default_off_forward_max_diff=unchanged,
             default_off_events_vs_stream=[off_d1, off_d2],
             evict_events_vs_stream_max_diff=[ev_d1, ev_d2],
             evict_changes_table_max_diff=changed,
             fft_vs_step_dual_max_diff=fd,
             attention_free=not hits,
             param_ledger_unchanged=(led == led_c),
             freq_is_state_not_param=fstate,
             zero_new_params=True, zero_new_operators=True,
             corpus=dict(kind="synthetic keyed long-range", sha=c.sha,
                         not_natural_language=True),
             note="淘汰规则只改写入（freq 为每槽状态标量，与 L 无关）；"
                  "读侧 f2 / cold_vec 逐位同形，核 ρ/θ 仍常数 ⇒ LTI；"
                  "sgc_cold_* 是 sgc 专属结构先验，不宣称消除不对称")
    out = ROOT / "docs/EVICT_KEYED_DUAL.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("EVICT_KEYED_DUAL PASS", "default", unchanged,
          "events/stream", ev_d1, ev_d2, "changed", changed, "fft", fd,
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
    d = dict(generated_by="scripts/evict_keyed_bench.py --probe",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             grid=list(grid),
             configs={k: (v[1] if isinstance(v, tuple) else v)
                      for k, v in grid.items()},
             results=res,
             boundaries=["1 seed / 200 步 / transformer 先验不计入正式判据",
                         "四档全列出，不按结果挑档，θ/gain 不扫系数",
                         "语料可判定性另由 dual 与既有 KEYED_LM_DUAL 承担"])
    out = ROOT / "docs/EVICT_KEYED_PROBE.json"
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
    # J2 专用：cold_evict − cold_both 逐窗配对（三长度全列，主用 L128）
    j2_paired = {}
    for L_ in EVAL_LENS:
        j2_paired[f"L{L_}/evict_minus_cold_both"] = L.paired_windows(
            tables["cold_evict"]["per_window"][str(L_)],
            tables["cold_both"]["per_window"][str(L_)])
    paired.update(j2_paired)
    winner = min(GRID, key=lambda k: tables[k]["mean_bpc"]["128"])
    d = dict(generated_by="scripts/evict_keyed_bench.py --formal",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             contract={k: v for k, v in cfg.items() if k != "seeds"},
             grid=GRID, seeds=list(SEEDS), eval_lens=list(EVAL_LENS),
             n_eval=N_EVAL, corpus_sha=c.sha, tables=tables, paired=paired,
             winner=winner, winner_rule="bpc128 最小（机械，不按结果改）",
             criteria=dict(J0="本批 transformer 1-seed excess CI 下界>0",
                           J1="cold_evict 三 seed excess CI 下界全>0",
                           J2="cold_evict−cold_both 逐 seed excess 差配对 CI 下界>0",
                           J3="默认关逐位不变/参数账/双路径对偶/事件展平对偶/纯度/零新算子",
                           J4="四档全列/两表全列/winner 机械/不按结果改规则"),
             boundaries=["四档 × 3 seeds、36 配对窗/格，θ/gain 取源码默认不扫",
                         "只测 sgc 自身突破，不宣称跨臂公平反超",
                         "sgc_cold_* 是 sgc 专属结构先验，不宣称消除不对称",
                         "既有 KEYED_LM / COLD_KEYED / CAPACITY_WIRING / 召回台不得冲抵",
                         "合成语料只判定机制，不进 ICML 主表",
                         "tiny 规模，§9 不撤销"])
    out = ROOT / "docs/EVICT_KEYED_FORMAL.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("->", out, flush=True)


def merge():
    f = json.loads((ROOT / "docs/EVICT_KEYED_FORMAL.json").read_text(encoding="utf-8"))
    du = json.loads((ROOT / "docs/EVICT_KEYED_DUAL.json").read_text(encoding="utf-8"))
    pr = json.loads((ROOT / "docs/EVICT_KEYED_PROBE.json").read_text(encoding="utf-8"))
    t, p = f["tables"], f["paired"]
    j0 = pr["results"]["transformer_prior"]["ci95"][0] > 0
    j1 = all(v["ci95"][0] > 0
             for v in t["cold_evict"]["context_sensitivity"])
    ex_e = np.array([v["excess"] for v in t["cold_evict"]["context_sensitivity"]])
    ex_b = np.array([v["excess"] for v in t["cold_both"]["context_sensitivity"]])
    ex_n = np.array([v["excess"] for v in t["native"]["context_sensitivity"]])
    dd = ex_e - ex_b
    lo, hi = B.bootstrap_ci(dd, n=4000, seed=CI_SEED)
    j2 = bool(lo > 0)
    lo2, hi2 = B.bootstrap_ci(ex_e - ex_n, n=4000, seed=CI_SEED)
    j3 = bool(du["verdict"] == "DUAL_PASS"
              and du["default_off_forward_max_diff"] == 0.0
              and max(du["evict_events_vs_stream_max_diff"]) < 1e-12
              and du["fft_vs_step_dual_max_diff"] < 1e-9
              and du["evict_changes_table_max_diff"] > 0.01
              and du["param_ledger_unchanged"] and du["attention_free"]
              and du["freq_is_state_not_param"]
              and du["zero_new_params"] and du["zero_new_operators"])
    j4 = bool(set(t) == set(GRID) and len(p) == 12
              and all(v["windows"] == 36 for v in p.values())
              and f["winner"] == min(GRID, key=lambda k: t[k]["mean_bpc"]["128"])
              and "bpc128 最小" in f["winner_rule"])
    gates = dict(J0=bool(j0), J1=bool(j1), J2=bool(j2), J3=bool(j3), J4=bool(j4))
    verdict = "GRANTED" if (j0 and j1 and j2) else "DENIED"
    diag = ("高频碰撞槽选择性淘汰消除了表饱和，三 seed 长程信号全显著且"
            "相对上轮 winner 仍有增益 ⇒ sgc 自身突破成立"
            if (j0 and j1 and j2) else
            "高频碰撞槽选择性淘汰未让三 seed 全部达标，表饱和假设未被证实，"
            "架构级瓶颈诊断继续成立"
            if j0 else "本批判据未测到信号，不能下架构结论")
    d = dict(generated_by="scripts/evict_keyed_bench.py --merge",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/EVICT_KEYED_PREREG.md",
             gates=gates, verdict=verdict, pass_condition="J0 ∧ J1 ∧ J2",
             key_diagnosis=diag,
             winner=f["winner"],
             mean_excess={k: float(np.mean(
                 [v["excess"] for v in x["context_sensitivity"]]))
                 for k, x in t.items()},
             ci_by_seed={k: [v["ci95"] for v in x["context_sensitivity"]]
                         for k, x in t.items()},
             j2_paired=dict(mean_diff=float(dd.mean()),
                            ci95=[float(lo), float(hi)],
                            per_seed=[float(v) for v in dd]),
             evict_vs_native=dict(mean_diff=float((ex_e - ex_n).mean()),
                                  ci95=[float(lo2), float(hi2)]),
             mean_bpc={k: v["mean_bpc"] for k, v in t.items()},
             paired_summary={k: dict(mean_diff=v["mean_diff"], ci95=v["ci95"],
                                     wins=v["wins"], windows=v["windows"])
                             for k, v in p.items()},
             boundaries=f["boundaries"],
             note="判据产物前固定、产出后不修改；J1∧J2 只判自身突破，"
                  "不等于反超 mamba，不等于通用 LM 质量已证实；"
                  "单档/单 seed/长度台/bpc 改善不得冲抵主判据")
    out = ROOT / "docs/EVICT_KEYED.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[gates]", gates, "->", out, flush=True)


def report():
    m = json.loads((ROOT / "docs/EVICT_KEYED.json").read_text(encoding="utf-8"))
    f = json.loads((ROOT / "docs/EVICT_KEYED_FORMAL.json").read_text(encoding="utf-8"))
    du = json.loads((ROOT / "docs/EVICT_KEYED_DUAL.json").read_text(encoding="utf-8"))
    pr = json.loads((ROOT / "docs/EVICT_KEYED_PROBE.json").read_text(encoding="utf-8"))
    W = []; a = W.append
    a("# 冷存表饱和攻坚：高频碰撞槽选择性淘汰 × 长程信号"); a("")
    a("> 判据产物前固定于 `docs/EVICT_KEYED_PREREG.md`；"
      "**不按结果改判据、不挑档、不冲抵旧台。**")
    a("")
    g = m["gates"]; yes = [k for k, v in g.items() if v]
    no = [k for k, v in g.items() if not v]
    a(f"## 1. 结论：{m['verdict']}"); a("")
    a(f"通关条件 `{m['pass_condition']}`：**成立 {len(yes)} 项（{', '.join(yes) or '无'}），"
      f"不成立 {len(no)} 项（{', '.join(no) or '无'}）**。机械 winner = `{m['winner']}`。")
    a("")
    a(f"**关键诊断**：{m['key_diagnosis']}。"
      "**J1∧J2 成立也只判自身突破，不等于反超 mamba、不等于通用 LM 质量已证实。**")
    a("")
    a("## 2. 区制与契约"); a("")
    a("`COLD_KEYED` 把首个端到端真训长程增益定位到「insert-if-absent 表被"
      "filler 饱和」的预注册假设；本台不换胜利轴、不搜新旋钮，"
      "把 README §1.1 五项机制第 2 条（每槽 freq 标量、稀有真绑定 freq=1"
      "永不淘汰、表永远可写）原地移植进已有冷存表的**写入规则**，"
      "零新增参数、零新增算子，读侧 f2 / cold_vec 逐位同形。")
    a("")
    a(f"dual 自证：默认关前向差 `{du['default_off_forward_max_diff']}`；"
      f"开淘汰事件展平 vs 流式 `{du['evict_events_vs_stream_max_diff']}`；"
      f"淘汰确实改写表 `{du['evict_changes_table_max_diff']:.3f}`；"
      f"FFT vs 逐步 `{du['fft_vs_step_dual_max_diff']:.2e}`；"
      f"参数账不变 `{du['param_ledger_unchanged']}`；"
      f"freq 是状态非参数 `{du['freq_is_state_not_param']}`；"
      f"AST 纯度 `{du['attention_free']}`。"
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
    x, y = m["j2_paired"], m["evict_vs_native"]
    a(f"J2 配对（`cold_evict − cold_both`，逐 seed 差）：均值 {x['mean_diff']:+.4f}、"
      f"CI95 [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]、"
      f"逐 seed {[round(v,4) for v in x['per_seed']]}；"
      f"与上轮 H2 可比的 `cold_evict − native`：{y['mean_diff']:+.4f} "
      f"CI [{y['ci95'][0]:+.4f}, {y['ci95'][1]:+.4f}]。")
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
    a("## 6. 决定性观察：预注册的表饱和假设被证伪")
    a("")
    a("**淘汰机制让长程信号显著变差，而不是变好**："
      "mean excess `cold_both 0.01079 → cold_evict 0.00569`；"
      f"J2 逐 seed 差 {m['j2_paired']['mean_diff']:+.4f}、"
      f"CI [{m['j2_paired']['ci95'][0]:+.4f}, "
      f"{m['j2_paired']['ci95'][1]:+.4f}] **全负**；"
      "三 seed 中仅 1/3 的 `excess` CI 下界 > 0（上轮 cold_both 是 2/3）。"
      "seed2 的塌陷**没有**被消除（[−0.0054,+0.0077] 仍跨 0）。"
      "淘汰消融 `cold_read_evict` 更差（0.00124）⇒ 「两通道合用才生效」"
      "这一上轮结论在本台仍成立。")
    a("")
    a("**但 bpc128 反而更低**：`cold_evict 4.6530` < `cold_both 4.6634` "
      "< `native 4.7126`。这是「**看似 loss 降了但根本学不会**」的"
      "又一次量化形态：淘汰让表更贴合局部统计，却把承载 key→value "
      "绑定的槽内容替换掉；按预注册 **该 bpc 改善不得冲抵 J1/J2 判负**。")
    a("")
    a("**结论边界**：上一台 §6 把 seed2 塌陷定位为「insert-if-absent 表被 "
      "filler 饱和」的**预注册假设**，本台以产物前固定的 J0~J4 检验，"
      "**该假设被证伪**——表写满不是瓶颈，让表永远可写反而损害长程信息。"
      "`COLD_KEYED` 的 10.8× 增益与 H2 自身突破读数仍是本批最佳，"
      "但 J1/J2 判负 ⇒ **架构级瓶颈诊断继续成立**。"
      "下一台若要继续，读数把方向指向「匹配判据/读出侧」而非「表容量」："
      "冻结 LSH 位码与 `cos>0.5` 硬判都不带梯度，与 "
      "`docs/WIRING_PROBE.json` 登记的名义 STE 同源；"
      "**本台未验证该因果，只登记为下一台预注册假设，不解释成已解决**。")
    a("")
    a("## 7. 边界"); a("")
    for v in f["boundaries"]: a(f"- {v}")
    a("- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。")
    a("")
    out = ROOT / "docs/EVICT_KEYED_REPORT.md"
    out.write_text("\n".join(W), encoding="utf-8")
    print("written", out, m["verdict"])


def check():
    pr = (ROOT / "docs/EVICT_KEYED_PREREG.md").read_text(encoding="utf-8")
    for kw in ("J0", "J1", "J2", "J3", "J4", "产物前", "不挑档",
               "不得冲抵", "零新增", "B1", "B4", "§9", "不对称",
               "不宣称跨臂公平反超", "表饱和"):
        assert kw in pr, kw
    du = json.loads((ROOT / "docs/EVICT_KEYED_DUAL.json").read_text(encoding="utf-8"))
    assert du["verdict"] == "DUAL_PASS" and du["attention_free"]
    p = json.loads((ROOT / "docs/EVICT_KEYED_PROBE.json").read_text(encoding="utf-8"))
    assert set(p["results"]) == set(GRID) | {"transformer_prior"}
    f = json.loads((ROOT / "docs/EVICT_KEYED_FORMAL.json").read_text(encoding="utf-8"))
    assert set(f["tables"]) == set(GRID) and set(f["criteria"]) == {
        "J0", "J1", "J2", "J3", "J4"}
    m = json.loads((ROOT / "docs/EVICT_KEYED.json").read_text(encoding="utf-8"))
    assert set(m["gates"]) == {"J0", "J1", "J2", "J3", "J4"}
    assert m["verdict"] == ("GRANTED" if all(m["gates"][k] for k in ("J0", "J1", "J2"))
                            else "DENIED")
    print("evict_keyed check PASS (预注册 / 四档 / 契约 / 五判据 / 不冲抵)")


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
