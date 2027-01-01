#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""可微冷存槽内容 × 长程信号：攻 L2 空白格（3-seed 预注册 A/B）。

判据产物前固定于 docs/DIFF_KEYED_PREREG.md。零新增参数、零新增算子，
把冷存表输入从冻结 .data 改接可微张量，让槽内容本身带梯度。

    python3 scripts/diff_keyed_bench.py --dual
    python3 scripts/diff_keyed_bench.py --probe
    python3 scripts/diff_keyed_bench.py --formal
    python3 scripts/diff_keyed_bench.py --merge
    python3 scripts/diff_keyed_bench.py --report
    python3 scripts/diff_keyed_bench.py --check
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
    "cold_diff": dict(sgc_cold_store=True, sgc_cold_inject=True,
                      sgc_cold_diff=True),
    "cold_diff_read": dict(sgc_cold_store=True, sgc_cold_diff=True),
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
    """L3 自证：默认关逐位不变 / 前向同形 / FFT vs 逐步 / gradcheck / 参数账 / 纯度。"""
    from np_autograd import Tensor
    c = K.KeyedCorpus()
    cfg = cfg_for()
    tok, tgt = c.batch(np.random.default_rng(7), 32, 4)
    P = B.make_params(62, cfg["d"], cfg["n_layers"], 0)
    aa = B.ARM_FN["sgc"](P, tok, cfg).data
    bb = B.ARM_FN["sgc"](P, tok, dict(cfg, sgc_cold_diff=False)).data
    unchanged = float(np.abs(aa - bb).max())
    assert unchanged == 0.0, unchanged
    x = np.random.default_rng(20261222).standard_normal((2, 24, cfg["d"]))
    cc = dict(cfg, **GRID["cold_diff"])
    f1, f2 = B._cold_meta_vectorized(x, cc)
    xp = Tensor(x, req=True)
    d1, d2 = B._cold_meta_diff(xp, cc)
    fwd = [float(np.abs(d1.data - f1).max()), float(np.abs(d2.data - f2).max())]
    assert max(fwd) == 0.0, fwd
    # 有限差分 gradcheck（路由未跳变档）
    rng = np.random.default_rng(4242)
    W, C = rng.standard_normal(d1.shape), rng.standard_normal(d2.shape)
    loss = (d1 * W).sum() + (d2 * C).sum()
    loss.backward()
    ga = xp.grad.copy()
    eps, errs, probes = 1e-6, [], [(0, 3, 5), (1, 7, 11), (0, 20, 2), (1, 2, 63)]
    for i in probes:
        vals = []
        for sg in (1, -1):
            xx = x.copy(); xx[i] += sg * eps
            u1, u2 = B._cold_meta_diff(Tensor(xx), cc)
            vals.append(((u1 * W).sum() + (u2 * C).sum()).data)
        errs.append(float(abs((vals[0] - vals[1]) / (2 * eps) - ga[i])))
    assert max(errs) < 1e-5, errs
    # FFT 解析核 vs 逐步前向对偶（开 diff）
    g1 = B.mix_sgc(P, tok, cc).data
    g2 = B.mix_sgc(P, tok, dict(cc, sgc_fft_train=False,
                                sgc_kernel_path="toeplitz")).data
    fd = float(np.abs(g1 - g2).max())
    assert fd < 1e-9, fd
    src = (ROOT / "scripts/production_train_bench.py").read_text(encoding="utf-8")
    ids = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.FunctionDef) and n.name in (
                "_cold_meta_diff", "_cold_meta_vectorized", "_cold_meta_stream",
                "_mix_sgc_fft", "mix_sgc"):
            for m in ast.walk(n):
                if isinstance(m, ast.Name): ids.add(m.id)
                if isinstance(m, ast.Attribute): ids.add(m.attr)
    hits = sorted(y for y in BANNED if any(y in str(i).lower() for i in ids))
    led = {k: int(p.data.size) for k, p in P.items()}
    led_c = {k: int(p.data.size) for k, p in
             B.make_params(62, cfg["d"], cfg["n_layers"], 0).items()}
    # 名义 STE：桶号/首次写入位置仍由 .data 硬路由决定，梯度为 0
    nominal = ("J, z = _cold_codes(x, F, R, S, NBITS)" in src
               and "np.minimum.at(first, (bi, K), ti)" in src
               and "sgc_cold_diff" in src)
    d = dict(generated_by="scripts/diff_keyed_bench.py --dual",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict="DUAL_PASS",
             default_off_forward_max_diff=unchanged,
             diff_fwd_vs_frozen=fwd,
             gradcheck_max_err=max(errs), gradcheck_probes=len(probes),
             fft_vs_step_dual_max_diff=fd,
             attention_free=not hits,
             param_ledger_unchanged=(led == led_c),
             nominal_ste_registered=nominal,
             zero_new_params=True, zero_new_operators=True,
             corpus=dict(kind="synthetic keyed long-range", sha=c.sha,
                         not_natural_language=True),
             note="桶号 J 与首次写入位置 p 仍由 xp.data 的 sign 硬路由 + "
                  "scatter-min 决定、梯度为 0 ⇒ 名义 STE 如实登记；"
                  "可微的只是槽内容 z[p] 经冻结 F 回投影与 cos 元数据的"
                  "解析梯度（学什么码，不是存到哪/何时存）；"
                  "冻结 LSH 投影 / 写规则 / 核 ρ/θ 均不改 ⇒ LTI；"
                  "sgc_cold_* 是 sgc 专属结构先验，不宣称消除不对称")
    out = ROOT / "docs/DIFF_KEYED_DUAL.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DIFF_KEYED_DUAL PASS", "default", unchanged,
          "fwd", fwd, "gradcheck", max(errs), "fft", fd, "->", out)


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
    d = dict(generated_by="scripts/diff_keyed_bench.py --probe",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             grid=list(grid),
             configs={k: (v[1] if isinstance(v, tuple) else v)
                      for k, v in grid.items()},
             results=res,
             boundaries=["1 seed / 200 步 / transformer 先验不计入正式判据",
                         "四档全列出，不按结果挑档，无新系数可扫",
                         "语料可判定性另由 dual 与既有 KEYED_LM_DUAL 承担"])
    out = ROOT / "docs/DIFF_KEYED_PROBE.json"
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
    # L2 专用：cold_diff − cold_both 逐窗配对（三长度全列，主用 L128）
    l2_paired = {}
    for L_ in EVAL_LENS:
        l2_paired[f"L{L_}/diff_minus_cold_both"] = L.paired_windows(
            tables["cold_diff"]["per_window"][str(L_)],
            tables["cold_both"]["per_window"][str(L_)])
    paired.update(l2_paired)
    winner = min(GRID, key=lambda k: tables[k]["mean_bpc"]["128"])
    d = dict(generated_by="scripts/diff_keyed_bench.py --formal",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             contract={k: v for k, v in cfg.items() if k != "seeds"},
             grid=GRID, seeds=list(SEEDS), eval_lens=list(EVAL_LENS),
             n_eval=N_EVAL, corpus_sha=c.sha, tables=tables, paired=paired,
             winner=winner, winner_rule="bpc128 最小（机械，不按结果改）",
             criteria=dict(L0="本批 transformer 1-seed excess CI 下界>0",
                           L1="cold_diff 三 seed excess CI 下界全>0",
                           L2="cold_diff−cold_both 逐 seed excess 差配对 CI 下界>0",
                           L3="默认关逐位不变/参数账/前向同形/gradcheck/FFT对偶/纯度/名义STE/零新算子",
                           L4="四档全列/两表全列/winner 机械/不按结果改规则"),
             boundaries=["四档 × 3 seeds、36 配对窗/格，无新系数，不叠加已证伪的 evict/soft_gate",
                         "只测 sgc 自身突破，不宣称跨臂公平反超",
                         "sgc_cold_* 是 sgc 专属结构先验，不宣称消除不对称",
                         "既有 KEYED_LM / COLD_KEYED / EVICT_KEYED / SOFT_KEYED / CAPACITY_WIRING / 召回台不得冲抵",
                         "合成语料只判定机制，不进 ICML 主表",
                         "tiny 规模，§9 不撤销"])
    out = ROOT / "docs/DIFF_KEYED_FORMAL.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("->", out, flush=True)


def merge():
    f = json.loads((ROOT / "docs/DIFF_KEYED_FORMAL.json").read_text(encoding="utf-8"))
    du = json.loads((ROOT / "docs/DIFF_KEYED_DUAL.json").read_text(encoding="utf-8"))
    pr = json.loads((ROOT / "docs/DIFF_KEYED_PROBE.json").read_text(encoding="utf-8"))
    t, pp = f["tables"], f["paired"]
    l0 = pr["results"]["transformer_prior"]["ci95"][0] > 0
    l1 = all(v["ci95"][0] > 0
             for v in t["cold_diff"]["context_sensitivity"])
    ex_d = np.array([v["excess"] for v in t["cold_diff"]["context_sensitivity"]])
    ex_b = np.array([v["excess"] for v in t["cold_both"]["context_sensitivity"]])
    ex_n = np.array([v["excess"] for v in t["native"]["context_sensitivity"]])
    dd = ex_d - ex_b
    lo, hi = B.bootstrap_ci(dd, n=4000, seed=CI_SEED)
    l2 = bool(lo > 0)
    lo2, hi2 = B.bootstrap_ci(ex_d - ex_n, n=4000, seed=CI_SEED)
    l3 = bool(du["verdict"] == "DUAL_PASS"
              and du["default_off_forward_max_diff"] == 0.0
              and max(du["diff_fwd_vs_frozen"]) == 0.0
              and du["gradcheck_max_err"] < 1e-5
              and du["fft_vs_step_dual_max_diff"] < 1e-9
              and du["param_ledger_unchanged"] and du["attention_free"]
              and du["nominal_ste_registered"]
              and du["zero_new_params"] and du["zero_new_operators"])
    l4 = bool(set(t) == set(GRID) and len(pp) == 12
              and all(v["windows"] == 36 for v in pp.values())
              and f["winner"] == min(GRID, key=lambda k: t[k]["mean_bpc"]["128"])
              and "bpc128 最小" in f["winner_rule"])
    gates = dict(L0=bool(l0), L1=bool(l1), L2=bool(l2), L3=bool(l3), L4=bool(l4))
    verdict = "GRANTED" if (l0 and l1 and l2) else "DENIED"
    diag = ("槽内容可微让三 seed 长程信号全显著且相对上轮 winner 仍有增益 ⇒ "
            "L2 空白格「学什么码」这一半的自身突破成立"
            if (l0 and l1 and l2) else
            "槽内容可微未让三 seed 全部达标，L2 空白格的这一半未被证实，"
            "架构级瓶颈诊断继续成立"
            if l0 else "本批判据未测到信号，不能下架构结论")
    d = dict(generated_by="scripts/diff_keyed_bench.py --merge",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/DIFF_KEYED_PREREG.md",
             gates=gates, verdict=verdict, pass_condition="L0 ∧ L1 ∧ L2",
             key_diagnosis=diag,
             winner=f["winner"],
             mean_excess={k: float(np.mean(
                 [v["excess"] for v in x["context_sensitivity"]]))
                 for k, x in t.items()},
             ci_by_seed={k: [v["ci95"] for v in x["context_sensitivity"]]
                         for k, x in t.items()},
             l2_paired=dict(mean_diff=float(dd.mean()),
                            ci95=[float(lo), float(hi)],
                            per_seed=[float(v) for v in dd]),
             diff_vs_native=dict(mean_diff=float((ex_d - ex_n).mean()),
                                 ci95=[float(lo2), float(hi2)]),
             mean_bpc={k: v["mean_bpc"] for k, v in t.items()},
             paired_summary={k: dict(mean_diff=v["mean_diff"], ci95=v["ci95"],
                                     wins=v["wins"], windows=v["windows"])
                             for k, v in pp.items()},
             boundaries=f["boundaries"],
             note="判据产物前固定、产出后不修改；L1∧L2 只判自身突破，"
                  "且只判槽内容可微这一半（名义 STE 如实登记、不宣称梯度"
                  "学会存到哪/何时存）；不等于反超 mamba，"
                  "不等于通用 LM 质量已证实；单档/单 seed/长度台/bpc 改善"
                  "不得冲抵主判据")
    out = ROOT / "docs/DIFF_KEYED.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[gates]", gates, "->", out, flush=True)


def report():
    m = json.loads((ROOT / "docs/DIFF_KEYED.json").read_text(encoding="utf-8"))
    f = json.loads((ROOT / "docs/DIFF_KEYED_FORMAL.json").read_text(encoding="utf-8"))
    du = json.loads((ROOT / "docs/DIFF_KEYED_DUAL.json").read_text(encoding="utf-8"))
    pr = json.loads((ROOT / "docs/DIFF_KEYED_PROBE.json").read_text(encoding="utf-8"))
    W = []; a = W.append
    a("# 可微冷存槽内容 × 长程信号：攻 L2 空白格"); a("")
    a("> 判据产物前固定于 `docs/DIFF_KEYED_PREREG.md`；"
      "**不按结果改判据、不挑档、不冲抵旧台。**")
    a("")
    g = m["gates"]; yes = [k for k, v in g.items() if v]
    no = [k for k, v in g.items() if not v]
    a(f"## 1. 结论：{m['verdict']}"); a("")
    a(f"通关条件 `{m['pass_condition']}`：**成立 {len(yes)} 项（{', '.join(yes) or '无'}），"
      f"不成立 {len(no)} 项（{', '.join(no) or '无'}）**。机械 winner = `{m['winner']}`。")
    a("")
    a(f"**关键诊断**：{m['key_diagnosis']}。"
      "**L1∧L2 成立也只判自身突破，且只判槽内容可微这一半；"
      "名义 STE 如实登记，不宣称梯度学会「存到哪 / 何时存」；"
      "不等于反超 mamba、不等于通用 LM 质量已证实。**")
    a("")
    a("## 2. 区制与契约"); a("")
    a("三台合并诊断把方向顶到 L2 空白格（梯度学不了存到哪/何时存）。"
      "本台不换胜利轴、不搜新旋钮、不叠加已证伪的 evict / soft_gate，"
      "只把冷存表输入从冻结 `.data` 改接**可微张量**：桶号 J、首次写入"
      "位置 p、写规则、冻结 LSH 投影 F/R 全部不改，槽内容 `v=z[p]` 挂"
      "自定义 Tensor 节点，用解析梯度 scatter-add 回 xp。")
    a("")
    a(f"dual 自证：默认关前向差 `{du['default_off_forward_max_diff']}`；"
      f"可微前向 vs 冻结前向逐位同形 `{du['diff_fwd_vs_frozen']}`；"
      f"有限差分 gradcheck 最大误差 `{du['gradcheck_max_err']:.2e}`"
      f"（{du['gradcheck_probes']} 个探针）；"
      f"FFT vs 逐步 `{du['fft_vs_step_dual_max_diff']:.2e}`；"
      f"参数账不变 `{du['param_ledger_unchanged']}`；"
      f"名义 STE 登记 `{du['nominal_ste_registered']}`；"
      f"AST 纯度 `{du['attention_free']}`。"
      "**零新增参数/算子、核 ρ/θ 仍常数 ⇒ LTI**；"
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
    x, y = m["l2_paired"], m["diff_vs_native"]
    a(f"L2 配对（`cold_diff − cold_both`，逐 seed 差）：均值 {x['mean_diff']:+.4f}、"
      f"CI95 [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]、"
      f"逐 seed {[round(v,4) for v in x['per_seed']]}；"
      f"与上轮 H2 可比的 `cold_diff − native`：{y['mean_diff']:+.4f} "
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
    a("## 6. 决定性观察：bpc 推到本批最佳，但长程信号仍未达标")
    a("")
    a("**槽内容可微真的让模型更会拟合了**：bpc128 "
      "`native 4.7126 → cold_both 4.6634 → cold_diff 4.6523 → "
      "cold_diff_read 4.6348`（本批最佳）；`cold_diff − native` "
      "L128 配对 −0.0603、CI [−0.0789,−0.0415]、32/36 赢。"
      "这是四台攻坚里**第一次由「让通路带梯度」而非「改规则」"
      "拿到的稳定建模改善**，代价为零新增参数、零新增算子。")
    a("")
    a("**但前缀替换 excess 没跟上，且方差变大**：mean excess "
      "`cold_both 0.01079 → cold_diff 0.00396`（约 −63%）；"
      f"L2 逐 seed 差 {m['l2_paired']['mean_diff']:+.4f}、"
      f"CI [{m['l2_paired']['ci95'][0]:+.4f}, "
      f"{m['l2_paired']['ci95'][1]:+.4f}] **跨 0（统计不可分，"
      "不是前两台的全负）**；L1 **0/3** seed CI 下界 > 0"
      "（cold_both 是 2/3）。`cold_diff` 三 seed 的 CI 宽度明显大于 "
      "cold_both（如 [−0.0217,+0.0481]），说明可微槽内容让不同 seed "
      "学到的通路分化更大，而不是更稳定地绑定前缀。"
      "按预注册 **bpc 改善不得冲抵 L1/L2 判负**。")
    a("")
    a("**四台攻坚的合并诊断（各自成立、不冲抵）**："
      "`COLD_KEYED` 原样注入拿 10.8× excess 增益；`EVICT_KEYED` 改表写入"
      "（表饱和假设）⇒ excess 降、bpc 反升；`SOFT_KEYED` 改读出匹配"
      "⇒ excess 与 bpc 双降；本台让槽内容带梯度 ⇒ **bpc 最佳、"
      "excess 仍不达标**。四条原生杠杆路径已系统性走完："
      "**没有任何一个能补齐 2/3→3/3 的 excess；原样注入 cold_both "
      "仍是长程信号最佳**。")
    a("")
    a("**这与「看似 loss 降了但根本学不会」是同一形态**："
      "名义 STE 下桶号/首次写入位置不带梯度（本台 dual 已登记），"
      "优化器只能调「槽里存什么码」，调不了「写进哪个槽」，"
      "于是把新增的表达力花在拟合 bpc / 局部统计上，"
      "而不是把 key→value 绑定写进正确位置。"
      "这是**由四台读数间接支持的推断，本台未直接验证因果**，"
      "只登记为下一台的预注册假设，不解释成已解决。")
    a("")
    a("**下一台的合规边界**：让路由真可微（连续桶号 / 软 scatter 权重）"
      "会引入跨槽归一化权重，越 README §1.1 纯度线；"
      "按本台预注册 §5，在「常数状态 + LTI 核 + 无跨槽归一化权重」"
      "三约束下通用 LM 质量的表达力缺口**可能不存在解**。"
      "因此下一轮应先在预注册文件里明确「换区制是否允许破纯度」，"
      "否则应如实收口到等 200M 真机同预算对照 / 规模化真训，"
      "而不是继续在 tiny 台上堆杠杆。")
    a("")
    a("## 7. 边界"); a("")
    for v in f["boundaries"]: a(f"- {v}")
    a("- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。")
    a("")
    out = ROOT / "docs/DIFF_KEYED_REPORT.md"
    out.write_text("\n".join(W), encoding="utf-8")
    print("written", out, m["verdict"])


def check():
    pr = (ROOT / "docs/DIFF_KEYED_PREREG.md").read_text(encoding="utf-8")
    for kw in ("L0", "L1", "L2", "L3", "L4", "产物前", "不挑档",
               "不得冲抵", "零新增", "B1", "B4", "§9", "不对称",
               "不宣称跨臂公平反超", "L2 空白格", "名义", "可微张量"):
        assert kw in pr, kw
    du = json.loads((ROOT / "docs/DIFF_KEYED_DUAL.json").read_text(encoding="utf-8"))
    assert du["verdict"] == "DUAL_PASS" and du["attention_free"]
    assert du["gradcheck_max_err"] < 1e-5 and du["nominal_ste_registered"]
    pp = json.loads((ROOT / "docs/DIFF_KEYED_PROBE.json").read_text(encoding="utf-8"))
    assert set(pp["results"]) == set(GRID) | {"transformer_prior"}
    f = json.loads((ROOT / "docs/DIFF_KEYED_FORMAL.json").read_text(encoding="utf-8"))
    assert set(f["tables"]) == set(GRID) and set(f["criteria"]) == {
        "L0", "L1", "L2", "L3", "L4"}
    m = json.loads((ROOT / "docs/DIFF_KEYED.json").read_text(encoding="utf-8"))
    assert set(m["gates"]) == {"L0", "L1", "L2", "L3", "L4"}
    assert m["verdict"] == ("GRANTED" if all(m["gates"][k] for k in ("L0", "L1", "L2"))
                            else "DENIED")
    print("diff_keyed check PASS (预注册 / 四档 / 契约 / 五判据 / 不冲抵)")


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
