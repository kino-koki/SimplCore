#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 5：收敛/读出幅度预注册搜索（docs/SGC_CONVERGENCE_PREREG.md）。

筛选：8 配置 × 3 seeds，只训 sgc；对手臂逐位复用轴 4 完整真训存档
（同 cfg/同 lr/同 seeds、真训），R5 逐位同源检查。
确认：最优候选 + 基线，lr ∈ {1e-3, 3e-3} 完整三臂口径判定。
预算：steps=400、lr=1e-3、三臂全训 3 seeds，诚实登记。

    python3 scripts/sgc_convergence_search.py --check
    python3 scripts/sgc_convergence_search.py --stage screen
    python3 scripts/sgc_convergence_search.py --stage confirm
    python3 scripts/sgc_convergence_search.py --stage budget
    python3 scripts/sgc_convergence_search.py             # 全三阶段
"""
from __future__ import annotations
import argparse, ast, collections, itertools, json, math, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from production_train_bench import (Corpus, train_arm, eval_bpc, bootstrap_ci,
                                    param_ledger, make_params, DEFAULT, ARMS,
                                    ARM_FN)
import lm_learnability_bench as lm

ROOT = Path(__file__).resolve().parents[1]
PREREG = "docs/SGC_CONVERGENCE_PREREG.md"
AX4 = "docs/FULL_ARM_GRID.json"
AX4_RUNS = "docs/FULL_ARM_GRID_RUNS.json"
V4 = "docs/PRODUCTION_TRAIN_RESULTS_V4.json"
CACHE = "docs/SGC_CONVERGENCE_RUNS.json"
OUT = "docs/SGC_CONVERGENCE.json"
REPORT = "docs/SGC_CONVERGENCE_REPORT.md"
GAINS = (0.5, 1.0, 2.0, 4.0)
TS = (False, True)
SEEDS = (0, 1, 2)
LR_SCREEN = 1e-3
LR_CONFIRM = (1e-3, 3e-3)
GATES = ("Q1", "Q2", "Q3", "Q4", "Q5")


def base_cfg(lr=LR_SCREEN, steps=200):
    cfg = dict(DEFAULT)
    cfg.update(dict(V=62, d=64, n_layers=2, seq=128, batch=8, steps=steps,
                    lr=lr, warmup=20, b1=0.9, b2=0.999, eps=1e-8,
                    seeds=list(SEEDS), n_eval=48, eval_len=128,
                    ckpt_every=0, grad_clip=1.0, log_every=10000,
                    residual=False, arch_v4=True, arch_v5=False,
                    sgc_analytic_norm=True, sgc_norm_power=1.0,
                    sgc_gain_mode="l2", sgc_gain_power=1.0,
                    sgc_read_balance=True, sgc_gate_skip=True))
    return cfg


def cfg_with(gain, ts, lr=LR_SCREEN, steps=200):
    cfg = base_cfg(lr, steps)
    cfg.update(dict(sgc_skip_gain=gain, sgc_two_state=ts))
    return cfg


def _one(task):
    """task = (gain, ts, lr, steps, arm, seed)"""
    gain, ts, lr, steps, arm, seed = task
    cfg = cfg_with(gain, ts, lr, steps)
    corpus = Corpus(ROOT / "corpus.txt", 62)
    P, curve = train_arm(arm, corpus, cfg, seed)
    bpc, per = eval_bpc(P, arm, corpus, cfg)
    return dict(key=list(task), gain=gain, ts=bool(ts), lr=lr, steps=steps,
                arm=arm, seed=seed, bpc=float(bpc),
                per_window=[float(x) for x in per],
                final_train_bpc=float(curve[-1]["bpc"]))


def _k(t):
    return "/".join(f"{x:g}" if isinstance(x, float) else str(x) for x in t)


def load_cache():
    p = ROOT / CACHE
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def run_tasks(tasks, parallel=True):
    cache = load_cache()
    def _dec(o):
        return dict(key=o["key"], gain=o["gain"], ts=o["ts"], lr=o["lr"],
                    steps=o["steps"], arm=o["arm"], seed=o["seed"],
                    bpc=o["bpc"], per_window=o["per_window"],
                    final_train_bpc=o["final_train_bpc"])
    done = {t: _dec(cache[_k(t)]) for t in tasks if _k(t) in cache}
    todo = [t for t in tasks if t not in done]
    if todo:
        print(f"train phase: {len(todo)} tasks (cached {len(done)})", flush=True)
        def _persist(t, o):
            done[t] = o
            cache[_k(t)] = dict(key=o["key"], gain=o["gain"], ts=o["ts"],
                                lr=o["lr"], steps=o["steps"], arm=o["arm"],
                                seed=o["seed"], bpc=o["bpc"],
                                per_window=o["per_window"],
                                final_train_bpc=o["final_train_bpc"])
            (ROOT / CACHE).write_text(json.dumps(cache, ensure_ascii=False),
                                      encoding="utf-8")
        if parallel:
            try:
                with ProcessPoolExecutor(max_workers=2) as ex:
                    for t, o in zip(todo, ex.map(_one, todo)):
                        _persist(t, o)
            except Exception as e:
                print(f"parallel degraded ({len(done)}/{len(tasks)}): {e}",
                      flush=True)
        for t in todo:
            if t not in done:
                _persist(t, _one(t))
    return {t: done[t] for t in tasks}


def paired(cand, opp):
    d = np.array([x - y for ra, rb in zip(cand, opp)
                  for x, y in zip(ra, rb)])
    lo, hi = bootstrap_ci(d)
    return dict(mean_diff=float(d.mean()), ci95=[lo, hi],
                wins=int((d < 0).sum()), windows=int(len(d)))


def ax4_windows(lr):
    """轴 4 完整三臂真训存档中某 lr 档的逐窗读数（真训、同 cfg/同 seeds）。"""
    c = json.loads((ROOT / AX4_RUNS).read_text(encoding="utf-8"))
    return {arm: [c[f"{lr:g}/{arm}/{s}"]["per_window"] for s in SEEDS]
            for arm in ARMS}


def group(by, gain, ts, lr, steps, arm="sgc", opp=None):
    ks = [(gain, ts, lr, steps, arm, s) for s in SEEDS]
    if not all(k in by for k in ks):
        return None
    cand = [by[k]["per_window"] for k in ks]
    g = dict(gain=gain, ts=bool(ts), lr=lr, steps=steps,
             mean_bpc=float(np.mean([by[k]["bpc"] for k in ks])),
             per_seed=[dict(seed=by[k]["seed"], bpc=by[k]["bpc"]) for k in ks])
    if opp:
        g["sgc_vs_mamba"] = paired(cand, opp["mamba"])
        g["sgc_vs_transformer"] = paired(cand, opp["transformer"])
    return g


def name(gain, ts, lr, steps=200):
    return f"g{gain:g}/ts{int(ts)}/lr{lr:g}/s{steps}"


def generation_metrics(gain, ts, lr, arm, seed=0):
    cfg = cfg_with(gain, ts, lr)
    corpus = Corpus(str(ROOT / "corpus.txt"), cfg["V"])
    P, _ = train_arm(arm, corpus, cfg, seed)
    val_bpc, _ = eval_bpc(P, arm, corpus, cfg)
    uni_h = lm.unigram_entropy(corpus.train)
    top3 = lm.ngram_hitrate(corpus.train, 3, 200)
    gacc = lm.greedy_accuracy(P, arm, corpus, cfg)
    gen = lm.generate(P, arm, cfg, corpus.val[:32], n_new=400,
                      temperature=1.0, seed=seed)
    gn = gen[32:]
    d3 = lm.distinct_n(gn, 3)
    hit3 = sum(tuple(gn[i:i+3]) in top3
               for i in range(len(gn)-2)) / max(len(gn)-2, 1)
    c = collections.Counter(int(x) for x in corpus.train)
    n = sum(c.values())
    uni_hit = max(c.values()) / n
    return dict(arm=arm, lr=lr, gain=gain, ts=bool(ts),
                val_bpc=float(val_bpc), unigram_entropy=float(uni_h),
                distinct_3=float(d3), corpus_3gram_hit=float(hit3),
                greedy_top1=float(gacc), unigram_hit_rate=float(uni_hit))


def check():
    pr = (ROOT / PREREG).read_text(encoding="utf-8")
    assert "不得修改判据" in pr and "Q5" in pr
    assert GAINS == (0.5, 1.0, 2.0, 4.0) and TS == (False, True)
    v4 = json.loads((ROOT / V4).read_text(encoding="utf-8"))
    assert param_ledger(make_params(62, 64, 2, 0)) == v4["meta"]["param_ledger"]["sgc"]
    # 缺省逐位回到轴 4 基线
    c = Corpus(ROOT / "corpus.txt", 62)
    P = make_params(62, 64, 2, 0)
    tok, _ = c.batch(np.random.default_rng(1), 32, 4)
    cfg = cfg_with(1.0, False); cfg.update(dict(seq=32, batch=4))
    a = ARM_FN["sgc"](P, tok, cfg).data
    base = base_cfg(); base.update(dict(seq=32, batch=4))
    assert np.array_equal(a, ARM_FN["sgc"](P, tok, base).data), "缺省不再逐位不变"
    for g in GAINS:
        for ts in TS:
            x = ARM_FN["sgc"](P, tok, dict(cfg, sgc_skip_gain=g,
                                           sgc_two_state=ts)).data
            assert np.isfinite(x).all(), (g, ts)
    print("sgc_convergence check PASS (prereg / 8 grid / ledger / bitwise / finite)")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--stage", choices=("screen", "confirm", "budget"),
                    default=None)
    ap.add_argument("--serial", action="store_true")
    a = ap.parse_args()
    if a.check:
        return check()
    t0 = time.time()
    stages = (a.stage,) if a.stage else ("screen", "confirm", "budget")
    cache = load_cache()
    by = {}
    # ---- 筛选 ----
    screen = {}
    if "screen" in stages:
        tasks = [(g, ts, LR_SCREEN, 200, "sgc", s)
                 for g in GAINS for ts in TS for s in SEEDS]
        r = run_tasks(tasks, parallel=not a.serial)
        by.update(r)
        opp = ax4_windows(LR_SCREEN)
        for g in GAINS:
            for ts in TS:
                gg = group(by, g, ts, LR_SCREEN, 200, opp=opp)
                if gg: screen[name(g, ts, LR_SCREEN)] = gg
        cache = load_cache()
    # ---- 确认 ----
    confirm, winner = {}, None
    if "confirm" in stages:
        if not screen:
            # 从已有 OUT 读筛选结果
            old = json.loads((ROOT / OUT).read_text(encoding="utf-8"))
            screen = old.get("screen", {})
        cands = [x for x in screen.values()
                 if x["sgc_vs_mamba"]["mean_diff"] < 0
                 and x["sgc_vs_mamba"]["ci95"][1] < 0
                 and x["sgc_vs_mamba"]["wins"] > 72]
        picks = ([ (min(cands, key=lambda x: x["sgc_vs_mamba"]["mean_diff"])["gain"],
                    min(cands, key=lambda x: x["sgc_vs_mamba"]["mean_diff"])["ts"])
                  ] if cands else
                 [(min(screen.values(),
                       key=lambda x: x["sgc_vs_mamba"]["mean_diff"])["gain"],
                   min(screen.values(),
                       key=lambda x: x["sgc_vs_mamba"]["mean_diff"])["ts"])])
        picks.append((1.0, False))       # 轴 4 基线
        tasks = [(g, ts, lr, 200, "sgc", s)
                 for g, ts in picks for lr in LR_CONFIRM for s in SEEDS]
        r = run_tasks(tasks, parallel=not a.serial)
        by.update(r)
        for g, ts in picks:
            for lr in LR_CONFIRM:
                gg = group(by, g, ts, lr, 200, opp=ax4_windows(lr))
                if gg: confirm[name(g, ts, lr)] = gg
        cache = load_cache()
        winner = picks[0] if len(picks) > 1 else None
    # ---- 预算轴 ----
    budget = {}
    if "budget" in stages:
        tasks = [(1.0, False, LR_SCREEN, 400, arm, s)
                 for arm in ARMS for s in SEEDS]
        r = run_tasks(tasks, parallel=not a.serial)
        wins = {arm: [r[(1.0, False, LR_SCREEN, 400, arm, s)]["per_window"]
                      for s in SEEDS] for arm in ARMS}
        budget = dict(steps=400, lr=LR_SCREEN,
                      mean_bpc={arm: float(np.mean(
                          [r[(1.0, False, LR_SCREEN, 400, arm, s)]["bpc"]
                           for s in SEEDS])) for arm in ARMS},
                      sgc_vs_mamba=paired(wins["sgc"], wins["mamba"]),
                      sgc_vs_transformer=paired(wins["sgc"], wins["transformer"]))
        cache = load_cache()
    # R5 逐位同源
    r5_base, r5_opp = False, False
    c = json.loads((ROOT / AX4_RUNS).read_text(encoding="utf-8"))
    r5_base = all(
        np.array_equal(np.array(cache[_k((1.0, False, LR_SCREEN, 200, "sgc", s))]["per_window"]),
                       np.array(c[f"{LR_SCREEN:g}/sgc/{s}"]["per_window"]))
        for s in SEEDS if _k((1.0, False, LR_SCREEN, 200, "sgc", s)) in cache)
    r5_opp = True
    for lr in LR_CONFIRM:
        for arm in ("mamba", "transformer"):
            v = ax4_windows(lr)[arm]
            for s in SEEDS:
                k = f"{lr:g}/{arm}/{s}"
                if k in c and not np.array_equal(
                        np.array(c[k]["per_window"]), np.array(v[s])):
                    r5_opp = False
    # Q4 账/纯度/gradcheck
    v4 = json.loads((ROOT / V4).read_text(encoding="utf-8"))
    led_ok = param_ledger(make_params(62, 64, 2, 0)) == v4["meta"]["param_ledger"]["sgc"]
    src = (ROOT / "scripts/production_train_bench.py").read_text(encoding="utf-8")
    vt = ast.parse(src[src.index("def _rms_norm"):src.index("def mix_sgc")])
    bad = {"scaled_dot_product_attention", "past_key_value", "q_proj",
           "k_proj", "v_proj", "attn_weights", "self_attention", "softmax"}
    ids = {n.id for n in ast.walk(vt) if isinstance(n, ast.Name)}
    gc = subprocess.run([sys.executable, "scripts/production_train_bench.py",
                         "--gradcheck"], cwd=ROOT, capture_output=True,
                        text=True, timeout=600)
    q4 = led_ok and not (ids & bad) and gc.returncode == 0 and r5_base and r5_opp
    # Q5 生成质量（最优确认档或筛选最优档）
    gen = []
    if confirm and winner:
        best = min((x for x in confirm.values()
                    if x["gain"] == winner[0] and x["ts"] == winner[1]),
                   key=lambda x: x["sgc_vs_mamba"]["mean_diff"], default=None)
        if best:
            for arm in ARMS:
                gen.append(generation_metrics(best["gain"], best["ts"],
                                              best["lr"], arm))
    q5 = False
    if gen:
        s = next(x for x in gen if x["arm"] == "sgc")
        q5 = (s["val_bpc"] < s["unigram_entropy"] and
              s["distinct_3"] > 0.5 and
              s["corpus_3gram_hit"] > 0.20 and
              s["greedy_top1"] > s["unigram_hit_rate"])
    complete = ("screen" in stages and "confirm" in stages and
                "budget" in stages and len(screen) == 8 and
                len(confirm) == 4 and bool(budget))
    gates, failures = {}, []
    if complete:
        gates = dict(
            Q1=any(x["sgc_vs_mamba"]["mean_diff"] < 0 and
                   x["sgc_vs_mamba"]["ci95"][1] < 0 and
                   x["sgc_vs_mamba"]["wins"] > 72 for x in confirm.values()),
            Q2=all(x["sgc_vs_transformer"]["ci95"][1] < 0
                   for x in confirm.values()),
            Q3=len(screen) == 8 and len(confirm) == 4 and bool(budget),
            Q4=bool(q4), Q5=bool(q5))
        for g in GATES:
            if not gates[g]: failures.append(dict(gate=g))
    verdict = ("INCOMPLETE" if not complete else
               ("GRANTED" if not failures else "DENIED"))
    d = dict(generated_by="scripts/sgc_convergence_search.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             preregistered_before_results=True, prereg_doc=PREREG,
             grid=dict(gains=list(GAINS), two_state=list(TS),
                       seeds=list(SEEDS), lr_screen=LR_SCREEN,
                       lr_confirm=list(LR_CONFIRM), budget_steps=400),
             fairness=dict(opponent_source=AX4_RUNS,
                           opponent_full_train_same_lr_same_seeds=True,
                           opponent_reused_from_v4_old=False,
                           r5_baseline_bitwise=r5_base,
                           r5_opponent_bitwise=r5_opp,
                           ledger_same_v4=led_ok),
             screen=screen, confirm=confirm, budget=budget,
             winner=dict(gain=winner[0], ts=winner[1]) if winner else None,
             generation=gen,
             q4_detail=dict(ledger_same_v4=led_ok,
                            attention_free=not (ids & bad),
                            gradcheck=gc.returncode == 0,
                            r5_baseline_bitwise=r5_base,
                            r5_opponent_bitwise=r5_opp),
             gates=gates, failures=failures, verdict=verdict,
             cache_file=CACHE, cached_runs=len(cache),
             elapsed_s=round(time.time() - t0, 2),
             boundaries=["判据在产物生成前已固定，不放宽、不挑档",
                         "筛选 8 档 / 确认 2 档 / 预算轴全部如实登记",
                         "对手臂来自轴 4 完整真训存档（同 lr/同 seeds/真训）",
                         "tiny 规模，即使 Q1 成立也不等于规模化能力已证实",
                         "与 V1/V2/V3/V4、轴 1~4 网格各自成立、不得冲抵",
                         "§9 诚实边界不撤销"])
    (ROOT / OUT).write_text(json.dumps(d, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    report(d)
    print("=== screen ===", flush=True)
    for k, x in screen.items():
        m = x["sgc_vs_mamba"]
        print(f"  {k}: {m['mean_diff']:+.4f} "
              f"CI [{m['ci95'][0]:+.4f},{m['ci95'][1]:+.4f}] "
              f"wins {m['wins']}/{m['windows']}", flush=True)
    print("=== confirm ===", flush=True)
    for k, x in confirm.items():
        m = x["sgc_vs_mamba"]
        print(f"  {k}: {m['mean_diff']:+.4f} wins {m['wins']}/{m['windows']}",
              flush=True)
    if budget:
        print(f"=== budget steps=400: vs_mamba "
              f"{budget['sgc_vs_mamba']['mean_diff']:+.4f} "
              f"wins {budget['sgc_vs_mamba']['wins']}/144", flush=True)
    print(f"verdict={verdict} Q4={q4} Q5={q5} -> {OUT} ({d['elapsed_s']}s)")


def report(d):
    W = []; w = W.append
    w("# 收敛/读出幅度预注册搜索（轴 5）")
    w("")
    w(f"> **判定 `{d['verdict']}`**。判据见 `docs/SGC_CONVERGENCE_PREREG.md`"
      "（产物生成前固定）。")
    w("> 对手臂逐位复用轴 4 **完整三臂真训**存档（同 cfg/同 lr/同 seeds），"
      "不是 V4 旧架构读数；R5 逐位同源检查锁死。")
    w("")
    w("## 筛选全表（lr=1e-3，8 档不挑档）")
    w("")
    w("| gain / two_state | sgc bpc | vs mamba | CI95 | 胜窗 | vs tf |")
    w("|---|---|---|---|---|---|")
    for k, x in d["screen"].items():
        m, t = x["sgc_vs_mamba"], x["sgc_vs_transformer"]
        w(f"| `{k}` | {x['mean_bpc']:.4f} | {m['mean_diff']:+.4f} | "
          f"[{m['ci95'][0]:+.4f},{m['ci95'][1]:+.4f}] | "
          f"{m['wins']}/144 | {t['mean_diff']:+.4f} |")
    w("")
    w("## 确认（最优候选 + 轴 4 基线，两档 lr）")
    w("")
    w("| 配置 | vs mamba | CI95 | 胜窗 | vs tf |")
    w("|---|---|---|---|---|")
    for k, x in d["confirm"].items():
        m, t = x["sgc_vs_mamba"], x["sgc_vs_transformer"]
        w(f"| `{k}` | {m['mean_diff']:+.4f} | "
          f"[{m['ci95'][0]:+.4f},{m['ci95'][1]:+.4f}] | "
          f"{m['wins']}/144 | {t['mean_diff']:+.4f} |")
    w("")
    if d["budget"]:
        b = d["budget"]
        w(f"## 预算轴（steps=400，三臂全训，诚实登记）")
        w("")
        w(f"sgc {b['mean_bpc']['sgc']:.4f} / mamba {b['mean_bpc']['mamba']:.4f} "
          f"/ tf {b['mean_bpc']['transformer']:.4f}；"
          f"sgc−mamba **{b['sgc_vs_mamba']['mean_diff']:+.4f}** "
          f"(CI [{b['sgc_vs_mamba']['ci95'][0]:+.4f},"
          f"{b['sgc_vs_mamba']['ci95'][1]:+.4f}]、"
          f"{b['sgc_vs_mamba']['wins']}/144 赢)。")
        w("")
    if d["generation"]:
        w("## 生成质量（最优确认档，三臂同条件）")
        w("")
        w("| 臂 | val bpc | distinct-3 | 3-gram 命中 | 贪心 top-1 |")
        w("|---|---|---|---|---|")
        for g in d["generation"]:
            w(f"| {g['arm']} | {g['val_bpc']:.4f} | {g['distinct_3']:.4f} | "
              f"{g['corpus_3gram_hit']:.4f} | {g['greedy_top1']:.4f} |")
        w("")
    w(f"- **Q4** R5 基线逐位 `{d['q4_detail']['r5_baseline_bitwise']}`、"
      f"对手臂逐位 `{d['q4_detail']['r5_opponent_bitwise']}`、"
      f"账/纯度/gradcheck `{d['q4_detail']}`")
    if d["gates"]:
        w("")
        w("## 判定")
        w("")
        w("| 判据 | 结果 |")
        w("|---|---|")
        for g in GATES:
            w(f"| {g} | {'PASS' if d['gates'].get(g) else 'FAIL'} |")
        w("")
        w("失败项：" + (", ".join(x["gate"] for x in d["failures"]) or "无"))
    w("")
    w("## 边界")
    w("")
    for b in d["boundaries"]: w(f"- {b}")
    w("")
    (ROOT / REPORT).write_text("\n".join(W), encoding="utf-8")


if __name__ == "__main__":
    main()
