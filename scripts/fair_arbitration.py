#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 6：公平仲裁（docs/FAIRNESS_ARBITRATION_PREREG.md）。

同参 / 同规模 / 同搜索预算（三臂各 8 档）/ 同算力预算 / 独立 seeds。
判据在产物生成前固定，不放宽、不挑档、不挑表。

    python3 scripts/fair_arbitration.py --check
    python3 scripts/fair_arbitration.py --probe     # 探测算力比例（产物前固定）
    python3 scripts/fair_arbitration.py --stage screen
    python3 scripts/fair_arbitration.py --stage final
    python3 scripts/fair_arbitration.py             # 全阶段
"""
from __future__ import annotations
import argparse, ast, collections, json, math, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from production_train_bench import (Corpus, train_arm, eval_bpc, bootstrap_ci,
                                    param_ledger, make_params, DEFAULT, ARMS,
                                    ARM_FN)
import lm_learnability_bench as lm

ROOT = Path(__file__).resolve().parents[1]
PREREG = "docs/FAIRNESS_ARBITRATION_PREREG.md"
BUDGET = "docs/FAIR_BUDGET.json"
AX5_RUNS = "docs/SGC_CONVERGENCE_RUNS.json"
V4 = "docs/PRODUCTION_TRAIN_RESULTS_V4.json"
CACHE = "docs/FAIR_ARBITRATION_RUNS.json"
OUT = "docs/FAIR_ARBITRATION.json"
REPORT = "docs/FAIR_ARBITRATION_REPORT.md"
GAINS = (0.5, 1.0, 2.0, 4.0)
TOGGLES = (False, True)
SEED_SCREEN = (0, 1, 2)
SEED_FINAL = (3, 4, 5)
LR = 1e-3
STEPS_EQ = 200
GATES = ("F1", "F2", "F3", "F4", "F5")
SW = {
    "sgc": ("sgc_skip_gain", "sgc_two_state"),
    "mamba": ("mamba_read_gain", "mamba_state_diff"),
    "transformer": ("tf_out_gain", "tf_residual_gain"),
}


def base_cfg(steps=STEPS_EQ, lr=LR):
    warmup = max(1, round(20 * steps / STEPS_EQ))
    cfg = dict(DEFAULT)
    cfg.update(dict(V=62, d=64, n_layers=2, seq=128, batch=8, steps=steps,
                    lr=lr, warmup=warmup, b1=0.9, b2=0.999, eps=1e-8,
                    seeds=[0], n_eval=48, eval_len=128, ckpt_every=0,
                    grad_clip=1.0, log_every=10000, residual=False,
                    arch_v4=True, arch_v5=False, sgc_analytic_norm=True,
                    sgc_norm_power=1.0, sgc_gain_mode="l2",
                    sgc_gain_power=1.0, sgc_read_balance=True,
                    sgc_gate_skip=True))
    return cfg


def cfg_for(arm, g, tg, steps=STEPS_EQ, lr=LR):
    kg, kt = SW[arm]
    cfg = base_cfg(steps, lr)
    cfg.update({kg: g, kt: tg})
    return cfg


def _one(task):
    """task = (arm, g, tg, steps, seed)"""
    arm, g, tg, steps, seed = task
    cfg = cfg_for(arm, g, tg, steps)
    corpus = Corpus(ROOT / "corpus.txt", 62)
    t = time.time()
    P, curve = train_arm(arm, corpus, cfg, seed)
    bpc, per = eval_bpc(P, arm, corpus, cfg)
    return dict(arm=arm, g=g, tg=bool(tg), steps=steps, seed=seed,
                bpc=float(bpc), per_window=[float(x) for x in per],
                wall_s=round(time.time() - t, 2))


def _k(arm, g, tg, steps, seed):
    return f"{arm}/{g:g}/{int(tg)}/{steps}/{seed}"


def load_cache():
    p = ROOT / CACHE
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def import_ax5_sgc():
    """把轴 5 的 sgc 侧 8 档筛选（同 cfg/lr/seeds）转成公平仲裁缓存，R6 逐位同源。"""
    p = ROOT / AX5_RUNS
    if not p.exists(): return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    out, checked = {}, 0
    for k, v in d.items():
        q = k.split("/")
        if len(q) == 6 and q[4] == "sgc" and float(q[2]) == LR and int(q[3]) == STEPS_EQ:
            g, tg, seed = float(q[0]), q[1] == "True", int(q[5])
            out[_k("sgc", g, tg, STEPS_EQ, seed)] = dict(
                arm="sgc", g=g, tg=tg, steps=STEPS_EQ, seed=seed,
                bpc=v["bpc"], per_window=v["per_window"],
                wall_s=None, imported_from=AX5_RUNS)
            checked += 1
    return out


def run_tasks(tasks, parallel=True):
    cache = load_cache()
    if "sgc" in {t[0] for t in tasks}:
        imp = import_ax5_sgc()
        for k, v in imp.items():
            cache.setdefault(k, v)
        (ROOT / CACHE).write_text(json.dumps(cache, ensure_ascii=False),
                                  encoding="utf-8")
    done = {t: cache[_k(*t)] for t in tasks if _k(*t) in cache}
    todo = [t for t in tasks if t not in done]
    if todo:
        print(f"train phase: {len(todo)} tasks (cached {len(done)})", flush=True)
        def _persist(t, o):
            done[t] = o
            cache[_k(*t)] = o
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


def windows(by, arm, g, tg, steps, seeds):
    ks = [(arm, g, tg, steps, s) for s in seeds]
    if not all(k in by for k in ks): return None
    return [by[k]["per_window"] for k in ks]


def mean_bpc(by, arm, g, tg, steps, seeds):
    ks = [(arm, g, tg, steps, s) for s in seeds]
    return float(np.mean([by[k]["bpc"] for k in ks])) if all(k in by for k in ks) else None


def probe():
    """产物前固定算力比例：每臂 200 步 1 seed 实测 wall_s。"""
    out = dict(protocol="fair wall-clock probe (200 steps, 1 seed, before results)",
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               steps_ref=STEPS_EQ, lr=LR, wall_s={}, steps_equal_budget={})
    for arm in ARMS:
        o = _one((arm, 1.0, False, STEPS_EQ, 0))
        out["wall_s"][arm] = o["wall_s"]
    w = out["wall_s"]["sgc"]
    for arm in ARMS:
        out["steps_equal_budget"][arm] = max(1, round(STEPS_EQ * w / out["wall_s"][arm]))
    out["ratio_vs_sgc"] = {a: round(out["wall_s"][a] / w, 4) for a in ARMS}
    (ROOT / BUDGET).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                               encoding="utf-8")
    print("probe", out["wall_s"], "-> steps", out["steps_equal_budget"])
    return out


def active_ledger():
    """名义账与活跃账（B2 如实登记）。"""
    P = make_params(62, 64, 2, 0)
    led = param_ledger(P)
    sgc_only = sum(v for k, v in led["per_tensor"].items()
                   if "logit_rho" in k or "theta" in k)
    return dict(nominal_non_embed=led["non_embed"],
                sgc_only_trainable_scalars=int(sgc_only),
                active_non_embed={"sgc": led["non_embed"],
                                  "mamba": led["non_embed"] - int(sgc_only),
                                  "transformer": led["non_embed"] - int(sgc_only)},
                note="B2 已登记：sgc 实际活跃参数多 %d 个标量（+%.3f%%）"
                     % (sgc_only, 100 * sgc_only / led["non_embed"]))


def generation_metrics(arm, g, tg, steps, seed=3):
    cfg = cfg_for(arm, g, tg, steps)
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
    uni_hit = max(c.values()) / sum(c.values())
    return dict(arm=arm, g=g, tg=bool(tg), steps=steps,
                val_bpc=float(val_bpc), unigram_entropy=float(uni_h),
                distinct_3=float(d3), corpus_3gram_hit=float(hit3),
                greedy_top1=float(gacc), unigram_hit_rate=float(uni_hit))


def check():
    pr = (ROOT / PREREG).read_text(encoding="utf-8")
    assert "不得修改判据" in pr and "B1" in pr and "B5" in pr and "F5" in pr
    assert set(SW) == set(ARMS)
    assert GAINS == (0.5, 1.0, 2.0, 4.0) and TOGGLES == (False, True)
    v4 = json.loads((ROOT / V4).read_text(encoding="utf-8"))
    assert param_ledger(make_params(62, 64, 2, 0)) == v4["meta"]["param_ledger"]["sgc"]
    # R6 缺省逐位：三臂各旋钮取默认时逐位回到各自基线
    c = Corpus(ROOT / "corpus.txt", 62); P = make_params(62, 64, 2, 0)
    tok, _ = c.batch(np.random.default_rng(1), 32, 4)
    base = base_cfg(); base.update(dict(seq=32, batch=4))
    for arm in ARMS:
        kg, kt = SW[arm]
        cfg = dict(base); cfg.update({kg: 1.0, kt: False, "seq": 32, "batch": 4})
        assert np.array_equal(ARM_FN[arm](P, tok, cfg).data,
                              ARM_FN[arm](P, tok, base).data), arm
        for g in GAINS:
            for tg in TOGGLES:
                x = ARM_FN[arm](P, tok, dict(cfg, **{kg: g, kt: tg})).data
                assert np.isfinite(x).all(), (arm, g, tg)
    # 对称旋钮只被对应臂读取
    src = (ROOT / "scripts/production_train_bench.py").read_text(encoding="utf-8")
    mb = src[src.index("def mix_mamba"):src.index("def mix_transformer")]
    assert 'sgc_out_rms' not in mb, "B5 未清除（mamba 仍读 sgc 旋钮）"
    print("fair_arbitration check PASS (prereg / symmetric grid / R6 bitwise / B5 clean)")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--stage", choices=("screen", "final"), default=None)
    ap.add_argument("--serial", action="store_true")
    a = ap.parse_args()
    if a.check: return check()
    if a.probe: return probe()
    if not (ROOT / BUDGET).exists():
        probe()
    budget = json.loads((ROOT / BUDGET).read_text(encoding="utf-8"))
    steps_bud = budget["steps_equal_budget"]
    t0 = time.time()
    stages = (a.stage,) if a.stage else ("screen", "final")
    # ---------------- 筛选（三臂各 8 档，同 cfg/lr/seeds） ----------------
    screen, winners = {}, {}
    if "screen" in stages:
        tasks = [(arm, g, tg, STEPS_EQ, s)
                 for arm in ARMS for g in GAINS for tg in TOGGLES
                 for s in SEED_SCREEN]
        by = run_tasks(tasks, parallel=not a.serial)
        for arm in ARMS:
            for g in GAINS:
                for tg in TOGGLES:
                    b = mean_bpc(by, arm, g, tg, STEPS_EQ, SEED_SCREEN)
                    if b is None: continue
                    screen[_k(arm, g, tg, STEPS_EQ, "screen")] = dict(
                        arm=arm, g=g, tg=bool(tg), steps=STEPS_EQ,
                        mean_bpc=b,
                        per_seed=[dict(seed=s, bpc=by[(arm, g, tg, STEPS_EQ, s)]["bpc"])
                                  for s in SEED_SCREEN])
            rows = [x for x in screen.values() if x["arm"] == arm]
            if len(rows) == 8:
                w = min(rows, key=lambda x: x["mean_bpc"])   # 同一规则，不参照对手
                winners[arm] = dict(g=w["g"], tg=w["tg"], mean_bpc=w["mean_bpc"])
        print("winners", winners, flush=True)
    # ---------------- 最终仲裁（独立 seeds，两种预算口径） ----------------
    final = {}
    if "final" in stages:
        if len(winners) < 3:
            old = json.loads((ROOT / OUT).read_text(encoding="utf-8")) \
                  if (ROOT / OUT).exists() else {}
            winners = old.get("winners", {})
            screen = old.get("screen", screen)
        if len(winners) == 3:
            for label, steps_fn in (("equal_steps", lambda a: STEPS_EQ),
                                    ("equal_compute", lambda a: steps_bud[a])):
                tasks = []
                for arm in ARMS:
                    st = steps_fn(arm)
                    for s in SEED_FINAL:
                        tasks.append((arm, winners[arm]["g"], winners[arm]["tg"], st, s))
                # sgc 在 equal_compute 档 steps 与 equal_steps 相同：复用同一份缓存
                by = run_tasks(sorted(set(tasks)), parallel=not a.serial)
                tab = dict(label=label, steps={a: steps_fn(a) for a in ARMS},
                           mean_bpc={}, sgc_vs_mamba=None, sgc_vs_transformer=None)
                ws = {}
                for arm in ARMS:
                    st = steps_fn(arm)
                    ws[arm] = windows(by, arm, winners[arm]["g"],
                                      winners[arm]["tg"], st, SEED_FINAL)
                    tab["mean_bpc"][arm] = mean_bpc(
                        by, arm, winners[arm]["g"], winners[arm]["tg"],
                        st, SEED_FINAL)
                if all(ws[a] is not None for a in ARMS):
                    tab["sgc_vs_mamba"] = paired(ws["sgc"], ws["mamba"])
                    tab["sgc_vs_transformer"] = paired(ws["sgc"], ws["transformer"])
                final[label] = tab
    # ---------------- F4 公平账 ----------------
    led = active_ledger()
    imp = import_ax5_sgc()
    cache = load_cache()
    r6 = all(
        np.array_equal(np.array(cache[_k("sgc", g, tg, STEPS_EQ, s)]["per_window"]),
                       np.array(imp[_k("sgc", g, tg, STEPS_EQ, s)]["per_window"]))
        for g in GAINS for tg in TOGGLES for s in SEED_SCREEN
        if _k("sgc", g, tg, STEPS_EQ, s) in cache and
           _k("sgc", g, tg, STEPS_EQ, s) in imp)
    src = (ROOT / "scripts/production_train_bench.py").read_text(encoding="utf-8")
    vt = ast.parse(src[src.index("def _rms_norm"):src.index("def mix_sgc")])
    bad = {"scaled_dot_product_attention", "past_key_value", "q_proj",
           "k_proj", "v_proj", "attn_weights", "self_attention", "softmax"}
    ids = {n.id for n in ast.walk(vt) if isinstance(n, ast.Name)}
    gc = subprocess.run([sys.executable, "scripts/production_train_bench.py",
                         "--gradcheck"], cwd=ROOT, capture_output=True,
                        text=True, timeout=600)
    f4 = (led["nominal_non_embed"] == 32800 and r6 and
          not (ids & bad) and gc.returncode == 0)
    # ---------------- F5 生成质量（同算力最终档，三臂同条件） ----------------
    gen = []
    if "equal_compute" in final and final["equal_compute"]["sgc_vs_mamba"]:
        for arm in ARMS:
            gen.append(generation_metrics(arm, winners[arm]["g"],
                                         winners[arm]["tg"], steps_bud[arm]))
    f5 = False
    if gen:
        s = next(x for x in gen if x["arm"] == "sgc")
        f5 = (s["val_bpc"] < s["unigram_entropy"] and s["distinct_3"] > 0.5
              and s["corpus_3gram_hit"] > 0.20
              and s["greedy_top1"] > s["unigram_hit_rate"])
    complete = (len(screen) == 24 and len(winners) == 3 and
                len(final) == 2 and
                all(final[k]["sgc_vs_mamba"] for k in final) and bool(gen))
    gates, failures = {}, []
    if complete:
        ec = final["equal_compute"]
        gates = dict(
            F1=(ec["sgc_vs_mamba"]["mean_diff"] < 0 and
                ec["sgc_vs_mamba"]["ci95"][1] < 0 and
                ec["sgc_vs_mamba"]["wins"] > 72),
            F2=all(t["sgc_vs_transformer"]["ci95"][1] < 0
                   for t in final.values()),
            F3=(len(screen) == 24 and len(final) == 2),
            F4=bool(f4), F5=bool(f5))
        for g in GATES:
            if not gates[g]: failures.append(dict(gate=g))
    verdict = ("INCOMPLETE" if not complete else
               ("GRANTED" if not failures else "DENIED"))
    d = dict(generated_by="scripts/fair_arbitration.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             preregistered_before_results=True, prereg_doc=PREREG,
             grid=dict(gains=list(GAINS), toggles=list(TOGGLES),
                       arms=list(ARMS), seed_screen=list(SEED_SCREEN),
                       seed_final=list(SEED_FINAL), lr=LR,
                       steps_equal=STEPS_EQ,
                       steps_equal_compute=steps_bud),
             fairness=dict(probed_wall_s=budget["wall_s"],
                           ratio_vs_sgc=budget["ratio_vs_sgc"],
                           active_ledger=led,
                           symmetric_grid=True, same_winner_rule=True,
                           independent_final_seeds=True,
                           no_opponent_reuse=False,
                           r6_sgc_import_bitwise=bool(r6),
                           attention_free_in_sgc_norm=not (ids & bad),
                           gradcheck=gc.returncode == 0),
             screen=screen, winners=winners, final=final, generation=gen,
             gates=gates, failures=failures, verdict=verdict,
             cache_file=CACHE, cached_runs=len(cache),
             elapsed_s=round(time.time() - t0, 2),
             boundaries=["判据在产物生成前已固定，不放宽、不挑档、不挑表",
                         "三臂各 8 档筛选 / 各自最优按同一规则 / 独立 seeds 确认",
                         "同步数与同算力两张表全列出",
                         "B2 的 32 个活跃标量差已如实登记，不宣称已消除",
                         "tiny 规模，即使 F1 成立也不等于规模化能力已证实",
                         "与 V1/V2/V3/V4、轴 1~5 各自成立、不得冲抵",
                         "§9 诚实边界不撤销"])
    (ROOT / OUT).write_text(json.dumps(d, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    report(d)
    print("=== winners ===", winners, flush=True)
    for k, t in final.items():
        if t["sgc_vs_mamba"]:
            m = t["sgc_vs_mamba"]
            print(f"  {k}: vs_mamba {m['mean_diff']:+.4f} "
                  f"CI [{m['ci95'][0]:+.4f},{m['ci95'][1]:+.4f}] "
                  f"wins {m['wins']}/144", flush=True)
    print(f"verdict={verdict} F4={f4} F5={f5} -> {OUT} ({d['elapsed_s']}s)")


def report(d):
    W = []; w = W.append
    w("# 公平仲裁（轴 6）：同参 / 同规模 / 同搜索预算 / 同算力预算")
    w("")
    w(f"> **判定 `{d['verdict']}`**。判据见 `docs/FAIRNESS_ARBITRATION_PREREG.md`"
      "（产物生成前固定）。")
    w("> 三臂各得 8 档调优机会、各自最优按同一规则选出、独立 seeds 确认、"
      "同步数与同算力两表全列出。")
    w("")
    w("## 公平账")
    w("")
    led = d["fairness"]["active_ledger"]
    w(f"- 名义 non_embed：{led['nominal_non_embed']}（三臂逐位相同）")
    w(f"- 活跃 non_embed：sgc {led['active_non_embed']['sgc']} / "
      f"mamba {led['active_non_embed']['mamba']} / "
      f"transformer {led['active_non_embed']['transformer']}")
    w(f"- B2 如实登记：{led['note']}")
    w(f"- 探测 wall_s(200 步)：{d['fairness']['probed_wall_s']}")
    w(f"- 同算力步数：{d['grid']['steps_equal_compute']}")
    w("")
    w("## 筛选全表（三臂各 8 档，同 cfg/lr/seeds）")
    w("")
    w("| 臂 | g | toggle | mean bpc |")
    w("|---|---|---|---|")
    for x in d["screen"].values():
        w(f"| {x['arm']} | {x['g']:g} | {int(x['tg'])} | {x['mean_bpc']:.4f} |")
    w("")
    w("## 各自最优（同一规则：自身 bpc 最小，不参照对手）")
    w("")
    for arm, x in d["winners"].items():
        w(f"- {arm}: g={x['g']:g}, toggle={int(x['tg'])}, bpc={x['mean_bpc']:.4f}")
    w("")
    w("## 最终仲裁（独立 seeds 3/4/5，两表全列出）")
    w("")
    w("| 预算口径 | sgc bpc | mamba bpc | tf bpc | sgc−mamba (CI95, 胜窗) | sgc−tf |")
    w("|---|---|---|---|---|---|")
    for k, t in d["final"].items():
        if not t["sgc_vs_mamba"]: continue
        m, z = t["sgc_vs_mamba"], t["sgc_vs_transformer"]
        w(f"| {k} | {t['mean_bpc']['sgc']:.4f} | {t['mean_bpc']['mamba']:.4f} | "
          f"{t['mean_bpc']['transformer']:.4f} | {m['mean_diff']:+.4f} "
          f"[{m['ci95'][0]:+.4f},{m['ci95'][1]:+.4f}] {m['wins']}/144 | "
          f"{z['mean_diff']:+.4f} |")
    w("")
    if d["generation"]:
        w("## 生成质量（同算力最终档，三臂同条件）")
        w("")
        w("| 臂 | val bpc | distinct-3 | 3-gram 命中 | 贪心 top-1 |")
        w("|---|---|---|---|---|")
        for g in d["generation"]:
            w(f"| {g['arm']} | {g['val_bpc']:.4f} | {g['distinct_3']:.4f} | "
              f"{g['corpus_3gram_hit']:.4f} | {g['greedy_top1']:.4f} |")
        w("")
    if d["gates"]:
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
