#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 4：完整三臂真训共同 lr 网格 + 生成质量硬判据。

实现 docs/FULL_ARM_GRID_PREREG.md；判据在产物生成前固定，不放宽、不挑档。
**三臂全部真训，不复用任何对手臂旧读数**（与轴 1/2/3 的机制对照不同）。

    python3 scripts/full_arm_grid.py --check
    python3 scripts/full_arm_grid.py              # 3 lr × 3 臂 × 3 seeds
    python3 scripts/full_arm_grid.py --lr 0.006  # 单档补跑
"""
from __future__ import annotations
import argparse, ast, collections, json, math, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from production_train_bench import (Corpus, train_arm, eval_bpc, bootstrap_ci,
                                    param_ledger, make_params, DEFAULT, ARMS,
                                    ARM_FN, save_ckpt)
import lm_learnability_bench as lm

ROOT = Path(__file__).resolve().parents[1]
PREREG = "docs/FULL_ARM_GRID_PREREG.md"
V4 = "docs/PRODUCTION_TRAIN_RESULTS_V4.json"
CACHE = "docs/FULL_ARM_GRID_RUNS.json"
LRS = (1e-3, 3e-3, 6e-3)
SEEDS = (0, 1, 2)
GATES = ("P1", "P2", "P3", "P4", "P5")


def base_cfg(lr):
    cfg = dict(DEFAULT)
    cfg.update(dict(V=62, d=64, n_layers=2, seq=128, batch=8, steps=200,
                    lr=lr, warmup=20, b1=0.9, b2=0.999, eps=1e-8,
                    seeds=list(SEEDS), n_eval=48, eval_len=128,
                    ckpt_every=0, grad_clip=1.0, log_every=10000,
                    residual=False, arch_v4=True, arch_v5=False,
                    sgc_analytic_norm=True, sgc_norm_power=1.0,
                    sgc_gain_mode="l2", sgc_gain_power=1.0,
                    sgc_read_balance=True, sgc_gate_skip=True))
    return cfg


def _one(task):
    lr, arm, seed = task
    cfg = base_cfg(lr)
    corpus = Corpus(ROOT / "corpus.txt", 62)
    P, curve = train_arm(arm, corpus, cfg, seed)
    bpc, per = eval_bpc(P, arm, corpus, cfg)
    return dict(key=(lr, arm, seed), lr=lr, arm=arm, seed=seed,
                bpc=float(bpc), per_window=[float(x) for x in per],
                final_train_bpc=float(curve[-1]["bpc"]))


def paired(cand, opp):
    d = np.array([x - y for ra, rb in zip(cand, opp)
                  for x, y in zip(ra, rb)])
    lo, hi = bootstrap_ci(d)
    return dict(mean_diff=float(d.mean()), ci95=[lo, hi],
                wins=int((d < 0).sum()), windows=int(len(d)))


def load_cache():
    p = ROOT / CACHE
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _k(lr, arm, seed):
    return f"{lr:g}/{arm}/{seed}"


def run_tasks(tasks, parallel=True):
    cache = load_cache()
    def _dec(o):
        return dict(key=(o["lr"], o["arm"], o["seed"]), lr=o["lr"],
                    arm=o["arm"], seed=o["seed"], bpc=o["bpc"],
                    per_window=o["per_window"],
                    final_train_bpc=o["final_train_bpc"])
    done = {t: _dec(cache[_k(*t)]) for t in tasks if _k(*t) in cache}
    todo = [t for t in tasks if t not in done]
    if todo:
        print(f"train phase: {len(todo)} tasks (cached {len(done)})", flush=True)
        if parallel:
            try:
                with ProcessPoolExecutor(max_workers=2) as ex:
                    for t, o in zip(todo, ex.map(_one, todo)):
                        done[t] = o
            except Exception as e:
                print(f"parallel degraded ({len(done)}/{len(tasks)}): {e}",
                      flush=True)
        for t in todo:
            if t not in done:
                done[t] = _one(t)
        for t in todo:
            if t in done:
                o = done[t]
                cache[_k(*t)] = dict(lr=o["lr"], arm=o["arm"], seed=o["seed"],
                                     bpc=o["bpc"], per_window=o["per_window"],
                                     final_train_bpc=o["final_train_bpc"])
        (ROOT / CACHE).write_text(json.dumps(cache, ensure_ascii=False),
                                  encoding="utf-8")
    return {t: done[t] for t in tasks}


def generation_metrics(lr, arm, seed=0):
    """与 lm_learnability_bench 同源的自回归生成诊断（同条件）。"""
    cfg = base_cfg(lr)
    corpus = Corpus(str(ROOT / "corpus.txt"), cfg["V"])
    P, _ = train_arm(arm, corpus, cfg, seed)
    val_bpc, _ = eval_bpc(P, arm, corpus, cfg)
    uniform = math.log2(corpus.V)
    uni_h = lm.unigram_entropy(corpus.train)
    top3 = lm.ngram_hitrate(corpus.train, 3, 200)
    gacc = lm.greedy_accuracy(P, arm, corpus, cfg)
    gen = lm.generate(P, arm, cfg, corpus.val[:32], n_new=400,
                      temperature=1.0, seed=seed)
    gen_new = gen[32:]
    d3, d5 = lm.distinct_n(gen_new, 3), lm.distinct_n(gen_new, 5)
    hit3 = sum(tuple(gen_new[i:i+3]) in top3
               for i in range(len(gen_new)-2)) / max(len(gen_new)-2, 1)
    c = collections.Counter(int(x) for x in corpus.train)
    n = sum(c.values())
    p_corpus = {k: v / n for k, v in c.items()}
    cg = collections.Counter(int(x) for x in gen_new)
    ng = sum(cg.values())
    p_gen = {k: v / ng for k, v in cg.items()}
    tv = lm.tv_distance(p_corpus, p_gen)
    uni_hit = max(p_corpus.values())
    return dict(arm=arm, lr=lr, val_bpc=float(val_bpc),
                uniform=float(uniform), unigram_entropy=float(uni_h),
                distinct_3=float(d3), distinct_5=float(d5),
                corpus_3gram_hit=float(hit3), greedy_top1=float(gacc),
                unigram_hit_rate=float(uni_hit), unigram_tv=float(tv),
                sample_head="".join({v: k for k, v in corpus.stoi.items()}[int(x)]
                                    for x in gen_new[:80]))


def check():
    s = (ROOT / PREREG).read_text(encoding="utf-8")
    assert "不得修改判据" in s and "P5" in s
    assert LRS == (1e-3, 3e-3, 6e-3) and SEEDS == (0, 1, 2)
    cfg = base_cfg(3e-3)
    assert cfg["sgc_gain_mode"] == "l2" and cfg["sgc_gate_skip"] is True
    assert cfg["sgc_read_balance"] is True
    led = param_ledger(make_params(62, 64, 2, 0))
    v4 = json.loads((ROOT / V4).read_text(encoding="utf-8"))
    assert led == v4["meta"]["param_ledger"]["sgc"], "参数账偏离 V4"
    assert "全部真训" in s and "不复用任何对手臂旧读数" in s
    print("full_arm_grid check PASS (prereg / 3 lr / 3 arms / ledger / fairness)")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--serial", action="store_true")
    ap.add_argument("--out", default="docs/FULL_ARM_GRID.json")
    ap.add_argument("--report", default="docs/FULL_ARM_GRID_REPORT.md")
    a = ap.parse_args()
    if a.check:
        return check()
    t0 = time.time()
    lrs = (a.lr,) if a.lr is not None else LRS
    tasks = [(lr, arm, sd) for lr in lrs for arm in ARMS for sd in SEEDS]
    print(f"tasks={len(tasks)} lrs={lrs}", flush=True)
    by = run_tasks(tasks, parallel=not a.serial)
    cache = load_cache()
    # 只用本轮 lr 档，且必须三臂三 seed 齐全
    rows = []
    for lr in lrs:
        ks = [(lr, arm, sd) for arm in ARMS for sd in SEEDS]
        if not all(k in by for k in ks):
            print(f"lr={lr:g} incomplete, skip row", flush=True)
            continue
        w = {arm: [by[(lr, arm, sd)]["per_window"] for sd in SEEDS]
             for arm in ARMS}
        row = dict(lr=lr,
                   mean_bpc={arm: float(np.mean([by[(lr, arm, sd)]["bpc"]
                                                for sd in SEEDS]))
                             for arm in ARMS},
                   sgc_vs_mamba=paired(w["sgc"], w["mamba"]),
                   sgc_vs_transformer=paired(w["sgc"], w["transformer"]))
        rows.append(row)
    rows.sort(key=lambda r: r["lr"])
    # R4 公平自检：lr=3e-3 的 mamba/transformer 逐位复现 V4
    v4 = json.loads((ROOT / V4).read_text(encoding="utf-8"))
    r4 = False
    if any(abs(r["lr"] - 3e-3) < 1e-12 for r in rows):
        for arm in ("mamba", "transformer"):
            v = [[float(x) for x in rec["per_window"]]
                 for rec in v4["runs"][arm]]
            w = [by[(3e-3, arm, sd)]["per_window"] for sd in SEEDS]
            r4 = all(np.array_equal(np.array(x), np.array(y))
                     for x, y in zip(v, w))
            if not r4: break
    # P4：账 / 纯度 / gradcheck
    led = param_ledger(make_params(62, 64, 2, 0))
    led_ok = led == v4["meta"]["param_ledger"]["sgc"]
    src = (ROOT / "scripts/production_train_bench.py").read_text(encoding="utf-8")
    vt = ast.parse(src[src.index("def _rms_norm"):src.index("def mix_sgc")])
    bad = {"scaled_dot_product_attention", "past_key_value", "q_proj",
           "k_proj", "v_proj", "attn_weights", "self_attention", "softmax"}
    ids = {n.id for n in ast.walk(vt) if isinstance(n, ast.Name)}
    gc = subprocess.run([sys.executable, "scripts/production_train_bench.py",
                         "--gradcheck"], cwd=ROOT, capture_output=True,
                        text=True, timeout=600)
    p4 = led_ok and not (ids & bad) and gc.returncode == 0
    # 生成质量（最优 lr 档，三臂同条件）
    gen = []
    best_lr = None
    complete = (len(rows) == len(LRS))
    if complete:
        cands = [r for r in rows if r["sgc_vs_mamba"]["ci95"][1] < 0]
        best_lr = (min(cands, key=lambda r: r["sgc_vs_mamba"]["mean_diff"])["lr"]
                   if cands else
                   min(rows, key=lambda r: r["sgc_vs_mamba"]["mean_diff"])["lr"])
        for arm in ARMS:
            gen.append(generation_metrics(best_lr, arm))
    p5 = False
    if gen:
        s = gen[0]
        p5 = (s["val_bpc"] < s["unigram_entropy"] and
              s["distinct_3"] > 0.5 and
              s["corpus_3gram_hit"] > 0.20 and
              s["greedy_top1"] > s["unigram_hit_rate"])
    # 判定
    gates, failures = {}, []
    if complete:
        gates = dict(
            P1=any(r["sgc_vs_mamba"]["mean_diff"] < 0 and
                   r["sgc_vs_mamba"]["ci95"][1] < 0 and
                   r["sgc_vs_mamba"]["wins"] > 72 for r in rows),
            P2=all(r["sgc_vs_transformer"]["ci95"][1] < 0 for r in rows),
            P3=len(rows) == 3,
            P4=bool(p4), P5=bool(p5))
        for g in GATES:
            if not gates[g]: failures.append(dict(gate=g))
    verdict = ("INCOMPLETE" if not complete else
               ("GRANTED" if not failures else "DENIED"))
    d = dict(generated_by="scripts/full_arm_grid.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             preregistered_before_results=True, prereg_doc=PREREG,
             grid=dict(lrs=list(LRS), arms=list(ARMS), seeds=list(SEEDS),
                       fixed="sgc: gain=l2/1.0 + read_balance + gate_skip, "
                             "arch_v4, zero new params, LTI"),
             fairness=dict(all_arms_trained=True,
                           opponent_windows_reused=False,
                           same_cfg_same_lr_same_seeds=True,
                           ledger_same_v4=led_ok,
                           v4_mamba_transformer_bitwise=r4),
             rows=rows, generation=gen, generation_lr=best_lr,
             p4_detail=dict(ledger_same_v4=led_ok,
                            attention_free=not (ids & bad),
                            gradcheck=gc.returncode == 0),
             gates=gates, failures=failures, verdict=verdict,
             cache_file=CACHE, cached_runs=len(cache),
             elapsed_s=round(time.time() - t0, 2),
             boundaries=["判据在产物生成前已固定，不放宽、不挑档",
                         "三档共同 lr 全部如实登记",
                         "三臂全部真训、不复用旧对手臂读数",
                         "tiny 规模，不是 350m/1b/3b 配方",
                         "与 V1/V2/V3/V4 真训表、轴 1/2/3 网格、"
                         "§1.1 机制对照台各自成立、不得冲抵",
                         "§9 诚实边界不撤销"])
    (ROOT / a.out).write_text(json.dumps(d, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    report(d, a.report)
    for r in rows:
        m, t = r["sgc_vs_mamba"], r["sgc_vs_transformer"]
        print(f"  lr={r['lr']:g}: vs_mamba {m['mean_diff']:+.4f} "
              f"CI [{m['ci95'][0]:+.4f},{m['ci95'][1]:+.4f}] "
              f"wins {m['wins']}/{m['windows']} | vs_tf {t['mean_diff']:+.4f}",
              flush=True)
    print(f"verdict={verdict} R4={r4} P4={p4} P5={p5} "
          f"-> {a.out}  ({d['elapsed_s']}s)")


def report(d, path):
    W = []; w = W.append
    w("# 完整三臂真训共同 lr 网格 + 生成质量（轴 4）")
    w("")
    w(f"> **判定 `{d['verdict']}`**。判据见 `docs/FULL_ARM_GRID_PREREG.md`"
      "（产物生成前固定）。")
    w("> 三臂**全部真训、不复用旧对手臂读数**；三档共同 lr 全列出、不挑档。")
    w("")
    w("| lr | sgc bpc | mamba bpc | tf bpc | sgc−mamba (CI95, 胜窗) | sgc−tf |")
    w("|---|---|---|---|---|---|")
    for r in d["rows"]:
        m, t = r["sgc_vs_mamba"], r["sgc_vs_transformer"]
        w(f"| {r['lr']:g} | {r['mean_bpc']['sgc']:.4f} | "
          f"{r['mean_bpc']['mamba']:.4f} | {r['mean_bpc']['transformer']:.4f} | "
          f"{m['mean_diff']:+.4f} [{m['ci95'][0]:+.4f},{m['ci95'][1]:+.4f}] "
          f"{m['wins']}/{m['windows']} | {t['mean_diff']:+.4f} |")
    w("")
    if d["generation"]:
        w(f"## 生成质量（lr={d['generation_lr']:g}，三臂同条件）")
        w("")
        w("| 臂 | val bpc | distinct-3 | 3-gram 命中 | 贪心 top-1 | unigram TV |")
        w("|---|---|---|---|---|---|")
        for g in d["generation"]:
            w(f"| {g['arm']} | {g['val_bpc']:.4f} | {g['distinct_3']:.4f} | "
              f"{g['corpus_3gram_hit']:.4f} | {g['greedy_top1']:.4f} | "
              f"{g['unigram_tv']:.4f} |")
        w("")
        w(f"语料 unigram 熵 {d['generation'][0]['unigram_entropy']:.4f}、"
          f"uniform {d['generation'][0]['uniform']:.4f}、"
          f"unigram 命中率 {d['generation'][0]['unigram_hit_rate']:.4f}。")
        w("")
        w("生成样本（sgc 前 80 字符）：")
        w("")
        w("```")
        w(d["generation"][0]["sample_head"].replace("\n", " "))
        w("```")
    w("")
    w(f"- **公平**：V4 的 mamba/transformer 逐位复现 "
      f"{'是' if d['fairness']['v4_mamba_transformer_bitwise'] else '否'}；"
      f"P4 账/纯度/gradcheck {d['p4_detail']}")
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
    (ROOT / path).write_text("\n".join(W), encoding="utf-8")


if __name__ == "__main__":
    main()
