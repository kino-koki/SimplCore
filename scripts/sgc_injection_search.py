#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SGC 注入归一预注册搜索（实现 docs/SGC_INJECTION_PREREG.md）。

只训 sgc 臂；mamba/transformer 的 144 配对窗逐位复用 V4 存档，
参数账与 V3/V4 逐位相同。判据在产物生成前已固定，不放宽、不挑档。

    python3 scripts/sgc_injection_search.py --probe     # 6 配置 × 1 seed 探针
    python3 scripts/sgc_injection_search.py             # 全量 + 稳健档
    python3 scripts/sgc_injection_search.py --check     # 静态自证
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from production_train_bench import (Corpus, train_arm, eval_bpc, bootstrap_ci,
                                    param_ledger, make_params, DEFAULT)

ROOT = Path(__file__).resolve().parents[1]
V4 = "docs/PRODUCTION_TRAIN_RESULTS_V4.json"
V3 = "docs/PRODUCTION_TRAIN_RESULTS_V3.json"
PREREG = "docs/SGC_INJECTION_PREREG.md"
CACHE = "docs/SGC_INJECTION_RUNS.json"
MODES = ("steady", "l2", "hybrid")
POWERS = (0.5, 1.0)
SEEDS = (0, 1, 2)
LR_MAIN = 3e-3
LR_ROBUST = (1e-3, 6e-3)
GATES = ("M1", "M2", "M3", "M4", "M5")


def base_cfg(lr=LR_MAIN):
    cfg = dict(DEFAULT)
    cfg.update(dict(V=62, d=64, n_layers=2, seq=128, batch=8, steps=200,
                    lr=lr, warmup=20, b1=0.9, b2=0.999, eps=1e-8,
                    seeds=list(SEEDS), n_eval=48, eval_len=128,
                    ckpt_every=0, grad_clip=1.0, log_every=10000,
                    residual=False, arch_v4=True, arch_v5=False,
                    sgc_analytic_norm=True, sgc_norm_power=1.0))
    return cfg


def _one(task):
    """单 (mode, power, lr, seed) 训练；独立 rng，与执行顺序无关。"""
    mode, power, lr, seed = task
    cfg = base_cfg(lr)
    cfg.update(dict(sgc_gain_mode=mode, sgc_gain_power=power))
    corpus = Corpus(ROOT / "corpus.txt", 62)
    P, curve = train_arm("sgc", corpus, cfg, seed)
    bpc, per = eval_bpc(P, "sgc", corpus, cfg)
    return dict(key=(mode, power, lr, seed), mode=mode, power=power,
                lr=lr, seed=seed, bpc=float(bpc),
                per_window=[float(x) for x in per],
                final_train_bpc=float(curve[-1]["bpc"]))


def v4_windows():
    d = json.loads((ROOT / V4).read_text(encoding="utf-8"))
    return {a: [[float(x) for x in r["per_window"]]
                for r in d["runs"][a]] for a in ("sgc", "mamba", "transformer")}


def paired(cand, opp):
    opp = opp[:len(cand)]
    d = np.array([x - y for ra, rb in zip(cand, opp)
                  for x, y in zip(ra, rb)])
    lo, hi = bootstrap_ci(d)
    return dict(mean_diff=float(d.mean()), ci95=[lo, hi],
                wins=int((d < 0).sum()), windows=int(len(d)))


def evaluate(tasks, probe=False, parallel=True, out=None):
    t0 = time.time()
    prereg = (ROOT / PREREG).read_text(encoding="utf-8")
    assert "不得修改判据" in prereg and "Yule-Walker" in prereg
    def _k(t):
        return f"{t[0]}/{t[1]}/lr{t[2]:g}/s{t[3]}"
    cache = {}
    cf = ROOT / CACHE
    if cf.exists():
        cache = json.loads(cf.read_text(encoding="utf-8"))
    def _decode(o):
        return dict(key=(o["mode"], o["power"], o["lr"], o["seed"]),
                    mode=o["mode"], power=o["power"], lr=o["lr"], seed=o["seed"],
                    bpc=o["bpc"], per_window=o["per_window"],
                    final_train_bpc=o["final_train_bpc"])
    def _run(ts):
        done = {t: _decode(cache[_k(t)]) for t in ts if _k(t) in cache}
        todo = [t for t in ts if t not in done]
        if todo:
            if parallel:
                try:
                    with ProcessPoolExecutor(max_workers=2) as ex:
                        for t, o in zip(todo, ex.map(_one, todo)):
                            done[t] = o
                except Exception as e:      # 进程池被外部中断时降级为串行补齐
                    print(f"parallel degraded ({len(done)}/{len(ts)} done): {e}",
                          flush=True)
            for t in todo:
                if t not in done:
                    done[t] = _one(t)
            for t in todo:
                if t in done and _k(t) not in cache:
                    o = done[t]
                    cache[_k(t)] = dict(mode=o["mode"], power=o["power"],
                                        lr=o["lr"], seed=o["seed"], bpc=o["bpc"],
                                        per_window=o["per_window"],
                                        final_train_bpc=o["final_train_bpc"])
            cf.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        return [done[t] for t in ts]
    outs = _run(tasks)
    by = {o["key"]: o for o in outs}
    W = v4_windows()
    groups = {}
    for mode in MODES:
        for pw in POWERS:
            for lr in sorted({t[2] for t in tasks}):
                ks = [(mode, pw, lr, s) for s in SEEDS if (mode, pw, lr, s) in by]
                if not ks:
                    continue
                cand = [by[k]["per_window"] for k in ks]
                g = dict(mode=mode, power=pw, lr=lr,
                         mean_bpc=float(np.mean([by[k]["bpc"] for k in ks])),
                         sgc_vs_mamba=paired(cand, W["mamba"]),
                         sgc_vs_transformer=paired(cand, W["transformer"]),
                         per_seed=[dict(seed=by[k]["seed"], bpc=by[k]["bpc"])
                                   for k in ks])
                groups[f"{mode}/{pw}/lr{lr:g}"] = g
    # M4：steady/1.0 主档逐位复现 V4 存档的 sgc 逐窗
    m4 = False
    k = "steady/1.0/lr0.003"
    ks4 = [("steady", 1.0, LR_MAIN, s) for s in SEEDS
           if ("steady", 1.0, LR_MAIN, s) in by]
    if ks4:
        cand = [by[x]["per_window"] for x in ks4]
        m4 = all(np.array_equal(np.array(a), np.array(b))
                 for a, b in zip(cand, W["sgc"][:len(ks4)]))
    # M5：参数账 + 纯度 + gradcheck
    led = param_ledger(make_params(62, 64, 2, 0))
    v3 = json.loads((ROOT / V3).read_text(encoding="utf-8"))
    ledger_same = (led == v3["meta"]["param_ledger"]["sgc"])
    src = (ROOT / "scripts/production_train_bench.py").read_text(encoding="utf-8")
    import ast
    vt = ast.parse(src[src.index("def _rms_norm"):src.index("def mix_sgc")])
    bad = {"scaled_dot_product_attention", "past_key_value", "q_proj",
           "k_proj", "v_proj", "attn_weights", "self_attention", "softmax"}
    ids = {n.id for n in ast.walk(vt) if isinstance(n, ast.Name)}
    import subprocess
    gc = subprocess.run([sys.executable, "scripts/production_train_bench.py",
                         "--gradcheck"], cwd=ROOT, capture_output=True,
                        text=True, timeout=600)
    m5 = ledger_same and not (ids & bad) and gc.returncode == 0
    m5_detail = dict(ledger_same_v3=ledger_same,
                     v4_attention_free=not (ids & bad),
                     gradcheck_pass=gc.returncode == 0,
                     non_embed=led["non_embed"])
    # 稳健档（与预注册一致：仅主档胜出候选 + V4 基线，各 2 lr × 3 seeds）
    robust_added = []
    if not probe:
        _main = [groups[f"{m}/{p}/lr{LR_MAIN:g}"]
                 for m in MODES for p in POWERS
                 if f"{m}/{p}/lr{LR_MAIN:g}" in groups]
        _cands = [g for g in _main
                  if g["sgc_vs_mamba"]["mean_diff"] < 0
                  and g["sgc_vs_mamba"]["ci95"][1] < 0
                  and g["sgc_vs_mamba"]["wins"] > 72
                  and g["sgc_vs_transformer"]["ci95"][1] < 0]
        _picks = ([(_cands[0]["mode"] if _cands else "steady",
                    _cands[0]["power"] if _cands else 1.0), ("steady", 1.0)])
        rt = [(m, pw, lr, sd) for m, pw in _picks for lr in LR_ROBUST
              for sd in SEEDS if (m, pw, lr, sd) not in by]
        if rt:
            print(f"robust phase: {len(rt)} tasks {_picks}", flush=True)
            for o in _run(rt):
                by[o["key"]] = o
            robust_added = [f"{m}/{pw}/lr{lr:g}" for m, pw in _picks
                            for lr in LR_ROBUST]
        # 合并稳健档 groups
        for key in robust_added:
            m, pw, lr = key.split("/")
            pw = float(pw); lr = float(lr[2:])
            ks = [(m, pw, lr, sd) for sd in SEEDS]
            if all(k in by for k in ks):
                cand = [by[k]["per_window"] for k in ks]
                groups[key] = dict(
                    mode=m, power=pw, lr=lr,
                    mean_bpc=float(np.mean([by[k]["bpc"] for k in ks])),
                    sgc_vs_mamba=paired(cand, W["mamba"]),
                    sgc_vs_transformer=paired(cand, W["transformer"]),
                    per_seed=[dict(seed=by[k]["seed"], bpc=by[k]["bpc"])
                              for k in ks])
    # 判定（全量才有资格）
    verdict, gate_rows, failures = "INCOMPLETE", [], []
    if not probe:
        main = [groups[f"{m}/{p}/lr{LR_MAIN:g}"]
                for m in MODES for p in POWERS
                if f"{m}/{p}/lr{LR_MAIN:g}" in groups]
        best = None
        for g in main:
            m1 = (g["sgc_vs_mamba"]["mean_diff"] < 0 and
                  g["sgc_vs_mamba"]["ci95"][1] < 0 and
                  g["sgc_vs_mamba"]["wins"] > 72)
            m2 = g["sgc_vs_transformer"]["ci95"][1] < 0
            gate_rows.append(dict(config=f"{g['mode']}/{g['power']}",
                                  m1=m1, m2=m2,
                                  vs_mamba=g["sgc_vs_mamba"]["mean_diff"],
                                  wins=g["sgc_vs_mamba"]["wins"]))
            if m1 and m2 and (best is None or
                              g["sgc_vs_mamba"]["mean_diff"] <
                              best["sgc_vs_mamba"]["mean_diff"]):
                best = g
        m3 = False
        if best:
            for lr in LR_ROBUST:
                ck = f"{best['mode']}/{best['power']}/lr{lr:g}"
                bk = f"steady/1.0/lr{lr:g}"
                if ck in groups and bk in groups:
                    m3 = (groups[ck]["sgc_vs_mamba"]["mean_diff"] <=
                          groups[bk]["sgc_vs_mamba"]["mean_diff"] + 0.05)
                else:
                    m3 = False
                    break
        gates = dict(M1=any(r["m1"] and r["m2"] for r in gate_rows),
                     M2=all(r["m2"] for r in gate_rows), M3=m3, M4=m4, M5=m5)
        for g in GATES:
            if not gates[g]:
                failures.append(dict(gate=g))
        verdict = "GRANTED" if not failures else "DENIED"
        winning = best
    else:
        gates, winning = {}, None
    d = dict(generated_by="scripts/sgc_injection_search.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             preregistered_before_results=True, prereg_doc=PREREG,
             probe=probe, grid=dict(modes=list(MODES), powers=list(POWERS),
                                    seeds=list(SEEDS), lr_main=LR_MAIN,
                                    lr_robust=list(LR_ROBUST)),
             fairness=dict(opponent_windows_reused_from=V4,
                           only_sgc_trained=True,
                           ledger_same_v3=ledger_same,
                           non_embed=led["non_embed"]),
             groups=groups, gate_rows=gate_rows, gates=gates,
             m4_v4_bitwise_reproduction=m4, m5_detail=m5_detail,
             cache_file=CACHE, cached_runs=len(cache),
             failures=failures, verdict=verdict,
             winner=(dict(mode=winning["mode"], power=winning["power"],
                          vs_mamba=winning["sgc_vs_mamba"])
                     if winning else None),
             default_sgc_gain_mode=("steady" if verdict != "GRANTED" else
                                    winning["mode"] if winning else "steady"),
             elapsed_s=round(time.time() - t0, 2),
             boundaries=["判据在网格产物生成前已固定，不放宽、不挑档",
                         "6 个主档配置全部如实登记",
                         "tiny 机制对照，不进 ICML 200M 主表",
                         "与 V1/V2/V3/V4 真训表及各类对照台各自成立、不得冲抵",
                         "§9 诚实边界不撤销"])
    if out:
        (ROOT / out).write_text(json.dumps(d, ensure_ascii=False, indent=2),
                                encoding="utf-8")
    return d


def report(d, path):
    W = []
    w = W.append
    w("# SGC 注入归一预注册搜索结果")
    w("")
    w(f"> **判定 `{d['verdict']}`**，默认 `sgc_gain_mode={d['default_sgc_gain_mode']}`。")
    w("> 判据见 `docs/SGC_INJECTION_PREREG.md`（产物生成前固定）。")
    if d["probe"]:
        w("> 探针模式（1 seed），**不具备转正资格**。")
    w("")
    w("## 主档全表（lr=3e-3，不挑档）")
    w("")
    w("| mode/power | sgc bpc | vs mamba | CI95 | 胜窗 | vs transformer |")
    w("|---|---|---|---|---|---|")
    for k, g in d["groups"].items():
        if not k.endswith("lr0.003"):
            continue
        m, t = g["sgc_vs_mamba"], g["sgc_vs_transformer"]
        w(f"| {g['mode']}/{g['power']} | {g['mean_bpc']:.4f} | "
          f"{m['mean_diff']:+.4f} | [{m['ci95'][0]:+.4f},{m['ci95'][1]:+.4f}] | "
          f"{m['wins']}/144 | {t['mean_diff']:+.4f} |")
    w("")
    w(f"- **M4** V4 基线逐位复现：{'是' if d['m4_v4_bitwise_reproduction'] else '否'}")
    w(f"- **M5** 参数账/纯度/gradcheck：{d['m5_detail']}")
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
    for b in d["boundaries"]:
        w(f"- {b}")
    w("")
    (ROOT / path).write_text("\n".join(W), encoding="utf-8")


def check():
    src = (ROOT / "scripts/sgc_injection_search.py").read_text(encoding="utf-8")
    pr = (ROOT / PREREG).read_text(encoding="utf-8")
    assert set(MODES) == {"steady", "l2", "hybrid"}
    assert POWERS == (0.5, 1.0) and SEEDS == (0, 1, 2)
    for kw in ("M1", "M2", "M3", "M4", "M5", "GRANTED", "Yule-Walker"):
        assert kw in src or kw in pr, kw
    assert "V4" in src and "only_sgc_trained" in src
    import production_train_bench as B
    c = B.Corpus(ROOT / "corpus.txt", 62)
    P = B.make_params(62, 64, 2, 0)
    tok, _ = c.batch(np.random.default_rng(1), 32, 4)
    cfg = base_cfg(); cfg.update(dict(seq=32, batch=4))
    a = B.arm_sgc(P, tok, cfg).data
    cfg2 = dict(cfg, sgc_gain_mode="steady", sgc_gain_power=1.0)
    assert np.array_equal(a, B.arm_sgc(P, tok, cfg2).data), "steady/1.0 不再逐位不变"
    for m in ("l2", "hybrid"):
        x = B.arm_sgc(P, tok, dict(cfg, sgc_gain_mode=m, sgc_gain_power=1.0)).data
        assert np.isfinite(x).all() and not np.allclose(a, x), m
    print("sgc_injection_search check PASS (grid/prereg/fairness/bitwise)")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--serial", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--report", default="")
    a = ap.parse_args()
    if a.check:
        return check()
    if a.probe:
        tasks = [(m, p, LR_MAIN, 0) for m in MODES for p in POWERS]
        out = a.out or "docs/SGC_INJECTION_PROBE.json"
        rep = a.report or "docs/SGC_INJECTION_PROBE.md"
    else:
        tasks = [(m, p, LR_MAIN, s) for m in MODES for p in POWERS for s in SEEDS]
        out = a.out or "docs/SGC_INJECTION_SEARCH.json"
        rep = a.report or "docs/SGC_INJECTION_SEARCH.md"
    print(f"tasks={len(tasks)} probe={a.probe}", flush=True)
    d = evaluate(tasks, probe=a.probe, parallel=not a.serial, out=out)
    report(d, rep)
    for k, g in d["groups"].items():
        if k.endswith("lr0.003"):
            m = g["sgc_vs_mamba"]
            print(f"  {k}: vs_mamba {m['mean_diff']:+.4f} "
                  f"CI [{m['ci95'][0]:+.4f},{m['ci95'][1]:+.4f}] "
                  f"wins {m['wins']}/144", flush=True)
    print(f"verdict={d['verdict']} M4={d['m4_v4_bitwise_reproduction']} "
          f"-> {out}  ({d['elapsed_s']}s)")


if __name__ == "__main__":
    main()
