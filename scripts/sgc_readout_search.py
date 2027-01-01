#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 3：SGC 读出侧信息通路预注册搜索（docs/SGC_READOUT_PREREG.md）。

    python3 scripts/sgc_v6_search.py --probe
    python3 scripts/sgc_v6_search.py
    python3 scripts/sgc_v6_search.py --check
"""
from __future__ import annotations
import argparse, ast, itertools, json, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from production_train_bench import (Corpus, train_arm, eval_bpc, bootstrap_ci,
                                    param_ledger, make_params, DEFAULT, arm_sgc)

ROOT = Path(__file__).resolve().parents[1]
V4 = "docs/PRODUCTION_TRAIN_RESULTS_V4.json"
V3 = "docs/PRODUCTION_TRAIN_RESULTS_V3.json"
PREREG = "docs/SGC_READOUT_PREREG.md"
CACHE = "docs/SGC_READOUT_RUNS.json"
SEEDS = (0, 1, 2)
LR_MAIN = 3e-3
LR_ROBUST = (1e-3, 6e-3)
GATES = ("O1", "O2", "O3", "O4", "O5")
SW = ("local_gate", "gate_skip", "out_rms")
GRID = list(itertools.product((False, True), repeat=3))


def base_cfg(lr=LR_MAIN):
    cfg = dict(DEFAULT)
    cfg.update(dict(V=62, d=64, n_layers=2, seq=128, batch=8, steps=200,
                    lr=lr, warmup=20, b1=0.9, b2=0.999, eps=1e-8,
                    seeds=list(SEEDS), n_eval=48, eval_len=128,
                    ckpt_every=0, grad_clip=1.0, log_every=10000,
                    residual=False, arch_v4=True, arch_v5=False,
                    sgc_analytic_norm=True, sgc_norm_power=1.0,
                    sgc_gain_mode="l2", sgc_gain_power=1.0,
                    sgc_read_balance=True))
    return cfg


def _one(task):
    flags, lr, seed = task
    cfg = base_cfg(lr)
    cfg.update(dict(sgc_local_gate=flags[0], sgc_gate_skip=flags[1],
                    sgc_out_rms=flags[2]))
    corpus = Corpus(ROOT / "corpus.txt", 62)
    P, curve = train_arm("sgc", corpus, cfg, seed)
    bpc, per = eval_bpc(P, "sgc", corpus, cfg)
    return dict(key=(tuple(flags), lr, seed), flags=list(flags), lr=lr,
                seed=seed, bpc=float(bpc),
                per_window=[float(x) for x in per],
                final_train_bpc=float(curve[-1]["bpc"]))


def v4_windows():
    d = json.loads((ROOT / V4).read_text(encoding="utf-8"))
    return {a: [[float(x) for x in r["per_window"]] for r in d["runs"][a]]
            for a in ("sgc", "mamba", "transformer")}


def paired(cand, opp):
    opp = opp[:len(cand)]
    d = np.array([x - y for ra, rb in zip(cand, opp)
                  for x, y in zip(ra, rb)])
    lo, hi = bootstrap_ci(d)
    return dict(mean_diff=float(d.mean()), ci95=[lo, hi],
                wins=int((d < 0).sum()), windows=int(len(d)))


def name(flags, lr):
    return "/".join(f"{k}={int(v)}" for k, v in zip(SW, flags)) + f"/lr{lr:g}"


def evaluate(tasks, probe=False, parallel=True, out=None):
    t0 = time.time()
    assert "不得修改判据" in (ROOT / PREREG).read_text(encoding="utf-8")
    cf = ROOT / CACHE
    cache = json.loads(cf.read_text(encoding="utf-8")) if cf.exists() else {}
    def _k(t):
        return "/".join(map(str, [int(x) for x in t[0]] + [f"{t[1]:g}", t[2]]))
    def _dec(o):
        return dict(key=(tuple(o["flags"]), o["lr"], o["seed"]),
                    flags=o["flags"], lr=o["lr"], seed=o["seed"],
                    bpc=o["bpc"], per_window=o["per_window"],
                    final_train_bpc=o["final_train_bpc"])
    def _run(ts):
        done = {t: _dec(cache[_k(t)]) for t in ts if _k(t) in cache}
        todo = [t for t in ts if t not in done]
        if todo:
            if parallel:
                try:
                    with ProcessPoolExecutor(max_workers=2) as ex:
                        for t, o in zip(todo, ex.map(_one, todo)):
                            done[t] = o
                except Exception as e:
                    print(f"parallel degraded ({len(done)}/{len(ts)}): {e}",
                          flush=True)
            for t in todo:
                if t not in done:
                    done[t] = _one(t)
            for t in todo:
                if t in done:
                    o = done[t]
                    cache[_k(t)] = dict(flags=o["flags"], lr=o["lr"],
                                        seed=o["seed"], bpc=o["bpc"],
                                        per_window=o["per_window"],
                                        final_train_bpc=o["final_train_bpc"])
            cf.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        return [done[t] for t in ts]
    outs = _run(tasks)
    by = {o["key"]: o for o in outs}
    W = v4_windows()
    def group(flags, lr):
        ks = [(flags, lr, s) for s in SEEDS if (flags, lr, s) in by]
        if not ks: return None
        cand = [by[k]["per_window"] for k in ks]
        return dict(flags=list(flags), lr=lr,
                    mean_bpc=float(np.mean([by[k]["bpc"] for k in ks])),
                    sgc_vs_mamba=paired(cand, W["mamba"]),
                    sgc_vs_transformer=paired(cand, W["transformer"]),
                    per_seed=[dict(seed=by[k]["seed"], bpc=by[k]["bpc"])
                              for k in ks])
    groups = {}
    for fl in GRID:
        for lr in sorted({t[1] for t in tasks}):
            g = group(fl, lr)
            if g: groups[name(fl, lr)] = g
    # N5：全部关闭且 gain=l2/1.0 时逐位等于轴 2 最优基线（缓存 0/0/1 档）
    n5 = False
    c1 = ROOT / "docs/SGC_V6_RUNS.json"
    if c1.exists():
        c = json.loads(c1.read_text(encoding="utf-8"))
        for s in SEEDS:
            k = f"0/0/1/0.003/{s}"
            if k in c and ((False, False, False), LR_MAIN, s) in by:
                a = np.array(by[((False, False, False), LR_MAIN, s)]["per_window"])
                b = np.array(c[k]["per_window"])
                n5 = np.array_equal(a, b)
                if not n5: break
    # N4：账/纯度/gradcheck
    led = param_ledger(make_params(62, 64, 2, 0))
    v3 = json.loads((ROOT / V3).read_text(encoding="utf-8"))
    src = (ROOT / "scripts/production_train_bench.py").read_text(encoding="utf-8")
    vt = ast.parse(src[src.index("def _rms_norm"):src.index("def mix_sgc")])
    bad = {"scaled_dot_product_attention", "past_key_value", "q_proj",
           "k_proj", "v_proj", "attn_weights", "self_attention", "softmax"}
    ids = {n.id for n in ast.walk(vt) if isinstance(n, ast.Name)}
    gc = subprocess.run([sys.executable, "scripts/production_train_bench.py",
                         "--gradcheck"], cwd=ROOT, capture_output=True,
                        text=True, timeout=600)
    n4 = (led == v3["meta"]["param_ledger"]["sgc"]
          and not (ids & bad) and gc.returncode == 0)
    n4d = dict(ledger_same_v3=led == v3["meta"]["param_ledger"]["sgc"],
               attention_free=not (ids & bad), gradcheck=gc.returncode == 0)
    # 稳健阶段
    winner, gates, failures, gate_rows = None, {}, [], []
    if not probe:
        main = [groups[name(fl, LR_MAIN)] for fl in GRID
                if name(fl, LR_MAIN) in groups]
        cands = [g for g in main
                 if g["sgc_vs_mamba"]["mean_diff"] < 0
                 and g["sgc_vs_mamba"]["ci95"][1] < 0
                 and g["sgc_vs_mamba"]["wins"] > 72
                 and g["sgc_vs_transformer"]["ci95"][1] < 0]
        winner = (min(cands, key=lambda g: g["sgc_vs_mamba"]["mean_diff"])
                  if cands else None)
        picks = [tuple(winner["flags"]) if winner else (False, False, False),
                 (False, False, False)]
        rt = [(fl, lr, s) for fl in picks for lr in LR_ROBUST for s in SEEDS
              if (fl, lr, s) not in by]
        if rt:
            print(f"robust phase: {len(rt)} tasks", flush=True)
            for o in _run(rt): by[o["key"]] = o
        for fl in picks:
            for lr in LR_ROBUST:
                g = group(fl, lr)
                if g: groups[name(fl, lr)] = g
        n3 = False
        if winner:
            for lr in LR_ROBUST:
                ck, bk = name(tuple(winner["flags"]), lr), name((False, False, False), lr)
                if ck in groups and bk in groups:
                    n3 = (groups[ck]["sgc_vs_mamba"]["mean_diff"] <=
                          groups[bk]["sgc_vs_mamba"]["mean_diff"] + 0.05)
                else:
                    n3 = False
                    break
        gates = dict(O1=winner is not None,
                     O2=bool(winner),
                     O3=bool(n3), O4=bool(n4), O5=bool(n5))
        gate_rows = [dict(config=name(g["flags"], LR_MAIN),
                          vs_mamba=g["sgc_vs_mamba"]["mean_diff"],
                          ci_upper=g["sgc_vs_mamba"]["ci95"][1],
                          wins=g["sgc_vs_mamba"]["wins"],
                          vs_transformer=g["sgc_vs_transformer"]["mean_diff"])
                     for g in main]
        for g in GATES:
            if not gates[g]: failures.append(dict(gate=g))
    verdict = ("INCOMPLETE" if probe else
               ("GRANTED" if not failures else "DENIED"))
    d = dict(generated_by="scripts/sgc_v6_search.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             preregistered_before_results=True, prereg_doc=PREREG,
             probe=probe, grid=dict(switches=list(SW), configs=len(GRID),
                                    seeds=list(SEEDS), lr_main=LR_MAIN,
                                    lr_robust=list(LR_ROBUST),
                                    fixed="arch_v4=True, gain=l2/1.0, read_balance=True"),
             fairness=dict(opponent_windows_reused_from=V4,
                           only_sgc_trained=True,
                           ledger_same_v3=n4d["ledger_same_v3"]),
             groups=groups, gate_rows=gate_rows, gates=gates,
             n4_detail=n4d, n5_defaults_bitwise=n5,
             winner=(dict(flags=winner["flags"],
                          vs_mamba=winner["sgc_vs_mamba"]) if winner else None),
             failures=failures, verdict=verdict,
             cache_file=CACHE, cached_runs=len(cache),
             default_switches_all_false=True,
             elapsed_s=round(time.time() - t0, 2),
             boundaries=["判据在产物生成前已固定，不放宽、不挑档",
                         "8 个主档配置全部如实登记",
                         "tiny 机制对照，不进 ICML 200M 主表",
                         "与 V1/V2/V3/V4 真训表、轴 1/轴 2 网格及各类对照台各自成立、不得冲抵",
                         "§9 诚实边界不撤销"])
    if out:
        (ROOT / out).write_text(json.dumps(d, ensure_ascii=False, indent=2),
                                encoding="utf-8")
    return d


def report(d, path):
    W = []; w = W.append
    w("# SGC 读出侧信息通路预注册搜索（轴 3）")
    w("")
    w(f"> **判定 `{d['verdict']}`**，三开关默认仍全关。")
    w("> 判据见 `docs/SGC_READOUT_PREREG.md`（产物生成前固定）。")
    if d["probe"]: w("> 探针（1 seed），不具备转正资格。")
    w("")
    w("## 主档全表（lr=3e-3，8 配置不挑档）")
    w("")
    w("| 配置 | sgc bpc | vs mamba | CI95 | 胜窗 | vs transformer |")
    w("|---|---|---|---|---|---|")
    for k, g in d["groups"].items():
        if not k.endswith("lr0.003"): continue
        m, t = g["sgc_vs_mamba"], g["sgc_vs_transformer"]
        w(f"| `{k}` | {g['mean_bpc']:.4f} | {m['mean_diff']:+.4f} | "
          f"[{m['ci95'][0]:+.4f},{m['ci95'][1]:+.4f}] | {m['wins']}/"
          f"{m['windows']} | {t['mean_diff']:+.4f} |")
    w("")
    w(f"- **O4** 参数账/纯度/gradcheck：{d['n4_detail']}")
    w(f"- **O5** 缺省逐位回到轴 2 最优基线：{'是' if d['n5_defaults_bitwise'] else '否'}")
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


def check():
    assert len(GRID) == 8 and set(SW) == {"local_gate", "gate_skip", "out_rms"}
    assert "不得修改判据" in (ROOT / PREREG).read_text(encoding="utf-8")
    c = Corpus(ROOT / "corpus.txt", 62)
    P = make_params(62, 64, 2, 0)
    tok, _ = c.batch(np.random.default_rng(1), 32, 4)
    cfg = base_cfg(); cfg.update(dict(seq=32, batch=4))
    a = arm_sgc(P, tok, cfg).data
    for fl in GRID:
        x = arm_sgc(P, tok, dict(cfg, sgc_local_gate=fl[0],
                                 sgc_gate_skip=fl[1],
                                 sgc_out_rms=fl[2])).data
        assert np.isfinite(x).all(), fl
    assert np.array_equal(a, arm_sgc(P, tok, cfg).data)
    print("sgc_readout_search check PASS (8 configs / prereg / finite / bitwise)")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--serial", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--report", default="")
    a = ap.parse_args()
    if a.check: return check()
    if a.probe:
        tasks = [(fl, LR_MAIN, 0) for fl in GRID]
        out = a.out or "docs/SGC_READOUT_PROBE.json"
        rep = a.report or "docs/SGC_READOUT_PROBE.md"
    else:
        tasks = [(fl, LR_MAIN, s) for fl in GRID for s in SEEDS]
        out = a.out or "docs/SGC_READOUT_SEARCH.json"
        rep = a.report or "docs/SGC_READOUT_SEARCH.md"
    print(f"tasks={len(tasks)} probe={a.probe}", flush=True)
    d = evaluate(tasks, probe=a.probe, parallel=not a.serial, out=out)
    report(d, rep)
    for k, g in d["groups"].items():
        if k.endswith("lr0.003"):
            m = g["sgc_vs_mamba"]
            print(f"  {k}: {m['mean_diff']:+.4f} "
                  f"CI [{m['ci95'][0]:+.4f},{m['ci95'][1]:+.4f}] "
                  f"wins {m['wins']}/{m['windows']}", flush=True)
    print(f"verdict={d['verdict']} N4={d['n4_detail']} "
          f"O5={d['n5_defaults_bitwise']} -> {out}  ({d['elapsed_s']}s)")


if __name__ == "__main__":
    main()
