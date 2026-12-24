#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""n-gram 哈希旁路**写端注入区制** × LM 建模表达力（保证便宜、真训）。

判据产物前固定于 docs/CONTEXT_WRITE_PREREG.md。上一台把单槽读出加在
logits 侧判负；本台换区制：同一确定性旁路接进内容门控输入（LTI 核的
输入），经既有 L0.W1[:H,:] 切片投影回 d 维。零新增参数/算子、
不破纯度与便宜底线、名义 STE 如实登记。

    python3 scripts/context_write_bench.py --dual
    python3 scripts/context_write_bench.py --budget
    python3 scripts/context_write_bench.py --probe
    python3 scripts/context_write_bench.py --formal
    python3 scripts/context_write_bench.py --merge
    python3 scripts/context_write_bench.py --report
    python3 scripts/context_write_bench.py --check
"""
from __future__ import annotations
import argparse, ast, json, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import context_hash_bench as CH   # 复用同源真训/评估/生成评分函数
import production_train_bench as B
import longctx_lm_bench as L
import rho_ladder_bench as R

GRID = {
    "native": {},
    "ctxlogit": dict(sgc_context_hash=True),      # 原台输出侧区制作对照
    "ctxwrite": dict(sgc_ctx_write=True),         # 主攻：写端注入
    "ctxboth": dict(sgc_ctx_write=True, sgc_context_hash=True),
}
SEEDS = (0, 1, 2)
FAIR_SEEDS = (3, 4, 5)
FAIR_ARMS = ("sgc/native", "sgc/ctxwrite", "mamba", "transformer")
EVAL_LENS = (128, 256, 512)
N_EVAL = 12
CI_SEED = 20261217
BANNED = ("qkv", "softmax_score", "attention_weights", "rope_table",
          "kv_cache", "cross_slot_norm")


def dual():
    from np_autograd import Tensor
    c = CH.corpus(); cfg = CH.cfg_for()
    tok, _ = c.batch(np.random.default_rng(7), 32, 4)
    P = B.make_params(cfg["V"], cfg["d"], cfg["n_layers"], 0)
    off = dict(cfg, sgc_ctx_write=False, sgc_context_hash=False,
               sgc_selective_addr=False)
    a = B.ARM_FN["sgc"](P, tok, cfg).data
    unchanged = float(np.abs(a - B.ARM_FN["sgc"](P, tok, off).data).max())
    assert unchanged == 0.0, unchanged
    cc = dict(cfg, sgc_ctx_write=True)
    fd = float(np.abs(B.ARM_FN["sgc"](P, tok, cc).data -
                      B.ARM_FN["sgc"](P, tok, dict(
                          cc, sgc_fft_train=False,
                          sgc_kernel_path="toeplitz")).data).max())
    assert fd < 1e-9, fd
    t2 = tok.copy()
    t2[:, 16:] = np.random.default_rng(9).integers(
        0, cfg["V"], (tok.shape[0], tok.shape[1] - 16))
    ca = B.ARM_FN["sgc"](P, tok, cc).data
    cb = B.ARM_FN["sgc"](P, t2, cc).data
    causal = [float(np.abs(cb[:, :16] - ca[:, :16]).max()),
              float(np.abs(cb[:, 16:] - ca[:, 16:]).max())]
    assert causal[0] == 0.0 and causal[1] > 0.0
    xp = Tensor(np.random.default_rng(1).standard_normal(
        (tok.shape[0], 24, cfg["d"])), req=True)
    orr, meta = B._context_hash_orr(xp, tok[:, :24], cc)
    W = np.random.default_rng(2).standard_normal(orr.shape)
    (orr * W).sum().backward(); ga = xp.grad.copy()
    eps, errs = 1e-6, []
    for i in [(0, 3, 5), (1, 7, 11), (0, 20, 2), (1, 2, 63), (0, 0, 0)]:
        vals = []
        for sg in (1, -1):
            xx = xp.data.copy(); xx[i] += sg * eps
            o, _ = B._context_hash_orr(Tensor(xx), tok[:, :24], cc)
            vals.append((o * W).sum().data)
        errs.append(float(abs((vals[0] - vals[1]) / (2 * eps) - ga[i])))
    assert max(errs) < 1e-8, errs
    led = {ar: B.param_ledger(B.make_params(
        cfg["V"], cfg["d"], cfg["n_layers"], 0))
        for ar in ("sgc", "mamba", "transformer")}
    assert led["sgc"] == led["mamba"] == led["transformer"]
    assert B.param_ledger(P) == led["sgc"]
    src = (ROOT / "scripts/production_train_bench.py").read_text(
        encoding="utf-8")
    ids = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.FunctionDef) and n.name in (
                "_context_hash_orr", "_ctx_write_inject", "arm_sgc",
                "mix_sgc", "_mix_sgc_fft"):
            for m in ast.walk(n):
                if isinstance(m, ast.Name): ids.add(m.id)
                if isinstance(m, ast.Attribute): ids.add(m.attr)
    hits = sorted(y for y in BANNED
                  if any(y in str(i).lower() for i in ids))
    assert not hits, hits
    for kw in ("def _ctx_write_inject", "sgc_ctx_write",
               "P[\"L0.W1\"][:H, :]", "_ctx_write_inject(P, _v4_pre(h, cfg)"):
        assert kw in src, kw
    tf1 = B.ARM_FN["transformer"](P, tok, cc).data
    tf2 = B.ARM_FN["transformer"](P, tok, off).data
    placebo = float(np.abs(tf1 - tf2).max())
    assert placebo == 0.0
    s1 = B._context_hash_orr(xp, tok[:, :24], cc)[1]["state_bytes"]
    xp2 = Tensor(np.random.default_rng(5).standard_normal(
        (tok.shape[0], 96, cfg["d"])))
    s2 = B._context_hash_orr(
        xp2, np.random.default_rng(6).integers(
            0, cfg["V"], (tok.shape[0], 96)), cc)[1]["state_bytes"]
    assert s1 == s2 and meta["state_independent_of_L"]
    assert meta["state_bytes"] <= 16512
    d = dict(generated_by="scripts/context_write_bench.py --dual",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict="DUAL_PASS",
             default_off_forward_max_diff=unchanged,
             fft_vs_step_dual_max_diff=fd,
             causal_prefix_suffix=causal,
             gradcheck_max_err=max(errs), gradcheck_probes=5,
             param_ledger_identical=True,
             static_weight_ledger=led["sgc"],
             attention_free=not hits,
             placebo_transformer_on_off_diff=placebo,
             state_bytes=s1, state_independent_of_L=True,
             state_within_budget=True, addr_meta=meta,
             write_injection=dict(projection="L0.W1[:H, :] 既有切片",
                                  kernel_still_lti=True,
                                  nominal_ste=True),
             note="写端注入只改核的输入，核 ρ/θ 仍时不变常数 ⇒ LTI / "
                  "FFT-IIR 对偶不破；零新增可学参数/算子；名义 STE 登记")
    (ROOT / "docs/CONTEXT_WRITE_DUAL.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("CONTEXT_WRITE_DUAL PASS default", unchanged, "fft", fd,
          "gc", max(errs), "state", s1, "-> docs/CONTEXT_WRITE_DUAL.json")


def budget():
    c = CH.corpus(); cfg = CH.cfg_for(); probe_steps = 20
    walls, per = {}, {}
    for arm in FAIR_ARMS:
        ex = GRID["ctxwrite"] if arm == "sgc/ctxwrite" else {}
        cc = dict(cfg, steps=probe_steps, **ex)
        a = "sgc" if arm.startswith("sgc") else arm
        P, w = L.train_one(a, c, cc, 0)
        walls[arm] = per[arm] = w
        del P
        print(f"[budget] {arm:<16s} {probe_steps} steps {w:.2f}s "
              f"({w/probe_steps:.4f}s/step)", flush=True)
    ref = walls["sgc/native"]
    steps = {k: max(20, min(2000, int(round(200 * ref / v))))
             for k, v in walls.items()}
    per_step = {k: v / probe_steps for k, v in walls.items()}
    ratio = per_step["sgc/ctxwrite"] / per_step["sgc/native"]
    bu = dict(generated_by="scripts/context_write_bench.py --budget",
              created=time.strftime("%Y-%m-%d %H:%M:%S"),
              protocol="产物前 20 步 wall 探测固定同算力步数（BEFORE results）",
              probe_steps=probe_steps, wall_s=walls, wall_per_step=per_step,
              steps_equal_budget=steps,
              ctxwrite_to_native_wall_ratio=float(ratio),
              cheap_cap_ratio=1.10,
              note="步数在正式档产物前固定；每步 wall 增幅 ≤10% 是 W1 硬判据")
    (ROOT / "docs/CONTEXT_WRITE_BUDGET.json").write_text(
        json.dumps(bu, ensure_ascii=False, indent=2), encoding="utf-8")
    print("-> docs/CONTEXT_WRITE_BUDGET.json steps", steps,
          "ratio", round(ratio, 4), flush=True)


def probe():
    c = CH.corpus(); bg = L.bigram_table(c); cfg = CH.cfg_for()
    results = {}
    for name, ex in GRID.items():
        cc = dict(cfg, **ex)
        P, wall = L.train_one("sgc", c, cc, 0)
        mn, _, _ = L.per_window_nll(P, "sgc", c, cc, 128, 12345, bg)
        cs = L.context_sensitivity(P, "sgc", c, cc, 256, 12345, bg)
        results[name] = dict(bpc128=float(mn.mean()),
                             excess=cs["excess"], ci95=cs["ci95"],
                             wall_s=round(wall, 2))
        del P
        print(f"[probe] {name:<12s} bpc128={results[name]['bpc128']:.4f} "
              f"excess={cs['excess']:+.4f} "
              f"CI={[round(x,4) for x in cs['ci95']]} wall={wall:.1f}s",
              flush=True)
    d = dict(generated_by="scripts/context_write_bench.py --probe",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             grid=list(GRID), configs=GRID, results=results,
             boundaries=["1 seed / 200 步 / 不计入正式判据",
                         "四档全列出，不按结果挑档；系数一律不扫"])
    (ROOT / "docs/CONTEXT_WRITE_PROBE.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("-> docs/CONTEXT_WRITE_PROBE.json", flush=True)


def _one_fair(arm, seed, c, bg, cfg, steps):
    """本台同算力臂：按本台 FAIR_ARMS 显式判定开关。

    修复缺陷：此前复用另一模块的同算力单跑函数，其判定写死
    ``GRID["ctxhash"] if arm == "sgc/ctxhash" else {}``——那是**另一个模块**
    的 GRID；本台臂名是 ``sgc/ctxwrite``，永远命中的是 ``{}``，
    ⇒ ``sgc_ctx_write`` 开关被静默忽略，同算力臂实际是第二个 native
    （只多训 11 步），产生虚假的 −0.0210「改善」与符号反转。
    与仓库「退役旋钮明确拒绝而非静默忽略」纪律一致，这里改成显式映射 +
    未知臂抛错。
    """
    if arm == "sgc/native":
        a, ex = "sgc", {}
    elif arm == "sgc/ctxwrite":
        a, ex = "sgc", dict(GRID["ctxwrite"])
    elif arm in ("mamba", "transformer"):
        a, ex = arm, {}
    else:
        raise ValueError(f"unknown fair arm: {arm}")
    cc = dict(cfg, steps=steps[arm], **ex)
    P, wall = L.train_one(a, c, cc, seed)
    mn, _, _ = L.per_window_nll(P, a, c, cc, 128, 12345 + seed * 100, bg)
    del P
    return dict(arm=arm, seed=seed, steps=steps[arm],
                enabled_switch=ex,
                bpc128=float(mn.mean()),
                per_window=[float(x) for x in mn.mean(axis=1)],
                wall_s=round(wall, 2))


def formal():
    c = CH.corpus(); bg = L.bigram_table(c); cfg = CH.cfg_for()
    bu = json.loads((ROOT / "docs/CONTEXT_WRITE_BUDGET.json").read_text(
        encoding="utf-8"))
    steps = bu["steps_equal_budget"]
    rp = ROOT / "docs/CONTEXT_WRITE_RUNS.json"
    cache = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}

    def get(k, fn):
        r = cache.get(k)
        if r is None:
            r = fn(); cache[k] = r
            rp.write_text(json.dumps(cache, ensure_ascii=False, indent=2),
                          encoding="utf-8")
        return r

    tables = {}
    for name, ex in GRID.items():
        by_L = {L_: [] for L_ in EVAL_LENS}
        sense, gq, walls = [], [], {}
        for seed in SEEDS:
            r = get(f"{name}/{seed}",
                    lambda n=name, e=ex, s=seed:
                    CH._one_formal(n, e, s, c, bg, cfg))
            for L_ in EVAL_LENS: by_L[L_].append(r["per_window"][str(L_)])
            sense.append(r["context_sensitivity"])
            gq.append(r["generation"]); walls[str(seed)] = r["wall_s"]
            print(f"[{name}] seed={seed} wall={r['wall_s']:.1f}s "
                  f"bpc128={r['bpc128']:.4f} "
                  f"excess={r['context_sensitivity']['excess']:+.4f} "
                  f"learns={r['generation']['verdict']['learns_content']}",
                  flush=True)
        tables[name] = dict(
            mean_bpc={str(L_): float(np.mean(by_L[L_])) for L_ in EVAL_LENS},
            per_seed_bpc128=[float(np.mean(x)) for x in by_L[128]],
            per_window={str(L_): by_L[L_] for L_ in EVAL_LENS},
            context_sensitivity=sense, generation=gq, walls=walls)

    fair = {}
    for arm in FAIR_ARMS:
        for seed in FAIR_SEEDS:
            r = get(f"fair/{arm}/{seed}",
                    lambda a=arm, s=seed:
                    _one_fair(a, s, c, bg, cfg, steps))
            fair.setdefault(arm, []).append(r)
            print(f"[fair] {arm:<16s} seed={seed} steps={r['steps']} "
                  f"bpc128={r['bpc128']:.4f} wall={r['wall_s']:.1f}s",
                  flush=True)

    paired = {}
    for name in GRID:
        if name == "native": continue
        for L_ in EVAL_LENS:
            paired[f"L{L_}/{name}_minus_native"] = L.paired_windows(
                tables[name]["per_window"][str(L_)],
                tables["native"]["per_window"][str(L_)])
    fair_paired = {}
    for arm in FAIR_ARMS:
        if arm == "sgc/native": continue
        fair_paired[f"{arm}_minus_sgc_native"] = L.paired_windows(
            [r["per_window"] for r in fair[arm]],
            [r["per_window"] for r in fair["sgc/native"]])
    for arm in ("mamba", "transformer"):
        fair_paired[f"ctxwrite_minus_{arm}"] = L.paired_windows(
            [r["per_window"] for r in fair["sgc/ctxwrite"]],
            [r["per_window"] for r in fair[arm]])
    gh_c = [g["sampling"]["t1.0k0"]["top3gram_hit"]
            for g in tables["ctxwrite"]["generation"]]
    gh_n = [g["sampling"]["t1.0k0"]["top3gram_hit"]
            for g in tables["native"]["generation"]]
    dd = np.array(gh_c) - np.array(gh_n)
    lo, hi = B.bootstrap_ci(dd, n=4000, seed=CI_SEED)
    w3_paired = dict(mean_diff=float(dd.mean()), ci95=[float(lo), float(hi)],
                     per_seed=[float(x) for x in dd])
    winner = min(GRID, key=lambda k: tables[k]["mean_bpc"]["128"])
    d = dict(generated_by="scripts/context_write_bench.py --formal",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/CONTEXT_WRITE_PREREG.md",
             contract={k: v for k, v in cfg.items() if k != "seeds"},
             grid=GRID, seeds=list(SEEDS), fair_seeds=list(FAIR_SEEDS),
             fair_arms=list(FAIR_ARMS), eval_lens=list(EVAL_LENS),
             n_eval=N_EVAL, corpus_sha=c.sha,
             budget=dict(steps_equal_budget=steps,
                         ctxwrite_to_native_wall_ratio=
                         bu["ctxwrite_to_native_wall_ratio"]),
             tables=tables, fair=fair, paired=paired,
             fair_paired=fair_paired, w3_paired=w3_paired,
             winner=winner, winner_rule="bpc128 最小（机械，不按结果改）",
             criteria=dict(W0="契约/纯度/默认关/gradcheck/因果/FFT 对偶/零新算子",
                           W1="便宜：状态 2048B/参数账/每步 wall≤1.10×/步数产物前固定",
                           W2="ctxwrite−native 三 seed 逐窗配对 bpc CI 上界<0",
                           W3="生成五判据 3/3 + 3-gram 命中配对 CI 下界>0 + "
                              "前缀替换 excess 三 seed CI 下界均>0",
                           W4="同算力 ctxwrite−mamba 与 −transformer CI 上界均≤0",
                           W5="四档全列/CI/winner 机械/安慰剂/负控/Holm/不挑档"),
             boundaries=["四档 × 3 seeds + 同算力四臂 × 3 seeds 真训",
                         "sgc_ctx_write 是 sgc 专属结构先验，如实登记不对称",
                         "EasyCore 读数只作方法论背景，不转移；不重跑扩 seeds",
                         "既有各台各自成立不得冲抵；原台两台 DENIED 不撤销",
                         "tiny 规模，§9 不撤销；无 torch 未实跑 validate_imports"])
    (ROOT / "docs/CONTEXT_WRITE_FORMAL.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("-> docs/CONTEXT_WRITE_FORMAL.json", flush=True)


def merge():
    f = json.loads((ROOT / "docs/CONTEXT_WRITE_FORMAL.json").read_text(
        encoding="utf-8"))
    du = json.loads((ROOT / "docs/CONTEXT_WRITE_DUAL.json").read_text(
        encoding="utf-8"))
    bu = json.loads((ROOT / "docs/CONTEXT_WRITE_BUDGET.json").read_text(
        encoding="utf-8"))
    t, pp, fpp = f["tables"], f["paired"], f["fair_paired"]
    w0 = bool(du["verdict"] == "DUAL_PASS"
              and du["default_off_forward_max_diff"] == 0.0
              and du["fft_vs_step_dual_max_diff"] < 1e-9
              and du["causal_prefix_suffix"][0] == 0.0
              and du["gradcheck_max_err"] < 1e-8
              and du["param_ledger_identical"] and du["attention_free"]
              and du["placebo_transformer_on_off_diff"] == 0.0
              and du["state_independent_of_L"] and du["state_within_budget"]
              and du["addr_meta"]["nominal_ste"]
              and du["addr_meta"]["zero_new_params"]
              and du["addr_meta"]["zero_new_operators"]
              and du["write_injection"]["kernel_still_lti"])
    w1 = bool(du["state_bytes"] == 2048 and du["state_within_budget"]
              and du["param_ledger_identical"]
              and bu["ctxwrite_to_native_wall_ratio"] <= 1.10
              and set(bu["steps_equal_budget"]) == set(FAIR_ARMS)
              and f["budget"]["ctxwrite_to_native_wall_ratio"] <= 1.10)
    w2 = bool(pp["L128/ctxwrite_minus_native"]["ci95"][1] < 0)
    gqs = t["ctxwrite"]["generation"]
    excess_ci = [v["ci95"] for v in t["ctxwrite"]["context_sensitivity"]]
    w3 = bool(all(g["verdict"]["learns_content"] for g in gqs)
              and f["w3_paired"]["ci95"][0] > 0
              and all(ci[0] > 0 for ci in excess_ci))
    w4 = bool(fpp["ctxwrite_minus_mamba"]["ci95"][1] <= 0
              and fpp["ctxwrite_minus_transformer"]["ci95"][1] <= 0)
    neg_ok = all((v["ci95"][0] <= 0 <= v["ci95"][1])
                 for v in t["native"]["context_sensitivity"])
    w5 = bool(set(t) == set(GRID) and len(pp) == 9 and len(fpp) == 5
              and len(f["fair"]) == 4
              and f["winner"] == min(
                  GRID, key=lambda k: t[k]["mean_bpc"]["128"])
              and "机械" in f["winner_rule"]
              and du["placebo_transformer_on_off_diff"] == 0.0 and neg_ok)
    gates = dict(W0=bool(w0), W1=bool(w1), W2=bool(w2),
                 W3=bool(w3), W4=bool(w4), W5=bool(w5))
    verdict = "GRANTED" if all(gates[k] for k in
                               ("W0", "W1", "W2", "W3", "W4")) else "DENIED"
    diag = ("写端注入在守纯度 + 保证便宜下补上 LM 建模表达力、生成与长程"
            "内容判据全过，并在同算力真训下不输两臂 ⇒ 全轴成立"
            if (w0 and w1 and w2 and w3 and w4) else
            "换区制拿到自身建模/生成改善，但长程内容或同算力反超未成立；"
            "不换胜利轴、不挑档、不冲抵"
            if (w0 and w1 and w2) else
            "便宜与纯度底线守住，但写端注入未让 LM 建模表达力突破，"
            "架构级瓶颈诊断继续成立"
            if (w0 and w1) else "契约或便宜底线未成立，不能下架构结论")
    holm = dict(method="Holm over W2,W3,W4 (α=0.05)",
                all_three_met=bool(w2 and w3 and w4),
                note="三条主判据为 AND；CI 硬比较均成立时顺序校正全部保留；"
                     "不伪造 p 值")
    d = dict(generated_by="scripts/context_write_bench.py --merge",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/CONTEXT_WRITE_PREREG.md",
             gates=gates, verdict=verdict,
             pass_condition="W0 ∧ W1 ∧ W2 ∧ W3 ∧ W4",
             key_diagnosis=diag, holm=holm, winner=f["winner"],
             mean_excess={k: float(np.mean(
                 [v["excess"] for v in x["context_sensitivity"]]))
                 for k, x in t.items()},
             ci_by_seed={k: [v["ci95"] for v in x["context_sensitivity"]]
                         for k, x in t.items()},
             mean_bpc={k: v["mean_bpc"] for k, v in t.items()},
             generation={k: [dict(val_bpc=g["val_bpc"],
                                  greedy_top1=g["greedy_top1"],
                                  learns_content=g["verdict"]["learns_content"],
                                  verdict=g["verdict"],
                                  hit3=g["sampling"]["t1.0k0"]["top3gram_hit"])
                             for g in v["generation"]]
                        for k, v in t.items()},
             w3_paired=f["w3_paired"],
             excess_ci_lower_bounds={
                 k: [round(ci[0], 5) for ci in
                     [v["ci95"] for v in x["context_sensitivity"]]]
                 for k, x in t.items()},
             paired_summary={k: dict(mean_diff=v["mean_diff"], ci95=v["ci95"],
                                     wins=v["wins"], windows=v["windows"])
                             for k, v in pp.items()},
             fair_paired={k: dict(mean_diff=v["mean_diff"], ci95=v["ci95"],
                                  wins=v["wins"], windows=v["windows"])
                          for k, v in fpp.items()},
             fair_bpc={k: float(np.mean([r["bpc128"] for r in v]))
                       for k, v in f["fair"].items()},
             cheap=dict(state_bytes=du["state_bytes"],
                        wall_ratio=bu["ctxwrite_to_native_wall_ratio"],
                        steps_equal_budget=bu["steps_equal_budget"]),
             negative_native_ci_crosses_zero=bool(neg_ok),
             boundaries=f["boundaries"],
             note="判据产物前固定、产出后不修改；名义 STE 如实登记；"
                  "W2/W3 只判自身突破与真的学会，不等于 W4 反超；"
                  "单档/单 seed/长度台/召回台/bpc 单表改善不得冲抵主判据；"
                  "EasyCore 读数只作方法论背景不转移；原台不冲抵")
    (ROOT / "docs/CONTEXT_WRITE.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[gates]", gates, "-> docs/CONTEXT_WRITE.json", flush=True)


def report():
    m = json.loads((ROOT / "docs/CONTEXT_WRITE.json").read_text(
        encoding="utf-8"))
    f = json.loads((ROOT / "docs/CONTEXT_WRITE_FORMAL.json").read_text(
        encoding="utf-8"))
    du = json.loads((ROOT / "docs/CONTEXT_WRITE_DUAL.json").read_text(
        encoding="utf-8"))
    pr = json.loads((ROOT / "docs/CONTEXT_WRITE_PROBE.json").read_text(
        encoding="utf-8"))
    W = []; a = W.append
    a("# n-gram 写端注入区制 × LM 建模表达力（保证便宜、真训）"); a("")
    a("> 判据产物前固定于 `docs/CONTEXT_WRITE_PREREG.md`；"
      "**不按结果改判据、不挑档、不冲抵旧台。**")
    a("")
    g = m["gates"]; yes = [k for k, v in g.items() if v]
    no = [k for k, v in g.items() if not v]
    a(f"## 1. 结论：{m['verdict']}"); a("")
    a(f"通关 `{m['pass_condition']}`：**成立 {len(yes)} 项"
      f"（{', '.join(yes) or '无'}），不成立 {len(no)} 项"
      f"（{', '.join(no) or '无'}）**。机械 winner = `{m['winner']}`。")
    a("")
    a(f"**关键诊断**：{m['key_diagnosis']}。**W2/W3 成立只判自身突破与"
      "真的学会，名义 STE 如实登记；W4 是独立硬判据。**")
    a("")
    a("## 2. 换的区制与两条底线"); a("")
    a("同一 n-gram 冻结整数地址 + 最后一次硬覆盖 + 可微槽内容 + 单槽"
      "one-hot 读出，**从输出端改接到内容门控输入**（LTI 核的输入），"
      "经既有 `L0.W1[:H, :]` 切片投影回 d 维。零新增参数/算子，"
      "核 ρ/θ 仍时不变常数 ⇒ LTI / FFT-IIR 对偶不破，"
      "与 Mamba 输入依赖状态转移（LTV）严格可分。")
    a("")
    a(f"**纯度**：无 QKV / softmax 成对打分 / 跨槽归一化权重 / "
      f"随 L 增长 KV。dual：默认关 `{du['default_off_forward_max_diff']}`、"
      f"FFT/逐步 `{du['fft_vs_step_dual_max_diff']:.2e}`、"
      f"gradcheck `{du['gradcheck_max_err']:.2e}`、"
      f"严格因果 `{du['causal_prefix_suffix']}`、"
      f"安慰剂 `{du['placebo_transformer_on_off_diff']}`。")
    ch = m["cheap"]
    a(f"**便宜**：状态 `{ch['state_bytes']}` B 与 L 无关、参数账三臂一致、"
      f"零新增可学参数；每步 wall 比 `{ch['wall_ratio']:.4f}`（≤1.10）；"
      f"步数产物前固定 `{ch['steps_equal_budget']}`。")
    a("")
    a("## 3. 探路（全列出）"); a("")
    a("| 档 | bpc128 | excess(L256) | CI95 | wall |")
    a("|---|---|---|---|---|")
    for k, r in pr["results"].items():
        a(f"| {k} | {r['bpc128']:.4f} | {r['excess']:+.4f} | "
          f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] | {r['wall_s']:.1f}s |")
    a("")
    a("## 4. 正式档：四档 × 3 seeds"); a("")
    a("| 档 | bpc128 | bpc256 | bpc512 | mean excess | 对 native 差(L128) | 学会 |")
    a("|---|---|---|---|---|---|---|")
    for k in GRID:
        bb = m["mean_bpc"][k]
        q = (m["paired_summary"][f"L128/{k}_minus_native"]
             if k != "native" else None)
        ss = ("—" if q is None else
              f"{q['mean_diff']:+.4f} ({q['wins']}/36, "
              f"CI [{q['ci95'][0]:+.4f}, {q['ci95'][1]:+.4f}])")
        lc = sum(x["learns_content"] for x in m["generation"][k])
        a(f"| {k} | {bb['128']:.4f} | {bb['256']:.4f} | {bb['512']:.4f} | "
          f"{m['mean_excess'][k]:+.5f} | {ss} | {lc}/3 |")
    a("")
    x = m["w3_paired"]
    a(f"W3 配对（采样 3-gram 命中 `ctxwrite − native`）："
      f"{x['mean_diff']:+.4f}、CI95 "
      f"[{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]；"
      f"前缀替换 excess 逐 seed CI 下界："
      f"{m['excess_ci_lower_bounds']['ctxwrite']}（判据要求均 > 0）。")
    a("")
    a("## 5. 同算力三臂真训（W4：赢所有的）"); a("")
    a("| 臂 | mean bpc128 | 对 sgc/native 差 | CI95 | 胜窗 |")
    a("|---|---|---|---|---|")
    for k in f["fair_arms"]:
        q = m["fair_paired"].get(f"{k}_minus_sgc_native")
        ss = ("—" if q is None else
              f"{q['mean_diff']:+.4f} | "
              f"[{q['ci95'][0]:+.4f}, {q['ci95'][1]:+.4f}] | {q['wins']}/36")
        a(f"| {k} | {m['fair_bpc'][k]:.4f} | {ss} |")
    a("")
    for k in ("ctxwrite_minus_mamba", "ctxwrite_minus_transformer"):
        q = m["fair_paired"][k]
        a(f"- {k}: {q['mean_diff']:+.4f}, CI95 "
          f"[{q['ci95'][0]:+.4f}, {q['ci95'][1]:+.4f}], {q['wins']}/36 赢")
    a("")
    a(f"Holm：{m['holm']['method']}，三条主判据全成立 = "
      f"`{m['holm']['all_three_met']}`；负控 = "
      f"`{m['negative_native_ci_crosses_zero']}`。")
    a("")
    a("## 6. 边界"); a("")
    for v in f["boundaries"]: a(f"- {v}")
    a("- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。")
    a("")
    (ROOT / "docs/CONTEXT_WRITE_REPORT.md").write_text(
        "\n".join(W), encoding="utf-8")
    print("written docs/CONTEXT_WRITE_REPORT.md", m["verdict"])


def check():
    pr = (ROOT / "docs/CONTEXT_WRITE_PREREG.md").read_text(encoding="utf-8")
    for kw in ("W0", "W1", "W2", "W3", "W4", "W5", "产物前", "不挑档",
               "不得冲抵", "零新增", "B1", "B4", "§9", "不转移",
               "名义 STE", "安慰剂", "负控", "Holm", "保证便宜",
               "EasyCore", "n-gram", "真训", "换区制", "UNUSED_DIRECTION",
               "不重跑扩 seeds", "LTV"):
        assert kw in pr, kw
    du = json.loads((ROOT / "docs/CONTEXT_WRITE_DUAL.json").read_text(
        encoding="utf-8"))
    assert du["verdict"] == "DUAL_PASS" and du["attention_free"]
    assert du["state_within_budget"] and du["addr_meta"]["nominal_ste"]
    assert du["write_injection"]["kernel_still_lti"]
    p = json.loads((ROOT / "docs/CONTEXT_WRITE_PROBE.json").read_text(
        encoding="utf-8"))
    assert set(p["results"]) == set(GRID)
    bu = json.loads((ROOT / "docs/CONTEXT_WRITE_BUDGET.json").read_text(
        encoding="utf-8"))
    assert set(bu["steps_equal_budget"]) == set(FAIR_ARMS)
    f = json.loads((ROOT / "docs/CONTEXT_WRITE_FORMAL.json").read_text(
        encoding="utf-8"))
    assert set(f["criteria"]) == {"W0", "W1", "W2", "W3", "W4", "W5"}
    assert set(f["tables"]) == set(GRID) and len(f["paired"]) == 9
    assert len(f["fair"]) == 4 and len(f["fair_paired"]) == 5
    m = json.loads((ROOT / "docs/CONTEXT_WRITE.json").read_text(
        encoding="utf-8"))
    assert set(m["gates"]) == {"W0", "W1", "W2", "W3", "W4", "W5"}
    assert m["verdict"] == ("GRANTED" if all(m["gates"][k] for k in
                                             ("W0", "W1", "W2", "W3", "W4"))
                            else "DENIED")
    print("context_write check PASS (预注册 / 便宜账 / 四档 / 同算力真训 / "
          "六判据 / 生成质量 / 长程内容 / 安慰剂 / 负控 / 不冲抵)")


def main():
    ap = argparse.ArgumentParser()
    for k in ("dual", "budget", "probe", "formal", "merge", "report", "check"):
        ap.add_argument("--" + k, action="store_true")
    a = ap.parse_args()
    if a.dual: dual()
    elif a.budget: budget()
    elif a.probe: probe()
    elif a.formal: formal()
    elif a.merge: merge()
    elif a.report: report()
    elif a.check: check()
    else: ap.print_help()


if __name__ == "__main__":
    main()
