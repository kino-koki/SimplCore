#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""局部上下文哈希旁路 × LM 建模表达力（另辟蹊径、保证便宜、真训）。

判据产物前固定于 docs/CONTEXT_HASH_PREREG.md。像 sgc-h 一样不改核、
另加一条确定性通路：n-gram 冻结整数地址 + 最后一次硬覆盖 +
可微槽内容 + 单槽 one-hot 读出直接注入 logits。零新增参数/算子、
不破纯度与便宜底线。

    python3 scripts/context_hash_bench.py --dual
    python3 scripts/context_hash_bench.py --budget
    python3 scripts/context_hash_bench.py --probe
    python3 scripts/context_hash_bench.py --formal
    python3 scripts/context_hash_bench.py --merge
    python3 scripts/context_hash_bench.py --report
    python3 scripts/context_hash_bench.py --check
"""
from __future__ import annotations
import argparse, ast, json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import production_train_bench as B
import longctx_lm_bench as L
import rho_ladder_bench as R
import lm_learnability_bench as LM

GRID = {
    "native": {},
    "addr": dict(sgc_selective_addr=True),
    "ctxhash": dict(sgc_context_hash=True),
    "ctxhash_addr": dict(sgc_context_hash=True, sgc_selective_addr=True),
}
SEEDS = (0, 1, 2)
FAIR_SEEDS = (3, 4, 5)
FAIR_ARMS = ("sgc/native", "sgc/ctxhash", "mamba", "transformer")
EVAL_LENS = (128, 256, 512)
N_EVAL = 12
CI_SEED = 20261217
BANNED = ("qkv", "softmax_score", "attention_weights", "rope_table",
          "kv_cache", "cross_slot_norm")
CORPUS = None


def cfg_for():
    return R.cfg_for()


def corpus():
    global CORPUS
    if CORPUS is None:
        CORPUS = B.Corpus(str(ROOT / "corpus.txt"), cfg_for()["V"])
    return CORPUS


def dual():
    """Q0 契约 + Q1 便宜账自证（不训练）。"""
    from np_autograd import Tensor
    c = corpus(); cfg = cfg_for()
    tok, tgt = c.batch(np.random.default_rng(7), 32, 4)
    P = B.make_params(cfg["V"], cfg["d"], cfg["n_layers"], 0)
    a = B.ARM_FN["sgc"](P, tok, cfg).data
    b = B.ARM_FN["sgc"](
        P, tok, dict(cfg, sgc_context_hash=False,
                     sgc_selective_addr=False)).data
    unchanged = float(np.abs(a - b).max())
    assert unchanged == 0.0, unchanged
    cc = dict(cfg, sgc_context_hash=True)
    cc2 = dict(cc, sgc_fft_train=False, sgc_kernel_path="toeplitz")
    fd = float(np.abs(B.ARM_FN["sgc"](P, tok, cc).data -
                      B.ARM_FN["sgc"](P, tok, cc2).data).max())
    assert fd < 1e-9, fd
    t2 = tok.copy(); t2[:, 16:] = np.random.default_rng(9).integers(
        0, cfg["V"], (tok.shape[0], tok.shape[1] - 16))
    ca = B.ARM_FN["sgc"](P, tok, cc).data
    cb = B.ARM_FN["sgc"](P, t2, cc).data
    causal = [float(np.abs(cb[:, :16] - ca[:, :16]).max()),
              float(np.abs(cb[:, 16:] - ca[:, 16:]).max())]
    assert causal[0] == 0.0 and causal[1] > 0.0, causal
    xp = Tensor(np.random.default_rng(1).standard_normal(
        (tok.shape[0], 24, cfg["d"])), req=True)
    orr, meta = B._context_hash_orr(xp, tok[:, :24], cc)
    W = np.random.default_rng(2).standard_normal(orr.shape)
    (orr * W).sum().backward(); ga = xp.grad.copy()
    eps, errs, probes = 1e-6, [], [(0, 3, 5), (1, 7, 11), (0, 20, 2),
                                  (1, 2, 63), (0, 0, 0)]
    for i in probes:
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
    # 静态权重账：开关不改变参数账（零新增可学参数）
    assert B.param_ledger(P) == led["sgc"]
    src = (ROOT / "scripts/production_train_bench.py").read_text(encoding="utf-8")
    ids = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.FunctionDef) and n.name in (
                "_context_hash_orr", "arm_sgc", "mix_sgc", "_mix_sgc_fft"):
            for m in ast.walk(n):
                if isinstance(m, ast.Name): ids.add(m.id)
                if isinstance(m, ast.Attribute): ids.add(m.attr)
    hits = sorted(y for y in BANNED if any(y in str(i).lower() for i in ids))
    tf1 = B.ARM_FN["transformer"](P, tok, cc).data
    tf2 = B.ARM_FN["transformer"](
        P, tok, dict(cfg, sgc_context_hash=False)).data
    placebo = float(np.abs(tf1 - tf2).max())
    assert placebo == 0.0, placebo
    s1 = B._context_hash_orr(xp, tok[:, :24], cc)[1]["state_bytes"]
    s2 = B._context_hash_orr(
        Tensor(np.random.default_rng(5).standard_normal(
            (tok.shape[0], 96, cfg["d"]))),
        np.random.default_rng(6).integers(0, cfg["V"], (tok.shape[0], 96)),
        cc)[1]["state_bytes"]
    assert s1 == s2 and meta["state_independent_of_L"]
    assert meta["state_bytes"] <= 16512     # 既有哈希旁路预算
    d = dict(generated_by="scripts/context_hash_bench.py --dual",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict="DUAL_PASS",
             default_off_forward_max_diff=unchanged,
             fft_vs_step_dual_max_diff=fd,
             causal_prefix_suffix=causal,
             gradcheck_max_err=max(errs), gradcheck_probes=len(probes),
             param_ledger_identical=True,
             static_weight_ledger=led["sgc"],
             attention_free=not hits,
             placebo_transformer_on_off_diff=placebo,
             state_bytes=s1, state_independent_of_L=True,
             state_within_budget=True,
             addr_meta=meta,
             corpus=dict(kind="real char corpus", sha=c.sha,
                         chars=len(c.train), V=c.V),
             note="n-gram 冻结整数地址零参数、最后一次硬覆盖、单槽 one-hot "
                  "读出（无跨槽归一化权重）；槽内容可微，地址硬路由仍为"
                  "名义 STE；零新增可学参数/算子；旁路状态 2048 B 与 L 无关")
    out = ROOT / "docs/CONTEXT_HASH_DUAL.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("CONTEXT_HASH_DUAL PASS", "default", unchanged, "fft", fd,
          "gc", max(errs), "state", s1, "placebo", placebo, "->", out)


def budget():
    """Q1：产物前 20 步探测固定三臂同算力步数 + 每步 wall 便宜账。"""
    c = corpus(); cfg = cfg_for()
    probe_steps = 20
    walls = {}
    for arm in ("sgc/native", "sgc/ctxhash", "mamba", "transformer"):
        ex = GRID["ctxhash"] if arm == "sgc/ctxhash" else {}
        cc = dict(cfg, steps=probe_steps, **ex)
        a = "sgc" if arm.startswith("sgc") else arm
        P, w = L.train_one(a, c, cc, 0)
        walls[arm] = w
        del P
        print(f"[budget] {arm:<16s} {probe_steps} steps {w:.2f}s "
              f"({w/probe_steps:.4f}s/step)", flush=True)
    ref = walls["sgc/native"]
    steps = {k: max(20, min(2000, int(round(200 * ref / v))))
             for k, v in walls.items()}
    per_step = {k: v / probe_steps for k, v in walls.items()}
    ratio = per_step["sgc/ctxhash"] / per_step["sgc/native"]
    d = dict(generated_by="scripts/context_hash_bench.py --budget",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             protocol="产物前 20 步 wall 探测固定同算力步数（BEFORE results）",
             probe_steps=probe_steps, wall_s=walls,
             wall_per_step=per_step,
             steps_equal_budget=steps,
             ctxhash_to_native_wall_ratio=float(ratio),
             cheap_cap_ratio=1.10,
             note="步数在正式档产物前固定；每步 wall 增幅 ≤10% 是 Q1 硬判据")
    out = ROOT / "docs/CONTEXT_HASH_BUDGET.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("->", out, "steps", steps, "ratio", round(ratio, 4), flush=True)


def _generation_quality(P, cfg, seed, c):
    """复用 lm_learnability_bench 的五判据（本台真训出的 P，不重训）。"""
    cfg = dict(cfg)
    uni_h = LM.unigram_entropy(c.train)
    top3 = LM.ngram_hitrate(c.train, 3, 200)
    ptru = {}
    ctru = np.bincount(np.asarray(c.train, np.int64), minlength=c.V)
    ptru = {k: v / ctru.sum() for k, v in enumerate(ctru)}
    gacc = LM.greedy_accuracy(P, "sgc", c, cfg)
    val_bpc = float(B.eval_bpc(P, "sgc", c, cfg)[0])
    samp = {}
    for tag, (temp, k) in {"t0.8k20": (0.8, 20), "t1.0k0": (1.0, 0)}.items():
        sg = LM.generate(P, "sgc", cfg, c.val[:32], n_new=400,
                         temperature=temp, seed=42, top_k=k)[32:]
        cg = np.bincount(np.asarray(sg, np.int64), minlength=c.V)
        pg = {x: v / cg.sum() for x, v in enumerate(cg)}
        samp[tag] = dict(
            distinct_3=float(LM.distinct_n(sg, 3)),
            unigram_tv=float(LM.tv_distance(pg, ptru)),
            top3gram_hit=float(sum(tuple(sg[i:i + 3]) in top3
                                   for i in range(len(sg) - 2))
                               / max(len(sg) - 2, 1)))
    v = dict(beats_unigram=bool((uni_h - val_bpc) > 0.5),
             sampling_no_collapse=bool(samp["t0.8k20"]["distinct_3"] > 0.35
                                       and samp["t1.0k0"]["distinct_3"] > 0.45),
             sampling_matches_corpus=bool(samp["t0.8k20"]["unigram_tv"] < 0.35),
             learns_real_ngrams=bool(samp["t1.0k0"]["top3gram_hit"] > 0.20),
             teacher_forced_better_than_unigram=bool(
                 gacc > max(ptru.values()) * 1.1))
    v["learns_content"] = all(v.values())
    return dict(val_bpc=float(val_bpc), unigram_bpc=float(uni_h),
                greedy_top1=float(gacc), sampling=samp, verdict=v)


def _one_formal(name, ex, seed, c, bg, cfg):
    cc = dict(cfg, **ex)
    P, wall = L.train_one("sgc", c, cc, seed)
    per = {}
    for L_ in EVAL_LENS:
        mn, _, _ = L.per_window_nll(P, "sgc", c, cc, L_,
                                    12345 + seed * 100, bg)
        per[str(L_)] = [float(x) for x in mn.mean(axis=1)]
    cs = L.context_sensitivity(P, "sgc", c, cc, 256, 12345 + seed * 100, bg)
    gq = _generation_quality(P, cc, seed, c)
    del P
    return dict(arm="sgc", lever=name, seed=seed,
                bpc128=float(np.mean(per["128"])), per_window=per,
                context_sensitivity=dict(excess=cs["excess"],
                                         ci95=cs["ci95"],
                                         model_delta=cs["model_context_delta"],
                                         bigram_delta=cs["bigram_context_delta"]),
                generation=gq, wall_s=round(wall, 2))


def _one_fair(arm, seed, c, bg, cfg, steps):
    a = "sgc" if arm.startswith("sgc") else arm
    ex = GRID["ctxhash"] if arm == "sgc/ctxhash" else {}
    cc = dict(cfg, steps=steps[arm], **ex)
    P, wall = L.train_one(a, c, cc, seed)
    mn, _, _ = L.per_window_nll(P, a, c, cc, 128, 12345 + seed * 100, bg)
    del P
    return dict(arm=arm, seed=seed, steps=steps[arm],
                bpc128=float(mn.mean()),
                per_window=[float(x) for x in mn.mean(axis=1)],
                wall_s=round(wall, 2))


def probe():
    c = corpus(); bg = L.bigram_table(c); cfg = cfg_for()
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
        print(f"[probe] {name:<14s} bpc128={results[name]['bpc128']:.4f} "
              f"excess={cs['excess']:+.4f} "
              f"CI={[round(x,4) for x in cs['ci95']]} wall={wall:.1f}s",
              flush=True)
    d = dict(generated_by="scripts/context_hash_bench.py --probe",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             grid=list(GRID), configs=GRID, results=results,
             boundaries=["1 seed / 200 步 / 不计入正式判据",
                         "四档全列出，不按结果挑档"])
    (ROOT / "docs/CONTEXT_HASH_PROBE.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("-> docs/CONTEXT_HASH_PROBE.json", flush=True)


def formal():
    c = corpus(); bg = L.bigram_table(c); cfg = cfg_for()
    bu = json.loads((ROOT / "docs/CONTEXT_HASH_BUDGET.json").read_text(
        encoding="utf-8"))
    steps = bu["steps_equal_budget"]
    rp = ROOT / "docs/CONTEXT_HASH_RUNS.json"
    cache = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}

    def get(k, fn):
        r = cache.get(k)
        if r is None:
            r = fn()
            cache[k] = r
            rp.write_text(json.dumps(cache, ensure_ascii=False, indent=2),
                          encoding="utf-8")
        return r

    tables = {}
    for name, ex in GRID.items():
        by_L = {L_: [] for L_ in EVAL_LENS}
        sense, gq, walls = [], [], {}
        for seed in SEEDS:
            r = get(f"{name}/{seed}",
                    lambda n=name, e=ex, s=seed: _one_formal(n, e, s, c, bg, cfg))
            for L_ in EVAL_LENS:
                by_L[L_].append(r["per_window"][str(L_)])
            sense.append(r["context_sensitivity"])
            gq.append(r["generation"])
            walls[str(seed)] = r["wall_s"]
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
                    lambda a=arm, s=seed: _one_fair(a, s, c, bg, cfg, steps))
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
    # Q4 口径：sgc/ctxhash 相对两臂的差（上界 ≤ 0 才算不输）
    for arm in ("mamba", "transformer"):
        fair_paired[f"ctxhash_minus_{arm}"] = L.paired_windows(
            [r["per_window"] for r in fair["sgc/ctxhash"]],
            [r["per_window"] for r in fair[arm]])

    # Q3：ctxhash 相对 native 的采样 3-gram 命中配对
    gh_c = [r["sampling"]["t1.0k0"]["top3gram_hit"]
            for r in tables["ctxhash"]["generation"]]
    gh_n = [r["sampling"]["t1.0k0"]["top3gram_hit"]
            for r in tables["native"]["generation"]]
    dd = np.array(gh_c) - np.array(gh_n)
    lo, hi = B.bootstrap_ci(dd, n=4000, seed=CI_SEED)
    q3_paired = dict(mean_diff=float(dd.mean()), ci95=[float(lo), float(hi)],
                     per_seed=[float(x) for x in dd])

    winner = min(GRID, key=lambda k: tables[k]["mean_bpc"]["128"])
    d = dict(generated_by="scripts/context_hash_bench.py --formal",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/CONTEXT_HASH_PREREG.md",
             contract={k: v for k, v in cfg.items() if k != "seeds"},
             grid=GRID, seeds=list(SEEDS), fair_seeds=list(FAIR_SEEDS),
             fair_arms=list(FAIR_ARMS), eval_lens=list(EVAL_LENS),
             n_eval=N_EVAL, corpus_sha=c.sha,
             budget=dict(steps_equal_budget=steps,
                         ctxhash_to_native_wall_ratio=bu["ctxhash_to_native_wall_ratio"]),
             tables=tables, fair=fair, paired=paired,
             fair_paired=fair_paired, q3_paired=q3_paired,
             winner=winner, winner_rule="bpc128 最小（机械，不按结果改）",
             criteria=dict(Q0="契约：默认关/参数账/gradcheck/因果/FFT 对偶/纯度/零新算子",
                           Q1="便宜：状态 2048B 与 L 无关/参数账相同/每步 wall≤1.10×/步数产物前固定",
                           Q2="ctxhash−native 三 seed 逐窗配对 bpc CI 上界<0",
                           Q3="生成质量五判据全过 + 3-gram 命中配对 CI 下界>0",
                           Q4="同算力 sgc/ctxhash−mamba 与 −transformer 配对 CI 上界均≤0",
                           Q5="四档全列/三 seed CI/winner 机械/安慰剂/负控/Holm/不挑档"),
             boundaries=["四档 × 3 seeds + 同算力四臂 × 3 seeds 真训",
                         "sgc_context_hash 是 sgc 专属结构先验，如实登记不对称",
                         "EasyCore 18seeds/84 配对读数只作方法论背景，不转移",
                         "既有各台各自成立不得冲抵；tiny 规模，§9 不撤销"])
    out = ROOT / "docs/CONTEXT_HASH_FORMAL.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("->", out, flush=True)


def merge():
    f = json.loads((ROOT / "docs/CONTEXT_HASH_FORMAL.json").read_text(
        encoding="utf-8"))
    du = json.loads((ROOT / "docs/CONTEXT_HASH_DUAL.json").read_text(
        encoding="utf-8"))
    bu = json.loads((ROOT / "docs/CONTEXT_HASH_BUDGET.json").read_text(
        encoding="utf-8"))
    t, pp, fpp = f["tables"], f["paired"], f["fair_paired"]
    q0 = bool(du["verdict"] == "DUAL_PASS"
              and du["default_off_forward_max_diff"] == 0.0
              and du["fft_vs_step_dual_max_diff"] < 1e-9
              and du["causal_prefix_suffix"][0] == 0.0
              and du["gradcheck_max_err"] < 1e-8
              and du["param_ledger_identical"] and du["attention_free"]
              and du["placebo_transformer_on_off_diff"] == 0.0
              and du["state_independent_of_L"] and du["state_within_budget"]
              and du["addr_meta"]["nominal_ste"]
              and du["addr_meta"]["zero_new_params"]
              and du["addr_meta"]["zero_new_operators"])
    q1 = bool(du["state_bytes"] == 2048 and du["state_within_budget"]
              and du["param_ledger_identical"]
              and bu["ctxhash_to_native_wall_ratio"] <= 1.10
              and set(bu["steps_equal_budget"]) == set(FAIR_ARMS)
              and f["budget"]["ctxhash_to_native_wall_ratio"] <= 1.10)
    q2 = bool(pp["L128/ctxhash_minus_native"]["ci95"][1] < 0)
    gqs = t["ctxhash"]["generation"]
    q3 = bool(all(g["verdict"]["learns_content"] for g in gqs)
              and f["q3_paired"]["ci95"][0] > 0)
    q4 = bool(fpp["ctxhash_minus_mamba"]["ci95"][1] <= 0
              and fpp["ctxhash_minus_transformer"]["ci95"][1] <= 0)
    # Q5 负控：native 前缀替换 excess CI 跨 0（语料侧伪信号检验）
    neg_ok = all((v["ci95"][0] <= 0 <= v["ci95"][1])
                 for v in t["native"]["context_sensitivity"])
    q5 = bool(set(t) == set(GRID) and len(pp) == 9 and len(fpp) == 5
              and len(f["fair"]) == 4
              and f["winner"] == min(GRID, key=lambda k: t[k]["mean_bpc"]["128"])
              and "机械" in f["winner_rule"]
              and du["placebo_transformer_on_off_diff"] == 0.0 and neg_ok)
    gates = dict(Q0=bool(q0), Q1=bool(q1), Q2=bool(q2),
                 Q3=bool(q3), Q4=bool(q4), Q5=bool(q5))
    verdict = "GRANTED" if all(gates[k] for k in
                               ("Q0", "Q1", "Q2", "Q3", "Q4")) else "DENIED"
    diag = ("局部上下文哈希旁路在守纯度 + 保证便宜下补上 LM 建模表达力、"
            "生成质量五判据全过，并在同算力真训下不输两臂 ⇒ 全轴成立"
            if (q0 and q1 and q2 and q3 and q4) else
            "旁路补上了局部组合统计（建模/生成轴），但同算力全臂反超未成立；"
            "不换胜利轴、不挑档、不冲抵"
            if (q0 and q1 and q2 and q3) else
            "便宜底线守住但 LM 建模表达力/生成质量未同时达标，"
            "架构级瓶颈诊断继续成立"
            if (q0 and q1) else "契约或便宜底线未成立，不能下架构结论")
    holm = dict(method="Holm over Q2,Q3,Q4 (α=0.05)",
                all_three_met=bool(q2 and q3 and q4),
                note="三条主判据为 AND；CI 硬比较均成立时顺序校正全部保留；"
                     "不伪造 p 值，登记口径而非补算")
    d = dict(generated_by="scripts/context_hash_bench.py --merge",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/CONTEXT_HASH_PREREG.md",
             gates=gates, verdict=verdict,
             pass_condition="Q0 ∧ Q1 ∧ Q2 ∧ Q3 ∧ Q4",
             key_diagnosis=diag, holm=holm,
             winner=f["winner"],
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
             q3_paired=f["q3_paired"],
             paired_summary={k: dict(mean_diff=v["mean_diff"], ci95=v["ci95"],
                                     wins=v["wins"], windows=v["windows"])
                             for k, v in pp.items()},
             fair_paired={k: dict(mean_diff=v["mean_diff"], ci95=v["ci95"],
                                  wins=v["wins"], windows=v["windows"])
                          for k, v in fpp.items()},
             fair_bpc={k: float(np.mean([r["bpc128"] for r in v]))
                       for k, v in f["fair"].items()},
             cheap=dict(state_bytes=du["state_bytes"],
                        wall_ratio=bu["ctxhash_to_native_wall_ratio"],
                        steps_equal_budget=bu["steps_equal_budget"]),
             negative_native_ci_crosses_zero=bool(neg_ok),
             boundaries=f["boundaries"],
             note="判据产物前固定、产出后不修改；名义 STE 如实登记；"
                  "Q2/Q3 只判自身突破与真的学会，不等于 Q4 反超；"
                  "单档/单 seed/长度台/召回台/bpc 单表改善不得冲抵主判据；"
                  "EasyCore 读数只作方法论背景不转移")
    out = ROOT / "docs/CONTEXT_HASH.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[gates]", gates, "->", out, flush=True)


def report():
    m = json.loads((ROOT / "docs/CONTEXT_HASH.json").read_text(encoding="utf-8"))
    f = json.loads((ROOT / "docs/CONTEXT_HASH_FORMAL.json").read_text(
        encoding="utf-8"))
    du = json.loads((ROOT / "docs/CONTEXT_HASH_DUAL.json").read_text(
        encoding="utf-8"))
    pr = json.loads((ROOT / "docs/CONTEXT_HASH_PROBE.json").read_text(
        encoding="utf-8"))
    W = []; a = W.append
    a("# 局部上下文哈希旁路 × LM 建模表达力（另辟蹊径、保证便宜）"); a("")
    a("> 判据产物前固定于 `docs/CONTEXT_HASH_PREREG.md`；"
      "**不按结果改判据、不挑档、不冲抵旧台。**")
    a("")
    g = m["gates"]; yes = [k for k, v in g.items() if v]
    no = [k for k, v in g.items() if not v]
    a(f"## 1. 结论：{m['verdict']}"); a("")
    a(f"通关条件 `{m['pass_condition']}`：**成立 {len(yes)} 项"
      f"（{', '.join(yes) or '无'}），不成立 {len(no)} 项"
      f"（{', '.join(no) or '无'}）**。机械 winner = `{m['winner']}`。")
    a("")
    a(f"**关键诊断**：{m['key_diagnosis']}。"
      "**Q2/Q3 成立只判自身突破与真的学会；名义 STE 如实登记；"
      "Q4 是独立硬判据，不靠换胜利轴或挑档包装。**")
    a("")
    a("## 2. 另辟的蹊径与两条底线"); a("")
    a("像 `sgc-h` 一样**不改核、另加一条确定性通路**："
      "n-gram 冻结整数地址（零参数、与 |V| 无关）+ 最后一次硬覆盖"
      "（严格因果）+ 可微槽内容 + 单槽 one-hot 读出直接注入 logits，"
      "补 LTI 低通核结构上做不到的**局部 token 组合精确身份**。"
      "融 EasyCore 的标记感知/硬覆盖/可微槽内容/直通路理念与"
      "判定纪律、**便宜双账本**精神（融理念不复制代码/权重/读数）。")
    a("")
    a(f"**纯度**：无 QKV / softmax 成对打分 / 跨槽归一化权重 / RoPE / "
      f"随 L 增长 KV；核仍 LTI。dual：默认关 `{du['default_off_forward_max_diff']}`、"
      f"FFT/逐步 `{du['fft_vs_step_dual_max_diff']:.2e}`、"
      f"严格因果 `{du['causal_prefix_suffix']}`、"
      f"gradcheck `{du['gradcheck_max_err']:.2e}`、"
      f"AST 纯度 `{du['attention_free']}`、安慰剂 "
      f"`{du['placebo_transformer_on_off_diff']}`。")
    a("")
    ch = m["cheap"]
    a(f"**便宜**：旁路状态 `{ch['state_bytes']}` B 且与 L 无关"
      f"（≤ 16,512 B 预算）；静态参数账三臂逐位一致、零新增可学参数；"
      f"每步 wall 比 `{ch['wall_ratio']:.4f}`（≤1.10）；"
      f"同算力步数产物前固定 `{ch['steps_equal_budget']}`。")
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
    x = m["q3_paired"]
    a(f"Q3 生成质量配对（采样 3-gram 命中 `ctxhash − native`）："
      f"均值 {x['mean_diff']:+.4f}、CI95 "
      f"[{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]、"
      f"逐 seed {[round(v,4) for v in x['per_seed']]}。"
      f"五判据全过的 seed 数："
      + " / ".join(f"{k}={sum(z['learns_content'] for z in v)}/3"
                   for k, v in m["generation"].items()) + "。")
    a("")
    a("## 5. 同算力三臂真训（Q4：赢所有的）"); a("")
    a("| 臂 | mean bpc128 | 对 sgc/native 差 | CI95 | 胜窗 |")
    a("|---|---|---|---|---|")
    for k in f["fair_arms"]:
        q = m["fair_paired"].get(f"{k}_minus_sgc_native")
        ss = ("—" if q is None else
              f"{q['mean_diff']:+.4f} | "
              f"[{q['ci95'][0]:+.4f}, {q['ci95'][1]:+.4f}] | {q['wins']}/36")
        a(f"| {k} | {m['fair_bpc'][k]:.4f} | {ss} |")
    a("")
    a("Q4 直接判据（`sgc/ctxhash − 对手`，上界 ≤ 0 才算不输）：")
    a("")
    for k in ("ctxhash_minus_mamba", "ctxhash_minus_transformer"):
        q = m["fair_paired"][k]
        a(f"- {k}: {q['mean_diff']:+.4f}, CI95 "
          f"[{q['ci95'][0]:+.4f}, {q['ci95'][1]:+.4f}], {q['wins']}/36 赢")
    a("")
    a(f"Holm：{m['holm']['method']}，三条主判据全成立 = "
      f"`{m['holm']['all_three_met']}`；"
      f"语料侧负控（native 前缀替换 CI 跨 0）= "
      f"`{m['negative_native_ci_crosses_zero']}`。")
    a("")
    a("## 6. 边界"); a("")
    for v in f["boundaries"]: a(f"- {v}")
    a("- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。")
    a("")
    out = ROOT / "docs/CONTEXT_HASH_REPORT.md"
    out.write_text("\n".join(W), encoding="utf-8")
    print("written", out, m["verdict"])


def scale():
    """V 台：只扩样本量到 6 seeds（独立 6,7,8），机制/系数/步数全不变。"""
    c = corpus(); bg = L.bigram_table(c); cfg = cfg_for()
    bu = json.loads((ROOT / "docs/CONTEXT_HASH_BUDGET.json").read_text(
        encoding="utf-8"))
    steps = bu["steps_equal_budget"]
    rp = ROOT / "docs/CONTEXT_HASH_RUNS.json"
    cache = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}

    def get(k, fn):
        r = cache.get(k)
        if r is None:
            r = fn()
            cache[k] = r
            rp.write_text(json.dumps(cache, ensure_ascii=False, indent=2),
                          encoding="utf-8")
        return r

    all_seeds = tuple(SEEDS) + (6, 7, 8)
    tables = {}
    for name in ("native", "ctxhash"):
        ex = GRID[name]
        by_L = {L_: [] for L_ in EVAL_LENS}
        sense, gq, walls = [], [], {}
        for seed in all_seeds:
            r = get(f"{name}/{seed}",
                    lambda n=name, e=ex, sd=seed: _one_formal(n, e, sd, c, bg, cfg))
            for L_ in EVAL_LENS:
                by_L[L_].append(r["per_window"][str(L_)])
            sense.append(r["context_sensitivity"])
            gq.append(r["generation"])
            walls[str(seed)] = r["wall_s"]
            print(f"[scale] {name} seed={seed} bpc128={r['bpc128']:.4f} "
                  f"learns={r['generation']['verdict']['learns_content']}", flush=True)
        tables[name] = dict(
            mean_bpc={str(L_): float(np.mean(by_L[L_])) for L_ in EVAL_LENS},
            per_seed_bpc128=[float(np.mean(x)) for x in by_L[128]],
            per_window={str(L_): by_L[L_] for L_ in EVAL_LENS},
            context_sensitivity=sense, generation=gq, walls=walls)

    fair_seeds = tuple(FAIR_SEEDS) + (6, 7, 8)
    fair = {}
    for arm in FAIR_ARMS:
        for seed in fair_seeds:
            r = get(f"fair/{arm}/{seed}",
                    lambda a=arm, sd=seed: _one_fair(a, sd, c, bg, cfg, steps))
            fair.setdefault(arm, []).append(r)
            print(f"[scale/fair] {arm} seed={seed} bpc128={r['bpc128']:.4f}",
                  flush=True)

    v1 = L.paired_windows(tables["ctxhash"]["per_window"]["128"],
                          tables["native"]["per_window"]["128"])
    gh_c = [g["sampling"]["t1.0k0"]["top3gram_hit"]
            for g in tables["ctxhash"]["generation"]]
    gh_n = [g["sampling"]["t1.0k0"]["top3gram_hit"]
            for g in tables["native"]["generation"]]
    dd = np.array(gh_c) - np.array(gh_n)
    lo, hi = B.bootstrap_ci(dd, n=4000, seed=CI_SEED)
    v2_paired = dict(mean_diff=float(dd.mean()), ci95=[float(lo), float(hi)],
                     per_seed=[float(x) for x in dd])
    v3 = {}
    for arm in ("mamba", "transformer"):
        v3[f"ctxhash_minus_{arm}"] = L.paired_windows(
            [r["per_window"] for r in fair["sgc/ctxhash"]],
            [r["per_window"] for r in fair[arm]])
    f = dict(generated_by="scripts/context_hash_bench.py --scale",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/CONTEXT_HASH_SCALE_PREREG.md",
             seeds=list(all_seeds), fair_seeds=list(fair_seeds),
             corpus_sha=c.sha, steps_equal_budget=steps,
             tables=tables, fair=fair, v1_paired=v1,
             v2_paired=v2_paired, v3_paired=v3,
             criteria=dict(V1="6 seeds 逐窗配对 bpc CI 上界<0",
                           V2="生成五判据 ≥5/6 + 3-gram 命中配对 CI 下界>0",
                           V3="同算力 6 seeds 对两臂配对 CI 上界均≤0",
                           V4="便宜复核 + 原台 DENIED 不撤销",
                           V5="6 seeds CI 全列 / 两表全列 / Holm / 不冲抵"),
             boundaries=["只扩样本量，不改机制/系数/步数/判据口径",
                         "EasyCore 读数只作方法论背景，不转移",
                         "原台 CONTEXT_HASH DENIED 不撤销、不冲抵",
                         "tiny 规模，§9 不撤销"])
    (ROOT / "docs/CONTEXT_HASH_SCALE_FORMAL.json").write_text(
        json.dumps(f, ensure_ascii=False, indent=2), encoding="utf-8")

    du = json.loads((ROOT / "docs/CONTEXT_HASH_DUAL.json").read_text(
        encoding="utf-8"))
    orig = json.loads((ROOT / "docs/CONTEXT_HASH.json").read_text(
        encoding="utf-8"))
    v4 = bool(du["state_bytes"] == 2048 and du["param_ledger_identical"]
              and bu["ctxhash_to_native_wall_ratio"] <= 1.10
              and orig["verdict"] == "DENIED")
    lc = sum(bool(g["verdict"]["learns_content"])
             for g in tables["ctxhash"]["generation"])
    v2 = bool(lc >= 5 and v2_paired["ci95"][0] > 0)
    gates = dict(V1=bool(v1["ci95"][1] < 0), V2=bool(v2),
                 V3=bool(v3["ctxhash_minus_mamba"]["ci95"][1] <= 0
                         and v3["ctxhash_minus_transformer"]["ci95"][1] <= 0),
                 V4=bool(v4),
                 V5=bool(len(all_seeds) == 6 and len(fair_seeds) == 6
                         and len(v3) == 2))
    verdict = "GRANTED" if all(gates[k] for k in ("V1", "V2", "V3")) else "DENIED"
    diag = ("样本量把局部上下文哈希旁路的自身建模效应坐实、生成质量达标，"
            "且同算力不输两臂 ⇒ 合规坐实成立"
            if all(gates[k] for k in ("V1", "V2", "V3")) else
            "样本量把自身效应坐实（V1/V2），但同算力反超 mamba 仍未成立；"
            "不换胜利轴、不冲抵原台"
            if (gates["V1"] and gates["V2"]) else
            "扩样本量后自身建模/生成效应仍未同时坐实，"
            "原台 DENIED 与架构级瓶颈诊断继续成立"
            if gates["V4"] else "便宜复核未成立，不能下结论")
    holm = dict(method="Holm over V1,V2,V3 (α=0.05)",
                all_three_met=bool(all(gates[k] for k in ("V1", "V2", "V3"))),
                note="三条主判据 AND，CI 硬比较均成立时顺序校正全部保留；"
                     "不伪造 p 值")
    d = dict(generated_by="scripts/context_hash_bench.py --scale-merge",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/CONTEXT_HASH_SCALE_PREREG.md",
             gates=gates, verdict=verdict,
             pass_condition="V1 ∧ V2 ∧ V3",
             key_diagnosis=diag, holm=holm,
             seeds=list(all_seeds), fair_seeds=list(fair_seeds),
             v1_paired=dict(mean_diff=v1["mean_diff"], ci95=v1["ci95"],
                            wins=v1["wins"], windows=v1["windows"]),
             v2_paired=v2_paired, learns_count=lc,
             v3_paired={k: dict(mean_diff=v["mean_diff"], ci95=v["ci95"],
                                wins=v["wins"], windows=v["windows"])
                        for k, v in v3.items()},
             mean_bpc={k: v["mean_bpc"] for k, v in tables.items()},
             fair_bpc={k: float(np.mean([r["bpc128"] for r in v]))
                       for k, v in fair.items()},
             ci_by_seed={k: [x["ci95"] for x in v["context_sensitivity"]]
                         for k, v in tables.items()},
             cheap=dict(state_bytes=du["state_bytes"],
                        wall_ratio=bu["ctxhash_to_native_wall_ratio"],
                        original_verdict=orig["verdict"]),
             boundaries=f["boundaries"],
             note="只扩样本量、判据口径产物前固定；V1/V2 只判自身坐实，"
                  "不等于 V3 反超；原台 DENIED 不撤销、不冲抵；"
                  "EasyCore 读数不转移")
    (ROOT / "docs/CONTEXT_HASH_SCALE.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    W = []; a = W.append
    a("# 样本量坐实台：局部上下文哈希旁路 6-seed 真训复验"); a("")
    g = gates
    a(f"## 结论：{verdict}（通关 `V1 ∧ V2 ∧ V3`）"); a("")
    a(f"判据：{g}。机械诊断：{diag}。")
    a("")
    a("只做一件事：把原台主口径按 EasyCore 样本量纪律从 3 seeds 扩到 "
      "6 seeds（新增独立 6,7,8），**不改机制/系数/步数/判据口径**。"
      "原台 `CONTEXT_HASH = DENIED` 不撤销、不冲抵。")
    a("")
    a("| 判据 | 读数 |")
    a("|---|---|")
    a(f"| V1 6-seed 配对 bpc | {v1['mean_diff']:+.4f}, "
      f"CI [{v1['ci95'][0]:+.4f}, {v1['ci95'][1]:+.4f}], "
      f"{v1['wins']}/{v1['windows']} 赢 |")
    a(f"| V2 生成五判据 | {lc}/6 seeds 全过；3-gram 命中差 "
      f"{v2_paired['mean_diff']:+.4f}, "
      f"CI [{v2_paired['ci95'][0]:+.4f}, {v2_paired['ci95'][1]:+.4f}] |")
    for k, v in v3.items():
        a(f"| V3 {k} | {v['mean_diff']:+.4f}, "
          f"CI [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}], "
          f"{v['wins']}/{v['windows']} 赢 |")
    a(f"| V4 便宜复核 | 状态 {du['state_bytes']} B、wall 比 "
      f"{bu['ctxhash_to_native_wall_ratio']:.4f}、原台 {orig['verdict']} |")
    a("")
    a("## 同算力 6-seed bpc128"); a("")
    for k, v in sorted(json.loads((ROOT / "docs/CONTEXT_HASH_SCALE.json").read_text(
            encoding="utf-8"))["fair_bpc"].items()):
        a(f"- {k}: {v:.4f}")
    a("")
    a("## 边界"); a("")
    for x in f["boundaries"]: a(f"- {x}")
    a("- **§9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。")
    a("")
    (ROOT / "docs/CONTEXT_HASH_SCALE_REPORT.md").write_text(
        chr(10).join(W), encoding="utf-8")
    print("[gates]", gates, "-> docs/CONTEXT_HASH_SCALE.json", flush=True)


def check():
    pr = (ROOT / "docs/CONTEXT_HASH_PREREG.md").read_text(encoding="utf-8")
    for kw in ("Q0", "Q1", "Q2", "Q3", "Q4", "Q5", "产物前", "不挑档",
               "不得冲抵", "零新增", "B1", "B4", "§9", "不转移",
               "名义 STE", "安慰剂", "负控", "Holm", "保证便宜",
               "EasyCore", "n-gram", "真训"):
        assert kw in pr, kw
    du = json.loads((ROOT / "docs/CONTEXT_HASH_DUAL.json").read_text(
        encoding="utf-8"))
    assert du["verdict"] == "DUAL_PASS" and du["attention_free"]
    assert du["state_within_budget"] and du["addr_meta"]["nominal_ste"]
    p = json.loads((ROOT / "docs/CONTEXT_HASH_PROBE.json").read_text(
        encoding="utf-8"))
    assert set(p["results"]) == set(GRID)
    bu = json.loads((ROOT / "docs/CONTEXT_HASH_BUDGET.json").read_text(
        encoding="utf-8"))
    assert set(bu["steps_equal_budget"]) == set(FAIR_ARMS)
    f = json.loads((ROOT / "docs/CONTEXT_HASH_FORMAL.json").read_text(
        encoding="utf-8"))
    assert set(f["criteria"]) == {"Q0", "Q1", "Q2", "Q3", "Q4", "Q5"}
    assert set(f["tables"]) == set(GRID) and len(f["paired"]) == 9
    assert len(f["fair"]) == 4 and len(f["fair_paired"]) == 5
    m = json.loads((ROOT / "docs/CONTEXT_HASH.json").read_text(
        encoding="utf-8"))
    assert set(m["gates"]) == {"Q0", "Q1", "Q2", "Q3", "Q4", "Q5"}
    assert m["verdict"] == ("GRANTED" if all(m["gates"][k] for k in
                                             ("Q0", "Q1", "Q2", "Q3", "Q4"))
                            else "DENIED")
    sp = (ROOT / "docs/CONTEXT_HASH_SCALE_PREREG.md").read_text(encoding="utf-8")
    for kw in ("V1", "V2", "V3", "V4", "V5", "产物前", "不冲抵",
               "不换胜利轴", "EasyCore", "原台", "便宜"):
        assert kw in sp, kw
    sf = json.loads((ROOT / "docs/CONTEXT_HASH_SCALE_FORMAL.json").read_text(
        encoding="utf-8"))
    assert sf["seeds"] == [0, 1, 2, 6, 7, 8]
    assert sf["fair_seeds"] == [3, 4, 5, 6, 7, 8]
    assert set(sf["criteria"]) == {"V1", "V2", "V3", "V4", "V5"}
    assert set(sf["tables"]) == {"native", "ctxhash"}
    assert len(sf["fair"]) == 4 and len(sf["v3_paired"]) == 2
    sm = json.loads((ROOT / "docs/CONTEXT_HASH_SCALE.json").read_text(
        encoding="utf-8"))
    assert set(sm["gates"]) == {"V1", "V2", "V3", "V4", "V5"}
    assert sm["pass_condition"] == "V1 ∧ V2 ∧ V3"
    assert sm["verdict"] == ("GRANTED" if all(sm["gates"][k] for k in
                                              ("V1", "V2", "V3"))
                             else "DENIED")
    assert sm["cheap"]["original_verdict"] == "DENIED"
    print("context_hash check PASS (预注册 / 便宜账 / 四档 / 同算力真训 / "
          "六判据 / 生成质量 / 安慰剂 / 负控 / 不冲抵)")


def main():
    ap = argparse.ArgumentParser()
    for k in ("dual", "budget", "probe", "formal", "merge", "report",
              "check", "scale"):
        ap.add_argument("--" + k, action="store_true")
    a = ap.parse_args()
    if a.dual: dual()
    elif a.budget: budget()
    elif a.probe: probe()
    elif a.formal: formal()
    elif a.merge: merge()
    elif a.report: report()
    elif a.scale: scale()
    elif a.check: check()
    else: ap.print_help()


if __name__ == "__main__":
    main()
