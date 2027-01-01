#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""全轴公平总仲裁：三臂原生并行实现下的同参 / 同算力 / 可复现总表。

判据产物前固定于 docs/TOTAL_FAIR_PREREG.md。零新增参数、零新增算子、
零新增架构改动 —— 只对称启用仓库已有的原生并行实现开关。

    python3 scripts/total_fair_arbitration.py --dual
    python3 scripts/total_fair_arbitration.py --budget
    python3 scripts/total_fair_arbitration.py --formal
    python3 scripts/total_fair_arbitration.py --merge
    python3 scripts/total_fair_arbitration.py --report
    python3 scripts/total_fair_arbitration.py --check
"""
from __future__ import annotations
import argparse, ast, hashlib, json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import production_train_bench as B

ARMS = ("sgc", "mamba", "transformer")
LRS = (1e-3, 3e-3)
SEED_SCREEN = (0, 1, 2)
SEED_FINAL = (3, 4, 5)
STEPS_EQ = 200
N_EVAL = 36
CI_SEED = 20261217
EVAL_LENS = (128, 256, 512)
NATIVE = {
    "sgc": dict(sgc_fft_train=True, sgc_kernel_path="toeplitz"),
    "mamba": dict(mamba_parallel_scan=True),
    "transformer": {},
}
DEFAULT_IMPL = {
    "sgc": dict(sgc_fft_train=False),
    "mamba": dict(mamba_parallel_scan=False),
    "transformer": {},
}
BANNED = ("qkv", "softmax_score", "attention_weights", "rope_table",
          "kv_cache", "cross_slot_norm")


def base_cfg(steps=STEPS_EQ, lr=1e-3, eval_len=128):
    warmup = max(1, round(20 * steps / STEPS_EQ))
    cfg = dict(B.DEFAULT)
    cfg.update(dict(V=62, d=64, n_layers=2, seq=128, batch=8, steps=steps,
                    lr=lr, warmup=warmup, b1=0.9, b2=0.999, eps=1e-8,
                    seeds=[0], n_eval=N_EVAL, eval_len=eval_len,
                    ckpt_every=0, grad_clip=1.0, log_every=10000,
                    residual=False, arch_v4=True, arch_v5=False,
                    sgc_analytic_norm=True, sgc_norm_power=1.0,
                    sgc_gain_mode="l2", sgc_gain_power=1.0,
                    sgc_read_balance=True, sgc_gate_skip=True))
    return cfg


def cfg_for(arm, lr, steps, eval_len=128):
    return dict(base_cfg(steps, lr, eval_len), **NATIVE[arm])


# 预注册口径护栏：sgc_kernel_fuse 是预注册产物之后加入的 opt-in 部署开关
# （DEFAULT=False、缺省行为逐位不变，见 docs/SPECTRAL_KERNEL_FUSION.md），
# 本台 36 次真训从不启用它。它随 base_cfg() 被带入配置字典，若计入 payload，
# 指纹会从产物固定的 3b7eb60d3c9fd2e3 漂到 584df614e77c95a6；而 formal
# 产物按"产出后不修改"纪律不能改，于是 CI 的 --dual 覆写 dual.json 后
# --check 永久失败。排除此键使指纹回到产物前口径：不动任何 runs / 判据 /
# 产物，只修"把无关开关算进指纹"这个口径 bug。
FP_EXCLUDE = ("sgc_kernel_fuse",)


def fingerprint():
    payload = dict(arms=list(ARMS), lrs=list(LRS),
                   seed_screen=list(SEED_SCREEN), seed_final=list(SEED_FINAL),
                   steps_eq=STEPS_EQ, n_eval=N_EVAL, eval_lens=list(EVAL_LENS),
                   native=NATIVE, corpus_sha=B.Corpus(ROOT / "corpus.txt", 62).sha,
                   base={k: v for k, v in base_cfg().items()
                         if isinstance(v, (int, float, bool, str))
                         and k not in FP_EXCLUDE})
    s = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(s.encode()).hexdigest()[:16], payload


def dual():
    """T4 自证：三臂并行-逐步前向/梯度对偶、参数账、纯度、状态账。"""
    c = B.Corpus(ROOT / "corpus.txt", 62)
    cfg = base_cfg(steps=5)
    tok, tgt = c.batch(np.random.default_rng(7), 32, 4)
    P = B.make_params(62, 64, 2, 0)
    rows = {}
    for arm in ARMS:
        on = dict(cfg, **NATIVE[arm])
        off = dict(cfg, **DEFAULT_IMPL[arm])
        a = B.ARM_FN[arm](P, tok, on).data
        b = B.ARM_FN[arm](P, tok, off).data
        fwd = float(np.abs(a - b).max())

        def grads(cc):
            for p in P.values(): p.zero_grad()
            B.cross_entropy(B.ARM_FN[arm](P, tok, cc), tgt).backward()
            return {k: p.grad.copy() for k, p in P.items()}
        g1, g0 = grads(on), grads(off)
        rel = max(float(np.abs(g1[k] - g0[k]).max()) /
                  max(1e-12, float(np.abs(g0[k]).max())) for k in g0)
        rows[arm] = dict(fwd_max_diff=fwd, grad_rel_max=rel,
                         native_switches=NATIVE[arm])
        assert fwd < 1e-9 and rel < 1e-9, (arm, fwd, rel)
    led = B.param_ledger(P)
    sgc_only = sum(v for k, v in led["per_tensor"].items()
                   if "logit_rho" in k or "theta" in k)
    src = (ROOT / "scripts/production_train_bench.py").read_text(encoding="utf-8")
    ids = set()
    for n in ast.walk(ast.parse(src)):
        # 纯度守卫只针对 SGC 自身路径；mamba/transformer 是对手臂，
        # 其 attention/softmax 是应有之义，不纳入 SGC 纯度判据。
        if isinstance(n, ast.FunctionDef) and n.name in (
                "mix_sgc", "_mix_sgc_fft", "_cold_meta_diff",
                "_cold_meta_vectorized", "_cold_meta_stream"):
            for m in ast.walk(n):
                if isinstance(m, ast.Name): ids.add(m.id)
                if isinstance(m, ast.Attribute): ids.add(m.attr)
    hits = sorted(y for y in BANNED if any(y in str(i).lower() for i in ids))
    # 便宜硬证据：状态字节与 L 无关；每步 wall 随 L 增长曲线（实测 3 步）
    rng = np.random.default_rng(11)
    wall_curve = {}
    for L in EVAL_LENS:
        cc = base_cfg(steps=5); cc["seq"] = L
        tkw, tgt2 = c.batch(rng, L, 8)
        for arm in ARMS:
            ca = dict(cc, **NATIVE[arm])
            PP = B.make_params(62, 64, 2, 0)
            t = time.time()
            for _ in range(3):
                for p in PP.values(): p.zero_grad()
                B.cross_entropy(B.ARM_FN[arm](PP, tkw, ca), tgt2).backward()
            wall_curve.setdefault(arm, {})[str(L)] = round((time.time() - t) / 3, 5)
    # 内存安全评测与 B.eval_bpc 逐位同形（L128 档；L512 用于防 OOM）
    e1, w1 = B.eval_bpc(P, "sgc", c, dict(cfg, **NATIVE["sgc"]))
    e2, w2 = _eval_safe(P, "sgc", c, dict(cfg, **NATIVE["sgc"]))
    safe_eval_dual = [float(abs(e1 - e2)), float(np.abs(w1 - w2).max())]
    assert max(safe_eval_dual) == 0.0, safe_eval_dual
    fp, payload = fingerprint()
    d = dict(generated_by="scripts/total_fair_arbitration.py --dual",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict="DUAL_PASS", dual=rows,
             param_ledger=led, sgc_only_trainable_scalars=int(sgc_only),
             attention_free=not hits,
             fixed_state_bytes=dict(sgc_iir=15968, hash_bypass=16512,
                                    note="与 L 无关；非随 L 增长 KV"),
             wall_per_step_by_L=wall_curve,
             safe_eval_vs_eval_bpc_max_diff=safe_eval_dual,
             fingerprint=fp, fingerprint_payload=payload,
             zero_new_params=True, zero_new_operators=True,
             zero_arch_changes=True,
             note="对称启用三臂各自原生并行实现；并行与逐步/串行数值逐位对偶；"
                  "B2 的 32 个 sgc 专属标量如实登记、不宣称消除；"
                  "状态字节取 README §1.1 已登记值，wall 曲线为本机实测")
    out = ROOT / "docs/TOTAL_FAIR_DUAL.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("TOTAL_FAIR_DUAL PASS", rows, "wall", wall_curve, "->", out)


def _eval_safe(P, arm, corpus, cfg, chunk=4):
    """与 B.eval_bpc 逐位同形的内存安全评测：分批 + 评估期只关 req 建图。

    L512 档整批 36 窗会让 sgc 原生 FFT/Toeplitz 路径物化 GB 级 autograd
    中间闭包 ⇒ 被 OOM kill（本台首次正式档实测崩在第 19 格）。
    req 只控制是否生成 _backward 闭包与 grad 缓冲，前向 .data 运算不变；
    分批把 (B,L,M,d) 中间量压到 chunk 份。算式逐字照抄 B.eval_bpc。
    """
    import longctx_lm_bench as L
    n = cfg["n_eval"]
    tok, tgt = corpus.eval_windows(n, cfg["eval_len"], 12345)
    nlls = []
    with L._eval_no_grad(P, True):
        for st in range(0, n, chunk):
            sl = slice(st, min(st + chunk, n))
            t, g = tok[sl], tgt[sl]
            lg = B.ARM_FN[arm](P, t, cfg).data
            z = lg - lg.max(-1, keepdims=True)
            e = np.exp(z); pr = e / e.sum(-1, keepdims=True)
            bi = np.arange(t.shape[0])[:, None]
            ti = np.arange(t.shape[1])[None, :]
            nll = -(np.log(pr[bi, ti, g] + 1e-12))
            nlls.append(nll.mean(axis=1) / math.log(2.0))
    per = np.concatenate(nlls)
    return float(per.mean()), per


def _one(arm, lr, steps, seed, with_long=False):
    cfg = cfg_for(arm, lr, steps)
    c = B.Corpus(ROOT / "corpus.txt", 62)
    t = time.time()
    P, _ = B.train_arm(arm, c, cfg, seed)
    bpc, per = _eval_safe(P, arm, c, cfg)
    out = dict(arm=arm, lr=lr, steps=steps, seed=seed, bpc=float(bpc),
               per_window=[float(x) for x in per],
               wall_s=round(time.time() - t, 2))
    if with_long:
        # 同一 P 直接换评测窗长，不重训（T3 长度外推）
        cc = cfg_for(arm, lr, steps, eval_len=512)
        v, w = _eval_safe(P, arm, c, cc)
        out["bpc512"] = float(v)
        out["per_window_512"] = [float(x) for x in w]
    return out


def budget():
    """产物前固定算力比例：三臂各 200 步 1 seed 实测 wall_s（原生实现）。"""
    out = dict(protocol="fair wall-clock probe (200 steps, 1 seed, BEFORE results)",
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               steps_ref=STEPS_EQ, lr=1e-3, wall_s={}, default_impl_wall_s={},
               steps_equal_budget={})
    for arm in ARMS:
        out["wall_s"][arm] = _one(arm, 1e-3, STEPS_EQ, 0)["wall_s"]
    w = out["wall_s"]["sgc"]
    for arm in ARMS:
        out["steps_equal_budget"][arm] = max(1, round(STEPS_EQ * w / out["wall_s"][arm]))
    out["ratio_vs_sgc"] = {a: round(out["wall_s"][a] / w, 4) for a in ARMS}
    # T6：缺省实现 vs 原生实现的 sgc 每步 wall（同 5 步口径）
    c = B.Corpus(ROOT / "corpus.txt", 62)
    tok, tgt = c.batch(np.random.default_rng(21), 128, 8)
    for name, sw in (("default_impl", DEFAULT_IMPL["sgc"]),
                     ("native_impl", NATIVE["sgc"])):
        cc = dict(base_cfg(steps=5), **sw)
        P = B.make_params(62, 64, 2, 0)
        t = time.time()
        for _ in range(5):
            for p in P.values(): p.zero_grad()
            B.cross_entropy(B.ARM_FN["sgc"](P, tok, cc), tgt).backward()
        out.setdefault("t6_wall_per_step_sgc", {})[name] = round((time.time() - t) / 5, 5)
    out["t6_speedup"] = round(out["t6_wall_per_step_sgc"]["default_impl"] /
                              out["t6_wall_per_step_sgc"]["native_impl"], 4)
    (ROOT / "docs/TOTAL_FAIR_BUDGET.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("budget", out["wall_s"], "-> steps", out["steps_equal_budget"],
          "T6 speedup", out["t6_speedup"], flush=True)
    return out


def _k(arm, lr, steps, seed):
    return f"{arm}/{lr:g}/{steps}/{seed}"


def formal():
    bu = json.loads((ROOT / "docs/TOTAL_FAIR_BUDGET.json").read_text(encoding="utf-8"))
    rp = ROOT / "docs/TOTAL_FAIR_RUNS.json"
    cache = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
    tables = {"equal_steps": {}, "equal_budget": {}}
    for tab, steps_of, seeds in (
            ("equal_steps", lambda a: STEPS_EQ, SEED_SCREEN),
            ("equal_budget", lambda a: bu["steps_equal_budget"][a], SEED_FINAL)):
        for arm in ARMS:
            for lr in LRS:
                st = steps_of(arm)
                rows = []
                for seed in seeds:
                    k = _k(arm, lr, st, seed)
                    o = cache.get(k)
                    if o is None:
                        o = _one(arm, lr, st, seed,
                                 with_long=(tab == "equal_budget"))
                    cache[k] = o
                    rp.write_text(json.dumps(cache, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
                    rows.append(o)
                    print(f"[{tab}] {arm:<12s} lr={lr:g} steps={st} "
                          f"seed={seed} bpc={o['bpc']:.4f} wall={o['wall_s']}s",
                          flush=True)
                tables[tab][f"{arm}/{lr:g}"] = dict(arm=arm, lr=lr, steps=st,
                                                     seeds=list(seeds),
                                                     bpc=float(np.mean(
                                                         [r["bpc"] for r in rows])),
                                                     per_window=[r["per_window"] for r in rows],
                                                     wall_s=[r["wall_s"] for r in rows],
                                                     per_window_512=(
                                                         [r["per_window_512"] for r in rows]
                                                         if tab == "equal_budget" else None),
                                                     bpc512=(float(np.mean(
                                                         [r["bpc512"] for r in rows]))
                                                             if tab == "equal_budget" else None))
    # 机械 winner：每臂按 bpc 最小选 lr（不参照对手）
    winners = {}
    for tab in tables:
        winners[tab] = {a: min(LRS, key=lambda lr: tables[tab][f"{a}/{lr:g}"]["bpc"])
                        for a in ARMS}
    # 配对：两表三长度全列
    paired = {}
    for tab in tables:
        for opp in ("mamba", "transformer"):
            cs = tables[tab][f"sgc/{winners[tab]['sgc']:g}"]
            os_ = tables[tab][f"{opp}/{winners[tab][opp]:g}"]
            d = np.array([x - y for ra, rb in zip(cs["per_window"], os_["per_window"])
                          for x, y in zip(ra, rb)])
            lo, hi = B.bootstrap_ci(d, n=4000, seed=CI_SEED)
            paired[f"{tab}/sgc_minus_{opp}"] = dict(
                mean_diff=float(d.mean()), ci95=[float(lo), float(hi)],
                wins=int((d < 0).sum()), windows=int(len(d)))
    # T3：L512 长度外推 = 同 P 换评测窗长（_one(with_long=True) 已产，不重训）
    long_paired, long_bpc = {}, {}
    for arm in ARMS:
        lr = winners["equal_budget"][arm]
        st = bu["steps_equal_budget"][arm]
        per = tables["equal_budget"][f"{arm}/{lr:g}"]["per_window_512"]
        assert per is not None and len(per) == len(SEED_FINAL)
        long_bpc[arm] = dict(lr=lr, steps=st,
                             bpc512=float(np.mean([np.mean(x) for x in per])),
                             per_window=per,
                             note="同一 P 换评测窗长，不重训；评估期分批+关 req 建图，数值逐位同形")
    for opp in ("mamba", "transformer"):
        d = np.array([x - y for ra, rb in zip(long_bpc["sgc"]["per_window"],
                                               long_bpc[opp]["per_window"])
                      for x, y in zip(ra, rb)])
        lo, hi = B.bootstrap_ci(d, n=4000, seed=CI_SEED)
        long_paired[f"L512/sgc_minus_{opp}"] = dict(
            mean_diff=float(d.mean()), ci95=[float(lo), float(hi)],
            wins=int((d < 0).sum()), windows=int(len(d)))
    fp, payload = fingerprint()
    d = dict(generated_by="scripts/total_fair_arbitration.py --formal",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/TOTAL_FAIR_PREREG.md",
             fingerprint=fp, native=NATIVE,
             budget=bu, tables=tables, winners=winners,
             winner_rule="每臂 bpc128 最小的 lr（机械，不参照对手）",
             paired=paired, long_bpc=long_bpc, long_paired=long_paired,
             runs=cache,
             criteria=dict(T1="同算力 sgc−mamba CI 上界<0 且胜窗>50%",
                           T2="同算力 sgc−transformer CI 上界<0 且胜窗>50%",
                           T3="L512 对两臂 CI 上界<0",
                           T4="参数账/状态字节/wall 曲线/并行对偶/纯度",
                           T5="两表全列/独立 seeds/winner 机械/指纹/清单/bundle",
                           T6="原生实现相对缺省 sgc 每步 wall 严格下降"),
             boundaries=["同参 / 同算力 / 同搜索预算 / 独立 seeds / 全臂真训",
                         "两表全列，同步数表不得冲抵同算力表",
                         "零新增参数/算子/架构改动，只对称启用原生并行实现",
                         "B2 的 32 个 sgc 专属标量如实登记、不宣称消除",
                         "tiny 规模，不进 ICML 200M 主表，各台不得冲抵",
                         "§9 不撤销，门禁 100% ≠ 整体生产可用度 100%"])
    out = ROOT / "docs/TOTAL_FAIR_FORMAL.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("->", out, flush=True)


def _win(p):
    return p["ci95"][1] < 0 and p["wins"] > p["windows"] / 2


def merge():
    f = json.loads((ROOT / "docs/TOTAL_FAIR_FORMAL.json").read_text(encoding="utf-8"))
    du = json.loads((ROOT / "docs/TOTAL_FAIR_DUAL.json").read_text(encoding="utf-8"))
    bu = f["budget"]
    p = f["paired"]
    t1 = _win(p["equal_budget/sgc_minus_mamba"])
    t2 = _win(p["equal_budget/sgc_minus_transformer"])
    lp = f["long_paired"]
    t3 = all(lp[f"L512/sgc_minus_{o}"]["ci95"][1] < 0
             for o in ("mamba", "transformer"))
    t4 = bool(du["verdict"] == "DUAL_PASS" and du["attention_free"]
              and du["param_ledger"]["non_embed"] == 32800
              and du["sgc_only_trainable_scalars"] == 32
              and all(max(r["fwd_max_diff"], r["grad_rel_max"]) < 1e-9
                      for r in du["dual"].values())
              and du["zero_new_params"] and du["zero_new_operators"]
              and du["zero_arch_changes"])
    t5 = bool(set(f["tables"]) == {"equal_steps", "equal_budget"}
              and len(f["runs"]) == 36
              and set(SEED_SCREEN).isdisjoint(set(SEED_FINAL))
              and "机械" in f["winner_rule"]
              and f["fingerprint"] == du["fingerprint"]
              and len(p) == 4 and len(lp) == 2)
    t6 = bool(bu["t6_speedup"] > 1.0
              and bu["t6_wall_per_step_sgc"]["native_impl"] <
              bu["t6_wall_per_step_sgc"]["default_impl"])
    gates = dict(T1=bool(t1), T2=bool(t2), T3=bool(t3), T4=bool(t4),
                 T5=bool(t5), T6=bool(t6))
    verdict = "GRANTED" if (t1 and t2 and t3) else "DENIED"
    diag = ("三臂原生并行实现下，同参同算力同搜索预算、独立 seeds 的全臂真训中 "
            "SGC 对 mamba 与 transformer 及 L512 长度轴全部配对显著胜出 ⇒ "
            "基于 SGC 自身框架且仍然便宜的全轴反超成立"
            if (t1 and t2 and t3) else
            "原生并行实现带来真实加速，但同算力同预算的全臂真训下 "
            "SGC 未对两臂与长度轴全部配对显著胜出；不换胜利轴、不挑档"
            if (t4 and t6) else "契约或加速未成立，不能下架构结论")
    d = dict(generated_by="scripts/total_fair_arbitration.py --merge",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/TOTAL_FAIR_PREREG.md",
             gates=gates, verdict=verdict, pass_condition="T1 ∧ T2 ∧ T3",
             key_diagnosis=diag,
             fingerprint=f["fingerprint"], winners=f["winners"],
             steps_equal_budget=bu["steps_equal_budget"],
             t6_speedup=bu["t6_speedup"],
             paired_summary=p, long_paired=lp,
             mean_bpc={tab: {k: v["bpc"] for k, v in t.items()}
                       for tab, t in f["tables"].items()},
             long_bpc={k: v["bpc512"] for k, v in f["long_bpc"].items()},
             boundaries=f["boundaries"],
             note="判据产物前固定、产出后不修改；同步数表、单 lr、单 seed、"
                  "加速轴、既有任何台的有利读数均不得冲抵 T1~T3；"
                  "T4/T5/T6 是契约与证据，不替代主判据；"
                  "B2 的 32 个 sgc 专属标量如实登记、不宣称消除")
    out = ROOT / "docs/TOTAL_FAIR.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[gates]", gates, "->", out, flush=True)


def report():
    m = json.loads((ROOT / "docs/TOTAL_FAIR.json").read_text(encoding="utf-8"))
    f = json.loads((ROOT / "docs/TOTAL_FAIR_FORMAL.json").read_text(encoding="utf-8"))
    du = json.loads((ROOT / "docs/TOTAL_FAIR_DUAL.json").read_text(encoding="utf-8"))
    W = []; a = W.append
    a("# 全轴公平总仲裁：原生并行实现下的同参 / 同算力 / 可复现总表"); a("")
    a("> 判据产物前固定于 `docs/TOTAL_FAIR_PREREG.md`；"
      "**不按结果改判据、不挑档、不冲抵旧台。**")
    a("")
    g = m["gates"]; yes = [k for k, v in g.items() if v]
    no = [k for k, v in g.items() if not v]
    a(f"## 1. 结论：{m['verdict']}"); a("")
    a(f"通关条件 `{m['pass_condition']}`：**成立 {len(yes)} 项（{', '.join(yes) or '无'}），"
      f"不成立 {len(no)} 项（{', '.join(no) or '无'}）**。")
    a("")
    a(f"**关键诊断**：{m['key_diagnosis']}。")
    a("")
    a("## 2. 区制：对齐 README §1「训练走 FFT」"); a("")
    a("历次公平仲裁的 `base_cfg` 把 `sgc_fft_train` / "
      "`mamba_parallel_scan` 留在缺省 `False` ⇒ SGC 实际跑逐步 IIR 循环、"
      "Mamba 跑串行 scan，**两者都没用自己的原生并行实现**。"
      "本台三臂**对称**启用各自原生实现（不偏袒）："
      "sgc `sgc_fft_train=True, sgc_kernel_path=toeplitz`、"
      "mamba `mamba_parallel_scan=True`、transformer 不变。"
      "**零新增参数 / 零新增算子 / 零新增架构改动**。")
    a("")
    a(f"dual 自证：并行 vs 逐步/串行前向与梯度逐位对偶 "
      + "、".join(f"`{k}` {v['fwd_max_diff']:.1e}/{v['grad_rel_max']:.1e}"
                 for k, v in du["dual"].items())
      + f"；参数账非嵌入 `{du['param_ledger']['non_embed']}`；"
      f"AST 纯度 `{du['attention_free']}`；"
      f"sgc 专属可训标量 `{du['sgc_only_trainable_scalars']}` "
      "**如实登记、不宣称消除（B2）**。")
    a("")
    a(f"**T6 真实加速**：缺省实现每步 "
      f"`{f['budget']['t6_wall_per_step_sgc']['default_impl']}`s → 原生实现 "
      f"`{f['budget']['t6_wall_per_step_sgc']['native_impl']}`s "
      f"（**{m['t6_speedup']}×**）。三臂 200 步实测 wall "
      + " ".join(f"`{k}` {v}s" for k, v in f["budget"]["wall_s"].items())
      + " ⇒ 同算力步数 "
      + " ".join(f"`{k}` {v}" for k, v in m["steps_equal_budget"].items()) + "。")
    a("")
    a("## 3. 两表（全列出，同步数表不冲抵同算力表）"); a("")
    a("| 表 | 臂 | winner lr | steps | bpc128 |")
    a("|---|---|---|---|---|")
    for tab, t in f["tables"].items():
        for arm in ARMS:
            lr = m["winners"][tab][arm]
            r = t[f"{arm}/{lr:g}"]
            a(f"| {tab} | {arm} | {lr:g} | {r['steps']} | {r['bpc']:.4f} |")
    a("")
    a("## 4. 主判据配对（逐窗 bootstrap CI）"); a("")
    a("| 配对 | 差 | CI95 | 胜窗 | 判定 |")
    a("|---|---|---|---|---|")
    for k, v in list(m["paired_summary"].items()) + list(m["long_paired"].items()):
        a(f"| {k} | {v['mean_diff']:+.4f} | "
          f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | "
          f"{v['wins']}/{v['windows']} | {'PASS' if _win(v) else 'FAIL'} |")
    a("")
    a("## 5. 便宜硬证据"); a("")
    a("| L | sgc | mamba | transformer |")
    a("|---|---|---|---|")
    for L in EVAL_LENS:
        wc = du["wall_per_step_by_L"]
        a(f"| {L} | {wc['sgc'][str(L)]} | {wc['mamba'][str(L)]} | "
          f"{wc['transformer'][str(L)]} |")
    a("")
    a(f"固定状态字节：IIR `{du['fixed_state_bytes']['sgc_iir']}` B、"
      f"哈希旁路 `{du['fixed_state_bytes']['hash_bypass']}` B，"
      "均与 L 无关，不是随 L 增长的 KV cache。"
      f"配置指纹 `{m['fingerprint']}`；语料 sha 由 fingerprint_payload 固定。")
    a("")
    a("## 6. 边界"); a("")
    for v in f["boundaries"]: a(f"- {v}")
    a("- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。")
    a("")
    out = ROOT / "docs/TOTAL_FAIR_REPORT.md"
    out.write_text("\n".join(W), encoding="utf-8")
    print("written", out, m["verdict"])


def check():
    pr = (ROOT / "docs/TOTAL_FAIR_PREREG.md").read_text(encoding="utf-8")
    for kw in ("T1", "T2", "T3", "T4", "T5", "T6", "产物前", "不得挑档",
               "不得冲抵", "零新增", "B1", "B4", "§9", "不宣称消除",
               "sgc_fft_train", "mamba_parallel_scan", "同算力", "可复现"):
        assert kw in pr, kw
    du = json.loads((ROOT / "docs/TOTAL_FAIR_DUAL.json").read_text(encoding="utf-8"))
    assert du["verdict"] == "DUAL_PASS" and du["attention_free"]
    f = json.loads((ROOT / "docs/TOTAL_FAIR_FORMAL.json").read_text(encoding="utf-8"))
    assert set(f["criteria"]) == {"T1", "T2", "T3", "T4", "T5", "T6"}
    assert len(f["runs"]) == 36 and f["fingerprint"] == du["fingerprint"]
    m = json.loads((ROOT / "docs/TOTAL_FAIR.json").read_text(encoding="utf-8"))
    assert set(m["gates"]) == {"T1", "T2", "T3", "T4", "T5", "T6"}
    assert m["verdict"] == ("GRANTED" if all(m["gates"][k] for k in ("T1", "T2", "T3"))
                            else "DENIED")
    print("total_fair check PASS (预注册 / 36 真训 / 两表 / 六判据 / 指纹 / 不冲抵)")


def main():
    ap = argparse.ArgumentParser()
    for k in ("dual", "budget", "formal", "merge", "report", "check"):
        ap.add_argument("--" + k, action="store_true")
    a = ap.parse_args()
    if a.dual: dual()
    elif a.budget: budget()
    elif a.formal: formal()
    elif a.merge: merge()
    elif a.report: report()
    elif a.check: check()
    else: ap.print_help()


if __name__ == "__main__":
    main()
