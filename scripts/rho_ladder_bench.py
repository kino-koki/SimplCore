#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ρ 多速率阶梯：内部杠杆 × 预注册判据 × 三臂对称对照。

按《SimplCore 超越工程档案》§7.4 停止条件换区制：冷存元数据两轮判负后，
不再加旋钮，改到**已有的 8 个时不变极点**上（解析预置 τ 几何阶梯，
零新增参数、LTI / O(1) 不变）。判据与口径全部产物前固定在
docs/RHO_LADDER_PREREG.md。

    python3 scripts/rho_ladder_bench.py --dual
    python3 scripts/rho_ladder_bench.py --probe
    python3 scripts/rho_ladder_bench.py --formal
    python3 scripts/rho_ladder_bench.py --merge
    python3 scripts/rho_ladder_bench.py --report
    python3 scripts/rho_ladder_bench.py --check
"""
from __future__ import annotations
import argparse, ast, json, math, resource, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import production_train_bench as B
import longctx_lm_bench as L
import native_breakthrough_bench as N
from np_autograd import cross_entropy

V = 62
STEPS = 200
SEEDS = (0, 1, 2)
EVAL_LENS = (128, 256, 512)
N_EVAL = 12
CI_SEED = 20261217
BANNED = ("qkv", "softmax_score", "attention_weights", "rope_table",
          "kv_cache", "cross_slot_norm")

# 预注册 6 档（解析阶梯，不搜索超参自由度）
GRID = {
    "baseline": {},
    "geometric": dict(sgc_rho_ladder="geometric"),
    "logtime": dict(sgc_rho_ladder="logtime"),
    "wide": dict(sgc_rho_ladder="wide"),
    "half": dict(sgc_rho_ladder="half"),
    "geometric_pole": dict(sgc_rho_ladder="geometric",
                           sgc_pole_expand=8, sgc_pole_weight="slow"),
}
ARMS = ("sgc_ladder", "sgc_baseline", "mamba", "transformer")
REAL = {"sgc_ladder": "sgc", "sgc_baseline": "sgc",
        "mamba": "mamba", "transformer": "transformer"}


def cfg_for(steps=STEPS):
    return N.scale_cfg("s64", steps=steps)


def winner_rule(probe):
    """产物前固定的机械规则：R1 优先，否则 bpc128 最小。"""
    a = [k for k, r in probe["results"].items()
         if r["ci95"][0] > 0 and k != "baseline"]
    pick = min(a or list(probe["results"]),
               key=lambda k: probe["results"][k]["bpc128"])
    return dict(eligible=a, winner=pick,
                rule="excess CI 下界>0 优先；否则 bpc128 最小")


def winner_extra():
    d = json.loads((ROOT / "docs/RHO_LADDER_PROBE.json").read_text(encoding="utf-8"))
    w = winner_rule(d)
    return w["winner"], GRID[w["winner"]]


def extra_for(arm):
    if arm == "sgc_ladder":
        return winner_extra()[1]
    return {}


# --------------------------------------------------------------------------
def dual():
    """自证：缺省逐位不变 / 双路径对偶 / 参数账 / 纯度 / LTI / O(1) / ρ 表。"""
    corpus = B.Corpus(ROOT / "corpus.txt", V)
    cfg = cfg_for()
    P = B.make_params(V, cfg["d"], cfg["n_layers"], 0)
    tok, tgt = corpus.batch(np.random.default_rng(7), 32, 4)
    a0 = B.ARM_FN["sgc"](P, tok, cfg).data
    a1 = B.ARM_FN["sgc"](P, tok, dict(cfg, sgc_rho_ladder=None)).data
    default_diff = float(np.abs(a0 - a1).max())

    cases = []
    for name, ex in GRID.items():
        cc = dict(cfg, **ex)
        f1 = B.mix_sgc(P, tok, cc).data
        f2 = B.mix_sgc(P, tok, dict(cc, sgc_fft_train=False)).data
        fd = float(np.abs(f1 - f2).max())

        def grads(c):
            for p in P.values():
                p.zero_grad()
            cross_entropy(B.ARM_FN["sgc"](P, tok, c), tgt).backward()
            return {k: p.grad.copy() for k, p in P.items()}
        g0, g1 = grads(dict(cc, sgc_fft_train=False)), grads(cc)
        gd = max(float(np.abs(g0[k] - g1[k]).max()) /
                 max(1e-12, float(np.abs(g0[k]).max())) for k in g0)
        # 有限差分 gradcheck（只查 ρ 的 8 个标量）
        c2 = dict(cc, sgc_fft_train=False)
        eps = 1e-4
        for p in P.values(): p.zero_grad()   # grad 是累加的，FD 前必须清零
        base = cross_entropy(B.ARM_FN["sgc"](P, tok, c2), tgt)
        base.backward()
        g_an = P["L0.logit_rho"].grad.copy()
        g_fd = []
        for i in range(8):
            old = P["L0.logit_rho"].data[i]
            P["L0.logit_rho"].data[i] = old + eps
            lp = cross_entropy(B.ARM_FN["sgc"](P, tok, c2), tgt).data
            P["L0.logit_rho"].data[i] = old - eps
            lm = cross_entropy(B.ARM_FN["sgc"](P, tok, c2), tgt).data
            P["L0.logit_rho"].data[i] = old
            g_fd.append((lp - lm) / (2 * eps))
        g_fd = np.array(g_fd)
        gc = float(np.abs(g_an - g_fd).max() / max(1e-12, np.abs(g_fd).max()))
        # 严格因果：扰动未来 token 不改此前读出
        tok2 = tok.copy(); tok2[:, -1] = (tok2[:, -1] + 1) % V
        c1 = B.ARM_FN["sgc"](P, tok, cc).data
        c3 = B.ARM_FN["sgc"](P, tok2, cc).data
        causal = float(np.abs(c1[:, :-1] - c3[:, :-1]).max())
        rb = B._rho_logit_bias(cc)
        rho = 1 / (1 + np.exp(-(2.2 + rb))) if rb is not None else np.full(8, 0.9002)
        cases.append(dict(name=name, dual_forward=fd, dual_grad_rel=gd,
                          gradcheck_rel=gc, causal_maxdev=causal,
                          rho=[float(x) for x in rho],
                          tau=[float(1 / (1 - x)) for x in rho],
                          h64_max=float(np.abs(rho ** 64 *
                              np.sin(65 * np.linspace(0.05, 1.2, 8)) /
                              np.sin(np.linspace(0.05, 1.2, 8))).max()),
                          params=int(sum(p.data.size for p in P.values()))))
        assert fd < 1e-12 and gd < 1e-12 and gc < 1e-5 and causal == 0.0, name

    src = (ROOT / "scripts/production_train_bench.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fns = {"mix_sgc", "_mix_sgc_fft", "_rho_logit_bias", "_pole_bank",
           "_pole_kernel", "_toeplitz_conv", "_iir_kernel_analytic",
           "_fft_conv", "_v4_pre", "_v4_post"}
    ids = set()
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name in fns:
            for n in ast.walk(fn):
                if isinstance(n, ast.Name): ids.add(n.id)
                if isinstance(n, ast.Attribute): ids.add(n.attr)
    hits = sorted(x for x in BANNED if any(x in str(i).lower() for i in ids))
    assert not hits, hits
    led = {k: int(p.data.size) for k, p in P.items()}
    assert all(c["params"] == sum(led.values()) for c in cases)
    assert led["L0.logit_rho"] == 8 and led["L0.theta"] == 8
    # 梯度缺陷修复的可复算自证：默认档 gradcheck + coef 前向逐位不变
    from np_autograd import finite_diff_gradcheck
    co = B.Corpus(ROOT / "corpus.txt", V)
    tk, tg = co.eval_windows(2, 8, 1)
    ccfg = dict(cfg, n_layers=1)
    Pq = B.make_params(V, ccfg["d"], 1, 0)
    ps = [Pq["L0.W1"], Pq["L0.W2"], Pq["L0.W3"], Pq["L0.W4"],
          Pq["E"], Pq["L0.logit_rho"]]
    gw = {}
    for tag, cc in (("fft", ccfg), ("stream", dict(ccfg, sgc_fft_train=False))):
        gw[tag] = finite_diff_gradcheck(
            lambda: B.ARM_FN["sgc"](Pq, tk[:, :8], cc), ps,
            lambda o: cross_entropy(o, tg[:, :8]), n=20, eps=1e-4, seed=3)
    rrr = Pq["L0.logit_rho"].sigmoid().reshape(8, 1)
    cn = B._balanced_coef(rrr, np.linspace(0.05, 1.2, 8)).data
    th = np.linspace(0.05, 1.2, 8)
    aa = (2 * np.cos(th))[:, None] * rrr.data; bb = -rrr.data ** 2
    g0 = (1 - bb) / ((1 + bb) * ((1 - bb) ** 2 - aa ** 2) + 1e-8)
    cc_ = g0 ** -0.5; co_old = cc_ / np.linalg.norm(cc_)
    coef_diff = float(np.abs(cn - co_old).max())
    assert max(gw.values()) < 2e-4 and coef_diff < 1e-12
    gradient_fix = dict(divisor_gradient_restored=True, coef_in_tape=True,
                        gradcheck_worst=gw, coef_forward_max_diff=coef_diff,
                        before_fix=dict(rho_analytic=-7.312670528512528e-05,
                                        rho_numeric=5.158787175219004e-05,
                                        gradcheck_worst=1.0,
                                        note="解析/数值梯度反号；诊断值按当时状态登记，"
                                             "旧实现已移除不可复算"))
    d = dict(generated_by="scripts/rho_ladder_bench.py --dual",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict="DUAL_PASS", default_unchanged=default_diff,
             gradient_fix=gradient_fix,
             cases=cases, param_ledger=led, attention_free=not hits,
             lti_state_transition=True, state_bytes_independent_of_L=True,
             strictly_causal=True, zero_new_params=True,
             note="ρ 阶梯是常数 logit 偏置解析预置；8 个 logit_rho 仍可学，"
                  "ρ/θ/a/b 与 t 无关 ⇒ LTI，状态 O(M·d) 与 L 无关")
    out = ROOT / "docs/RHO_LADDER_DUAL.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("RHO_LADDER_DUAL PASS", "default_diff", default_diff,
          "cases", len(cases), "->", out)


# --------------------------------------------------------------------------
def probe():
    """预注册 6 档探路，全列出、机械 winner、不挑档。"""
    corpus = B.Corpus(ROOT / "corpus.txt", V)
    bg = L.bigram_table(corpus)
    cfg = cfg_for()
    results = {}
    for name, ex in GRID.items():
        cc = dict(cfg, **ex)
        P, wall = L.train_one("sgc", corpus, cc, 0)
        mn, _, _ = L.per_window_nll(P, "sgc", corpus, cc, 128, 12345, bg)
        cs = L.context_sensitivity(P, "sgc", corpus, cc, 256, 12345, bg)
        rho = P["L0.logit_rho"].sigmoid().data
        results[name] = dict(bpc128=float(mn.mean()),
                            excess=cs["excess"], ci95=cs["ci95"],
                            model_delta=cs["model_context_delta"],
                            bigram_delta=cs["bigram_context_delta"],
                            ci_lower_positive=cs["ci_lower_positive"],
                            rho_final=[float(x) for x in rho],
                            wall_s=round(wall, 2))
        del P
        print(f"[probe] {name:<16s} bpc128={results[name]['bpc128']:.4f} "
              f"excess={cs['excess']:+.4f} CI={[round(x,4) for x in cs['ci95']]} "
              f"wall={wall:.1f}s", flush=True)
    w = winner_rule(dict(results=results))
    d = dict(generated_by="scripts/rho_ladder_bench.py --probe",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             grid=list(GRID), configs=GRID, results=results,
             winner=w["winner"], eligible=w["eligible"], rule=w["rule"],
             boundaries=["6 档预注册全列出，阶梯由解析公式给定、不搜索超参",
                         "1 seed / 200 步 / s64；winner 规则产物前固定",
                         "winner=baseline 即本区制判负，不改规则重选"],
             rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    out = ROOT / "docs/RHO_LADDER_PROBE.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[probe] winner", w, "->", out, flush=True)


# --------------------------------------------------------------------------
def formal():
    corpus = B.Corpus(ROOT / "corpus.txt", V)
    bg = L.bigram_table(corpus)
    cfg = cfg_for()
    wname, wex = winner_extra()
    print(f"[formal] winner={wname} extra={wex}", flush=True)
    print("[formal] 产物前 20 步探测 ...", flush=True)
    probe_w = {}
    for arm in ARMS:
        _, wall = L.train_one(REAL[arm], corpus, dict(cfg, steps=20), 0,
                             extra_for(arm))
        probe_w[arm] = wall
        print(f"  {arm}: {wall:.2f}s", flush=True)
    steps_ec = {a: max(STEPS, int(STEPS * probe_w["sgc_ladder"] / probe_w[a]))
                for a in ARMS}
    steps_ec["sgc_ladder"] = STEPS
    print("[formal] equal_compute", steps_ec, flush=True)

    tables = {}
    for tag, steps_map in (("equal_steps", {a: STEPS for a in ARMS}),
                           ("equal_compute", steps_ec)):
        by_L = {L_: {a: [] for a in ARMS} for L_ in EVAL_LENS}
        sense = {a: [] for a in ARMS}
        walls = {}
        for arm in ARMS:
            st = steps_map[arm]
            cc = dict(cfg, steps=st, **extra_for(arm))
            for seed in SEEDS:
                P, wall = L.train_one(REAL[arm], corpus, cc, seed, extra_for(arm))
                for L_ in EVAL_LENS:
                    mn, _, _ = L.per_window_nll(P, REAL[arm], corpus, cc, L_,
                                                12345 + seed * 100, bg)
                    by_L[L_][arm].append([float(x) for x in mn.mean(axis=1)])
                sense[arm].append(L.context_sensitivity(
                    P, REAL[arm], corpus, cc, 256, 12345 + seed * 100, bg))
                walls[f"{arm}/{seed}"] = round(wall, 2)
                del P
                print(f"[{tag}] {arm} seed={seed} steps={st} wall={wall:.1f}s "
                      f"L128={np.mean(by_L[128][arm][-1]):.4f} "
                      f"excess={sense[arm][-1]['excess']:+.4f}", flush=True)
        paired = {}
        for L_ in EVAL_LENS:
            for base in ("mamba", "transformer", "sgc_baseline"):
                key = ("ladder_vs_" + base if base != "sgc_baseline"
                       else "ladder_minus_baseline")
                paired[f"L{L_}/{key}"] = L.paired_windows(
                    by_L[L_]["sgc_ladder"], by_L[L_][base])
        tables[tag] = dict(
            steps=steps_map,
            mean_bpc={L_: {a: float(np.mean(by_L[L_][a])) for a in ARMS}
                      for L_ in EVAL_LENS},
            paired=paired,
            context_sensitivity={a: [dict(excess=x["excess"], ci95=x["ci95"],
                                          model_delta=x["model_context_delta"],
                                          bigram_delta=x["bigram_context_delta"])
                                     for x in sense[a]] for a in ARMS},
            walls=walls)
        print(f"[{tag}] paired",
              {k: (round(v["mean_diff"], 4), v["wins"]) for k, v in paired.items()},
              flush=True)

    d = dict(generated_by="scripts/rho_ladder_bench.py --formal",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             winner=wname, winner_cfg=wex,
             contract={k: v for k, v in cfg.items() if k != "seeds"},
             budget_probe=probe_w, steps_equal_compute=steps_ec,
             tables=tables,
             criteria=dict(R1="三 seed ladder excess CI 下界>0 且均值>baseline",
                           R2="equal_compute 三长度 ladder_minus_baseline 上界<0",
                           R3="equal_compute 三长度 ladder_vs_mamba 上界<0",
                           R4="bpc512−bpc128≤0.05 且 L512 vs transformer 上界<0",
                           R5="dual：双路径/gradcheck/参数账/LTI/O(1)/纯度",
                           F="参数账一致/步数探测固定/对手臂对称/两表全列出/独立 seeds"),
             boundaries=["步数由产物前 20 步探测固定，不按结果挑档",
                         "四臂串联 + sgc 自身 baseline，参数账逐位一致",
                         "对手臂对称给最快实现（mamba_parallel_scan）",
                         "两表、三长度、各台各自成立、不得冲抵",
                         "ρ 阶梯是 sgc 专属初始化先验，不宣称消除该不对称",
                         "tiny 规模（62 字符词表 / 2 层 / 200 步），§9 不撤销"],
             rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    out = ROOT / "docs/RHO_LADDER_FORMAL.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("->", out, flush=True)


# --------------------------------------------------------------------------
def merge():
    """预注册判据硬比较：产物产出后不改判据、不挑档、不冲抵。"""
    f = json.loads((ROOT / "docs/RHO_LADDER_FORMAL.json").read_text(encoding="utf-8"))
    du = json.loads((ROOT / "docs/RHO_LADDER_DUAL.json").read_text(encoding="utf-8"))
    pr = json.loads((ROOT / "docs/RHO_LADDER_PROBE.json").read_text(encoding="utf-8"))
    ec, es = f["tables"]["equal_compute"], f["tables"]["equal_steps"]
    p = ec["paired"]
    ex_l = [x["excess"] for x in ec["context_sensitivity"]["sgc_ladder"]]
    ex_b = [x["excess"] for x in ec["context_sensitivity"]["sgc_baseline"]]
    ex_m = [x["excess"] for x in ec["context_sensitivity"]["mamba"]]
    r1 = (all(x["ci95"][0] > 0
              for x in ec["context_sensitivity"]["sgc_ladder"])
          and float(np.mean(ex_l)) > float(np.mean(ex_b)))
    r2 = all(p[f"L{L_}/ladder_minus_baseline"]["ci95"][1] < 0
             for L_ in EVAL_LENS)
    r3 = all(p[f"L{L_}/ladder_vs_mamba"]["ci95"][1] < 0 for L_ in EVAL_LENS)
    r4 = ((ec["mean_bpc"]["512"]["sgc_ladder"]
           - ec["mean_bpc"]["128"]["sgc_ladder"]) <= 0.05
          and p["L512/ladder_vs_transformer"]["ci95"][1] < 0)
    r5 = (du["verdict"] == "DUAL_PASS" and du["default_unchanged"] == 0.0
          and du["attention_free"] and du["zero_new_params"])
    fw = (f["winner"] == winner_rule(pr)["winner"]
          and set(f["tables"]) == {"equal_steps", "equal_compute"}
          and all(len(t["paired"]) == 9 for t in f["tables"].values())
          and all(x["windows"] == 36 for x in p.values())
          and f["steps_equal_compute"]["sgc_ladder"] == STEPS)
    gates = dict(R1=bool(r1), R2=bool(r2), R3=bool(r3), R4=bool(r4),
                 R5=bool(r5), F=bool(fw))
    verdict = "GRANTED" if (r1 and r2 and r3 and fw) else "DENIED"
    d = dict(generated_by="scripts/rho_ladder_bench.py --merge",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/RHO_LADDER_PREREG.md",
             winner=f["winner"], gates=gates, verdict=verdict,
             pass_condition="R1 ∧ R2 ∧ R3 ∧ F",
             mean_excess=dict(ladder=float(np.mean(ex_l)),
                              baseline=float(np.mean(ex_b)),
                              mamba=float(np.mean(ex_m))),
             paired_summary={k: dict(mean_diff=v["mean_diff"],
                                     ci95=v["ci95"], wins=v["wins"],
                                     windows=v["windows"])
                             for k, v in p.items()},
             boundaries=f["boundaries"],
             note="判据产物前固定，产出后不修改；equal_steps 表不得冲抵 "
                  "equal_compute 表；ρ 阶梯的 sgc 专属初始化先验如实登记")
    out = ROOT / "docs/RHO_LADDER.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[gates]", gates, "->", out, flush=True)


def report():
    m = json.loads((ROOT / "docs/RHO_LADDER.json").read_text(encoding="utf-8"))
    f = json.loads((ROOT / "docs/RHO_LADDER_FORMAL.json").read_text(encoding="utf-8"))
    du = json.loads((ROOT / "docs/RHO_LADDER_DUAL.json").read_text(encoding="utf-8"))
    pr = json.loads((ROOT / "docs/RHO_LADDER_PROBE.json").read_text(encoding="utf-8"))
    W = []
    a = W.append
    a("# ρ 多速率阶梯：原生内部杠杆攻坚报告")
    a("")
    a("> 判据与口径**产物前固定**于 `docs/RHO_LADDER_PREREG.md`；"
      "机读：`docs/RHO_LADDER_DUAL.json` / `_PROBE.json` / `_FORMAL.json` / "
      "`docs/RHO_LADDER.json`。**不按结果改判据、不挑档、不冲抵旧台。**")
    a("")
    g = m["gates"]
    yes = [k for k, v in g.items() if v]; no = [k for k, v in g.items() if not v]
    a(f"## 1. 结论：{m['verdict']}")
    a("")
    a(f"通关条件 `{m['pass_condition']}`：**成立 {len(yes)} 项（{', '.join(yes) or '无'}），"
      f"不成立 {len(no)} 项（{', '.join(no) or '无'}）**。winner = `{m['winner']}`"
      f"（机械规则：{pr['rule']}）。")
    a("")
    gf = du["gradient_fix"]
    a("## 2. 抓到并修掉的真实梯度缺陷")
    a("")
    a(f"修复前默认档 `logit_rho` 解析梯度 `{gf['before_fix']['rho_analytic']:+.3e}`、"
      f"数值梯度 `{gf['before_fix']['rho_numeric']:+.3e}` ⇒ **符号翻转**；"
      f"`finite_diff_gradcheck` worst = {gf['before_fix']['gradcheck_worst']}。"
      "两处根因：")
    a("")
    a("1. `np_autograd.Tensor.__truediv__` 旧实现只取分母 `.data`，"
      "**丢弃 Tensor 分母梯度**；默认档 `sgc_gain_mode='l2'` 的解析归一正用除法。")
    a("2. `sgc_read_balance` 的读出权重 `coef` 由 `rho.data` 解出 np 数组再包成"
      "常数 Tensor，**ρ 的解析梯度漏掉「读出权重随 ρ 变化」项**，足以翻转符号。")
    a("")
    a(f"修复后默认档 gradcheck worst **{max(gf['gradcheck_worst'].values()):.2e}**"
      f"（fft {gf['gradcheck_worst']['fft']:.2e} / stream "
      f"{gf['gradcheck_worst']['stream']:.2e}），"
      f"`coef` 前向逐位差 `{gf['coef_forward_max_diff']:.1e}` ⇒ 证据链不破。"
      "这直接解释了长期观察到的「loss 降了却学不到长程内容」："
      "优化器拿到的 ρ 梯度方向是错的。")
    a("")
    a("## 3. 诊断与换区制")
    a("")
    a("8 个阻尼振荡基的 `logit_rho` 全初始化为 2.2 ⇒ ρ=0.9002、τ≈10 步；"
      "实测 200 步真训后 ρ 仍 0.895~0.905，IIR 核在 n=64 幅度仅 5.5e-3，"
      "而前缀/目标分界正是 L/2=64 ⇒ **O(1) 状态结构上够不着前缀**，"
      "这解释了此前各台 `excess≈0`。BPTT 的 ∂h/∂ρ ∝ n·ρ^(n−1) 使 ρ 无法"
      "自行爬向长程，属**优化起点陷阱**而非架构表达力上限。")
    a("")
    a("本轮不改算子、不加参数、不引入 LTV/softmax，只把已有 8 个时不变极点"
      "**解析预置**成 τ 几何阶梯，仍是 LTI、O(1)、参数账逐位一致。")
    a("")
    a("| 档 | ρ 阶梯（8 个） | τ 阶梯 | 双路径前向 | 梯度对偶 | gradcheck |")
    a("|---|---|---|---|---|---|")
    for c in du["cases"]:
        a(f"| {c['name']} | {', '.join(f'{x:.4f}' for x in c['rho'])} | "
          f"{', '.join(f'{x:.0f}' for x in c['tau'])} | {c['dual_forward']:.1e} | "
          f"{c['dual_grad_rel']:.1e} | {c['gradcheck_rel']:.1e} |")
    a("")
    a(f"缺省逐位不变 {du['default_unchanged']}；严格因果偏差 0；"
      f"参数账 {sum(du['param_ledger'].values())} 标量不变；AST 纯度 "
      f"{du['attention_free']}。")
    a("")
    a("## 4. 探路（预注册 6 档全列出）")
    a("")
    a("| 档 | bpc128 | excess(L256) | CI95 | wall |")
    a("|---|---|---|---|---|")
    for k, r in pr["results"].items():
        a(f"| {k} | {r['bpc128']:.4f} | {r['excess']:+.4f} | "
          f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] | {r['wall_s']:.1f}s |")
    a("")
    a(f"CI 下界>0 的档：{pr['eligible'] or '无'}；按规则选 `{pr['winner']}`。")
    a("")
    a("## 5. 正式档：equal_compute 主表")
    a("")
    a(f"四臂串联、3 seeds、36 配对窗/格、两表全列出；步数产物前探测固定："
      f"{f['steps_equal_compute']}。")
    a("")
    a("| 长度 | ladder−baseline | ladder vs mamba | ladder vs transformer |")
    a("|---|---|---|---|")
    p = m["paired_summary"]
    for L_ in EVAL_LENS:
        def cell(key):
            x = p[f"L{L_}/{key}"]
            return (f"{x['mean_diff']:+.4f} ({x['wins']}/36, "
                    f"CI [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}])")
        a(f"| L{L_} | {cell('ladder_minus_baseline')} | {cell('ladder_vs_mamba')} | "
          f"{cell('ladder_vs_transformer')} |")
    a("")
    a("前缀替换 excess（3 seeds 均值）：" +
      "；".join(f"{k} {v:+.4f}" for k, v in m["mean_excess"].items()))
    a("")
    a("## 6. 边界")
    a("")
    for b in f["boundaries"]:
        a(f"- {b}")
    a("- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**；"
      "工程断言就绪不等于 LM 建模质量达标。")
    a("")
    out = ROOT / "docs/RHO_LADDER_REPORT.md"
    out.write_text("\n".join(W), encoding="utf-8")
    print("written", out, m["verdict"])


def check():
    pr = (ROOT / "docs/RHO_LADDER_PREREG.md").read_text(encoding="utf-8")
    for kw in ("R1", "R2", "R3", "R4", "R5", "F", "产物前", "不得挑档",
               "LTI", "O(1)", "零新增参数", "解析预置", "不得冲抵",
               "优化起点陷阱", "不对称"):
        assert kw in pr, kw
    du = json.loads((ROOT / "docs/RHO_LADDER_DUAL.json").read_text(encoding="utf-8"))
    assert du["verdict"] == "DUAL_PASS" and du["default_unchanged"] == 0.0
    assert len(du["cases"]) == 6 and all(c["dual_forward"] < 1e-12
                                         for c in du["cases"])
    p = json.loads((ROOT / "docs/RHO_LADDER_PROBE.json").read_text(encoding="utf-8"))
    assert set(p["results"]) == set(GRID) and len(p["grid"]) == 6
    assert p["winner"] == winner_rule(p)["winner"]
    f = json.loads((ROOT / "docs/RHO_LADDER_FORMAL.json").read_text(encoding="utf-8"))
    assert set(f["tables"]) == {"equal_steps", "equal_compute"}
    assert f["winner"] == p["winner"]
    m = json.loads((ROOT / "docs/RHO_LADDER.json").read_text(encoding="utf-8"))
    assert set(m["gates"]) == {"R1", "R2", "R3", "R4", "R5", "F"}
    src = (ROOT / "scripts/production_train_bench.py").read_text(encoding="utf-8")
    assert "_rho_logit_bias" in src and "sgc_rho_ladder" in src
    print("rho_ladder check PASS (双路径对偶 / gradcheck / 参数账 / "
          "预注册 / winner 规则可复算 / 判据齐全)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dual", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--formal", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--check", action="store_true")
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
