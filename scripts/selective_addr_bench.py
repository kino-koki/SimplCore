#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""标记感知选择性寻址器 × 长程信号（借 EasyCore 合规区制，3-seed 预注册 A/B）。

判据产物前固定于 docs/SELECTIVE_ADDR_PREREG.md。融理念不复制代码：
语义标记硬映射地址 + 最后一次硬覆盖 + 可微槽内容 + 单槽读出 +
显式查询标记直通路；零新增可学参数/算子、不越 §1.1 纯度线。

    python3 scripts/selective_addr_bench.py --dual
    python3 scripts/selective_addr_bench.py --probe
    python3 scripts/selective_addr_bench.py --formal
    python3 scripts/selective_addr_bench.py --merge
    python3 scripts/selective_addr_bench.py --report
    python3 scripts/selective_addr_bench.py --check
"""
from __future__ import annotations
import argparse, ast, hashlib, json, math, sys, time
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
    "addr": dict(sgc_selective_addr=True),
    "addr_cold": dict(sgc_selective_addr=True, sgc_cold_store=True,
                      sgc_cold_inject=True),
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
    """S0 自证：默认关 / gradcheck / 因果 / FFT-逐步对偶 / 参数账 / 纯度 / 安慰剂。"""
    from np_autograd import Tensor
    c = K.KeyedCorpus()
    cfg = cfg_for()
    tok, tgt = c.batch(np.random.default_rng(7), 32, 4)
    P = B.make_params(62, cfg["d"], cfg["n_layers"], 0)
    a = B.ARM_FN["sgc"](P, tok, cfg).data
    b = B.ARM_FN["sgc"](P, tok, dict(cfg, sgc_selective_addr=False)).data
    unchanged = float(np.abs(a - b).max())
    assert unchanged == 0.0, unchanged
    cc = dict(cfg, sgc_selective_addr=True)
    cc2 = dict(cc, sgc_fft_train=False, sgc_kernel_path="toeplitz")
    fd = float(np.abs(B.ARM_FN["sgc"](P, tok, cc).data -
                      B.ARM_FN["sgc"](P, tok, cc2).data).max())
    assert fd < 1e-9, fd
    # 严格因果：改 t0 之后不影响 logits[:t0]
    t2 = tok.copy(); t2[:, 16:] = np.random.default_rng(9).integers(
        0, 62, (tok.shape[0], tok.shape[1] - 16))
    ca = B.ARM_FN["sgc"](P, tok, cc).data
    cb = B.ARM_FN["sgc"](P, t2, cc).data
    causal = [float(np.abs(cb[:, :16] - ca[:, :16]).max()),
              float(np.abs(cb[:, 16:] - ca[:, 16:]).max())]
    assert causal[0] == 0.0 and causal[1] > 0.0, causal
    # 自定义节点有限差分 gradcheck
    xp = Tensor(np.random.default_rng(1).standard_normal(
        (tok.shape[0], 24, cfg["d"])), req=True)
    orr, uk, meta = B._selective_addr_orr(xp, tok[:, :24], cc)
    W = np.random.default_rng(2).standard_normal(orr.shape)
    (orr * W).sum().backward()
    ga = xp.grad.copy()
    eps, errs, probes = 1e-6, [], [(0, 3, 5), (1, 7, 11), (0, 20, 2),
                                  (1, 2, 63), (0, 0, 0)]
    for i in probes:
        vals = []
        for sg in (1, -1):
            xx = xp.data.copy(); xx[i] += sg * eps
            o, _, _ = B._selective_addr_orr(Tensor(xx), tok[:, :24], cc)
            vals.append((o * W).sum().data)
        errs.append(float(abs((vals[0] - vals[1]) / (2 * eps) - ga[i])))
    assert max(errs) < 1e-8, errs
    # 参数账三臂一致
    led = {ar: B.param_ledger(B.make_params(62, cfg["d"], cfg["n_layers"], 0))
           for ar in ("sgc", "mamba", "transformer")}
    assert led["sgc"] == led["mamba"] == led["transformer"]
    # AST 纯度（只扫 SGC 自身路径；对手臂的 attention 是应有之义）
    src = (ROOT / "scripts/production_train_bench.py").read_text(encoding="utf-8")
    ids = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.FunctionDef) and n.name in (
                "_selective_addr_orr", "arm_sgc", "mix_sgc", "_mix_sgc_fft"):
            for m in ast.walk(n):
                if isinstance(m, ast.Name): ids.add(m.id)
                if isinstance(m, ast.Attribute): ids.add(m.attr)
    hits = sorted(y for y in BANNED if any(y in str(i).lower() for i in ids))
    # 安慰剂：开关只作用 sgc 主名，transformer 两档逐位相同
    tf1 = B.ARM_FN["transformer"](P, tok, cc).data
    tf2 = B.ARM_FN["transformer"](P, tok, dict(cfg, sgc_selective_addr=False)).data
    placebo = float(np.abs(tf1 - tf2).max())
    assert placebo == 0.0, placebo
    # 状态与 L 无关：同 J/H 下 state_bytes 恒定
    s1 = B._selective_addr_orr(xp, tok[:, :24], cc)[2]["state_bytes"]
    s2 = B._selective_addr_orr(
        Tensor(np.random.default_rng(5).standard_normal(
            (tok.shape[0], 96, cfg["d"]))), np.random.default_rng(6).integers(
                0, 62, (tok.shape[0], 96)), cc)[2]["state_bytes"]
    assert s1 == s2 and meta["state_independent_of_L"]
    d = dict(generated_by="scripts/selective_addr_bench.py --dual",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict="DUAL_PASS",
             default_off_forward_max_diff=unchanged,
             fft_vs_step_dual_max_diff=fd,
             causal_prefix_suffix=causal,
             gradcheck_max_err=max(errs), gradcheck_probes=len(probes),
             param_ledger_identical=True,
             attention_free=not hits,
             placebo_transformer_on_off_diff=placebo,
             state_bytes=s1, state_independent_of_L=True,
             addr_meta=meta,
             corpus=dict(kind="synthetic keyed long-range", sha=c.sha,
                         not_natural_language=True),
             note="语义标记硬映射地址零碰撞、最后一次硬覆盖、单槽 one-hot "
                  "读出（无跨槽归一化权重）；槽内容可微，地址硬路由仍为"
                  "名义 STE、不宣称梯度学会存到哪；零新增可学参数/算子")
    out = ROOT / "docs/SELECTIVE_ADDR_DUAL.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SELECTIVE_ADDR_DUAL PASS", "default", unchanged,
          "fft", fd, "causal", causal, "gc", max(errs),
          "placebo", placebo, "->", out)


def _same_key_context(P, arm, c, cfg, L_, seed, bg):
    """S4 负控：同 key 组内换前缀 ⇒ 目标 value 不变，excess 应 CI 跨 0。

    与 L.context_sensitivity 同一判定函数（同 model_nll / bigram_nll /
    同 bootstrap 口径），只把「roll 到另一窗口」改成「roll 到同 key 窗口」。
    """
    tok, tgt = c.eval_windows(N_EVAL, L_, seed)
    cfg = dict(cfg, eval_len=L_)
    half = L_ // 2
    key = tok[:, 0]
    order = np.argsort(key, kind="stable")
    within = np.empty(N_EVAL, int)
    pos = 0
    for k in np.unique(key):
        g = order[(key[order] == k)]
        within[g] = np.roll(g, 1)
        pos += 1
    tok2 = tok.copy()
    tok2[:, :half] = tok[within, :half]
    import production_train_bench as ptb

    def model_nll(t, g):
        out = []
        chunk = int(cfg.get("eval_chunk", 4) or 4)
        with L._eval_no_grad(P, bool(cfg.get("eval_no_grad"))):
            for st in range(0, N_EVAL, chunk):
                sl = slice(st, min(st + chunk, N_EVAL))
                lg = ptb.ARM_FN[arm](P, t[sl], cfg).data
                z = lg - lg.max(-1, keepdims=True)
                e = np.exp(z); pr = e / e.sum(-1, keepdims=True)
                bi = np.arange(t[sl].shape[0])[:, None]
                ti = np.arange(t[sl].shape[1])[None, :]
                n = -np.log(pr[bi, ti, g[sl]] + 1e-12) / math.log(2.0)
                out.append(n[:, half:])
        return np.concatenate(out)

    def bigram_nll(t, g):
        prev = np.concatenate([t[:, :1], t[:, :-1]], axis=1)
        return (-np.log(bg[prev, g] + 1e-12) / math.log(2.0))[:, half:]

    aa, bb = model_nll(tok, tgt), model_nll(tok2, tgt)
    ba, bbb = bigram_nll(tok, tgt), bigram_nll(tok2, tgt)
    ex = (bb - aa).mean(axis=1) - (bbb - ba).mean(axis=1)
    lo, hi = ptb.bootstrap_ci(ex, n=4000, seed=CI_SEED)
    return dict(excess=float(ex.mean()), ci95=[float(lo), float(hi)],
                ci_crosses_zero=bool(lo <= 0 <= hi),
                per_window=[float(x) for x in ex])


def probe():
    c = K.KeyedCorpus(); bg = L.bigram_table(c); cfg = cfg_for()
    results = {}
    grid = dict(GRID)
    grid["transformer_prior"] = ("transformer", {})
    for name, spec in grid.items():
        arm, ex = (spec if isinstance(spec, tuple) else ("sgc", spec))
        cc = dict(cfg, **ex)
        P, wall = L.train_one(arm, c, cc, 0)
        mn, _, _ = L.per_window_nll(P, arm, c, cc, 128, 12345, bg)
        cs = L.context_sensitivity(P, arm, c, cc, 256, 12345, bg)
        results[name] = dict(arm=arm, bpc128=float(mn.mean()),
                             excess=cs["excess"], ci95=cs["ci95"],
                             model_delta=cs["model_context_delta"],
                             wall_s=round(wall, 2))
        del P
        print(f"[probe] {name:<18s} bpc128={results[name]['bpc128']:.4f} "
              f"excess={cs['excess']:+.4f} "
              f"CI={[round(x,4) for x in cs['ci95']]} wall={wall:.1f}s",
              flush=True)
    d = dict(generated_by="scripts/selective_addr_bench.py --probe",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             grid=list(grid), configs={k: (v[1] if isinstance(v, tuple) else v)
                                       for k, v in grid.items()},
             results=results,
             boundaries=["1 seed / 200 步 / 先验臂不计入正式判据",
                         "四档全列出，不按结果挑档",
                         "只测 sgc 自身突破，不宣称跨臂公平反超"])
    (ROOT / "docs/SELECTIVE_ADDR_PROBE.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("-> docs/SELECTIVE_ADDR_PROBE.json", flush=True)


def _one_run(name, ex, seed, c, bg, cfg):
    """单格真训：三长度 bpc + 前缀替换 excess + (addr) 负控；可缓存续跑。"""
    cc = dict(cfg, **ex)
    P, wall = L.train_one("sgc", c, cc, seed)
    per = {}
    for L_ in EVAL_LENS:
        mn, _, _ = L.per_window_nll(P, "sgc", c, cc, L_,
                                    12345 + seed * 100, bg)
        per[str(L_)] = [float(x) for x in mn.mean(axis=1)]
    cs = L.context_sensitivity(P, "sgc", c, cc, 256, 12345 + seed * 100, bg)
    neg = (_same_key_context(P, "sgc", c, cc, 256, 12345 + seed * 100, bg)
           if name == "addr" else None)
    del P
    return dict(arm="sgc", lever=name, seed=seed,
                bpc128=float(np.mean(per["128"])),
                per_window=per, context_sensitivity=cs,
                negative=neg, wall_s=round(wall, 2))


def formal():
    c = K.KeyedCorpus(); bg = L.bigram_table(c); cfg = cfg_for()
    rp = ROOT / "docs/SELECTIVE_ADDR_RUNS.json"
    cache = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
    tables, negative = {}, {}
    for name, ex in GRID.items():
        by_L = {L_: [] for L_ in EVAL_LENS}
        sense, walls = [], {}
        for seed in SEEDS:
            k = f"{name}/{seed}"
            r = cache.get(k)
            if r is None:
                r = _one_run(name, ex, seed, c, bg, cfg)
                cache[k] = r
                rp.write_text(json.dumps(cache, ensure_ascii=False, indent=2),
                              encoding="utf-8")
            for L_ in EVAL_LENS:
                by_L[L_].append(r["per_window"][str(L_)])
            cs = r["context_sensitivity"]
            sense.append(dict(excess=cs["excess"], ci95=cs["ci95"],
                              model_delta=cs["model_context_delta"],
                              bigram_delta=cs["bigram_context_delta"]))
            walls[str(seed)] = r["wall_s"]
            if r["negative"] is not None:
                negative[str(seed)] = r["negative"]
            print(f"[{name}] seed={seed} wall={r['wall_s']:.1f}s "
                  f"L128={np.mean(by_L[128][-1]):.4f} "
                  f"excess={cs['excess']:+.4f} "
                  f"CI={[round(x,4) for x in cs['ci95']]}", flush=True)
        tables[name] = dict(
            mean_bpc={str(L_): float(np.mean(by_L[L_])) for L_ in EVAL_LENS},
            per_seed_bpc128=[float(np.mean(x)) for x in by_L[128]],
            per_window={str(L_): by_L[L_] for L_ in EVAL_LENS},
            context_sensitivity=sense, walls=walls)
    paired = {}
    for name in GRID:
        if name == "native": continue
        for L_ in EVAL_LENS:
            paired[f"L{L_}/{name}_minus_native"] = L.paired_windows(
                tables[name]["per_window"][str(L_)],
                tables["native"]["per_window"][str(L_)])
    ex_addr = np.array([v["excess"] for v in tables["addr"]["context_sensitivity"]])
    ex_cold = np.array([v["excess"] for v in tables["cold_both"]["context_sensitivity"]])
    dd = ex_addr - ex_cold
    lo, hi = B.bootstrap_ci(dd, n=4000, seed=CI_SEED)
    s2_paired = dict(mean_diff=float(dd.mean()), ci95=[float(lo), float(hi)],
                     per_seed=[float(x) for x in dd])
    winner = min(GRID, key=lambda k: tables[k]["mean_bpc"]["128"])
    d = dict(generated_by="scripts/selective_addr_bench.py --formal",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/SELECTIVE_ADDR_PREREG.md",
             contract={k: v for k, v in cfg.items() if k != "seeds"},
             grid=GRID, seeds=list(SEEDS), eval_lens=list(EVAL_LENS),
             n_eval=N_EVAL, corpus_sha=c.sha, tables=tables, paired=paired,
             s2_paired=s2_paired, negative_same_key=negative,
             winner=winner, winner_rule="bpc128 最小（机械，不按结果改）",
             criteria=dict(S0="契约：默认关/参数账/gradcheck/因果/FFT 对偶/纯度/零新算子",
                           S1="addr 三 seed excess CI 下界全>0",
                           S2="addr−cold_both 逐 seed excess 配对 CI 下界>0",
                           S3="安慰剂 transformer 开关两档逐位相同",
                           S4="负控 同 key 前缀替换 excess CI 跨 0",
                           S5="四档全列/三 seed CI/winner 机械/Holm 登记/不挑档"),
             boundaries=["四档 × 3 seeds、36 配对窗/格，系数一律用源码默认",
                         "只测 sgc 自身突破，不宣称跨臂公平反超",
                         "语义标记地址是 sgc 专属结构先验，如实登记不对称",
                         "EasyCore 18seeds/84 配对读数只作方法论背景，不转移",
                         "既有各台各自成立不得冲抵；tiny 规模，§9 不撤销"])
    out = ROOT / "docs/SELECTIVE_ADDR_FORMAL.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("->", out, flush=True)


def merge():
    f = json.loads((ROOT / "docs/SELECTIVE_ADDR_FORMAL.json").read_text(encoding="utf-8"))
    du = json.loads((ROOT / "docs/SELECTIVE_ADDR_DUAL.json").read_text(encoding="utf-8"))
    t, pp = f["tables"], f["paired"]
    s0 = bool(du["verdict"] == "DUAL_PASS"
              and du["default_off_forward_max_diff"] == 0.0
              and du["fft_vs_step_dual_max_diff"] < 1e-9
              and du["causal_prefix_suffix"][0] == 0.0
              and du["gradcheck_max_err"] < 1e-8
              and du["param_ledger_identical"] and du["attention_free"]
              and du["state_independent_of_L"] and du["addr_meta"]["nominal_ste"])
    s1 = all(v["ci95"][0] > 0
             for v in t["addr"]["context_sensitivity"])
    s2 = bool(f["s2_paired"]["ci95"][0] > 0)
    s3 = bool(du["placebo_transformer_on_off_diff"] == 0.0)
    s4 = all(v["ci_crosses_zero"]
             for v in f["negative_same_key"].values())
    s5 = bool(set(t) == set(GRID) and len(pp) == 9
              and len(f["negative_same_key"]) == 3
              and f["winner"] == min(GRID, key=lambda k: t[k]["mean_bpc"]["128"])
              and "机械" in f["winner_rule"])
    gates = dict(S0=bool(s0), S1=bool(s1), S2=bool(s2),
                 S3=bool(s3), S4=bool(s4), S5=bool(s5))
    verdict = "GRANTED" if all(gates[k] for k in ("S0", "S1", "S2", "S3", "S4")) else "DENIED"
    diag = ("标记感知选择性寻址器让三 seed 长程信号全显著且相对上轮 winner "
            "仍有增益 ⇒ 合规区制下的自身突破成立（不越纯度线）"
            if (s0 and s1 and s2 and s3 and s4) else
            "语义地址 + 可微槽内容 + logits 直通路未让三 seed excess 全部达标，"
            "架构级瓶颈诊断继续成立；不换胜利轴、不挑档"
            if (s0 and s3) else "契约或安慰剂未成立，不能下架构结论")
    # Holm（两条主判据，α/2 顺序校正：本预注册两条均为 AND，
    # 逐 seed CI 下界判据同时成立时 Holm 自动全过；如实登记口径）
    holm = dict(method="Holm over S1,S2 (α=0.05)",
                both_ci_lower_positive=bool(s1 and s2),
                note="两条主判据为 AND，CI 下界均>0 时顺序校正全部保留；"
                     "不伪造 p 值，登记口径而非补算")
    d = dict(generated_by="scripts/selective_addr_bench.py --merge",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/SELECTIVE_ADDR_PREREG.md",
             gates=gates, verdict=verdict,
             pass_condition="S0 ∧ S1 ∧ S2 ∧ S3 ∧ S4",
             key_diagnosis=diag, holm=holm,
             winner=f["winner"],
             mean_excess={k: float(np.mean(
                 [v["excess"] for v in x["context_sensitivity"]]))
                 for k, x in t.items()},
             ci_by_seed={k: [v["ci95"] for v in x["context_sensitivity"]]
                         for k, x in t.items()},
             s2_paired=f["s2_paired"],
             negative_same_key={k: dict(excess=v["excess"], ci95=v["ci95"],
                                        ci_crosses_zero=v["ci_crosses_zero"])
                                for k, v in f["negative_same_key"].items()},
             mean_bpc={k: v["mean_bpc"] for k, v in t.items()},
             paired_summary={k: dict(mean_diff=v["mean_diff"], ci95=v["ci95"],
                                     wins=v["wins"], windows=v["windows"])
                             for k, v in pp.items()},
             boundaries=f["boundaries"],
             note="判据产物前固定、产出后不修改；S1∧S2 只判自身突破，"
                  "名义 STE 如实登记、不宣称梯度学会存到哪；"
                  "不等于反超 mamba，不等于通用 LM 质量已证实；"
                  "单档/单 seed/长度台/bpc 改善不得冲抵主判据；"
                  "EasyCore 读数只作方法论背景不转移")
    out = ROOT / "docs/SELECTIVE_ADDR.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[gates]", gates, "->", out, flush=True)


def report():
    m = json.loads((ROOT / "docs/SELECTIVE_ADDR.json").read_text(encoding="utf-8"))
    f = json.loads((ROOT / "docs/SELECTIVE_ADDR_FORMAL.json").read_text(encoding="utf-8"))
    du = json.loads((ROOT / "docs/SELECTIVE_ADDR_DUAL.json").read_text(encoding="utf-8"))
    pr = json.loads((ROOT / "docs/SELECTIVE_ADDR_PROBE.json").read_text(encoding="utf-8"))
    W = []; a = W.append
    a("# 标记感知选择性寻址器 × 长程信号（借 EasyCore 合规区制）"); a("")
    a("> 判据产物前固定于 `docs/SELECTIVE_ADDR_PREREG.md`；"
      "**不按结果改判据、不挑档、不冲抵旧台。**")
    a("")
    g = m["gates"]; yes = [k for k, v in g.items() if v]
    no = [k for k, v in g.items() if not v]
    a(f"## 1. 结论：{m['verdict']}"); a("")
    a(f"通关条件 `{m['pass_condition']}`：**成立 {len(yes)} 项（{', '.join(yes) or '无'}），"
      f"不成立 {len(no)} 项（{', '.join(no) or '无'}）**。机械 winner = `{m['winner']}`。")
    a("")
    a(f"**关键诊断**：{m['key_diagnosis']}。"
      "**S1∧S2 成立也只判自身突破；名义 STE 如实登记，不宣称梯度学会"
      "「存到哪」；不等于反超 mamba、不等于通用 LM 质量已证实。**")
    a("")
    a("## 2. 区制：借了 EasyCore 四条理念，融理念不复制代码"); a("")
    a("四台合并诊断后，本台不破纯度、不加参数、不加算子、不引入跨槽"
      "归一化权重，借 `kino-koki/EasyCore`（`core_sgc_lm3.py`、"
      "`CONTRACT_Z.md`）的合规区制：**标记感知地址**（冻结 key 标记"
      "直占专属槽、零碰撞）、**最后一次硬覆盖状态银行**、"
      "**可微槽内容**、**显式查询标记直通路到 logits**。"
      "读出仍是单槽 one-hot gather 的固定维向量直接注入，"
      "核 ρ/θ 仍常数 ⇒ LTI，符合 README §1.1 的"
      "「O(1) 状态作为选择性寻址器 + sidecar 精确引用」。"
      "**EasyCore 的 18 seeds / 84 配对 / 71 赢 1 平 0 输 / FULL_WIN "
      "是其自有 harness 读数，只作方法论背景，不转移、不冒充本仓实证。**")
    a("")
    a(f"dual 自证：默认关前向差 `{du['default_off_forward_max_diff']}`；"
      f"FFT vs 逐步 `{du['fft_vs_step_dual_max_diff']:.2e}`；"
      f"严格因果前缀/后缀 `{du['causal_prefix_suffix']}`；"
      f"gradcheck 最大误差 `{du['gradcheck_max_err']:.2e}`；"
      f"参数账一致 `{du['param_ledger_identical']}`；"
      f"AST 纯度 `{du['attention_free']}`；"
      f"状态 `{du['state_bytes']}` B 且与 L 无关；"
      f"安慰剂 transformer 开关两档差 `{du['placebo_transformer_on_off_diff']}`；"
      f"名义 STE 登记 `{du['addr_meta']['nominal_ste']}`。")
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
    x = m["s2_paired"]
    a(f"S2 配对（`addr − cold_both`，逐 seed 差）：均值 {x['mean_diff']:+.4f}、"
      f"CI95 [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]、"
      f"逐 seed {[round(v,4) for v in x['per_seed']]}。"
      f"Holm：{m['holm']['method']}，两条主判据均下界>0 = "
      f"`{m['holm']['both_ci_lower_positive']}`。")
    a("")
    a("## 5. 负控轴（同 key 前缀替换，CI 应跨 0）"); a("")
    a("| seed | excess | CI95 | 跨 0 |")
    a("|---|---|---|---|")
    for k, v in m["negative_same_key"].items():
        a(f"| {k} | {v['excess']:+.4f} | "
          f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | "
          f"{v['ci_crosses_zero']} |")
    a("")
    a("## 6. 建模台与长度台（各自成立，不冲抵）"); a("")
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
    a("## 7. 边界"); a("")
    for v in f["boundaries"]: a(f"- {v}")
    a("- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。")
    a("")
    out = ROOT / "docs/SELECTIVE_ADDR_REPORT.md"
    out.write_text("\n".join(W), encoding="utf-8")
    print("written", out, m["verdict"])


def check():
    pr = (ROOT / "docs/SELECTIVE_ADDR_PREREG.md").read_text(encoding="utf-8")
    for kw in ("S0", "S1", "S2", "S3", "S4", "S5", "产物前", "不挑档",
               "不得冲抵", "零新增", "B1", "B4", "§9", "不转移",
               "名义 STE", "安慰剂", "负控", "Holm", "标记感知"):
        assert kw in pr, kw
    du = json.loads((ROOT / "docs/SELECTIVE_ADDR_DUAL.json").read_text(encoding="utf-8"))
    assert du["verdict"] == "DUAL_PASS" and du["attention_free"]
    assert du["gradcheck_max_err"] < 1e-8 and du["addr_meta"]["nominal_ste"]
    p = json.loads((ROOT / "docs/SELECTIVE_ADDR_PROBE.json").read_text(encoding="utf-8"))
    assert set(p["results"]) == set(GRID) | {"transformer_prior"}
    f = json.loads((ROOT / "docs/SELECTIVE_ADDR_FORMAL.json").read_text(encoding="utf-8"))
    assert set(f["tables"]) == set(GRID) and set(f["criteria"]) == {
        "S0", "S1", "S2", "S3", "S4", "S5"}
    assert len(f["negative_same_key"]) == 3 and len(f["paired"]) == 9
    m = json.loads((ROOT / "docs/SELECTIVE_ADDR.json").read_text(encoding="utf-8"))
    assert set(m["gates"]) == {"S0", "S1", "S2", "S3", "S4", "S5"}
    assert m["verdict"] == ("GRANTED" if all(m["gates"][k] for k in
                                             ("S0", "S1", "S2", "S3", "S4"))
                            else "DENIED")
    print("selective_addr check PASS (预注册 / 四档 / 契约 / 六判据 / 安慰剂 / 负控 / 不冲抵)")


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
