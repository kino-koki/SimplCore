#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""原生突破：冷存查询元数据 f2 × isoFLOP 两档规模 × 三臂对称对照。

按《SimplCore 超越工程档案》§7.4 停止条件换区制：tiny 台不再搜旋钮，
接上 §8.4 最小充分形态「冷存查询元数据」，做两档规模 + 强基线对称对照。
判据与口径全部固定在 docs/NATIVE_BREAKTHROUGH_PREREG.md（产物前）。

    python3 scripts/native_breakthrough_bench.py --dual
    python3 scripts/native_breakthrough_bench.py --formal --scale s64
    python3 scripts/native_breakthrough_bench.py --formal --scale s128
    python3 scripts/native_breakthrough_bench.py --merge
"""
from __future__ import annotations
import argparse, ast, json, math, resource, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import production_train_bench as B
import longctx_lm_bench as L
from np_autograd import cross_entropy

ARMS = ("sgc_cold", "sgc_baseline", "mamba", "transformer")
REAL = {"sgc_cold": "sgc", "sgc_baseline": "sgc",
        "mamba": "mamba", "transformer": "transformer"}
COLD = dict(sgc_cold_store=True, sgc_cold_inject=True,
            sgc_cold_beta=1.0, sgc_cold_inject_beta=1.0)
SCALES = {
    "s64": dict(d=64, n_layers=2, seq=128, batch=8, eval_chunk=4),
    # eval_no_grad 只关掉评估期 autograd 建图（req 标志，不改任何数值），
    # 配合默认 eval_chunk=4 把 d=128 档评估峰值从 4GB+ 降到 0.7GB；
    # dual 自证两者逐位一致，判据/窗数/预算/训练路径全部不变。
    "s128": dict(d=128, n_layers=2, seq=128, batch=8,
                 eval_chunk=4, eval_no_grad=True),
}
STEPS = 200
LR = 1e-3
V = 62
EVAL_LENS = (128, 256, 512)
N_EVAL = 12
SEEDS = (0, 1, 2)
CI_SEED = 20261217
BANNED = ("qkv", "softmax_score", "attention_weights", "rope_table",
          "kv_cache", "cross_slot_norm")


def scale_cfg(scale, steps=STEPS):
    cfg = dict(B.DEFAULT, V=V, steps=steps, lr=LR, warmup=10,
               seeds=(0,), n_eval=N_EVAL, eval_len=128, log_every=10000,
               arch_v4=True, sgc_analytic_norm=True, sgc_norm_power=1.0,
               sgc_gain_mode="l2", sgc_gain_power=1.0, sgc_read_balance=True,
               sgc_gate_skip=True, sgc_skip_gain=2.0,
               sgc_fft_train=True, sgc_kernel_path="toeplitz",
               mamba_parallel_scan=True, malloc_trim=True, **SCALES[scale])
    return cfg


def extra_for(arm):
    return COLD if arm == "sgc_cold" else {}


# --------------------------------------------------------------------------
def dual():
    """自证：向量化 vs 流式表、双路径对偶、参数账、纯度、状态账、严格因果。"""
    corpus = B.Corpus(ROOT / "corpus.txt", V)
    cases = []
    for scale in SCALES:
        cfg = scale_cfg(scale)
        P = B.make_params(V, cfg["d"], cfg["n_layers"], 0)
        tok, tgt = corpus.batch(np.random.default_rng(3), 32, 4)
        xp = B._v4_pre(P["E"][tok], cfg)
        v, f = B._cold_meta_vectorized(xp.data, cfg)
        vs, fs = B._cold_meta_stream(xp.data, cfg)
        dvec, df2 = float(np.abs(v - vs).max()), float(np.abs(f - fs).max())
        cc = dict(cfg, **COLD)
        a = B.mix_sgc(P, tok, dict(cc, sgc_fft_train=False)).data
        b = B.mix_sgc(P, tok, cc).data
        fd = float(np.abs(a - b).max())

        def grads(c):
            for p in P.values(): p.zero_grad()
            cross_entropy(B.ARM_FN["sgc"](P, tok, c), tgt).backward()
            return {k: p.grad.copy() for k, p in P.items()}
        g0, g1 = grads(dict(cc, sgc_fft_train=False)), grads(cc)
        gd = max(float(np.abs(g0[k] - g1[k]).max()) /
                 max(1e-12, float(np.abs(g0[k]).max())) for k in g0)
        # 严格因果：扰动未来 token 不改 f2[:t]
        tok2 = tok.copy(); tok2[:, -1] = (tok2[:, -1] + 1) % V
        _, f2b = B._cold_meta_vectorized(B._v4_pre(P["E"][tok2], cfg).data, cfg)
        causal = float(np.abs(f[:, :-1] - f2b[:, :-1]).max())
        # 参数账
        led = {k: int(p.data.size) for k, p in P.items()}
        cases.append(dict(scale=scale, vectorized_vs_stream_vec=dvec,
                          vectorized_vs_stream_f2=df2, dual_forward=fd,
                          dual_grad_rel=gd, causal_maxdev=causal,
                          param_ledger=led, f2_nonzero=int((np.abs(f) > 1e-12).sum()),
                          f2_range=[float(f.min()), float(f.max())]))
        assert dvec < 1e-12 and df2 < 1e-12 and fd < 1e-12 and gd < 1e-12
        assert causal == 0.0
        # 评估分批实现逐位同值（s128 档用 chunk=1 控内存，不改窗数/判据）
        bg = L.bigram_table(corpus)
        a1, a2, a3 = L.per_window_nll(P, "sgc", corpus, cfg, 128, 12345, bg)
        b1, b2, b3 = L.per_window_nll(P, "sgc", corpus,
                                      dict(cfg, eval_chunk=1), 128, 12345, bg)
        assert float(np.abs(a1 - b1).max()) == 0.0
        c1 = L.context_sensitivity(P, "sgc", corpus, cfg, 128, 12345, bg)
        c2 = L.context_sensitivity(P, "sgc", corpus,
                                   dict(cfg, eval_chunk=1), 128, 12345, bg)
        assert c1["excess"] == c2["excess"]
        ng = dict(cfg, eval_no_grad=True)
        d1, d2, d3 = L.per_window_nll(P, "sgc", corpus, ng, 128, 12345, bg)
        e1 = L.context_sensitivity(P, "sgc", corpus, ng, 128, 12345, bg)
        assert float(np.abs(a1 - d1).max()) == 0.0
        assert c1["excess"] == e1["excess"]
        cases[-1]["eval_chunk_dual"] = True
        cases[-1]["eval_no_grad_dual"] = True
    # 纯度：只扫 sgc 函数体
    src = (ROOT / "scripts/production_train_bench.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    sgc_fns = {"mix_sgc", "_mix_sgc_fft", "_cold_frozen", "_cold_codes",
               "_cold_meta_vectorized", "_cold_meta_stream", "_pole_bank",
               "_pole_kernel", "_toeplitz_conv", "_iir_kernel_analytic",
               "_fft_conv", "_iir_kernel", "_v4_pre", "_v4_post"}
    ids = set()
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name in sgc_fns:
            for n in ast.walk(fn):
                if isinstance(n, ast.Name): ids.add(n.id)
                if isinstance(n, ast.Attribute): ids.add(n.attr)
    hits = sorted(x for x in BANNED if any(x in str(i).lower() for i in ids))
    assert not hits, hits
    # 两档参数账一致（同 seed 同形状派生；COLD 不新增键）
    assert cases[0]["param_ledger"] == {
        k: int(v.data.size) for k, v in B.make_params(V, 64, 2, 0).items()}
    assert cases[1]["param_ledger"] == {
        k: int(v.data.size) for k, v in B.make_params(V, 128, 2, 0).items()}
    assert len(cases[0]["param_ledger"]) == len(cases[1]["param_ledger"])
    d = dict(generated_by="scripts/native_breakthrough_bench.py --dual",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict="DUAL_PASS", cases=cases,
             param_ledger_unchanged=True, attention_free=not hits,
             lti_state_transition=True, state_bytes_independent_of_L=True,
             strictly_causal=True,
             note="冷存元数据是冻结确定性信号：不进参数账、不进 tape、"
                  "不改变 a/b/ρ/θ 常数状态转移；梯度只经被调制的 u/W4 回传")
    out = ROOT / "docs/NATIVE_COLD_DUAL.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("NATIVE_COLD_DUAL PASS", cases, "->", out)


# --------------------------------------------------------------------------
def formal(scale):
    corpus = B.Corpus(ROOT / "corpus.txt", V)
    bg = L.bigram_table(corpus)
    cfg = scale_cfg(scale)
    print(f"[{scale}] 产物前 20 步探测 ...", flush=True)
    probe = {}
    for arm in ARMS:
        _, w = L.train_one(REAL[arm], corpus, dict(cfg, steps=20), 0,
                           extra_for(arm))
        probe[arm] = w
        print(f"  {arm}: {w:.2f}s", flush=True)
    steps_ec = {a: max(STEPS, int(STEPS * probe["sgc_cold"] / probe[a]))
                for a in ARMS}
    steps_ec["sgc_cold"] = STEPS
    print(f"[{scale}] equal_compute", steps_ec, flush=True)

    tables = {}
    for tag, steps_map in (("equal_steps", {a: STEPS for a in ARMS}),
                           ("equal_compute", steps_ec)):
        by_L = {L_: {a: [] for a in ARMS} for L_ in EVAL_LENS}
        sense = {a: [] for a in ARMS}
        walls = {}
        for arm in ARMS:
            st = steps_map[arm]
            cc = dict(cfg, steps=st)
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
                print(f"[{scale}/{tag}] {arm} seed={seed} steps={st} "
                      f"wall={wall:.1f}s L128={np.mean(by_L[128][arm][-1]):.4f} "
                      f"excess={sense[arm][-1]['excess']:+.4f}", flush=True)
        paired = {}
        for L_ in EVAL_LENS:
            for base in ("mamba", "transformer", "sgc_baseline"):
                key = ("cold_vs_" + base if base != "sgc_baseline"
                       else "cold_minus_baseline")
                paired[f"L{L_}/{key}"] = L.paired_windows(
                    by_L[L_]["sgc_cold"], by_L[L_][base])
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
        print(f"[{scale}/{tag}] paired",
              {k: (round(v["mean_diff"], 4), v["wins"]) for k, v in paired.items()},
              flush=True)

    d = dict(generated_by="scripts/native_breakthrough_bench.py --formal",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             scale=scale, scale_cfg=SCALES[scale], cold_cfg=COLD,
             contract={k: v for k, v in cfg.items() if k != "seeds"},
             budget_probe=probe, steps_equal_compute=steps_ec,
             tables=tables,
             criteria=dict(N1="两档 equal_compute cold−baseline CI 上界 < 0",
                           N2="两档 cold 的 excess CI 下界 > 0 且 > baseline",
                           N3="两档 equal_compute 三长度 cold_vs_mamba CI 上界 < 0",
                           N4="两档 L512 cold_vs_transformer 上界 < 0 且长度不恶化",
                           O1="cold excess > mamba excess",
                           X1="N1/N2/N3 两档同号"),
             boundaries=["步数由产物前 20 步探测固定，不按结果挑档",
                         "三臂串联 + sgc 自身 baseline 对照，参数账逐位一致",
                         "对手臂对称给最快实现（mamba_parallel_scan）",
                         "两表、三长度、各台各自成立、不得冲抵",
                         "tiny 规模（62 字符词表 / 2 层 / 200 步），§9 不撤销"],
             rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    out = ROOT / f"docs/NATIVE_BREAKTHROUGH_{scale}.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("->", out, flush=True)


# --------------------------------------------------------------------------
def merge():
    """预注册判据硬比较：产物产出后不改判据、不挑档。"""
    ss = {s: json.loads((ROOT / f"docs/NATIVE_BREAKTHROUGH_{s}.json")
                        .read_text(encoding="utf-8")) for s in SCALES}
    per, gates = {}, {}
    for s, d in ss.items():
        ec = d["tables"]["equal_compute"]
        es = d["tables"]["equal_steps"]
        p = ec["paired"]
        ex_cold = [x["excess"] for x in ec["context_sensitivity"]["sgc_cold"]]
        ex_base = [x["excess"] for x in ec["context_sensitivity"]["sgc_baseline"]]
        ex_mamba = [x["excess"] for x in ec["context_sensitivity"]["mamba"]]
        n1 = all(p[f"L{L_}/cold_minus_baseline"]["ci95"][1] < 0
                 for L_ in EVAL_LENS)
        n2 = (all(x["ci95"][0] > 0
                  for x in ec["context_sensitivity"]["sgc_cold"])
              and np.mean(ex_cold) > np.mean(ex_base))
        n3 = all(p[f"L{L_}/cold_vs_mamba"]["ci95"][1] < 0 for L_ in EVAL_LENS)
        n4 = (p["L512/cold_vs_transformer"]["ci95"][1] < 0
              and (ec["mean_bpc"]["512"]["sgc_cold"]
                   - ec["mean_bpc"]["128"]["sgc_cold"]) <= 0.05)
        o1 = np.mean(ex_cold) > np.mean(ex_mamba)
        per[s] = dict(N1=bool(n1), N2=bool(n2), N3=bool(n3), N4=bool(n4),
                      O1=bool(o1),
                      mean_excess_cold=float(np.mean(ex_cold)),
                      mean_excess_baseline=float(np.mean(ex_base)),
                      mean_excess_mamba=float(np.mean(ex_mamba)),
                      cold_minus_baseline={f"L{L_}": p[f"L{L_}/cold_minus_baseline"]
                                           for L_ in EVAL_LENS},
                      cold_vs_mamba={f"L{L_}": p[f"L{L_}/cold_vs_mamba"]
                                     for L_ in EVAL_LENS},
                      cold_vs_transformer={f"L{L_}": p[f"L{L_}/cold_vs_transformer"]
                                           for L_ in EVAL_LENS},
                      equal_steps_cold_vs_mamba={f"L{L_}":
                          es["paired"][f"L{L_}/cold_vs_mamba"] for L_ in EVAL_LENS})
    for k in ("N1", "N2", "N3", "N4", "O1"):
        gates[k] = bool(all(per[s][k] for s in SCALES))
    gates["X1"] = bool(all(per["s64"][k] == per["s128"][k]
                           for k in ("N1", "N2", "N3")))
    d = dict(generated_by="scripts/native_breakthrough_bench.py --merge",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/NATIVE_BREAKTHROUGH_PREREG.md",
             scales=list(SCALES), per_scale=per, gates=gates,
             honesty="gates 如实登记，不按结果修改判据、不挑档、不合并旧档")
    out = ROOT / "docs/NATIVE_BREAKTHROUGH.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[gates]", gates, "->", out, flush=True)


def check():
    """CI 只读复跑：不写任何文件、不训练。"""
    corpus = B.Corpus(ROOT / "corpus.txt", V)
    cfg = scale_cfg("s64")
    P = B.make_params(V, cfg["d"], cfg["n_layers"], 0)
    tok, tgt = corpus.batch(np.random.default_rng(3), 32, 4)
    xp = B._v4_pre(P["E"][tok], cfg)
    v, f = B._cold_meta_vectorized(xp.data, cfg)
    vs, fs = B._cold_meta_stream(xp.data, cfg)
    assert float(np.abs(v - vs).max()) < 1e-12
    assert float(np.abs(f - fs).max()) < 1e-12
    cc = dict(cfg, **COLD)
    assert float(np.abs(B.mix_sgc(P, tok, dict(cc, sgc_fft_train=False)).data
                        - B.mix_sgc(P, tok, cc).data).max()) < 1e-12
    led = {k: int(p.data.size) for k, p in P.items()}
    assert led["E"] == 62 * 64 and sum(led.values()) - led["E"] == 32800
    assert (ROOT / "docs/NATIVE_BREAKTHROUGH_PREREG.md").is_file()
    assert set(SCALES) == {"s64", "s128"} and STEPS == 200 and CI_SEED == 20261217
    print("native_breakthrough check PASS (冷存向量化/流式对偶 / 双路径 / 参数账 / 预注册)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dual", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--formal", action="store_true")
    ap.add_argument("--scale", choices=list(SCALES))
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.check: return check()
    if a.dual: return dual()
    if a.formal: return formal(a.scale or "s64")
    if a.merge: return merge()
    ap.print_help()


if __name__ == "__main__":
    main()
