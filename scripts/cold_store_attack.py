#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""「直到完全的好」：冷存查询元数据 f2 攻坚 + isoFLOP 两档规模对称仲裁。

承接两轴攻坚报告 §6：缺口在「内生总线看不到冷存查询元数据」。本轮把
`sgc_h_long` 哈希定容表的**冷存元数据**（最优相似度 f2 + 槽内容固定维
注入）真正接进读出侧（`sgc_cold_store`），不再是上轮的状态-余弦弱代理。

    python3 scripts/cold_store_attack.py --check
    python3 scripts/cold_store_attack.py --probe
    python3 scripts/cold_store_attack.py --formal

预注册判据见 docs/COLD_STORE_PREREG.md（产物前固定，不按结果修改）。
"""
from __future__ import annotations
import argparse, json, math, resource, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import production_train_bench as ptb
import longctx_lm_bench as L

ARMS = ("sgc", "mamba", "transformer")
CI_SEED = 20261217
SEEDS = (0, 1, 2)
EVAL_LENS = (128, 256, 512)


def cfg_for(steps=200, d=64, seq=128, lr=1e-3, cold=None):
    cfg = L.base_cfg(steps)
    cfg.update(dict(d=d, seq=seq, lr=lr, warmup=10))
    if cold: cfg.update(cold)
    return cfg


PROBE_GRID = {
    "baseline": {},
    "cold_b0.5": dict(sgc_cold_store=True, sgc_cold_beta=0.5, sgc_cold_S=512),
    "cold_b1": dict(sgc_cold_store=True, sgc_cold_beta=1.0, sgc_cold_S=512),
    "cold_b2": dict(sgc_cold_store=True, sgc_cold_beta=2.0, sgc_cold_S=512),
    "cold_b4": dict(sgc_cold_store=True, sgc_cold_beta=4.0, sgc_cold_S=512),
    "cold_b1_S128": dict(sgc_cold_store=True, sgc_cold_beta=1.0, sgc_cold_S=128),
    "cold_b2_S128": dict(sgc_cold_store=True, sgc_cold_beta=2.0, sgc_cold_S=128),
    "cold_b1_expand": dict(sgc_cold_store=True, sgc_cold_beta=1.0,
                           sgc_cold_S=512, sgc_pole_expand=8,
                           sgc_pole_weight="slow"),
    "inject_b0.5": dict(sgc_cold_inject=True, sgc_cold_inject_beta=0.5,
                        sgc_cold_S=128),
    "inject_b1": dict(sgc_cold_inject=True, sgc_cold_inject_beta=1.0,
                      sgc_cold_S=128),
    "inject_b2": dict(sgc_cold_inject=True, sgc_cold_inject_beta=2.0,
                      sgc_cold_S=128),
    "inject_b4": dict(sgc_cold_inject=True, sgc_cold_inject_beta=4.0,
                      sgc_cold_S=128),
}
# 预注册选定规则：A3（excess CI 下界>0）优先；A3 全 False 时取 bpc128 最小。
# 由 --probe 全表按该规则结算，选定后写死、不在 formal 里改。
WINNER = "baseline"


def probe(out):
    corpus = ptb.Corpus(ROOT / "corpus.txt", L.V)
    bg = L.bigram_table(corpus)
    res = {}
    for name, cold in PROBE_GRID.items():
        cfg = cfg_for(cold=cold)
        t = time.time()
        P, _ = ptb.train_arm("sgc", corpus, cfg, 0)
        wall = time.time() - t
        cs = L.context_sensitivity(P, "sgc", corpus, cfg, 256, 12345, bg)
        lr = L.long_range_metrics(P, "sgc", corpus, cfg, 256, 12345, bg)
        mn, _, _ = L.per_window_nll(P, "sgc", corpus, cfg, 128, 12345, bg)
        res[name] = dict(cold=cold, wall_s=round(wall, 2),
                         bpc128=float(mn.mean()),
                         model_context_delta=cs["model_context_delta"],
                         excess=cs["excess"], ci95=cs["ci95"],
                         long_range_gain=lr["long_range_gain"],
                         a3=cs["ci95"][0] > 0)
        print(f"[probe] {name:<18s} wall={wall:5.1f}s bpc128={mn.mean():.4f} "
              f"model_delta={cs['model_context_delta']:+.4f} "
              f"excess={cs['excess']:+.4f} CI={[round(x,4) for x in cs['ci95']]} "
              f"A3={res[name]['a3']}", flush=True)
    d = dict(generated_by="scripts/cold_store_attack.py --probe",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             contract="200 步 / 1 seed / d64 / seq128 / lr1e-3，只变冷存杠杆",
             grid=list(PROBE_GRID), results=res,
             note="A3 判据为前缀替换 excess 的 CI 下界 > 0；不挑档、全列出",
             rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    Path(out).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("->", out, flush=True)
    return d


def budget_probe(corpus, cfg, cold):
    out = {}
    for arm in ARMS:
        cc = dict(cfg, steps=20)
        t = time.time()
        ptb.train_arm(arm, corpus, cc, 0, cold if arm == "sgc" else None)
        out[arm] = time.time() - t
    return out


def run_table(corpus, bg, cfg, cold, steps_map, tag, scale_tag):
    """三臂串联、3 seeds、三长度逐窗配对 + 上下文敏感度，全列出。"""
    by_L = {L_: {a: [] for a in ARMS} for L_ in EVAL_LENS}
    sense = {a: [] for a in ARMS}
    walls = {}
    for arm in ARMS:
        st = steps_map[arm]
        cc = dict(cfg, steps=st)
        for seed in SEEDS:
            t0 = time.time()
            P, _ = ptb.train_arm(arm, corpus, cc, seed,
                                 cold if arm == "sgc" else None)
            wall = time.time() - t0
            for L_ in EVAL_LENS:
                mn, _, _ = L.per_window_nll(P, arm, corpus, cc, L_,
                                            12345 + seed * 100, bg)
                by_L[L_][arm].append([float(x) for x in mn.mean(axis=1)])
            sense[arm].append(L.context_sensitivity(
                P, arm, corpus, cc, 256, 12345 + seed * 100, bg))
            walls[f"{arm}/{seed}"] = round(wall, 2)
            del P
            print(f"[{scale_tag}/{tag}] {arm} seed={seed} steps={st} "
                  f"wall={wall:.1f}s L128={np.mean(by_L[128][arm][-1]):.4f} "
                  f"excess={sense[arm][-1]['excess']:+.4f}", flush=True)
    paired = {}
    for L_ in EVAL_LENS:
        for base in ("mamba", "transformer"):
            paired[f"L{L_}/sgc_vs_{base}"] = L.paired_windows(
                by_L[L_]["sgc"], by_L[L_][base])
    return dict(steps=steps_map,
                mean_bpc={L_: {a: float(np.mean(by_L[L_][a])) for a in ARMS}
                          for L_ in EVAL_LENS},
                paired=paired,
                context_sensitivity={a: [dict(excess=x["excess"],
                                              ci95=x["ci95"],
                                              model_delta=x["model_context_delta"])
                                         for x in sense[a]] for a in ARMS},
                walls=walls)


def formal(out, winner=WINNER):
    corpus = ptb.Corpus(ROOT / "corpus.txt", L.V)
    bg = L.bigram_table(corpus)
    cold = PROBE_GRID[winner]
    scales = {}
    # isoFLOP 两档规模：同一契约只放大 sgc 训练步数与对手臂对称补齐预算
    for scale_tag, base_steps in (("S1", 200), ("S2", 400)):
        cfg = cfg_for(base_steps, cold=cold)
        bp = budget_probe(corpus, cfg, cold)
        eq = {"sgc": base_steps}
        for arm in ("mamba", "transformer"):
            eq[arm] = max(base_steps, int(base_steps * bp["sgc"] / bp[arm]))
        print(f"[{scale_tag}] budget {bp} -> {eq}", flush=True)
        tables = {}
        for tag, sm in (("equal_steps", {a: base_steps for a in ARMS}),
                        ("equal_compute", eq)):
            tables[tag] = run_table(corpus, bg, cfg, cold, sm, tag, scale_tag)
            print(f"[{scale_tag}/{tag}] paired",
                  {k: (round(v["mean_diff"], 4), v["wins"])
                   for k, v in tables[tag]["paired"].items()}, flush=True)
        scales[scale_tag] = dict(base_steps=base_steps, budget_probe=bp,
                                 steps_equal_compute=eq, tables=tables)
    ec = {s: v["tables"]["equal_compute"]["paired"] for s, v in scales.items()}
    cs = {s: v["tables"]["equal_compute"]["context_sensitivity"]
          for s, v in scales.items()}
    gates = dict(
        C1=all(ec[s][f"L{L_}/sgc_vs_mamba"]["ci95"][1] < 0
               for s in scales for L_ in EVAL_LENS),
        C2=all(ec[s][f"L{L_}/sgc_vs_transformer"]["ci95"][1] < 0
               for s in scales for L_ in EVAL_LENS),
        C3=all(x["ci95"][0] > 0 for s in scales for x in cs[s]["sgc"]),
        C4=all(cs[s]["sgc"][0]["excess"] > cs[s]["mamba"][0]["excess"]
               for s in scales),
        C5=all(ec[s]["L512/sgc_vs_mamba"]["mean_diff"] <
               ec[s]["L128/sgc_vs_mamba"]["mean_diff"] for s in scales),
    )
    d = dict(generated_by="scripts/cold_store_attack.py --formal",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             winner=winner, winner_cfg=cold, scales=scales, gates=gates,
             criteria=dict(C1="两档三长度同算力 sgc_vs_mamba CI 上界<0",
                           C2="两档三长度同算力 sgc_vs_transformer CI 上界<0",
                           C3="两档 sgc 上下文敏感度 excess CI 下界>0",
                           C4="两档 sgc excess > mamba（O(1) 兑现）",
                           C5="两档 L512 对 mamba 差小于 L128（长度不恶化）"),
             boundaries=["winner 由 --probe 全表按预注册规则选定后固定",
                         "同算力步数由产物前 20 步探测固定，两档各自独立",
                         "三臂串联 sgc→mamba→transformer，参数账逐位一致",
                         "对手臂对称给各自最快实现（mamba_parallel_scan）",
                         "isoFLOP 两档规模只放大训练步数，lr/参数账三臂对称不变",
                         "tiny 规模，§9 不撤销；两档两表三长度各自成立、不得冲抵"],
             rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    Path(out).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[gates]", gates, "->", out, flush=True)
    return d


def check():
    corpus = ptb.Corpus(ROOT / "corpus.txt", L.V)
    P = ptb.make_params(L.V, L.D, L.NL, 0)
    cfg = cfg_for()
    tok, _ = corpus.batch(np.random.default_rng(7), 32, 4)
    # 缺省逐位不变
    a = ptb.mix_sgc(P, tok, dict(cfg, sgc_fft_train=False)).data
    b = ptb.mix_sgc(P, tok, cfg).data
    assert float(np.abs(a - b).max()) < 1e-12
    # 冷存元数据：向量化 vs 流式逐位对偶
    v, f = ptb._cold_meta_vectorized(P["E"].data[tok], cfg)
    v2, f2 = ptb._cold_meta_stream(P["E"].data[tok], cfg)
    assert float(np.abs(v - v2).max()) < 1e-12
    assert float(np.abs(f - f2).max()) < 1e-12
    # 7 档杠杆双路径前向/梯度对偶
    import np_autograd as A
    tgt = corpus.batch(np.random.default_rng(3), 32, 4)[1]
    def grads(cc):
        for p in P.values(): p.grad = np.zeros_like(p.data)
        A.cross_entropy(ptb.ARM_FN["sgc"](P, tok, cc), tgt).backward()
        return {k: p.grad.copy() for k, p in P.items()}
    led = {k: int(v.data.size) for k, v in P.items()}
    for name, cold in PROBE_GRID.items():
        cc = dict(cfg, **cold)
        x = ptb.mix_sgc(P, tok, dict(cc, sgc_fft_train=False)).data
        y = ptb.mix_sgc(P, tok, cc).data
        assert float(np.abs(x - y).max()) < 1e-12, name
        g, g2 = grads(dict(cc, sgc_fft_train=False)), grads(cc)
        gd = max(float(np.abs(g[k] - g2[k]).max()) /
                 max(1e-12, float(np.abs(g[k]).max())) for k in g)
        assert gd < 1e-12, (name, gd)
    P2 = ptb.make_params(L.V, L.D, L.NL, 0)
    assert {k: int(v.data.size) for k, v in P2.items()} == led
    assert WINNER in PROBE_GRID and ARMS == ("sgc", "mamba", "transformer")
    print("cold_store_attack check PASS (缺省对偶 / 冷存流式对偶 / "
          "12 档双路径对偶 / 参数账不变)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--formal", action="store_true")
    ap.add_argument("--winner", default=WINNER, choices=list(PROBE_GRID))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.check: return check()
    if a.probe: return probe(a.out or str(ROOT / "docs/COLD_STORE_PROBE.json"))
    if a.formal:
        return formal(a.out or str(ROOT / "docs/COLD_STORE_FORMAL.json"), a.winner)
    ap.print_help()


if __name__ == "__main__":
    main()
