#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""语言模型「是否真的学到内容」诊断台（纯 numpy，与训练台同源）。

用户主张：现有架构实测语言模型根本学不到任何内容。本脚本把「学到内容」
拆成**可实测**的硬指标，而不是只看 loss 数字：

1. 基线：uniform = log2(V)；语料 unigram 熵；语料 bigram 条件熵（上界）
2. 训练：与 production_train_bench 完全同源（同参数/同优化器/同语料）
3. held-out bpc（相对基线降幅）
4. **自回归生成质量**（核心）：
   - distinct-3 / distinct-5（重复退化检测）
   - 生成 unigram 分布与语料的 total variation / KL
   - 常见 3-gram 命中率（生成是否落在语料真实模式上）
   - 逐位置 top-1 准确率（贪心续写 vs 真实下一个字符）
5. 梯度流诊断：E / 各层 W 的梯度范数，确认不是梯度消失
6. **可学习性硬判据**：val bpc < unigram 熵、生成 distinct-3 > 阈值、
   常见 3-gram 命中率 > 阈值、贪心 top-1 > unigram 命中率

    python3 scripts/lm_learnability_bench.py --diagnose      # 诊断现有架构
    python3 scripts/lm_learnability_bench.py --quick         # 短跑
"""
from __future__ import annotations
import argparse, collections, json, math, os, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from production_train_bench import (make_params, ARM_FN, train_arm, eval_bpc,
                                    DEFAULT, Corpus, Adam, save_ckpt,
                                    bootstrap_ci)
from np_autograd import Tensor

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "corpus.txt"


def unigram_entropy(ids):
    c = collections.Counter(int(x) for x in ids)
    n = sum(c.values())
    return float(-sum(v / n * math.log2(v / n) for v in c.values()))


def ngram_hitrate(ids, k, topn=200):
    c = collections.Counter(tuple(int(x) for x in ids[i:i + k])
                           for i in range(len(ids) - k + 1))
    return set(x for x, _ in c.most_common(topn))


def distinct_n(seq, n):
    if len(seq) < n: return 0.0
    grams = [tuple(int(x) for x in seq[i:i + n]) for i in range(len(seq) - n + 1)]
    return len(set(grams)) / len(grams)


def tv_distance(p, q):
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0) - q.get(k, 0)) for k in keys)


def greedy_accuracy(P, arm, corpus, cfg, n_win=64, L=64):
    """贪心：给真实前缀，看 top-1 预测是否命中真实下一个字符。"""
    tok, tgt = corpus.eval_windows(n_win, L, seed=777)
    logits = ARM_FN[arm](P, tok, cfg).data
    pred = logits.argmax(-1)
    return float((pred == tgt).mean())


def generate(P, arm, cfg, prompt_ids, n_new=400, temperature=1.0, seed=0, top_k=0):
    """真自回归：每步把已生成序列喂回 ARM_FN（纯 numpy，逐步）。"""
    rng = np.random.default_rng(seed)
    ids = list(int(x) for x in prompt_ids)
    Lmax = cfg.get("gen_window", 128)
    for _ in range(n_new):
        ctx = np.array([ids[-Lmax:]], dtype=np.int64)
        logits = ARM_FN[arm](P, ctx, cfg).data[0, -1]
        if temperature <= 0:
            nxt = int(logits.argmax())
        else:
            z = (logits - logits.max()) / temperature
            if top_k:
                idx = np.argsort(z)[-top_k:]
                zz = np.full_like(z, -1e9); zz[idx] = z[idx]
                z = zz
            p = np.exp(z); p /= p.sum()
            nxt = int(rng.choice(len(p), p=p))
        ids.append(nxt)
    return ids


def build_cfg(overrides=None):
    cfg = dict(DEFAULT)
    cfg.update(dict(V=62, d=64, n_layers=2, seq=128, batch=8, steps=200,
                    lr=3e-3, warmup=20, b1=0.9, b2=0.999, eps=1e-8,
                    n_eval=48, eval_len=128, grad_clip=1.0, log_every=10000,
                    sgc_analytic_norm=True, sgc_norm_power=1.0))
    if overrides: cfg.update(overrides)
    return cfg


def diagnose(cfg, arm="sgc", seed=0, n_gen=400, out=None):
    t0 = time.time()
    corpus = Corpus(str(CORPUS), cfg["V"])
    uniform = math.log2(corpus.V)
    uni_h = unigram_entropy(corpus.train)
    top3 = ngram_hitrate(corpus.train, 3, 200)
    top5 = ngram_hitrate(corpus.train, 5, 200)
    itos = {v: k for k, v in corpus.stoi.items()}

    P, curve = train_arm(arm, corpus, cfg, seed)
    val_bpc, per_win = eval_bpc(P, arm, corpus, cfg)
    gacc = greedy_accuracy(P, arm, corpus, cfg)
    gen = generate(P, arm, cfg, corpus.val[:32], n_new=n_gen, temperature=0.0)
    gen_new = gen[32:]
    d3, d5 = distinct_n(gen_new, 3), distinct_n(gen_new, 5)
    gen_hit3 = sum(tuple(gen_new[i:i + 3]) in top3
                   for i in range(len(gen_new) - 2)) / max(len(gen_new) - 2, 1)
    gen_hit5 = sum(tuple(gen_new[i:i + 5]) in top5
                   for i in range(len(gen_new) - 4)) / max(len(gen_new) - 4, 1)
    cgen = collections.Counter(gen_new); ngen = sum(cgen.values())
    pgen = {k: v / ngen for k, v in cgen.items()}
    ctru = collections.Counter(int(x) for x in corpus.train); ntru = sum(ctru.values())
    ptru = {k: v / ntru for k, v in ctru.items()}
    tv = tv_distance(pgen, ptru)
    # 贪心生成的确定性重复检测
    sample = "".join(itos.get(int(i), "?") for i in gen_new[:200])
    # 采样生成（LM 实际用法；贪心重复是解码策略问题，须与模型能力分开判）
    samp = {}
    for tag, (temp, k) in {"t0.8k20": (0.8, 20), "t1.0k0": (1.0, 0)}.items():
        sg = generate(P, arm, cfg, corpus.val[:32], n_new=n_gen,
                      temperature=temp, seed=42, top_k=k)[32:]
        cg = collections.Counter(sg); ng = sum(cg.values())
        samp[tag] = dict(
            distinct_3=distinct_n(sg, 3), distinct_5=distinct_n(sg, 5),
            unigram_tv=tv_distance({x: v / ng for x, v in cg.items()}, ptru),
            top3gram_hit=sum(tuple(sg[i:i + 3]) in top3
                             for i in range(len(sg) - 2)) / max(len(sg) - 2, 1),
            sample="".join(itos.get(int(i), "?") for i in sg[:160]))
    # 最长重复子串（贪心塌缩的量化）
    def longest_repeat(seq):
        best = 0
        for i in range(len(seq)):
            for j in range(i + 1, min(i + 60, len(seq))):
                n = 0
                while j + n < len(seq) and seq[i + n] == seq[j + n]: n += 1
                best = max(best, n)
        return best
    lrep = longest_repeat(gen_new)

    # 梯度流诊断：单 batch 反传后各参数梯度范数
    for p in P.values(): p.zero_grad()
    rng = np.random.default_rng(9000 + seed)
    tok, tgt = corpus.batch(rng, cfg["seq"], cfg["batch"])
    from np_autograd import cross_entropy
    loss = cross_entropy(ARM_FN[arm](P, tok, cfg), tgt)
    loss.backward()
    grads = {k: float(np.linalg.norm(v.grad)) for k, v in P.items()}

    d = dict(
        generated_by="scripts/lm_learnability_bench.py",
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        arm=arm, cfg=dict(cfg), seed=seed, corpus=corpus.sha,
        baselines=dict(uniform_bpc=uniform, unigram_bpc=uni_h,
                       corpus_chars=len(corpus.train), V=corpus.V),
        results=dict(val_bpc=float(val_bpc),
                     below_uniform=float(uniform - val_bpc),
                     below_unigram=float(uni_h - val_bpc),
                     greedy_top1=gacc,
                     distinct_3=d3, distinct_5=d5,
                     gen_top3gram_hit=gen_hit3, gen_top5gram_hit=gen_hit5,
                     gen_unigram_tv=tv, greedy_longest_repeat=lrep,
                     sampling=samp,
                     train_bpc_first=curve[0]["bpc"],
                     train_bpc_last=curve[-1]["bpc"]),
        grad_norms=grads, grad_min=min(grads.values()), grad_max=max(grads.values()),
        greedy_generation=dict(longest_repeat=lrep, distinct_3=d3,
                               distinct_5=d5, top3gram_hit=gen_hit3,
                               unigram_tv=tv),
        generation=dict(prompt="".join(itos.get(int(i), "?") for i in corpus.val[:32]),
                        greedy_sample=sample, generated_ids=gen_new[:400]),
        verdict=dict(
            beats_unigram=(uni_h - val_bpc) > 0.5,
            sampling_no_collapse=samp["t0.8k20"]["distinct_3"] > 0.35
                                and samp["t1.0k0"]["distinct_3"] > 0.45,
            sampling_matches_corpus=samp["t0.8k20"]["unigram_tv"] < 0.35,
            learns_real_ngrams=samp["t1.0k0"]["top3gram_hit"] > 0.20,
            teacher_forced_better_than_unigram=gacc > max(ptru.values()) * 1.1),
        elapsed_s=round(time.time() - t0, 2))
    d["verdict"] = {k: bool(v) for k, v in d["verdict"].items()}
    d["verdict"]["learns_content"] = all(d["verdict"].values())
    if out:
        (ROOT / out).write_text(json.dumps(d, ensure_ascii=False, indent=2),
                                encoding="utf-8")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diagnose", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--arm", default="sgc")
    ap.add_argument("--cfg", default="")
    ap.add_argument("--out", default="docs/LM_LEARNABILITY.json")
    ap.add_argument("--check", action="store_true",
                    help="静态自证：不训练，核判据/基线/产物字段自洽")
    a = ap.parse_args()
    if a.check:
        b = json.loads((ROOT / "docs/LM_LEARNABILITY_BASELINE.json").read_text(encoding="utf-8"))
        v = json.loads((ROOT / "docs/LM_LEARNABILITY_V4.json").read_text(encoding="utf-8"))
        assert b["verdict"]["learns_content"] is False
        assert v["verdict"]["learns_content"] is True
        assert b["cfg"]["arch_v4"] is False and v["cfg"]["arch_v4"] is True
        assert b["corpus"] == v["corpus"] and b["cfg"]["steps"] == v["cfg"]["steps"]
        assert v["results"]["val_bpc"] < b["results"]["val_bpc"]
        assert v["greedy_generation"]["longest_repeat"] > 100
        assert "贪心" in (ROOT / "docs/LM_LEARNABILITY_REPORT.md").read_text(encoding="utf-8")
        assert set(v["verdict"]) == {"beats_unigram", "sampling_no_collapse",
                                    "sampling_matches_corpus", "learns_real_ngrams",
                                    "teacher_forced_better_than_unigram",
                                    "learns_content"}
        print("lm_learnability check PASS (before FAIL / after PASS)")
        return
    ov = json.loads(a.cfg) if a.cfg else {}
    cfg = build_cfg(ov)
    if a.quick: cfg.update(dict(steps=40, n_eval=16))
    d = diagnose(cfg, arm=a.arm, out=a.out)
    v, r, b = d["verdict"], d["results"], d["baselines"]
    print(f"=== {a.arm} learnability ===")
    print(f"uniform {b['uniform_bpc']:.4f} | unigram {b['unigram_bpc']:.4f} "
          f"| val {r['val_bpc']:.4f} (below unigram {r['below_unigram']:+.4f})")
    print(f"train bpc {r['train_bpc_first']:.4f} -> {r['train_bpc_last']:.4f}")
    print(f"greedy top1 {r['greedy_top1']:.4f} | dist3 {r['distinct_3']:.4f} "
          f"dist5 {r['distinct_5']:.4f} | 3gram hit {r['gen_top3gram_hit']:.4f} "
          f"| unigram TV {r['gen_unigram_tv']:.4f}")
    print(f"grad norm min {d['grad_min']:.2e} max {d['grad_max']:.2e}")
    print("verdict", v)
    print("sample:", repr(d["generation"]["greedy_sample"][:160]))
    print("written", a.out, d["elapsed_s"], "s")


if __name__ == "__main__":
    main()
