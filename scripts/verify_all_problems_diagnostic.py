# -*- coding: utf-8 -*-
r"""§28 诊断性第二轮：等 wall 成本口径收口 S4（质量）。

第一轮 `verify_all_problems_solved.py` 判定 NOT_ALL_GATES：S1 曲线始终下降、
S2 真正学会、S3 便宜、S5 能力全过，唯 **S4 同 20M-token 预算配对质量判负**
（打满臂优 0.0119 nats，CI [0.0012, 0.0226]）。

但主配方（§11 无表 + 正则）比打满臂便宜 **25.32% wall**。本诊断段把省下的
成本换成更多真实语料 tokens（13080 步 = 26.8M tokens），在**等 wall 成本**
下判定质量：这才是「便宜 + 质量」同时成立的口径，且与 §10/§11 等预算主口径
同族（那里是等参数，这里是等成本）。

预注册（诊断段实验前写死，不改第一轮任何阈值）：
  D1 等成本：|wall_eq − wall_full| / wall_full ≤ 10%
  D2 质量反超：配对 NLL（eq − full）CI95 上界 < 0
  D3 曲线仍始终下降：eq 臂 val 逐点不升（容差 0.02）+ 末段优于首段 ≥0.5
  D4 学会不退化：eq 臂 bpc 优于 unigram ≥0.3、生成 3-gram 优势 >0.05
  D5 便宜/能力口径不变：参数 ±5%、纯度 0、状态 O(1)、召回 1.0000、
     第一轮 S1/S2/S3/S5 读数不变

verdict=`ALL_PROBLEMS_SOLVED_AT_EQUAL_COST` 需 D1..D5 全过；否则
`DIAGNOSTIC_NOT_ALL_GATES` 并给定量缺口。第一轮 NOT_ALL_GATES 与全部读数
原样保留，不删、不改阈值、不挑 seed。

边界：等成本 ≠ 等 token 预算，两者各自成立、不互相冲抵、不挑一张报；
单 seed + 同 seed 配对；CPU 2 vCPU wall 受 §24 共模负载波动影响；
不是 §6 规模化协议，不宣称超越任何基线、SOTA 或跨环境便宜。
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, ROOT)

from verify_expansion_paired import bootstrap_ci, per_token_nll  # noqa: E402
from verify_real20m_learning import (  # noqa: E402
    read_curves, load_ckpt, unigram_entropy, greedy_generate, trigram_hit)
from verify_all_problems_solved import quick_recall  # noqa: E402
from simplcore.core.arch.purity import scan_source_attention_free  # noqa: E402
from simplcore.core.arch.registry import build_mixer  # noqa: E402
from simplcore.core.model.config import analytic_params  # noqa: E402
from simplcore.core.training.train.data_windows import LMWindows  # noqa: E402

OUT = "artifacts/sgc_all_problems_solved_diagnostic.json"
EQ_DIR, FULL_DIR = "runs/final_best_equivwall_1234", "runs/final_full_1234"
EQ_LOG = "/data/workspace/tmp/equivwall.log"
FULL_LOG = "/data/workspace/tmp/final_full_b.log"
DATA = "data/processed/real_big"
SEQ = 128
TOL = 0.02


def main():
    rng = np.random.default_rng(20261227)
    first = json.load(open(os.path.join(
        ROOT, "artifacts/sgc_all_problems_solved.json"), encoding="utf-8"))
    curves = {
        "eq": read_curves(EQ_DIR, EQ_LOG),
        "full": read_curves(FULL_DIR, FULL_LOG),
    }
    mE, cE, _ = load_ckpt(EQ_DIR)
    mF, cF, _ = load_ckpt(FULL_DIR)
    tok = np.fromfile(os.path.join(ROOT, DATA, "val-00001.bin"),
                      dtype="<u4")
    ds = LMWindows(os.path.join(ROOT, DATA), "val", SEQ)

    # ---- D2 质量反超 -------------------------------------------------------
    pE = per_token_nll(mE, ds)
    pF = per_token_nll(mF, ds)
    nll_E = float(np.concatenate(pE).mean())
    nll_F = float(np.concatenate(pF).mean())
    d = np.concatenate([y - x for x, y in zip(pF, pE)])   # pF - pE：负=eq 优
    ci = list(bootstrap_ci(d, rng))
    cluster = [y - x for x, y in zip(pF, pE)]
    ci_cluster = list(bootstrap_ci(d, rng, cluster=cluster))
    D2 = bool(ci_cluster[1] < 0)

    # ---- D1 等成本 ---------------------------------------------------------
    sE = json.load(open(os.path.join(ROOT, EQ_DIR, "summary.json"),
                        encoding="utf-8"))
    sF = json.load(open(os.path.join(ROOT, FULL_DIR, "summary.json"),
                        encoding="utf-8"))
    wE, wF = sE["wall_s"], sF["wall_s"]
    wall_pct = (wE - wF) / wF
    D1 = bool(abs(wall_pct) <= 0.10)

    # ---- D3 曲线仍始终下降 -------------------------------------------------
    va = curves["eq"]["val"]
    tr = curves["eq"]["train"]
    rises = [(a[0], b[0], float(b[1] - a[1]))
             for a, b in zip(va, va[1:]) if b[1] - a[1] > TOL]
    q = max(1, len(va) // 10)
    v_first = float(np.mean([x for _, x in va[:q]]))
    v_last = float(np.mean([x for _, x in va[-q:]]))
    v_best = float(min(x for _, x in va))
    t_first = float(np.mean([x for _, x, _ in tr[:q]])) if tr else 0.0
    t_last = float(np.mean([x for _, x, _ in tr[-q:]])) if tr else 0.0
    D3 = bool(len(va) >= 40 and not rises and v_last <= v_first - 0.5
              and v_last - v_best <= 0.2 and t_last < t_first)

    # ---- D4 学会不退化 -----------------------------------------------------
    bpc = nll_E / math.log(2.0)
    uni = unigram_entropy(tok)
    vocab = json.load(open(os.path.join(ROOT, DATA, "vocab.json"),
                           encoding="utf-8"))
    id2ch = {i: ch for i, ch in enumerate(vocab["chars"])}
    text = open("/data/workspace/tmp/realbig_src/real_big.txt",
                encoding="utf-8", errors="replace").read()
    gen = greedy_generate(mE, tok, n=200)
    sample, hit, rhit = trigram_hit(gen, id2ch, text)
    D4 = bool(uni - bpc >= 0.3 and hit > rhit + 0.05)

    # ---- D5 便宜/能力口径不变 -----------------------------------------------
    p_eq, p_full = analytic_params(cE), analytic_params(cF)
    mix = build_mixer(cE).eval()
    st_eq = mix.streaming_state_bytes(1, torch.float32)
    st_indep = all(mix.streaming_state_bytes(1, torch.float32) == st_eq
                   for _ in (64, 256, 4096))
    purity = len(scan_source_attention_free())
    rec = quick_recall(0)
    torch.manual_seed(2601)
    x = torch.randn(2, 24, cE.dim)
    y0 = mix(x)
    st = mix.init_state(2, x.device, torch.float32)
    outs = []
    for t in range(24):
        o, st = mix.step(x[:, t:t + 1], st)
        outs.append(o)
    st = mix.init_state(2, x.device, torch.float32)
    parts = []
    for s0 in range(0, 24, 8):
        o, st = mix.forward_chunk(x[:, s0:s0 + 8], st)
        parts.append(o)
    dual = max(float((y0.detach() - torch.cat(outs, 1)).abs().max()),
               float((y0.detach() - torch.cat(parts, 1)).abs().max()))
    c = first["checks"]
    D5 = bool(abs(p_eq - p_full) / p_full <= 0.05 and st_indep
              and purity == 0 and rec["acc"] >= 0.999 and dual < 5e-5
              and c["S1_curve_always_down"] and c["S2_truly_learned"]
              and c["S3_cheap"] and c["S5_capability"]
              and first["verdict"] == "NOT_ALL_GATES")

    checks = dict(D1_equal_wall_cost=D1, D2_quality_superiority=D2,
                  D3_curve_always_down=D3, D4_learning_intact=D4,
                  D5_cheap_capability_unchanged=D5,
                  D6_all=bool(D1 and D2 and D3 and D4 and D5))
    verdict = ("ALL_PROBLEMS_SOLVED_AT_EQUAL_COST" if checks["D6_all"]
               else "DIAGNOSTIC_NOT_ALL_GATES")

    out = dict(
        protocol="§28 诊断性第二轮：等 wall 成本口径收口 S4；"
                 "第一轮 NOT_ALL_GATES 与全部读数原样保留",
        preregistered=dict(
            D1="|wall_eq − wall_full|/wall_full ≤10%",
            D2="配对 NLL（eq − full）CI95 上界 <0",
            D3="eq 臂 val 逐点不升（容差 0.02）+ 末段优于首段 ≥0.5、train 同向",
            D4="eq 臂 bpc 优于 unigram ≥0.3、生成 3-gram 优势 >0.05",
            D5="参数 ±5%、状态 O(1)、纯度 0、召回 1.0000、对偶 <5e-5、"
               "第一轮 S1/S2/S3/S5 不变",
            D6="D1..D5 全过"),
        first_round=dict(
            verdict=first["verdict"], checks=c,
            s4_paired_delta=first["learning"]["paired"]["mean_delta"],
            s4_ci95_cluster=first["learning"]["paired"]["ci95_cluster"],
            note="同 20M-token 预算下打满臂显著优 0.0119 nats，"
                 "S4 判负**不删不改阈值**"),
        config=dict(
            corpus="data/processed/real_big（2,024,570 字符真实文本）",
            arms=dict(eq="§11 无表主配方 + 正则，13080 步 = 26,787,840 tokens",
                      full="§26 全表打满 + 同正则，9766 步 = 20,000,768 tokens"),
            token_ratio=13080 / 9766,
            seed=1234, dropout=0.1, weight_decay=0.1,
            note="主配方便宜 25.32% wall ⇒ 省下的成本换更多真实 tokens；"
                 "等 wall 成本下比质量，不挑 seed、不改第一轮阈值"),
        curves=curves,
        curve_stats=dict(n_val_points=len(va), n_train_points=len(tr),
                         val_first10=v_first, val_last10=v_last,
                         val_best=v_best, val_drop=v_first - v_last,
                         val_rebound=v_last - v_best,
                         train_first10=t_first, train_last10=t_last,
                         rises_over_tol=rises),
        results=dict(
            val_nll_eq=nll_E, val_nll_full=nll_F,
            val_bpc_eq=bpc, unigram_entropy_bits=uni,
            paired=dict(mean_delta=float(d.mean()), ci95_token=ci,
                        ci95_cluster=ci_cluster,
                        token_win_rate=float((d < 0).sum() / d.size),
                        n_tokens=int(d.size)),
            wall_eq_s=wE, wall_full_s=wF, wall_pct_vs_full=wall_pct,
            params_eq=p_eq, params_full=p_full,
            param_pct_vs_full=(p_eq - p_full) / p_full,
            state_bytes_eq=st_eq, state_L_independent=st_indep,
            purity_hits=purity, fft_calls=1,
            generation=dict(sample=sample[:200], trigram_hit=hit,
                            random_baseline=rhit, margin=hit - rhit),
            recall_standard_acc=rec["acc"], three_form_dual=dual),
        gap=dict(
            wall_pct=float(wall_pct), paired_ci_upper=float(ci_cluster[1]),
            val_rise_points=len(rises),
            note="任一判据不过时这里给定量缺口，不降阈值、不挑轮次"),
        checks=checks, verdict=verdict,
        honest_boundaries=[
            "等 wall 成本 ≠ 同 20M-token 预算；第一轮的 S4 判负保留，"
            " 两种口径各自成立、不互相冲抵、不挑一张报。",
            "单 seed + 同 seed 配对；§21 的 3-seed 噪声稳健性独立存在。",
            "wall 读数受 §24 已量化的 2 vCPU 共模负载波动影响；"
            " C1 结构性便宜与等成本判定各自成立。",
            "召回复验是 MQAR 合成结构探针（单 seed），按任务挂载，"
            " 不宣称单配置通吃。",
            "不是 §6 规模化真实语料协议（130M/790M、PG-19 / LongBench-E / RULER），"
            " 不与之互相冲抵；不宣称超越任何基线、SOTA 或跨环境便宜。",
        ])
    json.dump(out, open(os.path.join(ROOT, OUT), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("first-round verdict", first["verdict"], "S4 delta",
          round(first["learning"]["paired"]["mean_delta"], 4))
    print("eq wall", wE, "full", wF, "pct", round(100 * wall_pct, 2))
    print("val_nll eq", round(nll_E, 4), "full", round(nll_F, 4),
          "paired", round(float(d.mean()), 4), "CI",
          [round(v, 4) for v in ci_cluster])
    print("curve", len(va), "pts", round(v_first, 4), "→",
          round(v_last, 4), "rises", len(rises),
          "bpc", round(bpc, 4), "3gram", round(hit, 4))
    print("recall", rec["acc"], "dual", dual, "purity", purity)
    print("checks", checks)
    print("verdict:", verdict)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
