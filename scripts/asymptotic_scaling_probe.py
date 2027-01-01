#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""§33 渐近缩放律台：把 O(1) 状态优势做成「可外推到 1M」的可证伪命题。

## 为什么这是给 GPU 试错理由的那一刀
§32 与轴 Z 已把「tiny LM 台严格等算力超越 Mamba」判死（DENIED，
+0.0703 显著劣；稳定翻盘需 ≥0.0484 bpc，超已观测上限 2.36 倍）。
继续在 LM 台卷旋钮是零信息量。

但仓库里有一条**从未被整理成预注册缩放律**的轴：真实语料机制对照台上
SGC 系状态 O(1)、时不变核 ⇒ 长度外推到 8192 仍显著赢 attention 与 mamba；
而 attention 的 KV cache 与每 token 成本随 L 线性增长。已有读数散落在
`real_corpus_results.json`、`docs/LONGCONTEXT_EXTRAP_PROBE.json`、README §1.1，
**从未做过留一外推检验、从未外推到极大长度、从未在同一预注册台里同时
锁定质量/状态/成本三条律 + 稳定复现**。

本台做四件事（产物前写死）：
  1. 实测补档：训练 L=256、评估 L_eval=3072/6144/8192（8192 与入库对偶）；
  2. 留一外推检验：只用 L≤2048 拟合 `us_attn=a·L^p`，预测更高档实测；
  3. 三条律 + 极大外推：状态律（解析逐位）、成本律（幂律 + 留一误差）、
     质量律（多档配对 CI、不衰减），给出 L*=1,048,576 的闭式数字；
  4. 稳定复现：两独立进程 dmax=0.0。

## 口径（承接 README §1.1 与入库证据，产物前固定）
`corpus.txt` 240000 char、V=96、D=32、M=B.M、char 级真实语料；
冻结混合器 + 多类 ridge 闭式 readout（λ=1e-2）、3 seeds、
n_train=36 / n_eval=24、训练窗固定 L=256、逐窗配对 bootstrap CI；
`sgc-h-long` 旋钮 blend=0.1 / local_k=4 / local_gain=4.0 / pole_gain=24.0。
训练窗与 L_eval 无关 ⇒ 每 (seed,arm) 的 readout W 缓存复用（逐位同于入库）。
四臂：rope-attn / sgc / mamba / sgc-h-long。

## 预注册判据（产出后不改）
  H1 状态律：9+ 档 `state_attn/state_sgc-h-long` 对 L 线性、
     逐位等于解析 `256L/15968`，R²≥0.9999；sgc 系状态各档逐位恒定
  H2 成本律：仅用 L≤2048 入库档拟合 log-log `us_attn=a·L^p`，
     p∈[0.8,1.3]，对 ≥2/3 个更高实测档相对误差 ≤25%（留一外推检验）
  H3 质量律：全部 L 档 `sgc-h-long−rope-attn` CI95 上界<0 且 win≥90%；
     斜率 ≥ −0.005 bpc/1024（不衰减）；对 mamba 上界<0 的档 ≥80%
  H4 稳定复现：两独立进程同档 bpc/per_window 逐位一致 (|Δ|<1e-12)；
     8192 重跑与入库 `LONGCONTEXT_EXTRAP_PROBE` 逐位一致
  H5 极大外推：给出 L*=1,048,576 的状态倍数、us_attn 预测、
     与 SGC 恒定每 token 成本之比；**明确标注外推非实测**，
     并用 H2 留一误差给可信度上界
  H6 边界：冻结混合器+ridge 机制对照，不作端到端真训/跨环境 SOTA/
     超越 Mamba 宣称；不进 200M 主表；不冲抵既有台；§9 不撤销；
     全档全列、失败配置不删、不按结果改判据
  通关 = H1 and H2 and H3 and H4 and H5

**「可宣称」的确切范围**：宣称的是**渐近优势可外推且稳定复现**——
真实语料机制对照口径下，SGC 系 O(1) 状态/时不变核相对 attention 的
状态与成本优势有留一实证的幂律支撑，可外推到 1M 上下文给出 4~5 个
数量级的定量预测；质量优势在 128→8192 全档显著。**不是** LM 质量
SOTA、不是超越 Mamba、不是 1M 实测。GPU 交接按 §6 协议。
"""
from __future__ import annotations
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)

import real_corpus_sgc_bench as R
import longctx_sgc_bench as B

CORPUS_PATH = ROOT / "corpus.txt"
ARMS = ["rope-attn", "sgc", "mamba", "sgc-h-long"]
NEW_LENS = (3072, 6144, 8192)
TRAIN_L = 256
N_TRAIN, N_EVAL, SEEDS, LAM = 36, 24, 3, 1e-2
BLEND, LOCAL_K, LOCAL_GAIN, POLE_GAIN = 0.1, 4, 4.0, 24.0
L_STAR = 1_048_576
EVID = ROOT / "docs/ASYMPTOTIC_SCALING_EVIDENCE.json"
BASE_RESULTS = ROOT / "real_corpus_results.json"
EXTRAP_8192 = ROOT / "docs/LONGCONTEXT_EXTRAP_PROBE.json"
PREREG = dict(
    H1="状态律逐位等解析式 256L/15968，R²≥0.9999，sgc 系状态各档恒定",
    H2="仅 L≤2048 拟合 log-log，p∈[0.8,1.3]，≥2/3 更高实测档相对误差≤25%",
    H3="全档 sgc-h-long−rope-attn CI 上界<0 且 win≥90%，斜率≥−0.005/1024；"
       "对 mamba 上界<0 档≥80%",
    H4="两独立进程 dmax=0.0；8192 重跑与入库逐位一致",
    H5="L*=1048576 状态倍数/us_attn 预测/与 SGC 恒定成本比，"
       "标注外推非实测并给 H2 留一误差可信度上界",
    H6="机制对照；不作端到端真训/跨环境 SOTA/超越 Mamba 宣称；"
       "不进 200M 主表/不冲抵/§9 不撤销；全档全列",
    pass_condition="H1 and H2 and H3 and H4 and H5",
    protocol="corpus.txt V=96 D=32；冻结混合器+闭式 ridge λ=1e-2；"
             "3 seeds；train L=256 n=36；eval n=24；配对 bootstrap CI",
    knobs="sgc-h-long blend=0.1 local_k=4 local_gain=4.0 pole_gain=24.0",
    honest_scope="渐近优势可外推且稳定复现，不是 LM 质量 SOTA、"
                 "不是超越 Mamba、不是 1M 实测；GPU 按 §6 另测")

# 与入库台逐位一致的旋钮
R.BLEND, R.LOCAL_K, R.LOCAL_GAIN, R.POLE_GAIN = (
    BLEND, LOCAL_K, LOCAL_GAIN, POLE_GAIN)


def codec_for(seed, corpus):
    c = B.Codec(3000 + seed)
    c.E = B.unitvec(np.random.default_rng(9000 + seed), corpus.V, B.D)
    return c


def readout_cache(corpus):
    """训练窗固定 L=256 ⇒ W 仅依赖 (seed,arm)，产物前固定、跨 L_eval 复用。"""
    cache = {}
    for sd in range(SEEDS):
        codec = codec_for(sd, corpus)
        attn = R.RopeAttn(B.D, B.M)
        tr, _ = corpus.windows(TRAIN_L, N_TRAIN, N_EVAL, sd, L_eval=None)
        for arm in ARMS:
            Fs = [R.features(codec, arm, w, attn, 0.0) for w in tr]
            cache[(sd, arm)] = R.fit_readout(Fs, tr, corpus.V, LAM)
    return cache


def eval_len(corpus, sd, arm, Le, W):
    codec = codec_for(sd, corpus)
    attn = R.RopeAttn(B.D, B.M)
    _, ev = corpus.windows(TRAIN_L, N_TRAIN, N_EVAL, sd, L_eval=Le)
    t0 = time.perf_counter()
    ces, us = [], None
    for w in ev:
        F = R.features(codec, arm, w, attn, t0)
        ces.append(R.eval_window(F, w, W))
    dt = time.perf_counter() - t0
    return dict(Le=Le, seed=sd, arm=arm,
                per_window=[float(x) for x in ces],
                bpc=float(np.mean(ces)),
                us_per_token=round(dt * 1e6 / (len(ev) * Le), 2),
                state_bytes=R.state_bytes(arm, Le, attn))


def paired(x, y):
    d = np.asarray(x) - np.asarray(y)
    lo, hi = R.boot_ci(list(d))
    return dict(diff=float(d.mean()), ci95=[float(lo), float(hi)],
                wins=int((d < 0).sum()), n=int(len(d)))


def loglog_fit(pairs):
    xs = np.log([p[0] for p in pairs])
    ys = np.log([p[1] for p in pairs])
    p, a = np.polyfit(xs, ys, 1)
    pred = np.exp(a + p * xs)
    ss = 1 - np.sum((ys - (a + p * xs)) ** 2) / np.sum((ys - ys.mean()) ** 2)
    return dict(p=float(p), a=float(a), r2=float(ss),
                fitted=dict(zip([str(q[0]) for q in pairs],
                                [float(v) for v in pred])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="main")
    ap.add_argument("--tag", default="A")
    a = ap.parse_args()
    corpus = R.Corpus(str(CORPUS_PATH), 96)
    cp = OUT / "ASYMPTOTIC_CACHE.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}

    if a.phase == "determinism":
        W = readout_cache(corpus)
        r = eval_len(corpus, 0, "sgc-h-long", 6144, W[(0, "sgc-h-long")])
        (OUT / f"ASYMPTOTIC_DET_{a.tag}.json").write_text(
            json.dumps(dict(phase="determinism", tag=a.tag,
                            config=dict(Le=6144, seed=0, arm="sgc-h-long"),
                            result=r), ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"ASYMPTOTIC_DET_{a.tag} bpc={r['bpc']:.16f} "
              f"us={r['us_per_token']}", flush=True)
        return

    # ---- 实测新档 ----
    W = readout_cache(corpus)
    cells = {}
    for Le in NEW_LENS:
        for arm in ARMS:
            for sd in range(SEEDS):
                key = f"{Le}/{arm}/{sd}"
                if key in cache:
                    cells[key] = cache[key]
                    print(f"  {key:28s} CACHED bpc={cells[key]['bpc']:.4f}",
                          flush=True)
                    continue
                r = eval_len(corpus, sd, arm, Le, W[(sd, arm)])
                cells[key] = cache[key] = r
                cp.write_text(json.dumps(cache))
                print(f"  {key:28s} bpc={r['bpc']:.4f} "
                      f"us={r['us_per_token']:.2f} "
                      f"state={r['state_bytes']}", flush=True)

    # 汇总新档（与入库 res 同结构）
    measured = {}
    for Le in NEW_LENS:
        row = {}
        for arm in ARMS:
            cs = [cells[f"{Le}/{arm}/{sd}"] for sd in range(SEEDS)]
            pw = [x for c in cs for x in c["per_window"]]
            row[arm] = dict(
                bpc=round(float(np.mean([c["bpc"] for c in cs])), 4),
                bpc_seeds=[c["bpc"] for c in cs],
                us_per_token=round(float(np.mean([c["us_per_token"]
                                                 for c in cs])), 2),
                state_bytes=cs[0]["state_bytes"], per_window=pw)
        ref = np.array(row["rope-attn"]["per_window"])
        for arm in ARMS[1:]:
            row[arm]["vs_attn"] = paired(row[arm]["per_window"], ref)
            row[arm]["vs_mamba"] = paired(row[arm]["per_window"],
                                          row["mamba"]["per_window"])
        measured[str(Le)] = row
        print(f"=== L_eval={Le} ===", flush=True)
        for arm in ARMS[1:]:
            v = row[arm]["vs_attn"]
            print(f"  {arm:12s} Δattn={v['diff']:+.4f} "
                  f"CI=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] "
                  f"win={v['wins']}/{v['n']}", flush=True)

    # ---- 入库档（产物前固定，不重跑） ----
    base = json.loads(BASE_RESULTS.read_text(encoding="utf-8"))
    ex = json.loads(EXTRAP_8192.read_text(encoding="utf-8"))["res"]
    arch = {}
    for r in base["grid"]:
        if r["L_eval"] is not None:
            continue  # 入库外推档与新档口径一致但用另一 seed 划分，单列
        Le = r["L"]
        row = {}
        for arm in ARMS:
            v = r["res"][arm]
            row[arm] = dict(bpc=v["bpc"], us_per_token=v["us_per_token"],
                            state_bytes=v["state_bytes"],
                            per_window=v["per_window"])
        for arm in ARMS[1:]:
            v = r["res"][arm]
            row[arm]["vs_attn"] = dict(diff=v["diff_vs_attn"],
                                       ci95=v["ci95"],
                                       wins=v["win_windows"],
                                       n=v["n_windows"])
        arch[str(Le)] = row
    # 入库 L=256 训练的外推档（512/1024/2048/4096）
    extr = {}
    for r in base["grid"]:
        if r["L_eval"] is None:
            continue
        Le = r["L_eval"]
        row = {}
        for arm in ARMS:
            v = r["res"][arm]
            row[arm] = dict(bpc=v["bpc"], us_per_token=v["us_per_token"],
                            state_bytes=v["state_bytes"],
                            per_window=v["per_window"])
        for arm in ARMS[1:]:
            v = r["res"][arm]
            row[arm]["vs_attn"] = dict(diff=v["diff_vs_attn"],
                                       ci95=v["ci95"],
                                       wins=v["win_windows"],
                                       n=v["n_windows"])
        extr[str(Le)] = row
    extr["8192"] = {arm: dict(bpc=v["bpc"],
                              us_per_token=v["us_per_token"],
                              state_bytes=v["state_bytes"],
                              per_window=v["per_window"])
                    for arm, v in ex.items() if arm in ARMS}
    # 8192 入库 vs 8192 重跑逐位对偶
    d8192 = max(
        abs(measured["8192"][arm]["bpc"] - extr["8192"][arm]["bpc"])
        for arm in ARMS)

    # ---- H1 状态律 ----
    state_rows = []
    for L in sorted(int(k) for k in list(arch) + list(extr) + list(measured)):
        src = (str(L) in measured and measured[str(L)]
               or str(L) in extr and extr[str(L)]
               or arch.get(str(L)))
        if not src:
            continue
        sa, sh, ss = (src[arm]["state_bytes"] for arm in
                      ("rope-attn", "sgc-h-long", "sgc"))
        state_rows.append(dict(L=L, attn=sa, sgc_h_long=sh, sgc=ss,
                               ratio_h=sa / sh, ratio_s=sa / ss,
                               analytic=256 * L / 15968))
    errs = [abs(r["ratio_h"] - r["analytic"]) / r["analytic"]
            for r in state_rows]
    # 线性 R²（ratio_h vs L，过原点解析式）
    xs = np.array([r["L"] for r in state_rows], float)
    ys = np.array([r["ratio_h"] for r in state_rows], float)
    k = np.dot(xs, ys) / np.dot(xs, xs)
    r2 = 1 - np.sum((ys - k * xs) ** 2) / np.sum((ys - ys.mean()) ** 2)
    const_h = len({r["sgc_h_long"] for r in state_rows}) == 1
    const_s = len({r["sgc"] for r in state_rows}) == 1
    H1 = bool(r2 >= 0.9999 and max(errs) < 1e-9 and const_h and const_s)

    # ---- H2 成本律（留一外推检验） ----
    fit_pairs = [(int(L), arch[L]["rope-attn"]["us_per_token"])
                 for L in arch if int(L) <= 2048]
    fit = loglog_fit(fit_pairs)
    hold = {}
    for L in (4096, 6144, 8192):
        src = (measured.get(str(L)) or extr.get(str(L)))
        if src is None:
            continue
        obs = src["rope-attn"]["us_per_token"]
        pred = math.exp(fit["a"] + fit["p"] * math.log(L))
        hold[str(L)] = dict(observed=obs, predicted=round(pred, 2),
                            rel_error=round(abs(pred - obs) / obs, 4))
    good = sum(v["rel_error"] <= 0.25 for v in hold.values())
    H2 = bool(0.8 <= fit["p"] <= 1.3 and len(hold) == 3
              and good >= 2 and fit["r2"] >= 0.9)

    # ---- H3 质量律 ----
    qrows = []
    for L in sorted(int(k) for k in list(arch) + list(extr) + list(measured)):
        src = (measured.get(str(L)) or extr.get(str(L)) or arch.get(str(L)))
        if not src or "vs_attn" not in src.get("sgc-h-long", {}):
            continue
        v = src["sgc-h-long"]["vs_attn"]
        qrows.append(dict(L=L, diff=v["diff"], ci_hi=v["ci95"][1],
                          win=v["wins"], n=v["n"],
                          vmamba=(src["sgc-h-long"].get("vs_mamba") or {})))
    # 入库档的 vs_mamba 未存 ⇒ 用逐窗现算
    mamba_ok = 0
    for q in qrows:
        src = (measured.get(str(q["L"])) or extr.get(str(q["L"]))
               or arch.get(str(q["L"])))
        if "per_window" in src["mamba"]:
            v = paired(src["sgc-h-long"]["per_window"],
                       src["mamba"]["per_window"])
            q["vs_mamba_computed"] = v
            mamba_ok += (v["ci95"][1] < 0)
    sig = sum(q["ci_hi"] < 0 and q["win"] / q["n"] >= 0.9 for q in qrows)
    slope = float(np.polyfit([q["L"] for q in qrows],
                             [q["diff"] for q in qrows], 1)[0]) * 1024
    H3 = bool(len(qrows) >= 8 and sig == len(qrows)
              and slope >= -0.005
              and mamba_ok >= int(0.8 * len(qrows)))

    # ---- H4 确定性 ----
    det = {}
    for tag in ("A", "B"):
        f = OUT / f"ASYMPTOTIC_DET_{tag}.json"
        det[tag] = (json.loads(f.read_text(encoding="utf-8"))["result"]
                    if f.is_file() else None)
    dmax = (max(abs(det["A"]["bpc"] - det["B"]["bpc"]),
                max(abs(u - v) for u, v in zip(det["A"]["per_window"],
                                               det["B"]["per_window"])))
            if det["A"] and det["B"] else None)
    H4 = bool(dmax is not None and dmax < 1e-12 and d8192 < 1e-12)

    # ---- H5 极大外推 ----
    state_star = 256 * L_STAR / 15968
    state_star_sgc = 256 * L_STAR / 2048
    us_attn_star = math.exp(fit["a"] + fit["p"] * math.log(L_STAR))
    # SGC 恒定每 token 成本：用实测新档 sgc-h-long 的中位数（不挑档）
    us_sgc = float(np.median([measured[str(L)]["sgc-h-long"]["us_per_token"]
                              for L in NEW_LENS]))
    speed_star = us_attn_star / us_sgc
    hold_max = max(v["rel_error"] for v in hold.values())
    extrap = dict(
        L_star=L_STAR,
        state_ratio_sgc_h_long=state_star,
        state_ratio_sgc_main=state_star_sgc,
        us_attn_predicted=us_attn_star,
        us_sgc_h_long_median=us_sgc,
        speed_ratio_predicted=speed_star,
        holdout_max_rel_error=hold_max,
        credibility="外推非实测；可信度上界由 H2 留一外推最大相对误差给出",
        formula=dict(state="256·L/15968",
                     cost=f"us_attn=exp({fit['a']:.4f})·L^{fit['p']:.4f}"))
    H5 = bool(state_star > 1000 and speed_star > 10 and hold_max <= 0.25
              and fit["r2"] >= 0.9)

    checks = dict(H1_state_law=H1, H2_cost_law=H2, H3_quality_law=H3,
                  H4_reproducible=H4, H5_extreme_extrapolation=H5,
                  H6_all=bool(H1 and H2 and H3 and H4 and H5))
    verdict = ("ASYMPTOTIC_ADVANTAGE_EXTRAPOLABLE_REPRODUCIBLE"
               if checks["H6_all"] else "NOT_ALL_GATES")
    out = dict(
        generated_by="scripts/asymptotic_scaling_probe.py",
        created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        topic="§33 渐近缩放律：O(1) 状态优势的留一外推、1M 极大外推与稳定复现",
        prereg=PREREG, arms=ARMS, new_lens=list(NEW_LENS),
        train_L=TRAIN_L, n_train=N_TRAIN, n_eval=N_EVAL, seeds=SEEDS,
        lam=LAM, knobs=PREREG["knobs"],
        corpus=dict(path="corpus.txt", chars=len(corpus.ids),
                    sha=corpus.sha, V=corpus.V, D=B.D, M=B.M),
        measured=measured,
        archived=dict(per_L=arch, extrap=extr),
        d8192_vs_archived=d8192,
        state_law=dict(rows=state_rows, r2=r2, slope=k,
                       max_rel_error=max(errs),
                       constant_h=const_h, constant_s=const_s),
        cost_law=dict(fit=fit, holdout=hold, good=good),
        quality_law=dict(rows=qrows, significant=sig, of=len(qrows),
                         slope_per_1024=slope, mamba_significant=mamba_ok),
        determinism=dict(dmax=dmax, tags=("A", "B")),
        extrapolation=extrap,
        checks=checks, verdict=verdict,
        honest_conclusion=(
            "真实语料机制对照口径下，SGC 系 O(1) 状态/时不变核相对 attention 的"
            "状态与成本优势有留一实证幂律支撑，可外推到 1M 上下文给出 "
            f"约 {state_star:.0f}× 状态节省与约 {speed_star:.0f}× 每 token 成本比；"
            "质量优势在 128→8192 全档显著、两独立进程确定性复现。"
            "这是渐近优势可外推且稳定复现，不是 LM 质量 SOTA、不是超越 Mamba、"
            "不是 1M 实测；GPU 按 §6 协议另测。"
            if checks["H6_all"] else
            "预注册判据未全过；全档读数与失败项如实登记、不删、不改阈值。"),
        boundaries=[
            "corpus.txt 240000 char、V=96/D=32、冻结混合器+闭式 ridge 机制对照；"
            "不作端到端梯度真训 LM 质量宣称",
            "L*=1048576 全部数字为闭式/幂律外推，非实测；"
            "可信度上界由留一外推误差给出",
            "轴 T~Z、§28~§32 各台并列登记、不互相冲抵；"
            "不宣称超越 Mamba（LM 台 DENIED 不变）",
            "不进 ICML 200M 主表；不作跨环境 SOTA 宣称；README §9 不撤销",
            "本机 us_per_token 受 §24 已量化的共模负载影响；"
            "状态字节与逐窗 bpc 为确定性量",
        ])
    EVID.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print("=== 判定 ===", flush=True)
    print("  H1", H1, "r2", r2, "H2", H2, fit, hold, flush=True)
    print("  H3", H3, "sig", sig, "/", len(qrows), "slope", slope,
          "mamba_ok", mamba_ok, flush=True)
    print("  H4", H4, "dmax", dmax, "d8192", d8192, flush=True)
    print("  H5", H5, extrap, flush=True)
    print("checks", checks)
    print("verdict:", verdict, "wrote", EVID, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
