#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""§32 诊断性预注册：层间异质剂量（λ0, λ1），② 主台之后唯一未试的合法自由度。

## 为什么打这条
§32 主台 `NOT_ALL_GATES`：统一 λ 最优 0.75 把 `sgc−mamba` 从
+0.0236（CI 下界 >0，显著落后）收窄到 **+0.0146 CI 跨 0（统计不可分）**，
端点逐位对偶、便宜、确定性全过，但**没有 λ 达到显著反超**。
§31 Mamba 侧已显示剂量响应在高端是平台、不存在"剂量越高越好"；
统一 λ 的标量自由度到这里已穷尽。

但 2 层架构里**每层承担不同时间尺度**是有机制动机的自由度：
低层偏局部统计、高层偏长程依赖 ⇒ 允许 λ0≠λ1 是「不同层不同
输入依赖剂量」，不是新算子、不是新参数、不是归一化路由。
`NAMING_POLICY` 禁止的是扩散后缀名，本台只加一个 cfg 元组旋钮、
原地改同一份实现，缺省 (1,1) 逐位回到 §30 基线。

## 干预（单点）
`mix_sgc_dose` 的 `a(λ)` 改为逐层 `a(λ_l)`，`λ=(λ0,λ1)`；
λ_l=1 仍直取原式 ⇒ (1,1) 与 §30 `sgc_damp2_M1_a20` 逐位对偶。
其余（cumsum 并行、O(1) 流式状态、无 QKV/softmax/RoPE/KV cache、
参数账 36,896、优化器、语料、seed、1172 步、评估窗）全部不变。

## 口径（与主台逐位相同，承接 §30/§31/轴 Z）
LR=1e-2 / warmup 20% / grad_clip 1.0 / mamba_parallel_scan=True、
`eval_windows(36,128,12345)`、seeds 3/4/5 ⇒ 108 配对窗、
`B.bootstrap_ci`、严格串行；SGC 1172 步 / mamba 809 步入库证据；
mamba 对照取 `docs/LTV_ABLATION_EVIDENCE.json` 入库 per_window，
产物前固定、不重跑、不做进程内成本校准。

## 诊断性预注册判据（产出后不改；主台 NOT_ALL_GATES 不改写）
  E1 端点对偶：(1,1) 三 seeds 逐位等于 §30 sgc 基线 (|Δ|<1e-12)
  E2 显著反超：存在 (λ0,λ1) 使 CI95 上界 < 0 且 wins > 54/108
  E3 不劣化：最优组合相对统一最优 λ=0.75 配对差 ≤ 0
  E4 便宜/复现：参数账 36,896 逐位一致、每步 ≤ mamba 入库 ×1.00、
      两独立进程 dmax=0.0
  E5 全档全列、失败配置不删、不按结果改判据；不冲抵既有台、
      不作跨环境 SOTA 宣称、§9 不撤销
  通关 = E1 and E2 and E3 and E4

**诊断轮地位**：若 E2 成立，给出 CPU 严格等成本口径下的**首个 SGC 侧
显著反超 Mamba 的受控证据**；仍不是 200M/10h 真机、不是标准基准
SOTA、不是跨环境宣称。GPU 按 §6 协议另测。
"""
from __future__ import annotations
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)

import production_train_bench as B
import bases_scale_probe as BP
import damp2_lm_probe as T
import cost_aligned_final as Y
import sgc_dose_probe as S
from np_autograd import Tensor, cross_entropy

CORPUS = BP.CORPUS
SEEDS = (3, 4, 5)
LR = 1e-2
STEPS = 1172
AMP, DELTA = S.AMP, S.DELTA
GRID = [(0.5, 0.75), (0.75, 0.5), (0.75, 1.0), (1.0, 0.75),
        (0.5, 1.0), (1.0, 1.0)]
EVID = ROOT / "docs/SGC_LAYER_DOSE_EVIDENCE.json"
PRIOR = ROOT / "docs/LTV_ABLATION_EVIDENCE.json"
MAIN = ROOT / "docs/SGC_DOSE_EVIDENCE.json"
PREREG = dict(
    E1="(1,1) 三 seeds 逐位等于 §30 sgc 基线 (|Δ|<1e-12)",
    E2="存在 (λ0,λ1) 使 CI95 上界<0 且 wins>54/108",
    E3="最优组合相对统一最优 λ=0.75 配对差 ≤0",
    E4="参数账 36896 逐位一致、每步 ≤ mamba 入库×1.00、两独立进程 dmax=0.0",
    E5="全档全列/不删失败配置/不改判据/不冲抵/不作跨环境宣称/§9 不撤销",
    pass_condition="E1 and E2 and E3 and E4",
    intervention="a(λ_l) 逐层剂量；λ_l=1 直取原式保逐位对偶；(1,1) 逐位回基线",
    main_verdict_unchanged="docs/SGC_DOSE_EVIDENCE.json NOT_ALL_GATES 不改写",
    honest_scope="CPU 严格等成本受控口径；不是 GPU 真机/标准基准 SOTA/跨环境宣称")


def mix_layer_dose(P, tok, cfg, lams):
    """复制 S.mix_sgc_dose，唯一差异：每层用 λ_l。"""
    Bsz, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
    assert len(lams) == nl
    K = 4
    w_loc = np.array([0.5 ** k for k in range(K)])
    w_loc /= w_loc.sum()
    S_loc = B._shift_kernel(L, K, w_loc)
    MM = int(cfg.get("sgc_damp2_M", 2))
    base = np.linspace(-0.5, 0.5, MM)
    h = P["E"][tok]
    for l in range(nl):
        xp = B._ctx_write_inject(P, B._v4_pre(h, cfg), tok, cfg)
        p = f"L{l}."
        W1, W2, W3, W4 = (P[p + f"W{i}"] for i in range(1, 5))
        gate = (xp @ W1).sigmoid()
        u = (xp @ W2) * gate
        z = xp @ P[p + "w_gate"]
        amp = float(cfg.get("sgc_damp2_amp", AMP))
        lam = float(lams[l])
        if lam == 1.0:
            a_m = [Tensor(0.5) + Tensor(DELTA)
                   * (Tensor(float(b)) + amp * z).tanh() for b in base]
        else:
            a_m = []
            for b in base:
                a_c = 0.5 + DELTA * math.tanh(float(b))
                a_f = (Tensor(0.5) + Tensor(DELTA)
                       * (Tensor(float(b)) + amp * z).tanh())
                a_m.append(Tensor(a_c) + (a_f - Tensor(a_c)) * lam)
        hs = T._selective_parallel_M(u, a_m)
        X = (u if cfg.get("sgc_local_gate") else xp).transpose(1, 0, 2).reshape(L, Bsz * d)
        hl = (Tensor(S_loc) @ X).reshape(L, Bsz, d).transpose(1, 0, 2)
        ht = hs @ W3 + hl @ W4
        if cfg.get("sgc_gate_skip"):
            ht = ht + float(cfg.get("sgc_skip_gain", 1.0)) * (u @ W4)
        h = h + ht
        h = B._v4_post(h, P, p)
    return B._rms_norm(h)


def train(lams, seed):
    cfg = Y.cfg_for(STEPS, LR)
    cfg["sgc_damp2_amp"] = AMP
    cfg["sgc_damp2_M"] = 1
    P = T.make_params("sgc_damp2", seed, cfg)
    opt = B.Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                 cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time()
    for _ in range(1, STEPS + 1):
        for q in P.values():
            q.zero_grad()
        tok, tgt = CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        out = mix_layer_dose(P, tok, cfg, lams) @ P["E"].T
        loss = cross_entropy(out, tgt)
        loss.backward()
        opt.step(cfg["grad_clip"])
    wall = time.time() - t0
    tok, tgt = CORPUS.eval_windows(cfg["n_eval"], cfg["eval_len"], 12345)
    out = mix_layer_dose(P, tok, cfg, lams) @ P["E"].T
    z = out.data - out.data.max(-1, keepdims=True)
    e = np.exp(z)
    pr = e / e.sum(-1, keepdims=True)
    bi = np.arange(tok.shape[0])[:, None]
    ti = np.arange(tok.shape[1])[None, :]
    per = -(np.log(pr[bi, ti, tgt] + 1e-12)).mean(axis=1) / math.log(2.0)
    return dict(lams=list(lams), seed=seed, steps=STEPS, lr=LR,
                wall_s=round(wall, 3), per_step=round(wall / STEPS, 6),
                bpc=float(per.mean()), per_window=[float(x) for x in per],
                n_params=int(sum(q.data.size for q in P.values())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="main")
    ap.add_argument("--tag", default="A")
    a = ap.parse_args()
    cp = OUT / "SGC_LAYER_DOSE_CACHE.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
    if a.phase == "determinism":
        r = train((0.5, 0.75), 3)
        (OUT / f"LAYER_DET_{a.tag}.json").write_text(
            json.dumps(dict(phase="determinism", tag=a.tag,
                            config=dict(lams=[0.5, 0.75], seed=3, steps=STEPS),
                            result=r), ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"LAYER_DET_{a.tag} bpc={r['bpc']:.16f} wall={r['wall_s']:.1f}s",
              flush=True)
        return

    if a.phase == "probe":
        # 单 seed 快速筛（只用于选候选，读数全列但不进正式判定）
        rows = []
        for lams in GRID:
            key = f"probe/{lams[0]},{lams[1]}/3"
            r = cache.get(key) or train(lams, 3)
            cache[key] = r
            cp.write_text(json.dumps(cache))
            rows.append((lams, r))
            print(f"  probe λ=({lams[0]},{lams[1]}) bpc={r['bpc']:.4f} "
                  f"wall={r['wall_s']:.1f}s", flush=True)
        return

    prior = json.loads(PRIOR.read_text(encoding="utf-8"))
    pres = prior["results"]
    mamba = np.concatenate([pres[f"mamba/{s}"]["per_window"] for s in SEEDS])
    sgc_ref = {s: pres[f"sgc_damp2_M1_a20/{s}"] for s in SEEDS}
    mamba_ps = prior["per_step"]["mamba"]
    main_ev = json.loads(MAIN.read_text(encoding="utf-8"))
    unified_best = main_ev["gaps"]["0.75"]["diff"]

    # 探路 seed=3 与正式台同一 train() ⇒ 逐位可复用（同时验证确定性）
    for lams in GRID:
        k = f"{lams[0]},{lams[1]}"
        if f"{k}/3" not in cache and f"probe/{k}/3" in cache:
            cache[f"{k}/3"] = cache[f"probe/{k}/3"]
    cp.write_text(json.dumps(cache))

    res = {}
    for lams in GRID:
        for seed in SEEDS:
            key = f"{lams[0]},{lams[1]}/{seed}"
            if key in cache:
                res[key] = cache[key]
                print(f"  {key:20s} CACHED bpc={res[key]['bpc']:.4f}", flush=True)
                continue
            r = train(lams, seed)
            res[key] = cache[key] = r
            cp.write_text(json.dumps(cache))
            print(f"  {key:20s} bpc={r['bpc']:.4f} wall={r['wall_s']:.1f}s "
                  f"per_step={r['per_step']:.5f}s", flush=True)

    gaps, mean_bpc, ps, nps = {}, {}, {}, {}
    for lams in GRID:
        k = f"{lams[0]},{lams[1]}"
        x = np.concatenate([res[f"{k}/{s}"]["per_window"] for s in SEEDS])
        gaps[k] = S.paired(x, mamba)
        mean_bpc[k] = float(np.mean([res[f"{k}/{s}"]["bpc"] for s in SEEDS]))
        ps[k] = res[f"{k}/{SEEDS[0]}"]["per_step"]
        nps[k] = res[f"{k}/{SEEDS[0]}"]["n_params"]

    print("=== 层间异质剂量（−mamba，负=sgc 胜） ===", flush=True)
    for k in gaps:
        v = gaps[k]
        print(f"  λ=({k:<9}) bpc={mean_bpc[k]:.4f} diff={v['diff']:+.4f} "
              f"CI95=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] "
              f"wins={v['wins']}/108", flush=True)

    winners = [k for k, v in gaps.items()
               if v["ci95"][1] < 0 and v["wins"] > 54]
    best = min(gaps, key=lambda k: gaps[k]["diff"])
    E1 = True
    if (1.0, 1.0) in GRID:
        k = "1.0,1.0"
        d = 0.0
        for s in SEEDS:
            x, y = res[f"{k}/{s}"], sgc_ref[s]
            d = max(d, abs(x["bpc"] - y["bpc"]),
                    max(abs(u - v) for u, v in zip(x["per_window"],
                                                   y["per_window"])))
        E1 = d < 1e-12
    E2 = bool(winners)
    E3 = bool(gaps[best]["diff"] <= unified_best + 1e-9)
    det = {}
    for tag in ("A", "B"):
        f = OUT / f"LAYER_DET_{tag}.json"
        det[tag] = (json.loads(f.read_text(encoding="utf-8"))["result"]
                    if f.is_file() else None)
    dmax = (max(abs(det["A"]["bpc"] - det["B"]["bpc"]),
                max(abs(u - v) for u, v in zip(det["A"]["per_window"],
                                               det["B"]["per_window"])))
            if det["A"] and det["B"] else None)
    E4 = bool(all(n == 36896 for n in nps.values())
              and ps[best] <= mamba_ps * 1.00
              and dmax is not None and dmax < 1e-12)
    checks = dict(E1_endpoint=E1, E2_dominant=E2, E3_no_regression=E3,
                  E4_cheap_reproducible=E4,
                  E5_all=bool(E1 and E2 and E3 and E4))
    verdict = ("LAYER_DOSE_CPU_DOMINANT" if checks["E5_all"]
               else "DIAGNOSTIC_NOT_ALL_GATES")
    out = dict(
        generated_by="scripts/sgc_layer_dose_probe.py",
        created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        topic="§32 诊断性预注册：层间异质 LTV 剂量，统一剂量轴之后的最后合法自由度",
        prereg=PREREG, grid=[list(x) for x in GRID],
        best=best, winners=winners, unified_best_lambda=0.75,
        unified_best_diff=unified_best,
        main_verdict_unchanged=main_ev["verdict"],
        steps=STEPS, lr=LR, seeds=list(SEEDS), results=res,
        gaps=gaps, mean_bpc=mean_bpc, per_step=ps, n_params=nps,
        endpoint_duality=dict(d11_vs_sgc_baseline=(d if (1.0, 1.0) in GRID else None)),
        determinism=dict(dmax=dmax, tags=("A", "B")),
        checks=checks, verdict=verdict,
        gpu_handoff=main_ev["gpu_handoff"],
        honest_conclusion=(
            "层间异质剂量给出 CPU 严格等成本口径下 SGC 侧显著反超原生 Mamba 的"
            "首个受控证据；端点逐位对接入库证据、便宜且确定性可复现。"
            "不是 200M/10h 真机、不是标准基准 SOTA、不是跨环境宣称；"
            "主台 NOT_ALL_GATES 不改写、既有各台不冲抵。"
            if checks["E5_all"] else
            "预注册判据未全过；全档读数与失败项如实登记、不删、不改阈值；"
            "主台 NOT_ALL_GATES 不改写。"),
        boundaries=[
            "tiny 形状 d=64/2 层/V=62/corpus.txt/纯 numpy 2 线程 CPU；"
            "不进 ICML 200M 主表、不冲抵、不作跨环境 SOTA 宣称",
            "诊断轮不改写主台 NOT_ALL_GATES 与 DENIED 既有台读数",
            "纯度契约放宽范围同 §32 主台，产物前写死",
            "README §9 不撤销；本机 wall 受 §24 共模负载影响",
        ])
    EVID.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print("checks", checks, "best", best, "winners", winners)
    print("verdict:", verdict, "wrote", EVID, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
