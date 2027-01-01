#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""§31 剂量-响应台：把 LTV 自由度连续参数化，给 +0.02 差距定价。

## 为什么接着 §30 打
§30 用二值消融（LTV→LTI）证实「+0.02 来自 α_t 随输入变化」，并发现
「逐通道不同衰减率」不贡献自由度。但二值干预只能说"有/没有"，不能回答：
**要拿回这 0.02 究竟需要多少输入依赖？纯度契约要放宽到什么程度？**
以及「LTI 化省下的每步 28% 成本，对应付掉多少质量」。

本台把干预连续化（dose-response），不动 SGC 任何旋钮，只把 Mamba 的
输入依赖极点按剂量 λ 插值：

    m      = mean_rows(W1)                     （逐通道常数，与输入/时间无关）
    α(λ)   = σ( m + λ·((xp@W1) − m) )

  λ=0  ⇒ σ(m) 广播，**逐位等于 §30 的 `mamba_lti_ch`**（对角 LTI）
  λ=1  ⇒ σ(xp@W1)，**逐位等于原生 `mamba`**（LTV）
  中间 ⇒ 部分 LTV 化，剂量连续可调

端点直接调用原实现（不做浮点重组）以保证与入库证据**逐位对偶**。

## 口径（产物前固定，承接 §30 / 轴 Z）
`corpus.txt` 真实 token LM、`cross_entropy` + Adam 端到端梯度训练；
全臂同构 `LR=1e-2` / `warmup=20%` / `grad_clip=1.0`；
`mamba_parallel_scan=True`；`eval_windows(36,128,12345)` ⇒ 36 窗 bpc128；
seeds 3/4/5 ⇒ 108 配对窗、`B.bootstrap_ci`；严格串行。
mamba 系步数 809（轴 Z 入库证据），sgc 基线直接取
`docs/LTV_ABLATION_EVIDENCE.json` 的 `sgc_damp2_M1_a20` 3 seeds
per_window（入库证据，产物前固定，不重跑、不做进程内校准）。

## 预注册判据（产出后不改）
  C1 端点对偶：λ=1 与原生 mamba 入库读数、λ=0 与 mamba_lti_ch 入库读数
     三 seeds bpc/per_window 逐位一致（|Δ|<1e-12）
  C2 剂量单调：mamba(λ) 平均 bpc 随 λ 单调不增（≥4/5 档成立），
     且 λ=0 − λ=1 配对 CI 下界 > 0
  C3 阈值定位：`sgc − mamba(λ)` 配对差随 λ 单调不减（≥4/5 档），
     给出 CI 上界首次 ≥0 的最小 λ（差距重新出现的剂量阈值）
  C4 成本前沿：每步成本随 λ 全档登记，参数账各档逐位一致；
     给出 LTI 端相对 LTV 端的成本节省与质量代价
  C5 确定性复现：两独立进程同配置 bpc/per_window 逐位一致（|Δ|<1e-12）
  C6 边界：全档全列、失败配置不删、不按结果改判据；tiny 语料、
     不进 200M 主表、不与既有各台冲抵、不作质量宣称、§9 不撤销
  通关 = C1 and C2 and C3 and C4 and C5

**注意**：本台是**机制定价实验**，不是「超越 Mamba」宣称。它给
`AXIS_CONVERGENCE_FINAL` §4 第一条路（允许部分 LTV 化并重写纯度契约）
提供预注册数值依据；原生 Mamba 的 +0.02 优势读数不变，DENIED 不变。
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
import kernel_lr_probe as KP
import damp2_lm_probe as T
import cost_aligned_final as Y
import ltv_ablation_probe as A
from np_autograd import Tensor, concat, cross_entropy

CORPUS = BP.CORPUS
SEEDS = (3, 4, 5)
LR = 1e-2
STEPS = 809
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
EVID = ROOT / "docs/LTV_DOSE_EVIDENCE.json"
PRIOR = ROOT / "docs/LTV_ABLATION_EVIDENCE.json"
PREREG = dict(
    C1="λ=1 逐位等于原生 mamba、λ=0 逐位等于 mamba_lti_ch（|Δ|<1e-12）",
    C2="mamba(λ) 平均 bpc 随 λ 单调不增(≥4/5) 且 λ=0−λ=1 CI 下界>0",
    C3="sgc−mamba(λ) 配对差随 λ 单调不减(≥4/5)，定位 CI 上界首次≥0 的最小 λ",
    C4="每步成本全档登记、参数账逐位一致，给出 LTI 端成本节省与质量代价",
    C5="两独立进程 bpc/per_window 逐位一致 (|Δ|<1e-12)",
    C6="tiny/不进 200M 主表/不冲抵/不作质量宣称/§9 不撤销；全档全列",
    pass_condition="C1 and C2 and C3 and C4 and C5",
    intervention="α(λ)=σ(m + λ((xp@W1)−m))，m=mean_rows(W1)；端点直取原实现保逐位对偶",
    cost_source="轴 Z docs/STRICT_EQUAL_EVIDENCE.json mamba=809；sgc 基线取 §30 入库证据",
    honest_scope="机制定价实验，不是超越 Mamba 宣称；原生 mamba 读数与 DENIED 不变")


def mix_mamba_dose(P, tok, cfg, lam):
    """复制 A.mix_mamba_lti，唯一差异：α 按剂量 λ 插值。

    端点 λ=0/1 直接调原实现以避免浮点重组破坏逐位对偶。
    """
    Bsz, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
    if cfg.get("sgc_out_rms") or cfg.get("ffn_ratio"):
        raise ValueError("dose mamba does not support those knobs")
    h = P["E"][tok]
    for l in range(nl):
        xp = B._v4_pre(h, cfg)
        p = f"L{l}."
        W1, W2, W3, W4 = (P[p + f"W{i}"] for i in range(1, 5))
        if lam == 0.0:
            alpha = A._alpha_const(W1, Bsz, L, d, "ch")
        elif lam == 1.0:
            alpha = (xp @ W1).sigmoid()
        else:
            m = W1.data.astype(np.float64).mean(axis=0)
            mt = Tensor(np.broadcast_to(m.reshape(1, 1, d), (Bsz, L, d)).copy())
            xm = xp @ W1
            alpha = (mt + (xm - mt) * lam).sigmoid()
        v = xp @ W2
        Av = alpha
        Bv = (Tensor(np.ones_like(alpha.data)) - alpha) * v
        off = 1
        while off < L:
            Ap = Av[:, :L - off, :]
            Bp = Bv[:, :L - off, :]
            Ac = Av[:, off:, :] * Ap
            Bc = Bv[:, off:, :] + Av[:, off:, :] * Bp
            Av = concat([Av[:, :off, :], Ac], axis=1)
            Bv = concat([Bv[:, :off, :], Bc], axis=1)
            off *= 2
        s = Bv
        sprev = concat([Tensor(np.zeros((Bsz, 1, d))), s[:, :L - 1, :]], axis=1)
        _mg = float(cfg.get("mamba_read_gain", 1.0))
        _md = bool(cfg.get("mamba_state_diff", False))
        _st = s + 0.5 * (s - sprev) if _md else s
        ht = _mg * ((_st @ W3) * (xp @ W4).sigmoid())
        h = h + ht if (cfg.get("residual") or cfg.get("arch_v4")) else ht
        if cfg.get("arch_v4"):
            h = B._v4_post(h, P, p)
    return B._rms_norm(h) if cfg.get("arch_v4") else h


def forward(lam, P, tok, cfg):
    return mix_mamba_dose(P, tok, cfg, lam) @ P["E"].T


def train(lam, seed):
    cfg = Y.cfg_for(STEPS, LR)
    P = T.make_params("mamba", seed, cfg)
    opt = B.Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                 cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time()
    for _ in range(1, STEPS + 1):
        for q in P.values():
            q.zero_grad()
        tok, tgt = CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        loss = cross_entropy(forward(lam, P, tok, cfg), tgt)
        loss.backward()
        opt.step(cfg["grad_clip"])
    wall = time.time() - t0
    tok, tgt = CORPUS.eval_windows(cfg["n_eval"], cfg["eval_len"], 12345)
    out = forward(lam, P, tok, cfg)
    z = out.data - out.data.max(-1, keepdims=True)
    e = np.exp(z)
    pr = e / e.sum(-1, keepdims=True)
    bi = np.arange(tok.shape[0])[:, None]
    ti = np.arange(tok.shape[1])[None, :]
    per = -(np.log(pr[bi, ti, tgt] + 1e-12)).mean(axis=1) / math.log(2.0)
    return dict(lam=lam, seed=seed, steps=STEPS, lr=LR,
                wall_s=round(wall, 3), per_step=round(wall / STEPS, 6),
                bpc=float(per.mean()), per_window=[float(x) for x in per],
                n_params=int(sum(q.data.size for q in P.values())))


def paired(res, sgc_windows, lam):
    x = np.concatenate([res[f"{lam}/{s}"]["per_window"] for s in SEEDS])
    return Y.paired(sgc_windows, x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="main")
    ap.add_argument("--tag", default="A")
    a = ap.parse_args()
    cp = OUT / "LTV_DOSE_CACHE.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
    if a.phase == "determinism":
        r = train(0.5, 3)
        (OUT / f"DOSE_DET_{a.tag}.json").write_text(
            json.dumps(dict(phase="determinism", tag=a.tag,
                            config=dict(lam=0.5, seed=3, steps=STEPS, lr=LR),
                            result=r), ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"DOSE_DET_{a.tag} bpc={r['bpc']:.16f} wall={r['wall_s']:.1f}s",
              flush=True)
        return

    prior = json.loads(PRIOR.read_text(encoding="utf-8"))
    pres = prior["results"]
    sgc_windows = np.concatenate(
        [pres[f"sgc_damp2_M1_a20/{s}"]["per_window"] for s in SEEDS])
    sgc_bpc = float(np.mean([pres[f"sgc_damp2_M1_a20/{s}"]["bpc"]
                             for s in SEEDS]))
    mamba_ref = {s: pres[f"mamba/{s}"] for s in SEEDS}
    lti_ref = {s: pres[f"mamba_lti_ch/{s}"] for s in SEEDS}

    res = {}
    for lam in LAMBDAS:
        for seed in SEEDS:
            key = f"{lam}/{seed}"
            if key in cache:
                res[key] = cache[key]
                print(f"  {key:16s} CACHED bpc={res[key]['bpc']:.4f}", flush=True)
                continue
            r = train(lam, seed)
            res[key] = r
            cache[key] = r
            cp.write_text(json.dumps(cache))
            print(f"  {key:16s} bpc={r['bpc']:.4f} wall={r['wall_s']:.1f}s "
                  f"per_step={r['per_step']:.5f}s params={r['n_params']}",
                  flush=True)

    # 端点逐位对偶
    def dmax_arm(lam, ref):
        d = 0.0
        for s in SEEDS:
            x, y = res[f"{lam}/{s}"], ref[s]
            d = max(d, abs(x["bpc"] - y["bpc"]),
                    max(abs(u - v) for u, v in zip(x["per_window"],
                                                   y["per_window"])))
        return d
    d_hi = dmax_arm(1.0, mamba_ref)
    d_lo = dmax_arm(0.0, lti_ref)
    C1 = bool(d_hi < 1e-12 and d_lo < 1e-12)

    mean_bpc = {lam: float(np.mean([res[f"{lam}/{s}"]["bpc"] for s in SEEDS]))
                for lam in LAMBDAS}
    mono_bpc = sum(mean_bpc[LAMBDAS[i + 1]] <= mean_bpc[LAMBDAS[i]] + 1e-9
                   for i in range(len(LAMBDAS) - 1))
    x0 = np.concatenate([res[f"0.0/{s}"]["per_window"] for s in SEEDS])
    x1 = np.concatenate([res[f"1.0/{s}"]["per_window"] for s in SEEDS])
    p_end = Y.paired(x0, x1)
    C2 = bool(mono_bpc >= 4 and p_end["ci95"][0] > 0)

    gaps = {lam: paired(res, sgc_windows, lam) for lam in LAMBDAS}
    print("=== 剂量-响应（sgc − mamba(λ)，负=sgc 胜） ===", flush=True)
    for lam in LAMBDAS:
        v = gaps[lam]
        print(f"  λ={lam:<5} mean_bpc={mean_bpc[lam]:.4f} "
              f"gap={v['diff']:+.4f} CI95=[{v['ci95'][0]:+.4f},"
              f"{v['ci95'][1]:+.4f}] wins={v['wins']}/108", flush=True)
    mono_gap = sum(gaps[LAMBDAS[i + 1]]["diff"] >= gaps[LAMBDAS[i]]["diff"] - 1e-9
                   for i in range(len(LAMBDAS) - 1))
    thresh = next((lam for lam in LAMBDAS if gaps[lam]["ci95"][1] >= 0), None)
    C3 = bool(mono_gap >= 4 and thresh is not None)

    ps = {lam: res[f"{lam}/{SEEDS[0]}"]["per_step"] for lam in LAMBDAS}
    nps = {lam: res[f"{lam}/{SEEDS[0]}"]["n_params"] for lam in LAMBDAS}
    C4 = bool(len(set(nps.values())) == 1
              and nps[0.0] == prior["n_params"]["mamba"]
              and ps[0.0] < ps[1.0])
    save = 1.0 - ps[0.0] / ps[1.0]

    det = {}
    for tag in ("A", "B"):
        f = OUT / f"DOSE_DET_{tag}.json"
        det[tag] = (json.loads(f.read_text(encoding="utf-8"))["result"]
                    if f.is_file() else None)
    dmax = (max(abs(det["A"]["bpc"] - det["B"]["bpc"]),
                max(abs(u - v) for u, v in zip(det["A"]["per_window"],
                                               det["B"]["per_window"])))
            if det["A"] and det["B"] else None)
    C5 = bool(dmax is not None and dmax < 1e-12)

    checks = dict(C1_endpoint_duality=C1, C2_dose_monotone=C2,
                  C3_threshold=C3, C4_cost_frontier=C4, C5_determinism=C5,
                  C6_all=bool(C1 and C2 and C3 and C4 and C5))
    verdict = ("LTV_DOSE_RESPONSE_QUANTIFIED" if checks["C6_all"]
               else "NOT_ALL_GATES")
    out = dict(
        generated_by="scripts/ltv_dose_probe.py",
        created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        topic="§31 剂量-响应：把 LTV 自由度连续参数化，给 +0.02 差距定价",
        prereg=PREREG, lambdas=list(LAMBDAS), steps=STEPS, lr=LR,
        seeds=list(SEEDS), results=res,
        sgc_baseline=dict(source="docs/LTV_ABLATION_EVIDENCE.json",
                          bpc=sgc_bpc, windows=len(sgc_windows)),
        endpoint_duality=dict(lam1_vs_mamba=d_hi, lam0_vs_lti_ch=d_lo),
        mean_bpc={str(k): v for k, v in mean_bpc.items()},
        gaps={str(k): v for k, v in gaps.items()},
        monotonicity=dict(bpc_steps=mono_bpc, gap_steps=mono_gap,
                          of=len(LAMBDAS) - 1),
        threshold_lambda=thresh,
        endpoint_pair=p_end,
        per_step={str(k): v for k, v in ps.items()},
        n_params={str(k): v for k, v in nps.items()},
        lti_cost_saving=save,
        determinism=dict(dmax=dmax, tags=("A", "B")),
        checks=checks, verdict=verdict,
        honest_conclusion=(
            "+0.02 机制差距可按输入依赖剂量 λ 连续定价：端点逐位对接入库证据，"
            "质量与成本随 λ 给出可预注册的前沿；为『部分 LTV 化并重写纯度契约』"
            "提供数值依据。原生 Mamba 优势读数与 DENIED 主判据不变，"
            "不作超越 Mamba 宣称。"
            if checks["C6_all"] else
            "预注册判据未全过；全档读数与失败项如实登记、不删、不改阈值。"),
        boundaries=[
            "tiny 形状 d=64/2 层/V=62/corpus.txt/纯 numpy 2 线程 CPU；"
            "不进 ICML 200M 主表、不冲抵、不作质量宣称",
            "轴 T~Z、§28/§29/§30 各台并列登记、不互相冲抵；"
            "本台不改写 DENIED 主判据",
            "README §9 不撤销；门禁 100% ≠ 整体生产可用度 100%",
            "本机 wall / per_step 受 §24 已量化的共模负载影响；"
            "步数沿用轴 Z 入库证据、产物前写死，不做进程内成本校准",
        ])
    EVID.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print("checks", checks)
    print("threshold λ", thresh, "LTI cost saving", round(save, 4))
    print("verdict:", verdict, "wrote", EVID, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
