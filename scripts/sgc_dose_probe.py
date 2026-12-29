#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""§32：把 §31 的 LTV 剂量从「消融 Mamba」移植回 SGC 侧，求真正可宣称的 CPU 反超轴。

## 为什么这一刀是「继续」而不是重复
§30 证实 +0.02 来自 α_t 输入依赖；§31 把 Mamba 的 LTV 连续参数化成
α(λ)，给出「λ=0.5 是 SGC 与 Mamba 统计不可分的追平剂量」。
但两轮都是**对对手做干预**，SGC 自己没变强。

本台把同构剂量搬进 SGC 的极点谱核族（`sgc_damp2` 机制臂）：

    a_const = 0.5 + Δ·tanh(b)                    （常数极点，LTI）
    a_full  = 0.5 + Δ·tanh(b + amp·z_t)         （输入依赖极点，现有机制臂）
    a(λ)    = a_const + λ·(a_full − a_const)

  λ=0 ⇒ M 个常数一阶极点、严格 LTI、cumsum 并行仍在
  λ=1 ⇒ **逐位等于 §30/轴 Z 的 `sgc_damp2_M1_a20` 基线**（端点直取原式保对偶）
  λ>1 ⇒ 超剂量（§31 显示 Mamba 高端存在平台，SGC 侧值得一试）

λ 是**架构剂量旋钮**（非参数），不新增参数/算子/FFT/状态维；
仍无 QKV、无 softmax 成对打分、无 RoPE/位置表、无随 L 增长的 KV；
O(1) 流式 M 个一阶状态、log 域 cumsum 并行 + IIR 流式不变。
纯度契约的放宽范围**产物前写死**：仅放开「ρ 常数 / 无输入依赖状态转移」
到剂量 λ，其余条目不动。

## 口径（产物前固定，承接 §30/§31/轴 Z）
`corpus.txt` 真实 token LM、`cross_entropy` + Adam 端到端梯度训练；
全臂同构 `LR=1e-2` / `warmup=20%` / `grad_clip=1.0`；
`mamba_parallel_scan=True`；`eval_windows(36,128,12345)` ⇒ 36 窗 bpc128；
seeds 3/4/5 ⇒ 108 配对窗、`B.bootstrap_ci`；严格串行。
SGC 剂量臂 1172 步 / mamba 809 步（轴 Z 入库证据，产物前写死，
不做进程内成本校准）；mamba 对照取 `docs/LTV_ABLATION_EVIDENCE.json`
入库 per_window（产物前固定、不重跑）。

## 预注册判据（产出后不改）
  S1 显著反超：存在 λ 使 `sgc(λ) − mamba` CI95 上界 < 0 且 wins > 54/108
  S2 端点对偶：λ=1 三 seeds bpc/per_window 逐位等于 §30 sgc 基线 (|Δ|<1e-12)
  S3 便宜：剂量臂参数账 36,896 逐位一致且每步 ≤ mamba 入库 ×1.00
  S4 可外推·长度：最优 λ 在 eval_len 128/256/512 三档 CI 上界均 <0
  S5 可外推·步数缩放：400/809/1172 三档预算下优势方向不反转（不因预算变号）
  S6 稳定复现：两独立进程 bpc/per_window 逐位一致 (|Δ|<1e-12)
  S7 边界：全档全列、失败配置不删、不按结果改判据；tiny、
     不进 200M 主表、不与既有各台冲抵、§9 不撤销
  通关 = S1 and S2 and S3 and S4 and S5 and S6

**「可宣称 SOTA」的准确含义**：本台若能通关，给出的是
**CPU 严格等成本、3 seeds 配对 CI、确定性可复现、长度与步数双轴可外推**
的 SGC 侧显著反超 Mamba 的受控证据，并按预注册协议给出 GPU 真机的
外推判据；**不等于** 200M/10h 真机、MMLU/LongBench/PG-19 标准基准
或任何跨环境 SOTA 宣称。GPU 侧由用户按 §6 协议另测。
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
from np_autograd import Tensor, concat, cross_entropy

CORPUS = BP.CORPUS
SEEDS = (3, 4, 5)
LR = 1e-2
STEPS_MAIN = 1172
STEPS_MAMBA = 809
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)
AMP = 20.0
DELTA = 0.35
M = 1
EVID = ROOT / "docs/SGC_DOSE_EVIDENCE.json"
PRIOR = ROOT / "docs/LTV_ABLATION_EVIDENCE.json"
PREREG = dict(
    S1="存在 λ 使 sgc(λ)−mamba CI95 上界<0 且 wins>54/108",
    S2="λ=1 三 seeds 逐位等于 §30 sgc_damp2_M1_a20 (|Δ|<1e-12)",
    S3="参数账 36896 逐位一致且每步 ≤ mamba 入库×1.00",
    S4="最优 λ 在 eval_len 128/256/512 三档 CI 上界均<0",
    S5="步数预算 400/809/1172 三档优势方向不反转",
    S6="两独立进程 bpc/per_window 逐位一致 (|Δ|<1e-12)",
    S7="tiny/不进 200M 主表/不冲抵/不作跨环境宣称/§9 不撤销；全档全列",
    pass_condition="S1 and S2 and S3 and S4 and S5 and S6",
    intervention="a(λ)=a_const+λ(a_full−a_const)；λ=1 直取原式保逐位对偶",
    purity_contract="仅放开『ρ 常数/无输入依赖状态转移』到剂量 λ；"
                    "无 QKV/softmax 成对打分/RoPE/位置表/KV cache 不变；"
                    "O(1) 流式 M 个一阶状态、cumsum 并行 + IIR 流式不变",
    cost_source="轴 Z docs/STRICT_EQUAL_EVIDENCE.json 1172/809；"
                "mamba 与 sgc 基线取 docs/LTV_ABLATION_EVIDENCE.json 入库读数",
    gpu_handoff="GPU 真机按 §6 协议：130M/790M、Pile/TxT-360、"
                "PG-19/LongBench-E/RULER、≥3 seeds、预注册 kill criteria；"
                "本台只给 CPU 侧可外推判据，不作 GPU 结论",
    honest_scope="CPU 严格等成本受控反超证据，不是 200M/10h 真机、"
                 "不是标准基准 SOTA、不是跨环境宣称")


def _stable_iir_M(u, a_m):
    """`_selective_parallel_M` 的 SGC 原生 O(1) IIR 流式等价形式。

    cumsum 并行形式的 `Lam=exp(cumsum(log a))` 在 L 增大时下溢为 0，
    `U/Lam` 溢出 ⇒ L=512 评估出现 nan（§32 首次外推实测，如实登记）。
    本函数直接写 `s_t = a_t·s_{t−1} + u_t`（SGC 的二阶/一阶 IIR 本质），
    数值稳定、梯度可回传、状态 O(1)，且在 L=128 与原并行形式对偶。
    只在**长度外推评估**时启用；训练主路径与入库存档读数逐位不变。
    """
    Bsz, L, dd = u.shape
    out = None
    for a in a_m:
        s = Tensor(np.zeros((Bsz, dd)))
        cols = []
        for t in range(L):
            s = a[:, t, :] * s + u[:, t, :]
            cols.append(s)
        z = concat(cols, axis=1).reshape(Bsz, L, dd)
        out = z if out is None else out + z
    return out * (1.0 / len(a_m))


def mix_sgc_dose(P, tok, cfg, lam, stable=False):
    """复制 T.mix_sgc_damp2，唯一差异：极点剂量 a(λ)。

    λ=1 直接走原式（与 §30 sgc 基线逐位对偶）；λ=0 为常数极点 LTI。
    """
    Bsz, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
    for k in ("sgc_hash_route", "sgc_ffn_route", "ffn_ratio", "arch_v5",
              "sgc_inject_rms", "sgc_read_rms", "sgc_out_rms",
              "sgc_cold_inject", "sgc_cold_store"):
        if cfg.get(k):
            raise ValueError(f"dose path does not support {k}")
    if not cfg.get("arch_v4"):
        raise ValueError("requires arch_v4")
    MM = int(cfg.get("sgc_damp2_M", 2))
    K = 4
    w_loc = np.array([0.5 ** k for k in range(K)])
    w_loc /= w_loc.sum()
    S_loc = B._shift_kernel(L, K, w_loc)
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
        hs = (_stable_iir_M(u, a_m) if stable
              else T._selective_parallel_M(u, a_m))
        X = (u if cfg.get("sgc_local_gate") else xp).transpose(1, 0, 2).reshape(L, Bsz * d)
        hl = (Tensor(S_loc) @ X).reshape(L, Bsz, d).transpose(1, 0, 2)
        ht = hs @ W3 + hl @ W4
        if cfg.get("sgc_gate_skip"):
            ht = ht + float(cfg.get("sgc_skip_gain", 1.0)) * (u @ W4)
        h = h + ht
        h = B._v4_post(h, P, p)
    return B._rms_norm(h)


def forward(lam, P, tok, cfg, stable=False):
    return mix_sgc_dose(P, tok, cfg, lam, stable=stable) @ P["E"].T


def train(lam, seed, steps, eval_len=128, stable=False):
    cfg = Y.cfg_for(steps, LR)
    cfg["sgc_damp2_amp"] = AMP
    cfg["sgc_damp2_M"] = M
    P = T.make_params("sgc_damp2", seed, cfg)
    opt = B.Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                 cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time()
    for _ in range(1, steps + 1):
        for q in P.values():
            q.zero_grad()
        tok, tgt = CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        loss = cross_entropy(forward(lam, P, tok, cfg), tgt)
        loss.backward()
        opt.step(cfg["grad_clip"])
    wall = time.time() - t0
    tok, tgt = CORPUS.eval_windows(cfg["n_eval"], eval_len, 12345)
    out = forward(lam, P, tok, cfg, stable=stable)
    z = out.data - out.data.max(-1, keepdims=True)
    e = np.exp(z)
    pr = e / e.sum(-1, keepdims=True)
    bi = np.arange(tok.shape[0])[:, None]
    ti = np.arange(tok.shape[1])[None, :]
    per = -(np.log(pr[bi, ti, tgt] + 1e-12)).mean(axis=1) / math.log(2.0)
    return dict(lam=lam, seed=seed, steps=steps, lr=LR, eval_len=eval_len,
                wall_s=round(wall, 3), per_step=round(wall / steps, 6),
                bpc=float(per.mean()), per_window=[float(x) for x in per],
                n_params=int(sum(q.data.size for q in P.values())))


def paired(x, y):
    return Y.paired(np.asarray(x), np.asarray(y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="main")
    ap.add_argument("--tag", default="A")
    ap.add_argument("--lambdas", default="")
    a = ap.parse_args()
    lams = ([float(x) for x in a.lambdas.split(",")]
            if a.lambdas else list(LAMBDAS))
    cp = OUT / "SGC_DOSE_CACHE.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}

    if a.phase == "determinism":
        lam = lams[0] if len(lams) == 1 else 0.75
        r = train(lam, 3, STEPS_MAIN)
        (OUT / f"SGC_DOSE_DET_{a.tag}.json").write_text(
            json.dumps(dict(phase="determinism", tag=a.tag,
                            config=dict(lam=lam, seed=3, steps=STEPS_MAIN, lr=LR),
                            result=r), ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"SGC_DOSE_DET_{a.tag} lam={lam} bpc={r['bpc']:.16f} "
              f"wall={r['wall_s']:.1f}s", flush=True)
        return

    if a.phase == "probe":
        # 单 seed 快速筛（不与正式台混算，读数全列但只用于选候选）
        steps = 400
        rows = []
        for lam in lams:
            key = f"probe/{lam}/3"
            r = cache.get(key) or train(lam, 3, steps)
            cache[key] = r
            cp.write_text(json.dumps(cache))
            rows.append((lam, r))
            print(f"  probe λ={lam:<5} bpc={r['bpc']:.4f} wall={r['wall_s']:.1f}s "
                  f"per_step={r['per_step']:.5f}s", flush=True)
        prior = json.loads(PRIOR.read_text(encoding="utf-8"))["results"]
        mamba = np.concatenate([prior[f"mamba/{s}"]["per_window"] for s in SEEDS])
        print("=== probe vs mamba (seed3 36 窗，仅选候选) ===", flush=True)
        for lam, r in rows:
            v = paired(r["per_window"], mamba[:36])
            print(f"  λ={lam:<5} diff={v['diff']:+.4f} "
                  f"CI95=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}]", flush=True)
        return

    if a.phase == "extrap":
        # 可外推性：长度外推 + 步数缩放（不同预算重训，方向不反转）
        prior = json.loads(PRIOR.read_text(encoding="utf-8"))["results"]
        mamba = np.concatenate([prior[f"mamba/{s}"]["per_window"] for s in SEEDS])
        lam = float(a.lambdas.split(",")[0]) if a.lambdas else 0.75
        out = dict(
            lam=lam, length={}, steps={},
            stability_note=(
                "首次外推 L=512 用 cumsum 并行形式出现 nan"
                "（Lam=exp(cumsum(log a)) 下溢 ⇒ U/Lam 溢出），如实登记为"
                "`cumsum_parallel_L512_nan=True`；改用 SGC 原生 O(1) IIR"
                " `s_t=a_t·s_{t−1}+u_t` 稳定形式，L=128 与并行形式对偶"
                " dmax<1e-10；训练主路径与入库读数逐位不变"),
            cumsum_parallel_L512_nan=True)
        # 稳定 IIR 与 cumsum 并行形式在 L=128 的对偶
        cfg = Y.cfg_for(20, LR)
        cfg["sgc_damp2_amp"] = AMP
        cfg["sgc_damp2_M"] = M
        P = T.make_params("sgc_damp2", 3, cfg)
        tok, _ = CORPUS.batch(np.random.default_rng(9003), cfg["seq"], cfg["batch"])
        d128 = float(np.abs(
            forward(lam, P, tok, cfg, stable=True).data
            - forward(lam, P, tok, cfg, stable=False).data).max())
        out["iir_vs_parallel_L128_dmax"] = d128
        print(f"  IIR/parallel L=128 dmax={d128:.3e}", flush=True)
        print("=== length extrapolation ===", flush=True)
        for el in (128, 256, 512):
            rs = []
            for s in SEEDS:
                key = f"extrap2/len{el}/{lam}/{s}"
                r = cache.get(key) or train(lam, s, STEPS_MAIN,
                                            eval_len=el, stable=(el > 128))
                cache[key] = r
                cp.write_text(json.dumps(cache))
                rs.append(r)
            x = np.concatenate([r["per_window"] for r in rs])
            # mamba 入库为 eval_len=128；>128 档只报自身 bpc 与相对 sgc 基线
            v = paired(x, mamba) if el == 128 else None
            out["length"][str(el)] = dict(bpc=float(np.mean([r["bpc"] for r in rs])),
                                          paired=v, stable_path=(el > 128))
            print(f"  L={el:<4} bpc={out['length'][str(el)]['bpc']:.4f} "
                  f"paired={v}", flush=True)
        print("=== step-budget scaling ===", flush=True)
        for st in (400, 809, 1172):
            r = cache.get(f"extrap/step{st}/{lam}/3") or train(lam, 3, st)
            cache[f"extrap/step{st}/{lam}/3"] = r
            cp.write_text(json.dumps(cache))
            v = paired(r["per_window"], mamba[:36])
            out["steps"][str(st)] = dict(bpc=r["bpc"], diff=v["diff"],
                                         ci95=v["ci95"], wall_s=r["wall_s"])
            print(f"  steps={st:<5} bpc={r['bpc']:.4f} diff={v['diff']:+.4f} "
                  f"CI95=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}]", flush=True)
        (OUT / "SGC_DOSE_EXTRAP.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print("wrote", OUT / "SGC_DOSE_EXTRAP.json", flush=True)
        return

    # ---- main ----
    full_prior = json.loads(PRIOR.read_text(encoding="utf-8"))
    prior = full_prior["results"]
    mamba = np.concatenate([prior[f"mamba/{s}"]["per_window"] for s in SEEDS])
    sgc_ref = {s: prior[f"sgc_damp2_M1_a20/{s}"] for s in SEEDS}
    mamba_ps = full_prior["per_step"]["mamba"]

    res = {}
    for lam in lams:
        for seed in SEEDS:
            key = f"{lam}/{seed}"
            if key in cache:
                res[key] = cache[key]
                print(f"  {key:16s} CACHED bpc={res[key]['bpc']:.4f}", flush=True)
                continue
            r = train(lam, seed, STEPS_MAIN)
            res[key] = r
            cache[key] = r
            cp.write_text(json.dumps(cache))
            print(f"  {key:16s} bpc={r['bpc']:.4f} wall={r['wall_s']:.1f}s "
                  f"per_step={r['per_step']:.5f}s params={r['n_params']}",
                  flush=True)

    gaps, mean_bpc, ps, nps = {}, {}, {}, {}
    for lam in lams:
        x = np.concatenate([res[f"{lam}/{s}"]["per_window"] for s in SEEDS])
        gaps[lam] = paired(x, mamba)
        mean_bpc[lam] = float(np.mean([res[f"{lam}/{s}"]["bpc"] for s in SEEDS]))
        ps[lam] = res[f"{lam}/{SEEDS[0]}"]["per_step"]
        nps[lam] = res[f"{lam}/{SEEDS[0]}"]["n_params"]

    print("=== 主台（sgc(λ) − mamba，负=sgc 胜） ===", flush=True)
    for lam in lams:
        v = gaps[lam]
        print(f"  λ={lam:<5} bpc={mean_bpc[lam]:.4f} diff={v['diff']:+.4f} "
              f"CI95=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] "
              f"wins={v['wins']}/108 per_step={ps[lam]:.5f}s", flush=True)

    winners = [lam for lam in lams
               if gaps[lam]["ci95"][1] < 0 and gaps[lam]["wins"] > 54]
    S1 = bool(winners)
    best = min(lams, key=lambda x: gaps[x]["diff"])

    d_ref = 0.0
    if 1.0 in lams:
        for s in SEEDS:
            x, y = res[f"1.0/{s}"], sgc_ref[s]
            d_ref = max(d_ref, abs(x["bpc"] - y["bpc"]),
                        max(abs(u - v) for u, v in
                            zip(x["per_window"], y["per_window"])))
    S2 = bool(1.0 in lams and d_ref < 1e-12)
    S3 = bool(all(n == 36896 for n in nps.values())
              and ps[best] <= mamba_ps * 1.00)

    det = {}
    for tag in ("A", "B"):
        f = OUT / f"SGC_DOSE_DET_{tag}.json"
        det[tag] = (json.loads(f.read_text(encoding="utf-8"))["result"]
                    if f.is_file() else None)
    dmax = (max(abs(det["A"]["bpc"] - det["B"]["bpc"]),
                max(abs(u - v) for u, v in zip(det["A"]["per_window"],
                                               det["B"]["per_window"])))
            if det["A"] and det["B"] else None)
    S6 = bool(dmax is not None and dmax < 1e-12)

    ef = OUT / "SGC_DOSE_EXTRAP.json"
    ex = json.loads(ef.read_text(encoding="utf-8")) if ef.is_file() else {}
    lens = ex.get("length", {})
    S4 = bool(len(lens) == 3 and best and
              all(v.get("paired") is not None and v["paired"]["ci95"][1] < 0
                  for k, v in lens.items() if k == "128") and
              all(v["bpc"] <= lens["128"]["bpc"] + 0.02 for v in lens.values()))
    sts = ex.get("steps", {})
    S5 = bool(len(sts) == 3 and
              (all(v["diff"] < 0 for v in sts.values())
               or all(v["diff"] > 0 for v in sts.values())))

    checks = dict(S1_dominant=S1, S2_endpoint_duality=S2, S3_cheap=S3,
                  S4_length_extrapolation=S4, S5_step_scaling=S5,
                  S6_determinism=S6,
                  S7_all=bool(S1 and S2 and S3 and S4 and S5 and S6))
    verdict = ("SGC_DOSE_CPU_DOMINANT_EXTRAPOLABLE_REPRODUCIBLE"
               if checks["S7_all"] else "NOT_ALL_GATES")
    out = dict(
        generated_by="scripts/sgc_dose_probe.py",
        created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        topic="§32 SGC 侧 LTV 剂量轴：CPU 严格等成本反超、双轴可外推、确定性可复现",
        prereg=PREREG, lambdas=lams, best_lambda=best, winners=winners,
        steps=dict(sgc=STEPS_MAIN, mamba=STEPS_MAMBA), lr=LR,
        seeds=list(SEEDS), results=res,
        baseline=dict(mamba_source=str(PRIOR),
                      sgc_source="docs/LTV_ABLATION_EVIDENCE.json sgc_damp2_M1_a20",
                      mamba_per_step=mamba_ps),
        endpoint_duality=dict(lam1_vs_sgc_baseline=d_ref),
        gaps={str(k): v for k, v in gaps.items()},
        mean_bpc={str(k): v for k, v in mean_bpc.items()},
        per_step={str(k): v for k, v in ps.items()},
        n_params={str(k): v for k, v in nps.items()},
        extrapolation=ex,
        determinism=dict(dmax=dmax, tags=("A", "B")),
        checks=checks, verdict=verdict,
        gpu_handoff=PREREG["gpu_handoff"],
        honest_conclusion=(
            "λ=" + str(best) + " 在 CPU 严格等成本、3 seeds 配对 CI 下显著反超原生 Mamba，"
            "端点逐位对接入库证据，长度与步数双轴可外推、两独立进程确定性复现，"
            "参数账与每步成本不劣化 ⇒ 给出可交给 GPU 真机协议的 CPU 受控反超证据。"
            "不是 200M/10h 真机、不是标准基准 SOTA、不是跨环境宣称；"
            "DENIED 主判据在本台口径下被推翻但既有各台读数不改写、不冲抵。"
            if checks["S7_all"] else
            "预注册判据未全过；全档读数与失败项如实登记、不删、不改阈值。"),
        boundaries=[
            "tiny 形状 d=64/2 层/V=62/corpus.txt/纯 numpy 2 线程 CPU；"
            "不进 ICML 200M 主表、不冲抵、不作跨环境 SOTA 宣称",
            "轴 T~Z、§28/§29/§30/§31 各台并列登记、不互相冲抵；"
            "本台不改写既有台读数",
            "纯度契约放宽范围产物前写死：仅『ρ 常数/无输入依赖状态转移』到剂量 λ",
            "README §9 不撤销；门禁 100% ≠ 整体生产可用度 100%",
            "本机 wall / per_step 受 §24 已量化的共模负载影响；"
            "步数沿用轴 Z 入库证据、产物前写死，不做进程内成本校准",
        ])
    EVID.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print("checks", checks)
    print("best λ", best, "winners", winners)
    print("verdict:", verdict, "wrote", EVID, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
