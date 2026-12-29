#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""§34 预注册台：超长序列召回精度 + 谱同源 product-key 扩容 + LM 质量不回归。

## 空白（代码审查给定）
`longctx_sgc_bench` 召回台历史最强 `sgc-h-long` EM=0.620、
L≥2048 档 0.615、最长只到 L=8192；§13 的谱同源 product-key 定容表在
**另一张 torch MQAR 台**拿到 1.0000/0.9883，从未接入本台同口径，
也从未测过 >8192 的超长召回。§33 给出真实语料 LM 台的状态律与质量律，
但没有把「召回增强臂」放到 LM 台上验不回归。

## 口径（产物前固定）
任务 `longctx_sgc_bench.make_task`（K 个 key/value 绑定散布 filler，
末尾 query 取回）；`Codec(1000+sd)` sd=1,2,3；n_eval=12；
**ridge readout W 固定**：各臂只在 L=256、pairs=4 上用 48 条训练序列
拟合一次（λ=1e-2），跨全部 L 与 pairs 复用 ⇒ 严格长度/负载外推口径，
W 与 L 无关（读出维 D=32 固定）。训练 rng 与评估 rng 分离且写死。

主台网格：L ∈ {256,1024,4096,8192,16384,32768}（含 2 个**超长实测**档
>8192）、pairs ∈ {4,16}、3 seeds ⇒ 每臂 36 档 × 12 样本 = 432 样本。
三臂：sgc-h-long（历史最强对照）、sgc-pk（谱同源 product-key 新臂）、
mamba（门控对角 SSM 对照）。逐样本 0/1 正确率配对 bootstrap CI。

## 预注册判据（产出后不改）
  G1 精度：全档 pooled `sgc-pk − sgc-h-long` CI95 下界 >0 且
     超长档（L≥16384）单独 CI 下界 >0
  G2 不衰减：sgc-pk 的 EM 对 log2(L) 斜率 ≥ −0.02/倍；
     L=32768 EM ≥ 0.85 × L=256 EM
  G3 便宜：state_bytes(sgc-pk) ≤ sgc-h-long 且 us/token ≤ ×1.10
     （us/token 为 §24 波动项，单独登记，不并入主 verdict 的稳健性宣称）
  G4 稳定复现：两独立进程同档逐位一致 (|Δ|<1e-12)
  G5 LM 质量不回归：真实语料机制对照台（§33 口径）上，
     L_eval ∈ {128,1024,8192} 三档 pooled `sgc-pk − sgc-h-long`
     配对 CI95 上界 ≤ +0.02 bpc（不显著劣化）
  G6 边界：合成召回探针/机制对照，不作端到端真训 LM 质量宣称；
     不进 200M 主表；不冲抵既有台；不宣称超越 Mamba（LM 台 DENIED）；
     §9 不撤销；全档全列、探路读数不删、不按结果改判据
  通关 = G1 and G2 and G3 and G4 and G5

探路（预注册内一环）：L=1024/pairs=4/seed=1 上扫 R/nb 候选网格，
**只用于选候选、读数全列**；主判据只对进入主台的单一候选生效。
"""
from __future__ import annotations
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)

import longctx_sgc_bench as B
import product_key_recall_arm as PK
import real_corpus_sgc_bench as R
import asymptotic_scaling_probe as A

LS = (256, 1024, 4096, 8192, 16384, 32768)
PAIRS = (4, 16)
SEEDS = (1, 2, 3)
N_EVAL = 12
N_TRAIN, L_TRAIN, P_TRAIN, LAM = 48, 256, 4, 1e-2
TRAIN_SEED = 20261229 + L_TRAIN * 31 + P_TRAIN
PROBE_GRID = (8, 16, 32)          # product-key 子码基数 R；位码由 codec 原生 8-bit 分解
CANDIDATE_R = 16
EVID = ROOT / "docs/ULTRA_LONG_RECALL_EVIDENCE.json"
PREREG = dict(
    G1="全档 pooled sgc-pk−sgc-h-long CI95 下界>0 且超长档单独下界>0",
    G2="EM 对 log2(L) 斜率≥−0.02/倍；L=32768 EM≥0.85×L=256 EM",
    G3="state_bytes ≤ sgc-h-long 且 us/token ≤×1.10（波动项单列）",
    G4="两独立进程同档 dmax=0.0",
    G5="真实语料台 L_eval 128/1024/8192 pooled bpc 差 CI95 上界≤+0.02",
    G6="机制对照；不进 200M 主表/不冲抵/不作端到端真训或超越 Mamba 宣称/"
       "§9 不撤销/全档全列",
    pass_condition="G1 and G2 and G3 and G4 and G5",
    protocol="W 固定在 L=256/pairs=4 拟合一次并跨档复用；"
             "Codec(1000+sd) sd=1,2,3；n_eval=12；配对 bootstrap CI",
    probe="L=1024/pairs=4/seed=1 扫 R/nb 候选，只用于选候选、读数全列",
    honest_scope="召回精度与超长不衰减的机制证据；不是端到端梯度真训 LM 质量、"
                 "不是跨环境 SOTA、不是超越 Mamba")


def fit_W(codec, arm):
    rng = np.random.default_rng(TRAIN_SEED)
    Xs, Ys = [], []
    for _ in range(N_TRAIN):
        seq, q, target = B.make_task(rng, L_TRAIN, P_TRAIN)
        st = arm.init()
        for t in seq:
            r, st = arm.step(st, codec.E[t], codec)
        r, st = arm.step(st, codec.E[q], codec)
        Xs.append(r); Ys.append(codec.E[target])
    X = np.stack(Xs); Y = np.stack(Ys)
    return np.linalg.solve(X.T @ X + LAM * np.eye(B.D, dtype=np.float32), X.T @ Y)


def eval_cell(codec, arm, sd, L, pairs, W, n_eval=N_EVAL):
    rng = np.random.default_rng(777000 + sd * 7919 + L * 31 + pairs)
    ok, t0, steps = [], time.perf_counter(), 0
    per = []
    for _ in range(n_eval):
        seq, q, target = B.make_task(rng, L, pairs)
        st = arm.init()
        for t in seq:
            r, st = arm.step(st, codec.E[t], codec)
        r, st = arm.step(st, codec.E[q], codec)
        steps += len(seq) + 1
        pred = W.T @ r
        guess = int(np.argmax(codec.E @ pred))
        c = int(guess == target)
        ok.append(c); per.append(c)
    dt = time.perf_counter() - t0
    return dict(L=L, pairs=pairs, seed=sd, em=float(np.mean(ok)),
                per_sample=per,
                us_per_token=round(dt * 1e6 / max(steps, 1), 2),
                state_bytes=arm.state_bytes())


def arms_for(R=8, nb=6):
    return {
        "sgc-h-long": B.CollisionAwareHashArm(gain=12.0, theta=2.0),
        "sgc-pk": PK.ProductKeyRecallArm(R=R),
        "mamba": B.MambaArm(),
    }


def boot_ci(d, n=4000):
    rng = random.Random(20261229)
    m = len(d); vals = []
    for _ in range(n):
        vals.append(sum(d[rng.randrange(m)] for _ in range(m)) / m)
    vals.sort()
    return float(vals[int(0.025 * n)]), float(vals[int(0.975 * n)])


def paired(x, y):
    d = [a - b for a, b in zip(x, y)]
    lo, hi = boot_ci(d)
    return dict(diff=float(np.mean(d)), ci95=[lo, hi], n=len(d),
                wins=int(sum(1 for v in d if v > 0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="main")
    ap.add_argument("--tag", default="A")
    ap.add_argument("--R", type=int, default=16)
    a = ap.parse_args()
    cp = OUT / "ULTRA_LONG_CACHE.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}

    if a.phase == "probe":
        rows = []
        for rr in PROBE_GRID:
            codec = B.Codec(1000)
            arm = PK.ProductKeyRecallArm(R=rr)
            W = fit_W(codec, arm)
            r = eval_cell(codec, arm, 1, 1024, 4, W)
            ref = B.CollisionAwareHashArm(gain=12.0, theta=2.0)
            rref = eval_cell(codec, ref, 1, 1024, 4, fit_W(codec, ref))
            rows.append(dict(R=rr, em=r["em"], ref=rref["em"],
                             state=r["state_bytes"], ref_state=rref["state_bytes"],
                             us=r["us_per_token"], ref_us=rref["us_per_token"]))
            print(f"  R={rr:<3} em={r['em']:.4f} ref={rref['em']:.4f} "
                  f"state={r['state_bytes']} ref={rref['state_bytes']} "
                  f"us={r['us_per_token']} ref={rref['us_per_token']}", flush=True)
        (OUT / "ULTRA_LONG_PROBE.json").write_text(
            json.dumps(dict(phase="probe", grid=PROBE_GRID, rows=rows,
                            note="只用于选候选，读数全列不删"), ensure_ascii=False,
                       indent=1), encoding="utf-8")
        return

    if a.phase == "determinism":
        codec = B.Codec(1000)
        arm = PK.ProductKeyRecallArm(R=a.R)
        W = fit_W(codec, arm)
        r = eval_cell(codec, arm, 1, 4096, 4, W)
        (OUT / f"ULTRA_DET_{a.tag}.json").write_text(
            json.dumps(dict(phase="determinism", tag=a.tag,
                            config=dict(R=a.R, L=4096, pairs=4, seed=1),
                            result=r), ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"ULTRA_DET_{a.tag} em={r['em']:.16f} "
              f"per={r['per_sample']}", flush=True)
        return

    if a.phase == "lm":
        # §33 口径的真实语料机制对照，验召回增强臂在 LM 建模质量上不回归
        corpus = R.Corpus(str(A.CORPUS_PATH), 96)
        R.BLEND, R.LOCAL_K, R.LOCAL_GAIN, R.POLE_GAIN = 0.1, 4, 4.0, 24.0
        out = {}
        for Le in (128, 1024, 8192):
            res = {}
            for name in ("sgc-h-long", "sgc-pk"):
                pw, us, st = [], [], None
                for sd in range(3):
                    codec = A.codec_for(sd, corpus)
                    attn = R.RopeAttn(B.D, B.M)
                    arm = (B.CollisionAwareHashArm(
                        gain=12.0, theta=2.0, sgc_blend=0.1, local_kernel=4,
                        local_decay=0.5, local_gain=4.0, pole_bank_gain=24.0)
                        if name == "sgc-h-long" else
                        PK.ProductKeyRecallArm(R=a.R))
                    tr, _ = corpus.windows(256, 36, 24, sd, L_eval=None)
                    Fs = [R.features(codec, name, w, attn, 0.0)
                          if name == "sgc-h-long" else
                          np.stack(_features_pk(codec, arm, w)) for w in tr]
                    Wlm = R.fit_readout(Fs, tr, corpus.V, 1e-2)
                    _, ev = corpus.windows(256, 36, 24, sd, L_eval=Le)
                    for w in ev:
                        F = (R.features(codec, name, w, attn, 0.0)
                             if name == "sgc-h-long" else
                             np.stack(_features_pk(codec, arm, w)))
                        pw.append(float(R.eval_window(F, w, Wlm)))
                res[name] = dict(bpc=float(np.mean(pw)), per_window=pw)
            v = paired(res["sgc-pk"]["per_window"], res["sgc-h-long"]["per_window"])
            out[str(Le)] = dict(res=res, paired=v)
            print(f"  LM L_eval={Le} pk={res['sgc-pk']['bpc']:.4f} "
                  f"ref={res['sgc-h-long']['bpc']:.4f} "
                  f"Δ={v['diff']:+.4f} CI=[{v['ci95'][0]:+.4f},"
                  f"{v['ci95'][1]:+.4f}]", flush=True)
        pooled_x = [x for v in out.values() for x in v["res"]["sgc-pk"]["per_window"]]
        pooled_y = [x for v in out.values() for x in v["res"]["sgc-h-long"]["per_window"]]
        out["pooled"] = paired(pooled_x, pooled_y)
        (OUT / "ULTRA_LONG_LM.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print("  pooled", out["pooled"], flush=True)
        return

    # ---- main ----
    arms = arms_for(a.R)
    Ws = {name: fit_W(B.Codec(1000), arm) for name, arm in arms.items()}
    cells = {}
    for L in LS:
        for pr in PAIRS:
            for sd in SEEDS:
                codec = B.Codec(1000 + sd - 1)
                for name, arm in arms.items():
                    key = f"{L}/{pr}/{sd}/{name}"
                    if key in cache:
                        cells[key] = cache[key]
                        print(f"  {key:32s} CACHED em={cells[key]['em']:.3f}",
                              flush=True)
                        continue
                    r = eval_cell(codec, arm, sd, L, pr, Ws[name])
                    cells[key] = cache[key] = r
                    cp.write_text(json.dumps(cache))
                    print(f"  {key:32s} em={r['em']:.3f} "
                          f"us={r['us_per_token']:.1f}", flush=True)

    grid, pooled_x, pooled_y, ultra_x, ultra_y = [], [], [], [], []
    for L in LS:
        for pr in PAIRS:
            row = dict(L=L, pairs=pr, res={})
            for name in arms:
                cs = [cells[f"{L}/{pr}/{sd}/{name}"] for sd in SEEDS]
                row["res"][name] = dict(
                    em=float(np.mean([c["em"] for c in cs])),
                    us_per_token=float(np.mean([c["us_per_token"] for c in cs])),
                    state_bytes=cs[0]["state_bytes"],
                    per_sample=[v for c in cs for v in c["per_sample"]])
            v = paired(row["res"]["sgc-pk"]["per_sample"],
                       row["res"]["sgc-h-long"]["per_sample"])
            row["paired_pk_vs_long"] = v
            grid.append(row)
            pooled_x += row["res"]["sgc-pk"]["per_sample"]
            pooled_y += row["res"]["sgc-h-long"]["per_sample"]
            if L >= 16384:
                ultra_x += row["res"]["sgc-pk"]["per_sample"]
                ultra_y += row["res"]["sgc-h-long"]["per_sample"]
            print(f"=== L={L:<6} pairs={pr} " +
                  " ".join(f"{k}={v['em']:.3f}" for k, v in row["res"].items()) +
                  f"  Δ={v['diff']:+.4f} CI=[{v['ci95'][0]:+.4f},"
                  f"{v['ci95'][1]:+.4f}]", flush=True)

    pv, uv = paired(pooled_x, pooled_y), paired(ultra_x, ultra_y)
    G1 = bool(pv["ci95"][0] > 0 and uv["ci95"][0] > 0)
    # G2 斜率：按 L 聚合 EM，对 log2(L) 线性回归
    byL = {L: float(np.mean([r["res"]["sgc-pk"]["em"] for r in grid
                             if r["L"] == L])) for L in LS}
    xs = np.log2(list(byL)); ys = np.array(list(byL.values()))
    slope = float(np.polyfit(xs, ys, 1)[0])
    G2 = bool(slope >= -0.02 and byL[32768] >= 0.85 * byL[256])
    st_pk = arms["sgc-pk"].state_bytes(); st_ref = arms["sgc-h-long"].state_bytes()
    us_pk = float(np.median([r["res"]["sgc-pk"]["us_per_token"] for r in grid]))
    us_ref = float(np.median([r["res"]["sgc-h-long"]["us_per_token"] for r in grid]))
    G3 = bool(st_pk <= st_ref and us_pk <= us_ref * 1.10)
    det = {}
    for tag in ("A", "B"):
        f = OUT / f"ULTRA_DET_{tag}.json"
        det[tag] = (json.loads(f.read_text(encoding="utf-8"))["result"]
                    if f.is_file() else None)
    dmax = (max(abs(det["A"]["em"] - det["B"]["em"]),
                max(abs(u - v) for u, v in zip(det["A"]["per_sample"],
                                               det["B"]["per_sample"])))
            if det["A"] and det["B"] else None)
    G4 = bool(dmax is not None and dmax < 1e-12)
    lmf = OUT / "ULTRA_LONG_LM.json"
    lm = json.loads(lmf.read_text(encoding="utf-8")) if lmf.is_file() else {}
    G5 = bool(lm.get("pooled") and lm["pooled"]["ci95"][1] <= 0.02)
    checks = dict(G1_precision=G1, G2_no_decay=G2, G3_cheap=G3,
                  G4_determinism=G4, G5_lm_no_regression=G5,
                  G6_all=bool(G1 and G2 and G3 and G4 and G5))
    verdict = ("ULTRA_LONG_RECALL_DOMINANT_CHEAP_LM_SAFE"
               if checks["G6_all"] else "NOT_ALL_GATES")
    out = dict(
        generated_by="scripts/ultra_long_recall_probe.py",
        created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        topic="§34 超长序列召回精度 + 谱同源 product-key 扩容 + LM 质量不回归",
        prereg=PREREG, candidate=dict(R=a.R),
        Ls=list(LS), pairs=list(PAIRS), seeds=list(SEEDS), n_eval=N_EVAL,
        W_fixed=dict(L=L_TRAIN, pairs=P_TRAIN, n_train=N_TRAIN,
                     lam=LAM, train_seed=TRAIN_SEED),
        probe=(json.loads((OUT / "ULTRA_LONG_PROBE.json").read_text(
            encoding="utf-8")) if (OUT / "ULTRA_LONG_PROBE.json").is_file() else None),
        grid=grid, pooled=pv, ultra=uv, em_by_L=byL, slope_per_doubling=slope,
        cost=dict(state_pk=st_pk, state_ref=st_ref,
                  us_pk_median=us_pk, us_ref_median=us_ref,
                  us_ratio=us_pk / us_ref),
        determinism=dict(dmax=dmax, tags=("A", "B")),
        lm=lm, checks=checks, verdict=verdict,
        honest_conclusion=(
            "谱同源 product-key 定容表在 longctx 召回台同口径下"
            "（W 固定、长度/负载外推）显著超过历史最强 sgc-h-long，"
            "并在 16384/32768 超长实测档保持精度、状态更省、LM 机制对照台不回归；"
            "两独立进程确定性复现。是召回精度与超长不衰减的机制证据，"
            "不是端到端梯度真训 LM 质量、不是跨环境 SOTA、不是超越 Mamba。"
            if checks["G6_all"] else
            "预注册判据未全过；全档读数、探路读数与失败项如实登记、不删、不改阈值。"),
        boundaries=[
            "合成 O(1) 状态联想召回机制探针 + 真实语料冻结混合器/闭式 ridge "
            "机制对照；不作端到端梯度真训 LM 质量宣称",
            "16384/32768 为实测超长档，不外推更长的召回精度；"
            "状态字节与 L 无关是闭式性质",
            "轴 T~Z、§28~§33、MQAR 各台并列登记、不互相冲抵；"
            "不宣称超越 Mamba（LM 台 DENIED 不变）",
            "不进 ICML 200M 主表；不作跨环境 SOTA 宣称；README §9 不撤销",
            "us_per_token 受 §24 共模负载影响，作为波动项单独登记",
        ])
    EVID.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print("=== 判定 ===", flush=True)
    print("  pooled", pv, "ultra", uv, flush=True)
    print("  byL", byL, "slope", slope, flush=True)
    print("  cost", out["cost"], "dmax", dmax, flush=True)
    print("  lm pooled", lm.get("pooled"), flush=True)
    print("checks", checks)
    print("verdict:", verdict, "wrote", EVID, flush=True)
    return 0


def _features_pk(codec, arm, win):
    st = arm.init()
    rs = []
    for t in win:
        r, st = arm.step(st, codec.E[t], codec)
        rs.append(r)
    return rs


if __name__ == "__main__":
    raise SystemExit(main())
