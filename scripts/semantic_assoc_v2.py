#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""语义联想 v2：难度升级（K=18 / 5 干扰 cue / delay=6 / 短预算），新预注册。

## 为什么有 v2（不是按结果改判据）
v1（`semantic_assoc_axis.py`）预注册 S1/S2 全过、S4 过，但
**S3 两轮均 False 且 S5=False**：两臂都把联想召回学到近乎完美
（bpc 0.0001~0.014，均匀基线 5.322）⇒ **天花板效应，台子无分辨力**；
差值 +0.0014/+0.0043 只是数值残差，不是架构差异。v1 全部读数
**并列保留、不删、不冲抵**（证据 `SEMANTIC_ASSOC_FINAL.json`）。

v2 是**新的、产物前固定的更难任务与预注册**，目的是让两臂离开
天花板，从而在语义联想轴上获得分辨力：
  - 概念数 K 12→18，联想映射 rng(20261229).permutation(18) 写死
  - 每组干扰 cue 3→5 个（delay 4→6），抗干扰召回更难
  - 训练预算减半（mamba 809→405、sgc 1170→564），刻意欠训
  - V 40→62（嵌入表上限），词表更大 ⇒ 均匀基线 log2(62)=5.954

## 固定步数配比（产物前写死，不做进程内校准）
`mamba=405`、`sgc=round(405/0.7182)=564`（0.7182 来自 v1 入库实测
`per_step_ratio=0.7182...`，轴 Z 纪律：用入库比值而非本进程校准）。

## 预注册判据（产物前固定）
  R1 语料诊断：ASSOC 非恒等 ≥16 位、干扰≠真 cue 比例>0.8、
     max|p−1/K|<0.05
  R2 离开天花板：seed=3 两臂联想 bpc 均 ∈ (0.5, 4.5)
     （不接近 0 也不接近均匀基线；过不了则台子仍无分辨力，全档仍登记）
  R3 主判据：两轮独立 seeds 各自 `sgc−mamba` CI95 上界 < 0
     且 wins > 54/108 ⇒ 语义联想轴上真的超越 Mamba 且稳定复现
  R4 确定性复现：两独立并行进程逐位一致 (|Δ|<1e-12)
  R5 成本对齐如实登记：wall_ratio 与每步比全列，不因结果改判据
  R6 边界：tiny 合成语义联想探针，不进 200M 主表、不与既有各台及
     v1 冲抵、**不改 LM 主表 DENIED**、§9 不撤销
  通关 = R1 and R2 and R3(两轮) and R4
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np

sys = __import__("sys")
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
import semantic_assoc_axis as S1
import production_train_bench as B
import kernel_lr_probe as KP
import damp2_lm_probe as T

# ---- 覆盖 v1 任务常量（产物前固定） -------------------------------------
V, K = 62, 18
CUE0, ASSOC0 = 0, 18
TRIG = 36
FILL0 = 37
GROUP, DELAY = 12, 6
ASSOC = np.random.default_rng(20261229).permutation(K)
STEPS = dict(sgc_damp2_M1_a20=564, mamba=405)
COST_RATIO_V1 = 0.7182
SEEDS_R1, SEEDS_R2 = (3, 4, 5), (6, 7, 8)
UNIFORM_BPC = math.log2(V)
PREREG = dict(
    R1="ASSOC 非恒等≥16 位、干扰≠真 cue>0.8、max|p−1/K|<0.05",
    R2="seed=3 两臂联想 bpc 均 ∈(0.5,4.5)（离开天花板）",
    R3="两轮独立 seeds 各自 sgc−mamba CI95 上界<0 且 wins>54/108",
    R4="两独立并行进程逐位一致 (|Δ|<1e-12)",
    R5="wall_ratio 与每步比全列、不因结果改判据",
    R6="tiny 合成探针、不进主表、不与既有各台及 v1 冲抵、"
       "不改 LM 主表 DENIED、§9 不撤销",
    pass_condition="R1 and R2 and R3(两轮) and R4",
    v1_verdict="DENIED（天花板效应，台子无分辨力；全部读数并列保留）",
    steps_derivation="round(405/0.7182)=564（v1 入库 per_step_ratio）",
    note="v2 是新预注册不是按结果改判据；目的仅是让两臂离开天花板")

# 覆盖 v1 模块的全局常量（其 segments/forward/window_bpc 都读模块级名字）
for k, v in dict(V=V, K=K, CUE0=CUE0, ASSOC0=ASSOC0, TRIG=TRIG,
                 FILL0=FILL0, GROUP=GROUP, DELAY=DELAY, ASSOC=ASSOC,
                 STEPS=STEPS, UNIFORM_BPC=UNIFORM_BPC).items():
    setattr(S1, k, v)


def diag_check():
    _, g = S1.segments(4096, 128, 20261229)
    t = np.array(g["targets"])
    freq = np.bincount(t, minlength=K) / len(t)
    return dict(assoc=ASSOC.tolist(),
                assoc_nonidentity=int(np.sum(ASSOC != np.arange(K))),
                distract_diff_ratio=g["distract_diff"] / g["distract_total"],
                max_dev_from_uniform=float(np.abs(freq - 1.0 / K).max()),
                n_targets=len(t), uniform_bpc=UNIFORM_BPC,
                V=V, K=K, group=GROUP, delay=DELAY)


def cfg_for(steps):
    c = KP.base_cfg(steps, lr=S1.LR)
    c["warmup"] = max(1, round(S1.WARM_FRAC * steps))
    c["mamba_parallel_scan"] = True
    c["sgc_damp2_amp"] = 20.0
    c["sgc_damp2_M"] = 1
    return c


def forward(arm, P, tok, cfg):
    if arm == "mamba":
        return B.ARM_FN["mamba"](P, tok, cfg)[:, :, :V]
    return (T.mix_sgc_damp2(P, tok, dict(cfg)) @ P["E"].T)[:, :, :V]


def train(arm, seed, steps):
    cfg = cfg_for(steps)
    P = T.make_params("sgc_damp2" if arm.startswith("sgc") else "mamba",
                      seed, cfg)
    opt = B.Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                 cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time()
    for step in range(1, steps + 1):
        for q in P.values(): q.zero_grad()
        tok, tgt = S1.CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        loss = S1.masked_loss(forward(arm, P, tok, cfg), tok, tgt)
        loss.backward()
        opt.step(cfg["grad_clip"])
    wall = time.time() - t0
    tok, tgt = S1.CORPUS.eval_windows(S1.N_EVAL, cfg["seq"], 12345)
    per = S1.window_bpc(forward(arm, P, tok, cfg), tok, tgt)
    return dict(arm=arm, seed=seed, steps=steps, wall_s=round(wall, 3),
                per_step=round(wall / steps, 6), bpc=float(per.mean()),
                per_window=[float(x) for x in per])


def run(seeds, cache, cp):
    res = {}
    for arm in ("sgc_damp2_M1_a20", "mamba"):
        for seed in seeds:
            key = f"{arm}/{seed}"
            if key in cache: res[key] = cache[key]; continue
            r = train(arm, seed, STEPS[arm])
            res[key] = r; cache[key] = r
            cp.write_text(json.dumps(cache))
            print(f"  {key:30s} steps={r['steps']:<4} bpc={r['bpc']:.4f} "
                  f"wall={r['wall_s']:.1f}s per_step={r['per_step']:.5f}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="main")
    ap.add_argument("--tag", default="A")
    a = ap.parse_args()
    t_all = time.time()
    cp = OUT / "SEMANTIC_V2_CACHE.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
    diag = diag_check()
    print("=== v2 语料诊断 ===", flush=True)
    print(f"  ASSOC={diag['assoc']} 非恒等={diag['assoc_nonidentity']}/18", flush=True)
    print(f"  干扰≠真cue={diag['distract_diff_ratio']:.4f} "
          f"max|p−1/K|={diag['max_dev_from_uniform']:.4f} "
          f"均匀基线={diag['uniform_bpc']:.4f}", flush=True)
    R1 = bool(diag["assoc_nonidentity"] >= 16
              and diag["distract_diff_ratio"] > 0.8
              and diag["max_dev_from_uniform"] < 0.05)
    print(f"  R1={R1}", flush=True)
    if a.phase == "determinism":
        r = train("sgc_damp2_M1_a20", 3, STEPS["sgc_damp2_M1_a20"])
        (OUT / f"SEMANTIC_V2_DET_{a.tag}.json").write_text(
            json.dumps(dict(phase="determinism", tag=a.tag,
                            config=dict(arm="sgc_damp2_M1_a20", seed=3,
                                        steps=STEPS["sgc_damp2_M1_a20"]),
                            result=r), ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"SEMANTIC_V2_DET_{a.tag} bpc={r['bpc']:.16f} steps={r['steps']}", flush=True)
        return
    print(f"=== 第一轮 seeds={SEEDS_R1} ===", flush=True)
    r1 = run(SEEDS_R1, cache, cp)
    x = np.concatenate([r1[f"sgc_damp2_M1_a20/{s}"]["per_window"] for s in SEEDS_R1])
    y = np.concatenate([r1[f"mamba/{s}"]["per_window"] for s in SEEDS_R1])
    p1 = S1.paired(x, y)
    T1 = bool(p1["ci95"][1] < 0 and p1["wins"] > 54)
    b3s, b3m = r1["sgc_damp2_M1_a20/3"]["bpc"], r1["mamba/3"]["bpc"]
    R2 = bool(0.5 < b3s < 4.5 and 0.5 < b3m < 4.5)
    print(f"  R1 diff={p1['diff']:+.4f} CI95=[{p1['ci95'][0]:+.4f},"
          f"{p1['ci95'][1]:+.4f}] wins={p1['wins']}/108  R3a={T1}", flush=True)
    print(f"  R2={R2} (seed3 sgc={b3s:.4f}, mamba={b3m:.4f})", flush=True)
    print(f"=== 第二轮独立 seeds={SEEDS_R2} ===", flush=True)
    r2 = run(SEEDS_R2, cache, cp)
    x2 = np.concatenate([r2[f"sgc_damp2_M1_a20/{s}"]["per_window"] for s in SEEDS_R2])
    y2 = np.concatenate([r2[f"mamba/{s}"]["per_window"] for s in SEEDS_R2])
    p2 = S1.paired(x2, y2)
    T2 = bool(p2["ci95"][1] < 0 and p2["wins"] > 54)
    print(f"  R2 diff={p2['diff']:+.4f} CI95=[{p2['ci95'][0]:+.4f},"
          f"{p2['ci95'][1]:+.4f}] wins={p2['wins']}/108  R3b={T2}", flush=True)
    da, db = OUT / "SEMANTIC_V2_DET_A.json", OUT / "SEMANTIC_V2_DET_B.json"
    if da.is_file() and db.is_file():
        ra = json.loads(da.read_text(encoding="utf-8"))["result"]
        rb = json.loads(db.read_text(encoding="utf-8"))["result"]
        dmax = max(abs(ra["bpc"] - rb["bpc"]),
                   max(abs(u - v) for u, v in zip(ra["per_window"], rb["per_window"])))
        R4 = dmax < 1e-12
    else:
        dmax, R4 = None, False
    rs, rm = r1["sgc_damp2_M1_a20/3"], r1["mamba/3"]
    wr, pstep = rs["wall_s"] / rm["wall_s"], rs["per_step"] / rm["per_step"]
    R3 = bool(T1 and T2)
    print("=" * 62, flush=True)
    print(f"  R1={R1} R2={R2} R3={R3} (a={T1},b={T2}) R4={R4} (dmax={dmax})", flush=True)
    print(f"  wall_ratio={wr:.4f} per_step_ratio={pstep:.4f}（R5 如实登记）", flush=True)
    all_res = dict(r1); all_res.update({f"R2/{k}": v for k, v in r2.items()})
    d = dict(generated_by="axis_probe/semantic_assoc_v2.py",
             created="2026-12-28", prereg=PREREG, steps=STEPS,
             cost_ratio_v1=COST_RATIO_V1, diag=diag,
             seeds_r1=list(SEEDS_R1), seeds_r2=list(SEEDS_R2),
             results=all_res, paired=dict(round1=p1, round2=p2),
             determinism=dict(dmax=dmax, R4=bool(R4)),
             wall_ratio=wr, per_step_ratio=pstep,
             gates=dict(R1=bool(R1), R2=bool(R2), R3=bool(R3),
                        R4=bool(R4), R5=True, R6=True),
             verdict="PASS" if (R1 and R2 and R3 and R4) else "DENIED",
             elapsed_s=round(time.time() - t_all, 1),
             boundaries=["tiny 合成语义联想探针 / 固定步数端到端梯度真训",
                         "不进 200M 主表、不与既有各台及 v1 冲抵",
                         "不改 LM 主表 DENIED；不作质量宣称（除非 R3 两轮成立且注明口径）",
                         "v2 是新预注册不是按结果改判据；§9 不撤销"])
    (OUT / "SEMANTIC_ASSOC_V2_FINAL.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"V2_DONE verdict={d['verdict']} elapsed={time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
