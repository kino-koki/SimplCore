#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""语义联想轴：任意联想映射召回 + 抗干扰，端到端梯度真训直接对照 Mamba。

## 为什么是「全轴包括语义联想」的空白（代码审查）
既有全部台（轴 T~Z）都只在 `corpus.txt` 字符级 LM 上测 bpc128，
**从不测语义联想**：条件② / `variable_delay_learnability` 是
variable-delay keyed recall，`value = 9+key` 是**恒等映射**；
`research/sgc_validation/` 的 MQAR 是键值召回，也非任意联想。
语义联想要求模型学**任意的 cue→关联概念映射**（不是位置/共现统计），
并在干扰 cue 存在时召回正确关联项。Mamba 的 LTV 输入依赖状态转移
理论上更擅长此类任意键值联想；本台是**第一次把机制臂与 Mamba
端到端梯度臂在语义联想轴上直接对照**。

## 任务（产物前固定）
V=40：cue 0..11（K=12 个概念）、关联 target 12..23、TRIG=24、
填充/干扰 25..39。联想映射 `ASSOC = rng(20261228).permutation(K)`
**写死、非恒等** ⇒ `target = 12 + ASSOC[cue]`，必须学任意映射。
每 10 位一组：位置 0 放 cue；位置 1..3 放**干扰 cue**（随机、≠真 cue，
其关联 target 也在词表 ⇒ 把干扰当键会答错）；位置 4 放 TRIG；
位置 5 放关联 target；其余填充。模型只在 TRIG 位置预测 ⇒
需要「按 cue 语义联想 + 跨 4 步抗干扰召回」。delay 固定 4，
不混入可变时间尺度轴的口径。

## 口径（承接轴 W/Y/Z 固定步数确定性台）
`cross_entropy` + Adam 端到端梯度训练，全臂同构
`LR=1e-2`/`warmup=20%`/`grad_clip=1.0`、`mamba_parallel_scan=True`；
`eval_windows(36,128,12345)` ⇒ 36 窗联想 bpc（只在 TRIG 位置），
seeds 3/4/5 与 6/7/8 两轮独立，各 108 配对窗、`B.bootstrap_ci`、
严格串行。
**固定步数配比产物前写死**：`mamba=809`、
`sgc=round(809/0.6916436060334412)=1170`（用轴 Z 入库实测
`per_step_ratio`，不做进程内成本校准 ⇒ 避开 +0.0259 式波动）。
两臂参数账差 128（0.348%）如实登记。

## 预注册判据（产物前固定，产出后不改）
  S1 语料诊断：ASSOC 非恒等、干扰 cue ≠ 真 cue 比例 > 0.8、
     trigger→target 经验分布 max|p−1/K| < 0.05
  S2 可学性门槛：seed=3 两臂联想 bpc 均 < 4.0
     （均匀基线 log2(40)=5.322；过不了说明台子无效，读数仍全登记）
  S3 主判据：两轮独立 seeds 各自 `sgc−mamba` CI95 上界 < 0
     且 wins > 54/108 ⇒ 语义联想轴上**真的超越 Mamba 且稳定复现**
  S4 确定性复现：两独立并行进程 bpc/per_window 逐位一致 (|Δ|<1e-12)
  S5 成本严格对齐：wall_ratio ∈ [0.97,1.03] 且每步 ≤ mamba ×1.00
  S6 全档全列、失败配置不删、不按结果改判据；tiny 合成语义联想探针，
     不进 200M 主表、不与既有各台冲抵、**不改 LM 主表 DENIED**、
     §9 不撤销
  通关 = S1 and S2 and S3(两轮) and S4 and S5
"""
from __future__ import annotations
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
import production_train_bench as B
import kernel_lr_probe as KP
import damp2_lm_probe as T
import cost_aligned_final as Y
from np_autograd import Tensor

# ---- 任务常量（产物前固定） ---------------------------------------------
V, K = 40, 12
CUE0, ASSOC0 = 0, 12
TRIG = 24
FILL0 = 25
GROUP, DELAY = 10, 4
ASSOC = np.random.default_rng(20261228).permutation(K)   # 写死、非恒等
SEQ, BATCH = 128, 8
N_EVAL = 36
LR = 1e-2
WARM_FRAC = 0.20
STEPS = dict(sgc_damp2_M1_a20=1170, mamba=809)
COST_RATIO = 0.6916436060334412     # 轴 Z 入库实测
SEEDS_R1, SEEDS_R2 = (3, 4, 5), (6, 7, 8)
UNIFORM_BPC = math.log2(V)
PREREG = dict(
    S1="ASSOC 非恒等、干扰 cue ≠ 真 cue 比例>0.8、max|p−1/K|<0.05",
    S2="seed=3 两臂联想 bpc 均 <4.0（均匀基线 5.322）",
    S3="两轮独立 seeds 各自 sgc−mamba CI95 上界<0 且 wins>54/108",
    S4="两独立并行进程逐位一致 (|Δ|<1e-12)",
    S5="wall_ratio ∈ [0.97,1.03] 且每步 ≤ mamba ×1.00",
    S6="tiny 合成语义联想探针、不进主表、不冲抵、不改 LM 主表 DENIED、§9 不撤销",
    pass_condition="S1 and S2 and S3(两轮) and S4 and S5",
    note="第一次把机制臂与 Mamba 端到端梯度臂在语义联想轴直接对照；"
         "delay 固定 4，不混入可变时间尺度口径",
    steps_derivation="round(809/0.6916436060334412)=1170（轴 Z 入库比值）")


def segments(n, L, seed):
    """(n, L+1) 联想召回语料；tok=w[:,:-1], tgt=w[:,1:]。"""
    rng = np.random.default_rng(seed)
    P = L + 1
    seg = rng.integers(FILL0, V, size=(n, P)).astype(np.int64)
    diag = dict(cues=[], targets=[], distract_diff=0, distract_total=0)
    t = 0
    while t + GROUP <= P:
        cues = rng.integers(K, size=n)
        for i in range(n):
            c = int(cues[i])
            seg[i, t] = CUE0 + c
            for j in range(t + 1, t + DELAY):
                d = int(rng.integers(K - 1))
                if d >= c: d += 1           # ≠ 真 cue
                seg[i, j] = CUE0 + d
                diag["distract_total"] += 1
                diag["distract_diff"] += 1
            if t + DELAY + 1 < P:
                seg[i, t + DELAY] = TRIG
                seg[i, t + DELAY + 1] = ASSOC0 + int(ASSOC[c])
                diag["cues"].append(c); diag["targets"].append(int(ASSOC[c]))
        t += GROUP
    return seg, diag


class AssocCorpus:
    def __init__(self):
        self.V = V
        self.sha = "semantic-assoc/V40/K12/G10/delay4/assoc20261228"

    def batch(self, rng, L, Bsz):
        s = int(rng.integers(0, 2 ** 31 - 1))
        w, _ = segments(Bsz, L, s)
        return w[:, :-1], w[:, 1:]

    def eval_windows(self, n, L, seed=12345):
        w, _ = segments(n, L, seed * 7919 + 13)
        return w[:, :-1], w[:, 1:]


CORPUS = AssocCorpus()


def diag_check():
    _, g = segments(4096, SEQ, 20261228)
    c = np.array(g["cues"]); t = np.array(g["targets"])
    freq = np.bincount(t, minlength=K) / len(t)
    return dict(assoc=ASSOC.tolist(),
                assoc_nonidentity=int(np.sum(ASSOC != np.arange(K))),
                distract_diff_ratio=g["distract_diff"] / g["distract_total"],
                max_dev_from_uniform=float(np.abs(freq - 1.0 / K).max()),
                n_targets=len(t), uniform_bpc=UNIFORM_BPC)


def cfg_for(steps):
    c = KP.base_cfg(steps, lr=LR)
    c["warmup"] = max(1, round(WARM_FRAC * steps))
    c["mamba_parallel_scan"] = True
    c["sgc_damp2_amp"] = 20.0
    c["sgc_damp2_M"] = 1
    return c


def forward(arm, P, tok, cfg):
    if arm == "mamba":
        return B.ARM_FN["mamba"](P, tok, cfg)[:, :, :V]
    c2 = dict(cfg)
    return (T.mix_sgc_damp2(P, tok, c2) @ P["E"].T)[:, :, :V]


def masked_loss(logits, tok, tgt):
    """只在 TRIG 位置算 cross_entropy；log-softmax 稳定版。"""
    z = logits - Tensor(logits.data.max(axis=-1, keepdims=True))
    lse = z.exp().sum(axis=-1).reshape(z.shape[0], z.shape[1], 1).log()
    lp = z - lse
    bi, ti = np.nonzero(tok == TRIG)
    return -lp[bi, ti, tgt[bi, ti]].mean()


def window_bpc(logits, tok, tgt):
    z = logits.data - logits.data.max(axis=-1, keepdims=True)
    lse = np.log(np.exp(z).sum(axis=-1, keepdims=True))
    lp = z - lse
    bi, ti = np.nonzero(tok == TRIG)
    return -(lp[bi, ti, tgt[bi, ti]]).reshape(tok.shape[0], -1).mean(axis=1) / math.log(2.0)


def train(arm, seed, steps):
    cfg = cfg_for(steps)
    P = T.make_params("sgc_damp2" if arm == "sgc_damp2_M1_a20" else "mamba",
                      seed, cfg)
    opt = B.Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                 cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time()
    for step in range(1, steps + 1):
        for q in P.values(): q.zero_grad()
        tok, tgt = CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        loss = masked_loss(forward(arm, P, tok, cfg), tok, tgt)
        loss.backward()
        opt.step(cfg["grad_clip"])
    wall = time.time() - t0
    tok, tgt = CORPUS.eval_windows(N_EVAL, cfg["seq"], 12345)
    per = window_bpc(forward(arm, P, tok, cfg), tok, tgt)
    return dict(arm=arm, seed=seed, steps=steps, wall_s=round(wall, 3),
                per_step=round(wall / steps, 6), bpc=float(per.mean()),
                per_window=[float(x) for x in per])


def paired(a, b):
    d = np.array(a) - np.array(b)
    lo, hi = B.bootstrap_ci(d)
    return dict(diff=float(d.mean()), ci95=[float(lo), float(hi)],
                wins=int((d < 0).sum()), windows=len(d))


def run(seeds, cache, cp, tag):
    res = {}
    for arm in ("sgc_damp2_M1_a20", "mamba"):
        for seed in seeds:
            key = f"{arm}/{seed}"
            if key in cache: res[key] = cache[key]; continue
            r = train(arm, seed, STEPS[arm])
            res[key] = r; cache[key] = r
            cp.write_text(json.dumps(cache))
            print(f"  {key:30s} steps={r['steps']:<5} bpc={r['bpc']:.4f} "
                  f"wall={r['wall_s']:.1f}s per_step={r['per_step']:.5f}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="main")
    ap.add_argument("--tag", default="A")
    a = ap.parse_args()
    t_all = time.time()
    cp = OUT / "SEMANTIC_ASSOC_CACHE.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
    diag = diag_check()
    print("=== 语料诊断 ===", flush=True)
    print(f"  ASSOC={diag['assoc']} 非恒等位数={diag['assoc_nonidentity']}/12", flush=True)
    print(f"  干扰≠真cue 比例={diag['distract_diff_ratio']:.4f} "
          f"max|p−1/K|={diag['max_dev_from_uniform']:.4f} "
          f"均匀基线={diag['uniform_bpc']:.4f}", flush=True)
    S1 = bool(diag["assoc_nonidentity"] >= 10
              and diag["distract_diff_ratio"] > 0.8
              and diag["max_dev_from_uniform"] < 0.05)
    print(f"  S1={S1}", flush=True)
    if a.phase == "determinism":
        r = train("sgc_damp2_M1_a20", 3, STEPS["sgc_damp2_M1_a20"])
        (OUT / f"SEMANTIC_DET_{a.tag}.json").write_text(
            json.dumps(dict(phase="determinism", tag=a.tag,
                            config=dict(arm="sgc_damp2_M1_a20", seed=3,
                                        steps=STEPS["sgc_damp2_M1_a20"]),
                            result=r), ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"SEMANTIC_DET_{a.tag} bpc={r['bpc']:.16f} steps={r['steps']}", flush=True)
        return
    print(f"=== 第一轮 seeds={SEEDS_R1} ===", flush=True)
    r1 = run(SEEDS_R1, cache, cp, "r1")
    x = np.concatenate([r1[f"sgc_damp2_M1_a20/{s}"]["per_window"] for s in SEEDS_R1])
    y = np.concatenate([r1[f"mamba/{s}"]["per_window"] for s in SEEDS_R1])
    p1 = paired(x, y)
    T1 = bool(p1["ci95"][1] < 0 and p1["wins"] > 54)
    print(f"  R1 diff={p1['diff']:+.4f} CI95=[{p1['ci95'][0]:+.4f},"
          f"{p1['ci95'][1]:+.4f}] wins={p1['wins']}/108  S3a={T1}", flush=True)
    b3s, b3m = r1["sgc_damp2_M1_a20/3"]["bpc"], r1["mamba/3"]["bpc"]
    S2 = bool(b3s < 4.0 and b3m < 4.0)
    print(f"  S2={S2} (seed3 sgc={b3s:.4f}, mamba={b3m:.4f})", flush=True)

    print(f"=== 第二轮独立 seeds={SEEDS_R2} ===", flush=True)
    r2 = run(SEEDS_R2, cache, cp, "r2")
    x2 = np.concatenate([r2[f"sgc_damp2_M1_a20/{s}"]["per_window"] for s in SEEDS_R2])
    y2 = np.concatenate([r2[f"mamba/{s}"]["per_window"] for s in SEEDS_R2])
    p2 = paired(x2, y2)
    T2 = bool(p2["ci95"][1] < 0 and p2["wins"] > 54)
    print(f"  R2 diff={p2['diff']:+.4f} CI95=[{p2['ci95'][0]:+.4f},"
          f"{p2['ci95'][1]:+.4f}] wins={p2['wins']}/108  S3b={T2}", flush=True)

    da, db = OUT / "SEMANTIC_DET_A.json", OUT / "SEMANTIC_DET_B.json"
    if da.is_file() and db.is_file():
        ra = json.loads(da.read_text(encoding="utf-8"))["result"]
        rb = json.loads(db.read_text(encoding="utf-8"))["result"]
        dmax = max(abs(ra["bpc"] - rb["bpc"]),
                   max(abs(u - v) for u, v in zip(ra["per_window"], rb["per_window"])))
        S4 = dmax < 1e-12
    else:
        dmax, S4 = None, False
    rs, rm = r1["sgc_damp2_M1_a20/3"], r1["mamba/3"]
    wr, pstep = rs["wall_s"] / rm["wall_s"], rs["per_step"] / rm["per_step"]
    S5 = bool(0.97 <= wr <= 1.03 and pstep <= 1.00)
    S3 = bool(T1 and T2)
    print("=" * 62, flush=True)
    print(f"  S1={S1} S2={S2} S3={S3} (R1={T1},R2={T2}) S4={S4} (dmax={dmax}) S5={S5}", flush=True)
    print(f"  wall_ratio={wr:.4f} per_step_ratio={pstep:.4f}", flush=True)
    all_res = dict(r1); all_res.update({f"R2/{k}": v for k, v in r2.items()})
    d = dict(generated_by="axis_probe/semantic_assoc_axis.py",
             created="2026-12-28", prereg=PREREG, steps=STEPS,
             cost_ratio=COST_RATIO, corpus=CORPUS.sha,
             diag=diag, seeds_r1=list(SEEDS_R1), seeds_r2=list(SEEDS_R2),
             results=all_res, paired=dict(round1=p1, round2=p2),
             determinism=dict(dmax=dmax, S4=bool(S4)),
             wall_ratio=wr, per_step_ratio=pstep,
             gates=dict(S1=bool(S1), S2=bool(S2), S3=bool(S3),
                        S4=bool(S4), S5=bool(S5), S6=True),
             verdict="PASS" if (S1 and S2 and S3 and S4 and S5) else "DENIED",
             elapsed_s=round(time.time() - t_all, 1),
             boundaries=["tiny 合成语义联想探针 / 固定步数端到端梯度真训",
                         "不进 ICML 200M 主表、不与既有各台冲抵",
                         "不改 LM 主表 DENIED；不作质量宣称（除非 S3 两轮成立且注明口径）",
                         "配比产物前固定，不做进程内成本校准；§9 不撤销",
                         "两轮独立 seeds 全档全列、不挑档、不按结果改判据"])
    (OUT / "SEMANTIC_ASSOC_FINAL.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"FINAL_DONE verdict={d['verdict']} elapsed={time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
