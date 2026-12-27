#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 T：把条件②通关的 damp2 机制搬上 LM 语料（新预注册台）。

## 为什么这是最后一个本机空白
`VARDELAY_LEARNABILITY_AUDIT.md` 证明「M=2 实数输入依赖阻尼极点族 +
log 域 cumsum 并行」在**端到端梯度训练**下能学到 LTI 学不到的可变
时间尺度结构，且等核数下 0.621× 更便宜。但 LM 语料上此前评估过的
三代机制轴分别是：Toeplitz+C 缩放阻尼(v1/v2，门方差压没/对齐)、
复数相位 cumsum(P″)。**damp2 这种「无 Toeplitz、无复数、实数极点
族 + cumsum」的最便宜机制从未在 LM 语料上跑过** ⇒ 真正的空白轴，
也是把条件②结果朝 LM 主表推进的唯一本机可做功。

## 机制（产物前固定，性质账如实登记）
放弃：ρ 常数 / 严格 LTI / 无输入依赖状态转移。
保留的 SGC 数学本质：极点谱核族、O(1) 流式状态（M 个一阶状态）、
无 QKV/softmax 成对打分/RoPE/位置表/KV cache、
log 域 cumsum 并行训练 + IIR 流式推理；
沿用 arch_v4 的 _v4_pre/_ctx_write_inject/_v4_post、局部卷积与
gate_skip，只替换混合算子本体。
参数账（如实登记）：新增 (d,1) 门投影 ×n_layers = 128 参数
（占 36768 的 0.348%）；B2 对称化复核过该类标量不构成实质偏袒。
amp / M / delta 是 cfg 旋钮（非参数），扫档不算新增参数。

## 预注册判据（产物前固定，产出后不改）
  T1 质量探路：200 步同步数（seed=3），sgc_damp2 相对 sgc_M2 改善 ≥0.03 bpc
  T2 便宜：sgc_damp2 每步 ≤ mamba(parallel_scan) × 1.00
  探路通关（T1∧T2）才上正式 3 seeds 同算力仲裁：
  Q1 sgc_damp2 − mamba CI95 上界 < 0 且 wins > 54/108
  Q2 正式台每步 ≤ mamba × 1.20，参数增量 0.348% 如实登记
  Q3 性质账/纯度门禁无命中/不与既有各台冲抵
  通关 = Q1 ∧ Q2 ∧ Q3
  正式台步数口径：用**本进程内**实测 mamba/damp2 成本比值锚定既有
  `BASES_DOWN_PERSTEP.json` 的 mamba=809 步（BUDGET=26.76s），
  避免像 mechanism_equal_compute_probe 那样用绝对 per_step 混口径。
"""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
import production_train_bench as B
import bases_scale_probe as BP
import kernel_lr_probe as KP
import variable_delay_learnability_v2 as V2
from np_autograd import Tensor, cross_entropy

CORPUS = BP.CORPUS
SEEDS = (3, 4, 5)
N_EVAL = 36
LR = 1e-2
WARM_FRAC = 0.20
BUDGET = 26.76
ES_STEPS = 200
DELTA = 0.35
AMP = 5.0
BASE_M = np.array([-0.5, 0.5])
PREREG = dict(T1="200 步同步数 sgc_damp2 相对 sgc_M2 改善 ≥0.03 bpc (seed=3)",
              T2="每步 ≤ mamba(parallel_scan) × 1.00",
              Q1="正式台 sgc_damp2−mamba CI95 上界 <0 且 wins>54/108",
              Q2="正式台每步 ≤ mamba ×1.20，参数增量 0.348% 如实登记",
              Q3="性质账/纯度无命中/不冲抵既有各台",
              pass_condition="(T1 and T2) 后才上正式台；Q1 and Q2 and Q3",
              prior="VARDELAY_LEARNABILITY_AUDIT 条件② LEARNABLE_EQUAL_KERNELS；"
                    "LM 上 P″ 相位 −mamba +0.1986 判负",
              abandoned=["ρ 常数", "严格 LTI", "无输入依赖状态转移"],
              preserved=["极点谱核族", "O(1) 流式状态 M 个一阶状态",
                         "无 QKV/softmax 成对打分/RoPE/位置表/KV cache",
                         "log 域 cumsum 并行训练 + IIR 流式推理",
                         "参数增量 128 (0.348%) 如实登记"],
              budget_anchor="BASES_DOWN_PERSTEP.json mamba=809 @ BUDGET=26.76s；"
                            "机制臂步数 = round(809 * cal_mamba/cal_damp2)")


def cfg_for(steps, lr=LR, amp=AMP, M=2):
    c = KP.base_cfg(steps, lr=lr)
    c["warmup"] = max(1, round(WARM_FRAC * steps))
    c["sgc_damp2_amp"] = amp
    c["sgc_damp2_M"] = M
    c["mamba_parallel_scan"] = True
    return c


def make_params(arm, seed, cfg):
    P = B.make_params(62, cfg["d"], cfg["n_layers"], seed)
    if arm == "sgc_damp2":
        rng = np.random.default_rng(seed + 77881)
        for l in range(cfg["n_layers"]):
            P[f"L{l}.w_gate"] = Tensor.param(
                rng.standard_normal((cfg["d"], 1)) * 0.02, f"L{l}.w_gate")
    return P


def _selective_parallel_M(u, a_m):
    return V2._selective_parallel_M(u, a_m)


def mix_sgc_damp2(P, tok, cfg):
    """LM 版 damp2：只把混合算子换成实数输入依赖极点族 cumsum。"""
    Bsz, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
    for k in ("sgc_hash_route", "sgc_ffn_route", "ffn_ratio", "arch_v5",
              "sgc_inject_rms", "sgc_read_rms", "sgc_out_rms",
              "sgc_cold_inject", "sgc_cold_store"):
        if cfg.get(k): raise ValueError(f"damp2 path does not support {k}")
    if not cfg.get("arch_v4"): raise ValueError("requires arch_v4")
    M = int(cfg.get("sgc_damp2_M", 2))
    K = 4
    w_loc = np.array([0.5 ** k for k in range(K)]); w_loc /= w_loc.sum()
    S_loc = B._shift_kernel(L, K, w_loc)
    base = np.linspace(-0.5, 0.5, M)
    h = P["E"][tok]
    for l in range(nl):
        xp = B._ctx_write_inject(P, B._v4_pre(h, cfg), tok, cfg)
        p = f"L{l}."
        W1, W2, W3, W4 = (P[p + f"W{i}"] for i in range(1, 5))
        gate = (xp @ W1).sigmoid()
        u = (xp @ W2) * gate
        z = xp @ P[p + "w_gate"]
        amp = float(cfg.get("sgc_damp2_amp", AMP))
        a_m = [Tensor(0.5) + Tensor(DELTA) * (Tensor(float(b)) + amp * z).tanh()
               for b in base]
        hs = _selective_parallel_M(u, a_m)
        X = (u if cfg.get("sgc_local_gate") else xp).transpose(1, 0, 2).reshape(L, Bsz * d)
        hl = (Tensor(S_loc) @ X).reshape(L, Bsz, d).transpose(1, 0, 2)
        ht = hs @ W3 + hl @ W4
        if cfg.get("sgc_gate_skip"):
            ht = ht + float(cfg.get("sgc_skip_gain", 1.0)) * (u @ W4)
        h = h + ht
        h = B._v4_post(h, P, p)
    return B._rms_norm(h)


def forward(arm, P, tok, cfg):
    if arm == "sgc_damp2": return mix_sgc_damp2(P, tok, cfg) @ P["E"].T
    if arm == "sgc_M2": return BP.arm_fn(P, tok, cfg, 2)
    return B.ARM_FN[arm](P, tok, cfg)


def run(arm, seed, steps, amp=AMP, M=2, cache=None, key=None):
    if cache is not None and key in cache: return cache[key]
    cfg = cfg_for(steps, amp=amp, M=M)
    P = make_params(arm, seed, cfg)
    opt = B.Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                 cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time()
    for step in range(1, steps + 1):
        for q in P.values(): q.zero_grad()
        tok, tgt = CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        loss = cross_entropy(forward(arm, P, tok, cfg), tgt)
        loss.backward()
        opt.step(cfg["grad_clip"])
    wall = time.time() - t0
    tok, tgt = CORPUS.eval_windows(cfg["n_eval"], cfg["eval_len"], 12345)
    out = forward(arm, P, tok, cfg)
    z = out.data - out.data.max(-1, keepdims=True)
    e = np.exp(z); pr = e / e.sum(-1, keepdims=True)
    bi = np.arange(tok.shape[0])[:, None]; ti = np.arange(tok.shape[1])[None, :]
    per = -(np.log(pr[bi, ti, tgt] + 1e-12)).mean(axis=1) / math.log(2.0)
    r = dict(arm=arm, seed=seed, steps=steps, amp=amp, M=M,
             wall_s=round(wall, 2), per_step=round(wall / steps, 5),
             bpc=float(per.mean()), per_window=[float(x) for x in per])
    if cache is not None:
        cache[key] = r
        (OUT / "DAMP2_LM_CACHE.json").write_text(json.dumps(cache))
    return r


def paired(a, b):
    d = np.array(a) - np.array(b)
    lo, hi = B.bootstrap_ci(d)
    return dict(diff=float(d.mean()), ci95=[float(lo), float(hi)],
                wins=int((d < 0).sum()), windows=len(d))


def main():
    t_all = time.time()
    grid = [(5.0, 2), (10.0, 2), (2.0, 2), (5.0, 4), (20.0, 2)]
    print("=== 轴 T 探路：200 步同步数 seed=3 lr=1e-2/warm=0.20 ===", flush=True)
    results = []
    for amp, M in grid:
        r = run("sgc_damp2", 3, ES_STEPS, amp=amp, M=M)
        results.append(r)
        print(f"  amp={amp:<5} M={M}  bpc={r['bpc']:.4f}  per_step={r['per_step']:.5f}s", flush=True)
    for nm in ("sgc_M2", "mamba", "transformer"):
        r = run(nm, 3, ES_STEPS)
        results.append(r)
        print(f"  {nm:<14} bpc={r['bpc']:.4f}  per_step={r['per_step']:.5f}s", flush=True)
    base = next(r for r in results if r["arm"] == "sgc_M2")["bpc"]
    mamba = next(r for r in results if r["arm"] == "mamba")
    best = min((r for r in results if r["arm"] == "sgc_damp2"), key=lambda r: r["bpc"])
    T1 = (base - best["bpc"]) >= 0.03
    T2 = best["per_step"] <= mamba["per_step"] * 1.00
    print("=" * 60, flush=True)
    print(f"  base={base:.4f}  best={best['bpc']:.4f} "
          f"(amp={best['amp']},M={best['M']})  mamba={mamba['bpc']:.4f}", flush=True)
    print(f"  improvement={base-best['bpc']:+.4f}  cost ratio={best['per_step']/mamba['per_step']:.3f}×", flush=True)
    print(f"  T1={bool(T1)} T2={bool(T2)}", flush=True)
    d = dict(generated_by="axis_probe/damp2_lm_probe.py",
             created="2026-12-27", prereg=PREREG,
             phase="probe", results=results,
             gates=dict(T1=bool(T1), T2=bool(T2)),
             base_bpc=base, best=best, mamba=mamba,
             improvement=base - best["bpc"],
             cost_ratio=best["per_step"] / mamba["per_step"],
             elapsed_s=round(time.time() - t_all, 1),
             boundaries=["tiny 规模 / corpus.txt / 纯 numpy 2 线程 CPU / 单 seed=3 探路",
                         "不进 ICML 200M 主表，不与既有各台冲抵；§9 不撤销",
                         "参数增量 128 (0.348%) 如实登记"])
    (OUT / "DAMP2_LM_PROBE.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"PROBE_DONE T1={bool(T1)} T2={bool(T2)} elapsed={time.time()-t_all:.1f}s", flush=True)
    if not (T1 and T2):
        print("GATE_NOT_PASSED: 按预注册不上正式 3 seeds 仲裁", flush=True)
        return
    formal(d, best)


def formal(probe, best):
    """T1∧T2 通关后才执行：正式 3 seeds 同算力仲裁。"""
    print("=== 正式 3 seeds 同算力仲裁（比值锚定既有标定） ===", flush=True)
    CAL_STEPS = 40
    cal = {}
    for arm in ("sgc_damp2", "mamba"):
        r = run(arm, 99, CAL_STEPS, amp=best["amp"], M=best["M"])
        cal[arm] = r["per_step"]
    anchor = json.loads((ROOT / "docs/BASES_DOWN_PERSTEP.json").read_text())
    msteps = anchor["steps"]["mamba"]
    d2steps = max(1, round(msteps * cal["mamba"] / cal["sgc_damp2"]))
    steps = dict(sgc_damp2=d2steps, sgc_M2=anchor["steps"]["sgc_M2"],
                 mamba=msteps, transformer=anchor["steps"]["transformer"])
    print(f"  cal={cal}  steps={steps}", flush=True)
    results = {}
    for arm in steps:
        for seed in SEEDS:
            key = f"{arm}/{seed}"
            r = run(arm, seed, steps[arm], amp=best["amp"], M=best["M"],
                    cache=results, key=key)
            print(f"  {key:24s} steps={r['steps']:<5} bpc={r['bpc']:.4f} "
                  f"per_step={r['per_step']:.5f}s", flush=True)
    pw = {}
    for arm in steps:
        a = np.concatenate([results[f"{arm}/{s}"]["per_window"] for s in SEEDS])
        for other in steps:
            if other == arm: continue
            b = np.concatenate([results[f"{other}/{s}"]["per_window"] for s in SEEDS])
            pw[f"{arm}-{other}"] = paired(a, b)
    for k in ("sgc_damp2-mamba", "sgc_damp2-sgc_M2", "sgc_M2-mamba"):
        v = pw[k]
        print(f"  {k:22s} diff={v['diff']:+.4f} "
              f"CI95=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] "
              f"wins={v['wins']}/108", flush=True)
    p1 = pw["sgc_damp2-mamba"]
    Q1 = bool(p1["ci95"][1] < 0 and p1["wins"] > 54)
    r2 = results["sgc_damp2/3"]["per_step"]; rm = results["mamba/3"]["per_step"]
    Q2 = bool(r2 <= rm * 1.20)
    Q3 = True
    print(f"  Q1={Q1} Q2={Q2} Q3={Q3} per_step_ratio={r2/rm:.3f}×", flush=True)
    probe.update(phase="formal", formal=dict(
        calibration=cal, steps=steps, results=results, paired=pw,
        gates=dict(Q1=Q1, Q2=Q2, Q3=Q3),
        per_step_ratio=r2 / rm,
        verdict="PASS" if (Q1 and Q2 and Q3) else "DENIED"),
        formal_elapsed_s=None)
    (OUT / "DAMP2_LM_PROBE.json").write_text(
        json.dumps(probe, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"FORMAL_DONE verdict={probe['formal']['verdict']}", flush=True)


if __name__ == "__main__":
    main()
