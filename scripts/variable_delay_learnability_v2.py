#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""条件②可学性诊断 v2：修复实现缺陷 + 等核数对照（新预注册，与 v1 不冲抵）。

## v1 结果登记（不删、不冲抵）
`VARDELAY_LEARNABILITY.json`：L1/L2/L3 全 True、`damp` 通关
（equal_budget damp−lti **+0.3648** CI95 [+0.2796,+0.4519] 63/108），
且 damp 每步 0.00937s vs lti 0.03426s（0.273×）。
**但 v1 有两处必须修正的口径/实现问题**：
  ① `equal_budget/phase/5` 数值发散（acc=0.0000，RuntimeWarning
     `divide by zero in log`）。根因是 `masked_loss` 用
     `softmax().log()` 而非 log-softmax：训练后期 logits 幅度变大，
     `np.exp(z)` 下溢为 0 ⇒ `log(0)=-inf` ⇒ NaN。属诊断台实现缺陷，
     非 core autograd 缺陷（core 已在 `COMPLEX_GRAD_FIX_AUDIT` 验证）。
  ② `damp` 用**单个实数极点**，`lti`/`phase` 用 **M=2 复数极点**
     ⇒ 核数/状态维不等，"更便宜"里含核数差异，不能直接归因机制。

## v2 预注册（产物前固定）
  W1 修复：log-softmax 版 masked_loss 在 v1 发散配置上无 NaN
  W2 等核数：`damp2`（M=2 实数极点，与 lti/phase 状态维可比）
     相对 lti 的配对准确率差 CI95 下界 > 0 且 wins > 54/108
  W3 等核数便宜：damp2 每步 ≤ lti × 1.20
  W4 边界：诊断台、不进 200M 主表、不与既有各台/与 v1 冲抵、
     不产生质量宣称；§9 不撤销
  W5 两表全列、失败配置全登记、v1 读数并列保留
  通关 = W1 and W2 and W3 and W4 and W5（**仅可学性诊断**）
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
import variable_delay_learnability as V
import production_train_bench as B
from np_autograd import Tensor

PREREG = dict(W1="log-softmax 修复后 v1 发散配置无 NaN",
              W2="等核数 damp2−lti CI95 下界>0 且 wins>54/108",
              W3="damp2 每步 ≤ lti × 1.20",
              W4="诊断台、不进主表、不冲抵、不作质量宣称",
              W5="两表全列、失败配置全登记、v1 读数并列保留",
              pass_condition="W1 and W2 and W3 and W4 and W5（仅可学性诊断）",
              v1_verdict="LEARNABLE (damp)，但核数不等 + 1 配置数值发散 ⇒ "
                         "读数并列保留，v2 是新预注册不是按结果改判据")

BASE_M = np.array([-0.5, 0.5])       # M=2 实数极点基准，与 lti/phase 的 M=2 对称


def masked_loss_stable(logits, tok, tgt):
    """log-softmax：z − logsumexp(z)，避免 softmax().log() 下溢。"""
    z = logits - Tensor(logits.data.max(axis=-1, keepdims=True))   # 常数减项
    lse = z.exp().sum(axis=-1).reshape(z.shape[0], z.shape[1], 1).log()
    lp = z - lse
    bi, ti = np.nonzero(tok == V.TRIG)
    return -lp[bi, ti, tgt[bi, ti]].mean()


def _selective_parallel_M(u, a_m):
    """M 个实数输入依赖极点族；a_m 列表各 (B,L,1) Tensor。

    与 `_pole_parallel` 的 M=2 复数极点状态维可比（M 个一阶状态）。
    """
    Bsz, L, dd = u.shape
    tri = Tensor(np.tril(np.ones((L, L))))
    U = u
    out = None
    for a in a_m:
        Lam = (tri @ a.log()).exp().reshape(Bsz, L, 1)
        S = tri @ (U / Lam)
        z = (Lam * S).real()
        out = z if out is None else out + z
    return out * (1.0 / len(a_m))


def forward_v2(arm, P, tok):
    Bsz, L = tok.shape
    xp = P["E"][tok]
    u = (xp @ P["W2"]) * (xp @ P["W1"]).sigmoid()
    z = xp @ P["w_gate"]
    if arm == "lti":
        theta_t = Tensor(0.0) * z
        h = V._pole_parallel(u, theta_t, V.RHO, V.PHASE, V.COEF)
    elif arm == "phase":
        theta_t = Tensor(V.DELTA_TH) * (V.AMP_PHASE * z).tanh()
        h = V._pole_parallel(u, theta_t, V.RHO, V.PHASE, V.COEF)
    elif arm == "damp":
        a_t = Tensor(0.5) + Tensor(V.DELTA_A) * (V.AMP_DAMP * z).tanh()
        h = V._selective_parallel(u, a_t)
    elif arm == "damp2":
        a_m = [Tensor(0.5) + Tensor(V.DELTA_A)
               * (Tensor(float(b)) + V.AMP_DAMP * z).tanh() for b in BASE_M]
        h = _selective_parallel_M(u, a_m)
    else:
        raise ValueError(arm)
    out = h @ P["W3"] + xp @ P["W4"]
    return out @ P["E"].T


# 覆盖 v1 模块全局（train 引用的是模块级名字）
V.masked_loss = masked_loss_stable
V.forward = forward_v2
ARMS = ("lti", "phase", "damp", "damp2")


def main():
    t_all = time.time()
    diag = V.corpus_diagnosis()
    print(f"=== L1/W1 语料诊断：L1={diag['L1']} ===", flush=True)
    # W1：v1 发散配置（equal_budget/phase/5, steps=1269, seed=5）用修复版跑通
    w1 = V.train("phase", 5, 1269)
    W1 = np.isfinite(w1["acc"]) and all(np.isfinite(x) for x in w1["per_window"])
    print(f"  W1 修复配置 equal_budget/phase/5 acc={w1['acc']:.4f} "
          f"finite={W1} wall={w1['wall_s']:.2f}s", flush=True)
    print("=== 进程内成本校准（30 步 × 4 臂） ===", flush=True)
    cal = {}
    for arm in ARMS:
        r = V.train(arm, 99, 30)
        cal[arm] = r["per_step"]
        print(f"  {arm:<8} per_step={r['per_step']:.5f}s", flush=True)
    steps = {a: max(1, round(V.BUDGET / cal[a])) for a in cal}
    print("=== 同算力步数 ===", steps, flush=True)
    tables = dict(equal_budget=steps,
                  equal_steps={a: V.ES_STEPS for a in cal})
    results = {"W1_fix_config": w1}
    for tname, smap in tables.items():
        for arm in cal:
            for seed in V.SEEDS:
                key = f"{tname}/{arm}/{seed}"
                r = V.train(arm, seed, smap[arm])
                results[key] = r
                print(f"  {key:34s} steps={r['steps']:<5} acc={r['acc']:.4f} "
                      f"wall={r['wall_s']:.2f}s", flush=True)
                (OUT / "VARDELAY_V2_CACHE.json").write_text(json.dumps(results))
    pw = {}
    for tname in tables:
        pw[tname] = {}
        for arm in cal:
            a = np.concatenate([results[f"{tname}/{arm}/{s}"]["per_window"]
                                for s in V.SEEDS])
            for other in cal:
                if other == arm: continue
                b = np.concatenate([results[f"{tname}/{other}/{s}"]["per_window"]
                                    for s in V.SEEDS])
                pw[tname][f"{arm}-{other}"] = V.paired(a, b)
    print("=== 配对准确率差（正=前者胜） ===", flush=True)
    for tname in tables:
        for k in ("damp2-lti", "damp2-phase", "damp-lti", "phase-lti"):
            v = pw[tname][k]
            print(f"  {tname:14s} {k:14s} diff={v['diff']:+.4f} "
                  f"CI95=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] "
                  f"wins={v['wins']}/108", flush=True)
    v = pw["equal_budget"]["damp2-lti"]
    W2 = bool(v["ci95"][0] > 0 and v["wins"] > 54)
    r_d = results["equal_budget/damp2/3"]["per_step"]
    r_l = results["equal_budget/lti/3"]["per_step"]
    W3 = bool(r_d <= r_l * 1.20)
    W5 = all(np.isfinite(results[k]["acc"]) for k in results if k != "W1_fix_config")
    print("=" * 60, flush=True)
    print(f"  W1={W1} W2={W2} W3={W3} W4=True W5={W5} "
          f"damp2/lti per_step={r_d/r_l:.3f}×", flush=True)
    verdict = "LEARNABLE_EQUAL_KERNELS" if (W1 and W2 and W3 and W5) \
              else "NOT_CONFIRMED_EQUAL_KERNELS"
    d = dict(generated_by="axis_probe/variable_delay_learnability_v2.py",
             created="2026-12-27", prereg=PREREG,
             fix=dict(root_cause="masked_loss 用 softmax().log()，训练后期 "
                                 "np.exp(z) 下溢为 0 ⇒ log(0)=-inf ⇒ NaN",
                      change="改为 log-softmax z − logsumexp(z)",
                      w1_config=dict(arm="phase", seed=5, steps=1269),
                      w1_result=w1),
             equal_kernel_ledger=dict(
                 lti="M=2 复数极点 ρ_m e^{iθ_m}（固定）",
                 phase="M=2 复数极点（输入依赖相位）",
                 damp="M=1 实数极点（v1 单极点，核数不等）",
                 damp2="M=2 实数极点（输入依赖阻尼，与 lti/phase 状态维可比）",
                 base_m=BASE_M.tolist()),
             corpus_diagnosis=diag, calibration=cal, steps=steps,
             tables=tables, results=results, paired=pw,
             gates=dict(W1=bool(W1), W2=bool(W2), W3=bool(W3),
                        W4=True, W5=bool(W5)),
             damp2_vs_lti_per_step=r_d / r_l,
             verdict=verdict, elapsed_s=round(time.time() - t_all, 1),
             v1_reference="axis_probe/VARDELAY_LEARNABILITY.json（并列保留、不冲抵）",
             boundaries=["可学性诊断，**不是 LM 质量宣称**",
                         "不进 ICML 200M 主表，不与既有各台/与 v1 冲抵",
                         "tiny 合成语料 / 纯 numpy 2 线程 CPU",
                         "不改变 DENIED 主判据；§9 不撤销"])
    (OUT / "VARDELAY_LEARNABILITY_V2.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE verdict={verdict} elapsed={time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
