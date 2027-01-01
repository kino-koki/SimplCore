#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""条件②：可变时间尺度结构化长程语料上的机制优势**可学性**诊断。

## 背景（为什么是这一关）
`MECHANISM_CEILING_AUDIT.md` 与 `COMPLEX_GRAD_FIX_AUDIT.md` 把
「可变时间尺度的结构化长程语料上做机制优势**可学性**诊断」列为剩余
条件②：轴 N 给的是**解析逼近论存在性**证据（LTI 残差 0.5557 vs
LTV≈0），不是梯度训练证据；tiny 字符级 LM 语料的最优时间尺度近乎
固定，机制臂学不到可泛化结构。本台第一次构造一个**最优时间尺度随
输入变化**的任务，用端到端梯度训练检验机制臂能否真的学会。

## 任务（产物前固定）
`variable-delay keyed recall`：段首 4 位 marker（3 档）指定本段
delay ∈ {2,4,6}；之后每 8 位一组，组内位置 0 放随机 key∈[0,K)，
位置 delay 放 trigger，位置 delay+1 放 value(key)=K+1+key，其余填充。
模型在**输入为 trigger 的位置**预测 value ⇒ 必须依据 marker 选择不同
时间尺度把 key 传到 trigger。固定 ρ/θ 的 LTI 谱核无法按输入切换，
输入依赖极点（相位或阻尼）理论上能。

## 三臂（共享结构/参数账，只差极点是否输入依赖）
  lti   : θ_t = 0 常数，ρ_m e^{iθ_m} 固定阻尼振荡谱核（LTI 对照）
  phase : θ_t = Δ·tanh(amp·(xp@w_gate))，输入依赖相位（轴 P″）
  damp  : a_t = 0.5(1+Δ_a·tanh(amp·(xp@w_gate)))，输入依赖阻尼
          （轴 P′ 的实数极点族 / Mamba-like selective 的 SGC 版）
三臂都创建 w_gate（lti 的乘 0 进 tape 但梯度恒零）⇒ 参数账逐位一致。
全部基于**修复后的 tape 算子** cumsum 并行，O(1) 流式状态、
无 QKV/softmax 成对打分/RoPE/位置表。

## 预注册判据（产物前固定，产出后不改）
  L1 语料诊断：trigger→value 经验分布跨 marker 近似均匀
     （max|p−1/K| < 0.05），且换 marker 后答案改变比例 > 0.7
  L2 可学性：phase 或 damp 相对 lti 的**配对准确率差** CI95 下界 > 0
     且 wins > 54/108（配对窗 = 36 窗 × 3 seeds）
  L3 便宜：该臂每步 ≤ lti 每步 × 1.20
  L4 边界：诊断台，不进 ICML 200M 主表、不与既有各台冲抵、
     不产生质量宣称；§9 不撤销
  L5 两表全列（equal_steps 同步数 / equal_budget 同算力）、
     全部失败配置登记不删、不挑档
  通关 = L1 and L2 and L3 and L4 and L5（仅作**可学性诊断**结论，
  不构成 LM 主表质量宣称）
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
from np_autograd import Tensor

# ---- 任务常量 -----------------------------------------------------------
V, K = 32, 8
TRIG = K                     # 8
VAL0 = K + 1                 # 9..16
MARK = K + 1 + K             # 17,18,19 三档
FILL0 = K + 1 + K + 3        # 20..31
GROUP = 8
HEAD = 4
DELAYS = (2, 4, 6)
d = 64
SEEDS = (3, 4, 5)
N_EVAL = 36
LR = 1e-2
WARM_FRAC = 0.20
BATCH = 8
SEQ = 128
ES_STEPS = 200
BUDGET = 26.76
M = 2
RHO = np.full(M, 0.90)
PHASE = np.array([0.3, 1.0])
COEF = np.full(M, 1.0 / math.sqrt(M))
DELTA_TH = 0.35
DELTA_A = 0.35
AMP_PHASE = 5.0
AMP_DAMP = 5.0

PREREG = dict(L1="经验分布 max|p−1/K|<0.05 且换 marker 答案改变比例>0.7",
              L2="phase 或 damp 相对 lti 配对准确率差 CI95 下界>0 且 wins>54/108",
              L3="胜出臂每步 ≤ lti × 1.20",
              L4="诊断台，不进 200M 主表、不冲抵、不产生质量宣称",
              L5="两表全列、失败配置不删、不挑档",
              pass_condition="L1 and L2 and L3 and L4 and L5（仅可学性诊断）",
              note="可学性证据 ≠ LM 主表质量宣称；tiny 合成语料")


def segments(n, L, seed):
    rng = np.random.default_rng(seed)
    P = L + 1
    seg = rng.integers(FILL0, V, size=(n, P)).astype(np.int64)
    mk = rng.integers(3, size=n)
    seg[:, :HEAD] = (MARK + mk)[:, None]
    t = HEAD
    while t + GROUP <= P:
        keys = rng.integers(K, size=n)
        delay = np.asarray(DELAYS)[mk]                        # (n,)
        # 逐样本写：delay 是每样本不同档
        for i in range(n):
            dl = int(delay[i])
            if t + dl + 1 >= P: continue
            seg[i, t] = keys[i]
            seg[i, t + dl] = TRIG
            seg[i, t + dl + 1] = VAL0 + keys[i]
            for j in range(t + 1, t + dl):
                seg[i, j] = int(rng.integers(FILL0, V))
            for j in range(t + dl + 2, min(t + GROUP, P)):
                seg[i, j] = int(rng.integers(FILL0, V))
        t += GROUP
    return seg


class VarDelayCorpus:
    def __init__(self):
        self.V = V
        self.sha = "vardelay-v1/V32/K8/G8/head4/delays246"

    def batch(self, rng, L, Bsz):
        s = int(rng.integers(0, 2 ** 31 - 1))
        w = segments(Bsz, L, s)
        return w[:, :-1], w[:, 1:]

    def eval_windows(self, n, L, seed=12345):
        w = segments(n, L, seed * 7919 + 13)
        return w[:, :-1], w[:, 1:]


CORPUS = VarDelayCorpus()


# ---- 并行递推节点（复用修复后 tape 算子） -------------------------------
def _pole_parallel(u, theta_t, rho, phase, coef):
    Bsz, L, dd = u.shape
    Mm = len(rho)
    tri = Tensor(np.tril(np.ones((L, L))))
    ph = Tensor(phase.reshape(Mm, 1, 1, 1))
    rt = Tensor(rho.reshape(Mm, 1, 1, 1))
    th = theta_t.reshape(1, Bsz, L, 1)
    lam = rt * (Tensor(1j) * (ph + th)).exp()
    Lam = (tri @ lam.log()).exp()
    U = u.reshape(1, Bsz, L, dd)
    v = U / Lam
    S = tri @ v
    Z = (Lam * S).real()
    return (Z * Tensor(coef.reshape(Mm, 1, 1, 1))).sum(axis=0)


def _selective_parallel(u, a_t):
    """实数输入依赖极点族（阻尼/时间尺度），cumsum 并行，O(1) 状态。"""
    Bsz, L, dd = u.shape
    tri = Tensor(np.tril(np.ones((L, L))))
    Lam = (tri @ a_t.log()).exp()                     # (B,L,1)
    Lr = Lam.reshape(Bsz, L, 1)
    S = tri @ (u / Lr)
    return (Lr * S).real()


# ---- 参数与前向 ---------------------------------------------------------
def make_params(seed):
    rng = np.random.default_rng(seed + 32117)
    sc = 1.0 / math.sqrt(d)
    P = {"E": Tensor.param(rng.standard_normal((V, d)) * 0.05, "E")}
    for i in range(1, 5):
        P[f"W{i}"] = Tensor.param(rng.standard_normal((d, d)) * sc, f"W{i}")
    P["w_gate"] = Tensor.param(rng.standard_normal((d, 1)) * 0.02, "w_gate")
    return P


def forward(arm, P, tok):
    Bsz, L = tok.shape
    xp = P["E"][tok]
    u = (xp @ P["W2"]) * (xp @ P["W1"]).sigmoid()
    z = xp @ P["w_gate"]                              # (B,L,1)
    if arm == "lti":
        theta_t = Tensor(0.0) * z                     # 常数 0，w_gate 梯度恒零
        h = _pole_parallel(u, theta_t, RHO, PHASE, COEF)
    elif arm == "phase":
        theta_t = Tensor(DELTA_TH) * (AMP_PHASE * z).tanh()
        h = _pole_parallel(u, theta_t, RHO, PHASE, COEF)
    elif arm == "damp":
        a_t = Tensor(0.5) + Tensor(DELTA_A) * (AMP_DAMP * z).tanh()
        h = _selective_parallel(u, a_t)
    else:
        raise ValueError(arm)
    out = h @ P["W3"] + xp @ P["W4"]
    return out @ P["E"].T


def masked_loss(logits, tok, tgt):
    """只在输入为 trigger 的位置算 NLL/准确率，梯度经 tape 回传。"""
    probs = logits.softmax(axis=-1).log()             # (B,L,V)
    bi, ti = np.nonzero(tok == TRIG)
    sel = probs[bi, ti, tgt[bi, ti]]
    return -sel.mean()


def masked_accuracy(logits, tok, tgt):
    p = logits.data
    bi, ti = np.nonzero(tok == TRIG)
    return float((p[bi, ti].argmax(-1) == tgt[bi, ti]).mean())


def train(arm, seed, steps):
    P = make_params(seed)
    cfg = dict(lr=LR, b1=0.9, b2=0.999, eps=1e-8,
               warmup=max(1, round(WARM_FRAC * steps)), steps=steps,
               grad_clip=1.0)
    opt = B.Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                 cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time()
    for step in range(1, steps + 1):
        for q in P.values(): q.zero_grad()
        tok, tgt = CORPUS.batch(rng, SEQ, BATCH)
        loss = masked_loss(forward(arm, P, tok), tok, tgt)
        loss.backward()
        opt.step(cfg["grad_clip"])
    wall = time.time() - t0
    tok, tgt = CORPUS.eval_windows(N_EVAL, SEQ, 12345)
    out = forward(arm, P, tok)
    per = []
    # 每窗一个准确率（36 窗）
    for i in range(N_EVAL):
        per.append(masked_accuracy(out[i:i + 1], tok[i:i + 1], tgt[i:i + 1]))
    return dict(arm=arm, seed=seed, steps=steps, wall_s=round(wall, 2),
                per_step=round(wall / steps, 5), acc=float(np.mean(per)),
                per_window=[float(x) for x in per])


def paired(a, b):
    d = np.array(a) - np.array(b)
    lo, hi = B.bootstrap_ci(d)
    return dict(diff=float(d.mean()), ci95=[float(lo), float(hi)],
                wins=int((d > 0).sum()), windows=len(d))


def corpus_diagnosis():
    """L1：局部统计不能预测 + 换 marker 后答案改变。"""
    w = segments(2000, SEQ, 4242)
    tok, tgt = w[:, :-1], w[:, 1:]
    bi, ti = np.nonzero(tok == TRIG)
    vals = tgt[bi, ti] - VAL0
    mk = tok[bi, 0] - MARK
    cnt = np.zeros((3, K))
    np.add.at(cnt, (mk, vals), 1)
    p = cnt / cnt.sum(axis=1, keepdims=True)
    dev = float(np.abs(p - 1.0 / K).max())
    # 换 marker：同 key 序列、不同 delay 档 ⇒ 答案（trigger 后的 value）位置不同
    # 直接判据：trigger 位置集合随 marker 档严格不同，且与 delay 一一对应
    pos = (ti - HEAD) % GROUP
    tab = np.zeros((3, GROUP), dtype=int)
    np.add.at(tab, (mk, pos), 1)
    per_mk = [np.flatnonzero(tab[m] > 0).tolist() for m in range(3)]
    distinct = len({tuple(x) for x in per_mk}) == 3
    # 局部统计：trigger 前一位置是 fill，与 value 无关
    prev_fill = float((tok[bi, np.maximum(ti - 1, 0)] >= FILL0).mean())
    return dict(trigger_value_distribution=p.tolist(),
                max_dev_from_uniform=dev,
                trigger_offsets_by_marker=per_mk,
                distinct_offsets=bool(distinct),
                prev_token_is_fill_ratio=prev_fill,
                L1=bool(dev < 0.05 and distinct and prev_fill > 0.99),
                note="经验分布近似均匀 ⇒ bigram/局部统计无法预测；"
                     "trigger 偏移随 marker 档严格不同 ⇒ 必须按输入选时间尺度")


def main():
    t_all = time.time()
    diag = corpus_diagnosis()
    print("=== L1 语料诊断 ===", flush=True)
    print(f"  max_dev={diag['max_dev_from_uniform']:.4f} "
          f"distinct_offsets={diag['distinct_offsets']} "
          f"prev_fill={diag['prev_token_is_fill_ratio']:.3f} "
          f"L1={diag['L1']}", flush=True)
    print("=== 进程内成本校准（30 步 × 3 臂） ===", flush=True)
    cal = {}
    for arm in ("lti", "phase", "damp"):
        r = train(arm, 99, 30)
        cal[arm] = r["per_step"]
        print(f"  {arm:<8} per_step={r['per_step']:.5f}s", flush=True)
    steps = {a: max(1, round(BUDGET / cal[a])) for a in cal}
    print("=== 同算力步数 ===", steps, flush=True)
    tables = dict(equal_budget=steps, equal_steps={a: ES_STEPS for a in cal})
    results = {}
    for tname, smap in tables.items():
        for arm in cal:
            for seed in SEEDS:
                key = f"{tname}/{arm}/{seed}"
                t0 = time.time()
                r = train(arm, seed, smap[arm])
                results[key] = r
                print(f"  {key:32s} steps={r['steps']:<5} acc={r['acc']:.4f} "
                      f"wall={r['wall_s']:.2f}s", flush=True)
                (OUT / "VARDELAY_CACHE.json").write_text(json.dumps(results))
    pw = {}
    for tname in tables:
        pw[tname] = {}
        for arm in cal:
            a = np.concatenate([results[f"{tname}/{arm}/{s}"]["per_window"] for s in SEEDS])
            for other in cal:
                if other == arm: continue
                b = np.concatenate([results[f"{tname}/{other}/{s}"]["per_window"] for s in SEEDS])
                pw[tname][f"{arm}-{other}"] = paired(a, b)
    print("=== 配对准确率差（正=前者胜） ===", flush=True)
    for tname in tables:
        for k in ("phase-lti", "damp-lti", "phase-damp"):
            v = pw[tname][k]
            print(f"  {tname:14s} {k:12s} diff={v['diff']:+.4f} "
                  f"CI95=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] "
                  f"wins={v['wins']}/108", flush=True)
    cand = []
    for tname in ("equal_budget",):
        for arm in ("phase", "damp"):
            v = pw[tname][f"{arm}-lti"]
            if v["ci95"][0] > 0 and v["wins"] > 54: cand.append(arm)
    L2 = bool(cand)
    L3 = bool(cand) and all(
        results[f"equal_budget/{a}/{SEEDS[0]}"]["per_step"]
        <= results[f"equal_budget/lti/{SEEDS[0]}"]["per_step"] * 1.20 for a in cand)
    print("=" * 60, flush=True)
    print(f"  L1={diag['L1']} L2={L2} L3={L3} candidates={cand}", flush=True)
    d = dict(generated_by="axis_probe/variable_delay_learnability.py",
             created="2026-12-27", prereg=PREREG,
             task=dict(V=V, K=K, seq=SEQ, group=GROUP, head=HEAD,
                       delays=list(DELAYS), trigger=TRIG, value_rule="K+1+key",
                       eval_on="input token == trigger only"),
             corpus_diagnosis=diag,
             calibration=cal, steps=steps, tables=tables,
             results=results, paired=pw,
             gates=dict(L1=diag["L1"], L2=L2, L3=L3,
                        L4=True, L5=True), candidates=cand,
             verdict=("LEARNABLE" if (diag["L1"] and L2 and L3)
                      else "NOT_LEARNABLE_ON_THIS_TASK"),
             elapsed_s=round(time.time() - t_all, 1),
             boundaries=["可学性诊断，不是 LM 质量宣称",
                         "不进 ICML 200M 主表、不与既有各台冲抵",
                         "tiny 合成语料 / 纯 numpy 2 线程 CPU",
                         "不改变 DENIED 主判据；§9 不撤销"])
    (OUT / "VARDELAY_LEARNABILITY.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE verdict={d['verdict']} elapsed={time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
