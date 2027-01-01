#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 W：固定步数确定性复现台（直击「可稳定复现」与「训练上学到」）。

## 为什么这一关
`WALLCLOCK_LM_AUDIT` 说「稳定复现有硬约束」，但那**只在 wall-clock
口径下成立**：共享 CPU 负载让同预算步数漂移 75%。
本台换到**固定步数口径**：步数、语料、seed、算子全部固定 ⇒
结果应当确定性可复现。且**不重新做进程内成本校准**
（那是 +0.0259 不可复现的根因），配比用产物前写死的固定预注册值。

## 口径（产物前固定）
- 端到端梯度训练：`corpus.txt` 真实 token LM、`cross_entropy`
  + Adam，全臂同构 `LR=1e-2` / `warmup=20%` / `grad_clip=1.0`。
- **固定步数配比**（预注册写死，不随本进程负载变化）：
  `mamba=809`、`sgc_M2=773`（两者来自入库
  `docs/BASES_DOWN_PERSTEP.json` 的同算力标定），
  机制臂 `=1000`（1.236× mamba，依据历史多次实测其每步更便宜；
  该倍率在本台**产物前固定**，不做进程内重校准）。
- 评测 `eval_windows(36,128,12345)` ⇒ 36 窗 bpc128，
  seeds 3/4/5 ⇒ 108 配对窗、`B.bootstrap_ci`、严格串行。
- 五臂：`sgc_damp2_M1_a20` / `sgc_damp2_M2_a5` /
  `sgc_damp2_frozen` / `sgc_M2` / `mamba`。

## 预注册判据（产出后不改）
  W1 可稳定复现：同一 (arm, seed, steps) 在**两个独立进程**各跑一次，
     bpc 逐位一致（|Δ| < 1e-12）且 per_window 逐位一致
  W2 质量主判据：best_sgc − mamba CI95 上界 < 0 且 wins > 54/108
     ⇒ 固定步数稳定口径下 LM 端到端真训**真的超越 Mamba**
  W3 便宜：best_sgc 每步 ≤ mamba × 1.00，参数增量 128 (0.348%) 如实登记
  W4 训练上学到：可学版 bpc 优于 `sgc_damp2_frozen`（把输入依赖项
     ×0 ⇒ 退化成与输入无关的常数极点族，参数账逐位一致），且
     `w_gate` 训练前后变化范数 > 0 ⇒ 收益来自端到端学到的
     输入依赖极点，而非架构先验
  W5 边界：tiny 语料、不进 200M 主表、不与既有各台冲抵、
     不作质量宣称（除非 W2 成立）、§9 不撤销
  通关 = W1 and W2 and W3 and W4
"""
from __future__ import annotations
import argparse, json, math, sys, time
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
from np_autograd import cross_entropy, Tensor

CORPUS = BP.CORPUS
SEEDS = (3, 4, 5)
LR = 1e-2
WARM_FRAC = 0.20
AMP = dict(sgc_damp2_M1_a20=20.0, sgc_damp2_M2_a5=5.0,
           sgc_damp2_frozen=20.0)
M_OF = dict(sgc_damp2_M1_a20=1, sgc_damp2_M2_a5=2,
            sgc_damp2_frozen=1)
STEPS = dict(sgc_damp2_M1_a20=1000, sgc_damp2_M2_a5=1000,
             sgc_damp2_frozen=1000, sgc_M2=773, mamba=809)
ARMS = tuple(STEPS)
PREREG = dict(W1="两独立进程同配置 bpc 与 per_window 逐位一致 (|Δ|<1e-12)",
              W2="best_sgc − mamba CI95 上界<0 且 wins>54/108",
              W3="best_sgc 每步 ≤ mamba ×1.00；参数增量 128 (0.348%) 登记",
              W4="可学版优于 frozen 对照且 w_gate 变化范数 >0",
              W5="tiny 语料、不进主表、不冲抵、不作质量宣称、§9 不撤销",
              pass_condition="W1 and W2 and W3 and W4",
              note="固定步数口径，配比产物前写死、不做进程内成本校准；"
                   "消除 wall-clock 负载波动与 +0.0259 式校准波动")


def cfg_for(steps):
    c = KP.base_cfg(steps, lr=LR)
    c["warmup"] = max(1, round(WARM_FRAC * steps))
    c["mamba_parallel_scan"] = True
    return c


def forward(arm, P, tok, cfg):
    if arm in AMP:
        c2 = dict(cfg)
        c2["sgc_damp2_amp"] = AMP[arm]
        c2["sgc_damp2_M"] = M_OF[arm]
        if arm == "sgc_damp2_frozen":
            # 与 T.mix_sgc_damp2 逐行一致，只把输入依赖项 ×0
            return mix_frozen(P, tok, c2) @ P["E"].T
        return T.mix_sgc_damp2(P, tok, c2) @ P["E"].T
    if arm == "sgc_M2": return BP.arm_fn(P, tok, cfg, 2)
    return B.ARM_FN[arm](P, tok, cfg)


def mix_frozen(P, tok, cfg):
    """输入依赖项 ×0：a_m 与输入无关，退化成常数极点族（参数账不变）。"""
    Bsz, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
    M = int(cfg.get("sgc_damp2_M", 1))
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
        z = (xp @ P[p + "w_gate"]) * 0.0
        amp = float(cfg.get("sgc_damp2_amp", AMP["sgc_damp2_frozen"]))
        a_m = [Tensor(0.5) + Tensor(0.35) * (Tensor(float(b)) + amp * z).tanh()
               for b in base]
        hs = T._selective_parallel_M(u, a_m)
        X = (u if cfg.get("sgc_local_gate") else xp).transpose(1, 0, 2).reshape(L, Bsz * d)
        hl = (Tensor(S_loc) @ X).reshape(L, Bsz, d).transpose(1, 0, 2)
        ht = hs @ W3 + hl @ W4
        if cfg.get("sgc_gate_skip"):
            ht = ht + float(cfg.get("sgc_skip_gain", 1.0)) * (u @ W4)
        h = h + ht
        h = B._v4_post(h, P, p)
    return B._rms_norm(h)


def train(arm, seed, steps, want_gate=False):
    cfg = cfg_for(steps)
    P = T.make_params("sgc_damp2" if arm in AMP else arm, seed, cfg)
    g0 = None
    if want_gate and "L0.w_gate" in P:
        g0 = P["L0.w_gate"].data.copy()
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
    r = dict(arm=arm, seed=seed, steps=steps, wall_s=round(wall, 3),
             per_step=round(wall / steps, 6), bpc=float(per.mean()),
             per_window=[float(x) for x in per])
    if g0 is not None:
        r["w_gate_delta_norm"] = float(np.linalg.norm(P["L0.w_gate"].data - g0))
        r["w_gate_init_norm"] = float(np.linalg.norm(g0))
    return r


def paired(a, b):
    d = np.array(a) - np.array(b)
    lo, hi = B.bootstrap_ci(d)
    return dict(diff=float(d.mean()), ci95=[float(lo), float(hi)],
                wins=int((d < 0).sum()), windows=len(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="determinism",
                    choices=["determinism", "main"])
    ap.add_argument("--tag", default="A")
    a = ap.parse_args()
    t_all = time.time()
    if a.phase == "determinism":
        # 单配置，供两个独立进程各跑一次
        arm, seed = "sgc_damp2_M2_a5", 3
        r = train(arm, seed, STEPS[arm], want_gate=True)
        (OUT / f"FIXEDSTEP_DETERMINISM_{a.tag}.json").write_text(
            json.dumps(dict(generated_by="axis_probe/fixedstep_repro.py",
                            phase="determinism", tag=a.tag, config=dict(arm=arm, seed=seed,
                            steps=STEPS[arm]), result=r,
                            elapsed_s=round(time.time() - t_all, 1)),
                       ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"DETERMINISM_{a.tag} bpc={r['bpc']:.16f} "
              f"gate_delta={r.get('w_gate_delta_norm')} steps={r['steps']}", flush=True)
        return
    if a.phase == "main":
        cache = {}
        cp = OUT / "FIXEDSTEP_CACHE.json"
        if cp.is_file(): cache = json.loads(cp.read_text(encoding="utf-8"))
        results = {}
        for arm in ARMS:
            for seed in SEEDS:
                key = f"{arm}/{seed}"
                if key in cache: results[key] = cache[key]; continue
                r = train(arm, seed, STEPS[arm], want_gate=(arm in AMP))
                results[key] = r; cache[key] = r
                (OUT / "FIXEDSTEP_CACHE.json").write_text(json.dumps(cache))
                print(f"  {key:32s} steps={r['steps']:<5} bpc={r['bpc']:.4f} "
                      f"per_step={r['per_step']:.5f}s", flush=True)
        pw = {}
        for arm in ARMS:
            x = np.concatenate([results[f"{arm}/{s}"]["per_window"] for s in SEEDS])
            for other in ARMS:
                if other == arm: continue
                y = np.concatenate([results[f"{other}/{s}"]["per_window"] for s in SEEDS])
                pw[f"{arm}-{other}"] = paired(x, y)
        print("=== 配对（负=前者胜） ===", flush=True)
        for k in ("sgc_damp2_M1_a20-mamba", "sgc_damp2_M2_a5-mamba",
                  "sgc_M2-mamba", "sgc_damp2_frozen-mamba",
                  "sgc_damp2_M2_a5-sgc_damp2_frozen"):
            v = pw[k]
            print(f"  {k:38s} diff={v['diff']:+.4f} "
                  f"CI95=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] "
                  f"wins={v['wins']}/108", flush=True)
        # 确定性复现（两独立进程）
        A = OUT / "FIXEDSTEP_DETERMINISM_A.json"
        V = OUT / "FIXEDSTEP_DETERMINISM_B.json"
        if A.is_file() and V.is_file():
            ra = json.loads(A.read_text(encoding="utf-8"))["result"]
            rb = json.loads(V.read_text(encoding="utf-8"))["result"]
            dmax = max(abs(ra["bpc"] - rb["bpc"]),
                       max(abs(x - y) for x, y in zip(ra["per_window"], rb["per_window"])))
            W1 = dmax < 1e-12
        else:
            dmax, W1 = None, False
        learn = [k for k in ("sgc_damp2_M1_a20", "sgc_damp2_M2_a5")]
        best = min(learn, key=lambda k: pw[k + "-mamba"]["diff"])
        p = pw[best + "-mamba"]
        W2 = bool(p["ci95"][1] < 0 and p["wins"] > 54)
        r_b = results[best + "/3"]; r_m = results["mamba/3"]
        W3 = bool(r_b["per_step"] <= r_m["per_step"] * 1.00)
        gate = results.get("sgc_damp2_M2_a5/3", {}).get("w_gate_delta_norm", 0)
        p_frozen = pw["sgc_damp2_M2_a5-sgc_damp2_frozen"]
        W4 = bool(p_frozen["diff"] < 0 and gate > 0)
        print("=" * 60, flush=True)
        print(f"  best={best}  W1={W1} (dmax={dmax}) W2={W2} W3={W3} W4={W4}", flush=True)
        print(f"  per_step_ratio={r_b['per_step']/r_m['per_step']:.3f}× "
              f"gate_delta={gate}", flush=True)
        d = dict(generated_by="axis_probe/fixedstep_repro.py",
                 created="2026-12-27", prereg=PREREG, steps=STEPS,
                 seeds=list(SEEDS), results=results, paired=pw,
                 determinism=dict(dmax=dmax, W1=bool(W1)),
                 best=best, gates=dict(W1=bool(W1), W2=bool(W2),
                                      W3=bool(W3), W4=bool(W4), W5=True),
                 per_step_ratio=r_b["per_step"] / r_m["per_step"],
                 w_gate_delta_norm=gate,
                 verdict=("PASS" if (W1 and W2 and W3 and W4) else "DENIED"),
                 elapsed_s=round(time.time() - t_all, 1),
                 boundaries=["固定步数端到端梯度真训；tiny 形状 / corpus.txt",
                             "不进 ICML 200M 主表、不与既有各台冲抵",
                             "不新增质量宣称（除非 W2 成立）；§9 不撤销",
                             "配比产物前固定，不做进程内成本校准"])
        (OUT / "FIXEDSTEP_REPRO.json").write_text(
            json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"MAIN_DONE verdict={d['verdict']} elapsed={time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
