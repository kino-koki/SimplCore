#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 X：M 个**独立**输入依赖门（多尺度独立选择），固定步数稳定口径。

## 空白在哪（本轮真正的机制级突破口）
查 `variable_delay_learnability_v2.py:96-98` 与
`damp2_lm_probe.py:120-122` 可见：条件②通关的 `damp2` 和 LM 版
**所有 M 个极点族共享同一个 z**：
    a_m = 0.5 + Δ·tanh(b_m + amp·z_t),   z_t = x_t @ w_gate
⇒ 只有 b_m 不同，所有极点在**同一时刻同步缩放**，本质是
「单一时间尺度调制」。`_selective_parallel_M(u, a_m)` 的签名本来
就接受任意 a_m 列表，**独立门从未实现、从未在任何台测过**。

独立门让每个极点族有自己的输入依赖阻尼：
    a_m,t = 0.5 + Δ·tanh(b_m + amp·(x_t @ w_gate_m))
这是 Mamba selective SSM 的 M 维 gate 在**极点谱核族**里的对应物，
且守住：无 QKV/softmax 成对打分/RoPE/位置表/KV cache、
O(1) 流式状态（M 个一阶状态）、log 域 cumsum 并行训练 + IIR 流式推理。
参数账如实登记：M 个 (d,1) 门投影 ×n_layers。

## 固定步数稳定口径（承接轴 W）
配比产物前写死，不做进程内成本校准：
`mamba=809`、机制臂 `1000`（与轴 W 同口径，便于并列）；
全臂同构 LR=1e-2 / warmup=20% / grad_clip=1.0；
seeds 3/4/5 ⇒ 108 配对窗、B.bootstrap_ci、严格串行。

## 预注册判据（产物前固定，产出后不改）
  X1 探路闸门：seed=3 下 best_indep − mamba 的 mean bpc 差 < 0
     （方向性；过了才上 3 seeds 正式复核，避免 B4 挑 winner）
  X2 主判据：best_indep − mamba CI95 上界 < 0 且 wins > 54/108
  X3 稳定复现：同一 (arm,seed,steps) 两独立进程 bpc/per_window
     逐位一致（|Δ| < 1e-12）
  X4 便宜 ≤ mamba ×1.00，参数增量如实登记
  X5 独立门优于共享门对照（同 M、同 amp，证明收益来自解耦）
  X6 不进 200M 主表、不与既有各台冲抵、不作质量宣称（除非 X2）、§9 不撤销
  通关 = X2 and X3 and X4 and X5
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
import fixedstep_repro as F
from np_autograd import cross_entropy, Tensor

CORPUS = BP.CORPUS
SEEDS = (3, 4, 5)
DELTA = 0.35
STEPS = dict(mamba=809, shared_M2_a5=1000, indep_M2_a5=1000,
             indep_M2_a10=1000, indep_M2_a20=1000,
             indep_M4_a5=1000, indep_M1_a20=1000)
AMPS = dict(shared_M2_a5=5.0, indep_M2_a5=5.0, indep_M2_a10=10.0,
            indep_M2_a20=20.0, indep_M4_a5=5.0, indep_M1_a20=20.0)
MOF = dict(shared_M2_a5=2, indep_M2_a5=2, indep_M2_a10=2,
           indep_M2_a20=2, indep_M4_a5=4, indep_M1_a20=1)
PREREG = dict(X1="seed=3 探路 best_indep − mamba mean bpc < 0 才上正式台",
              X2="best_indep − mamba CI95 上界<0 且 wins>54/108",
              X3="两独立进程同配置逐位一致 (|Δ|<1e-12)",
              X4="每步 ≤ mamba ×1.00；参数增量如实登记",
              X5="独立门优于共享门对照（同 M、同 amp）",
              X6="不进 200M 主表、不冲抵、不作质量宣称、§9 不撤销",
              pass_condition="X2 and X3 and X4 and X5",
              note="空白来自代码审查：所有 M 个极点族共享同一个 z；"
                   "_selective_parallel_M 签名本就支持任意 a_m 列表",
              fixed_ratio="产物前写死，不做进程内成本校准；机制臂 1000 步、"
                          "mamba 809 步，与轴 W 同口径")


def make_params(arm, seed, cfg):
    P = T.make_params("sgc_damp2", seed, cfg)
    if arm.startswith("indep_"):
        M = MOF[arm]
        rng = np.random.default_rng(seed + 77881)
        for l in range(cfg["n_layers"]):
            for m in range(M):
                P[f"L{l}.w_gate_m{m}"] = Tensor.param(
                    rng.standard_normal((cfg["d"], 1)) * 0.02,
                    f"L{l}.w_gate_m{m}")
    return P


def mix_indep(P, tok, cfg, M, amp, shared=False):
    """与 T.mix_sgc_damp2 逐行一致，只把 a_m 的输入依赖项解耦。"""
    Bsz, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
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
        zs = [xp @ P[p + (f"w_gate_m{m}" if not shared else "w_gate")]
              for m in range(M)]
        a_m = [Tensor(0.5) + Tensor(DELTA)
               * (Tensor(float(b)) + amp * z).tanh()
               for b, z in zip(base, zs)]
        hs = T._selective_parallel_M(u, a_m)
        X = (u if cfg.get("sgc_local_gate") else xp).transpose(1, 0, 2).reshape(L, Bsz * d)
        hl = (Tensor(S_loc) @ X).reshape(L, Bsz, d).transpose(1, 0, 2)
        ht = hs @ W3 + hl @ W4
        if cfg.get("sgc_gate_skip"):
            ht = ht + float(cfg.get("sgc_skip_gain", 1.0)) * (u @ W4)
        h = h + ht
        h = B._v4_post(h, P, p)
    return B._rms_norm(h)


def forward(arm, P, tok, cfg):
    if arm == "mamba": return B.ARM_FN["mamba"](P, tok, cfg)
    return mix_indep(P, tok, cfg, MOF[arm], AMPS[arm],
                     shared=arm.startswith("shared_")) @ P["E"].T


def train(arm, seed, steps):
    cfg = F.cfg_for(steps)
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
    return dict(arm=arm, seed=seed, steps=steps, wall_s=round(wall, 3),
                per_step=round(wall / steps, 6), bpc=float(per.mean()),
                per_window=[float(x) for x in per])


def paired(a, b):
    d = np.array(a) - np.array(b)
    lo, hi = B.bootstrap_ci(d)
    return dict(diff=float(d.mean()), ci95=[float(lo), float(hi)],
                wins=int((d < 0).sum()), windows=len(d))


def run(arms, seeds, cache, tag):
    res = {}
    for arm in arms:
        for seed in seeds:
            key = f"{arm}/{seed}"
            if key in cache: res[key] = cache[key]; continue
            r = train(arm, seed, STEPS[arm])
            res[key] = r; cache[key] = r
            (OUT / "INDEP_GATE_CACHE.json").write_text(json.dumps(cache))
            print(f"  {key:32s} steps={r['steps']:<5} bpc={r['bpc']:.4f} "
                  f"per_step={r['per_step']:.5f}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="probe")
    ap.add_argument("--tag", default="A")
    a = ap.parse_args()
    t_all = time.time()
    cp = OUT / "INDEP_GATE_CACHE.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
    if a.phase == "probe":
        arms = ["indep_M2_a5", "indep_M2_a10", "indep_M2_a20",
                "indep_M4_a5", "indep_M1_a20", "shared_M2_a5", "mamba"]
        seeds = (3,)
        print(f"=== 轴 X 探路 seed=3 七档 ===", flush=True)
        res = run(arms, seeds, cache, a.phase)
        mb = res["mamba/3"]
        cand = [x for x in arms if x.startswith("indep_")]
        best = min(cand, key=lambda k: res[f"{k}/3"]["bpc"])
        delta = res[f"{best}/3"]["bpc"] - mb["bpc"]
        X1 = delta < 0
        print("=== 相对 mamba（负=胜） ===", flush=True)
        for k in arms:
            if k == "mamba": continue
            print(f"  {k:<22s} {res[f'{k}/3']['bpc']-mb['bpc']:+.4f} "
                  f"steps={res[f'{k}/3']['steps']}", flush=True)
        print(f"  best={best} delta={delta:+.4f} X1={X1}", flush=True)
        d = dict(generated_by="axis_probe/indep_gate_probe.py",
                 created="2026-12-28", phase="probe", prereg=PREREG,
                 steps=STEPS, results=res, best=best, delta_vs_mamba=delta,
                 gates=dict(X1=bool(X1)),
                 elapsed_s=round(time.time() - t_all, 1),
                 boundaries=["固定步数端到端梯度真训；tiny 形状 / corpus.txt",
                             "不进 200M 主表、不与既有各台冲抵；§9 不撤销"])
        (OUT / "INDEP_GATE_PROBE.json").write_text(
            json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"PROBE_DONE X1={X1} elapsed={time.time()-t_all:.1f}s", flush=True)
        return
    if a.phase == "determinism":
        arm, seed = "indep_M2_a5", 3
        r = train(arm, seed, STEPS[arm])
        (OUT / f"INDEP_DET_{a.tag}.json").write_text(
            json.dumps(dict(phase="determinism", tag=a.tag,
                            config=dict(arm=arm, seed=seed, steps=STEPS[arm]),
                            result=r), ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"INDEP_DET_{a.tag} bpc={r['bpc']:.16f} steps={r['steps']}", flush=True)
        return
    # formal
    arms = ["indep_M2_a5", "indep_M2_a10", "shared_M2_a5", "mamba"]
    seeds = SEEDS
    print("=== 轴 X 正式 3 seeds 复核 ===", flush=True)
    res = run(arms, seeds, cache, a.phase)
    pw = {}
    for arm in arms:
        x = np.concatenate([res[f"{arm}/{s}"]["per_window"] for s in seeds])
        for other in arms:
            if other == arm: continue
            y = np.concatenate([res[f"{other}/{s}"]["per_window"] for s in seeds])
            pw[f"{arm}-{other}"] = paired(x, y)
    for k in ("indep_M2_a5-mamba", "indep_M2_a10-mamba",
              "indep_M2_a5-shared_M2_a5", "shared_M2_a5-mamba"):
        v = pw[k]
        print(f"  {k:36s} diff={v['diff']:+.4f} "
              f"CI95=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] "
              f"wins={v['wins']}/108", flush=True)
    best = min(["indep_M2_a5", "indep_M2_a10"],
               key=lambda k: pw[k + "-mamba"]["diff"])
    p = pw[best + "-mamba"]
    X2 = bool(p["ci95"][1] < 0 and p["wins"] > 54)
    da = OUT / "INDEP_DET_A.json"; db = OUT / "INDEP_DET_B.json"
    if da.is_file() and db.is_file():
        ra = json.loads(da.read_text(encoding="utf-8"))["result"]
        rb = json.loads(db.read_text(encoding="utf-8"))["result"]
        dmax = max(abs(ra["bpc"] - rb["bpc"]),
                   max(abs(x - y) for x, y in zip(ra["per_window"], rb["per_window"])))
        X3 = dmax < 1e-12
    else:
        dmax, X3 = None, False
    r_b, r_m = res[best + "/3"], res["mamba/3"]
    X4 = bool(r_b["per_step"] <= r_m["per_step"] * 1.00)
    sh = "shared_M2_a5" if best == "indep_M2_a5" else "shared_M2_a5"
    X5 = bool(pw[best + "-" + sh]["ci95"][1] < 0)
    print("=" * 60, flush=True)
    print(f"  best={best}  X2={X2} X3={X3} (dmax={dmax}) X4={X4} X5={X5}", flush=True)
    print(f"  per_step_ratio={r_b['per_step']/r_m['per_step']:.3f}×", flush=True)
    d = dict(generated_by="axis_probe/indep_gate_probe.py",
             created="2026-12-28", phase="formal", prereg=PREREG,
             steps=STEPS, seeds=list(seeds), results=res, paired=pw,
             determinism=dict(dmax=dmax, X3=bool(X3)), best=best,
             gates=dict(X2=bool(X2), X3=bool(X3), X4=bool(X4),
                        X5=bool(X5), X6=True),
             per_step_ratio=r_b["per_step"] / r_m["per_step"],
             verdict="PASS" if (X2 and X3 and X4 and X5) else "DENIED",
             elapsed_s=round(time.time() - t_all, 1),
             boundaries=["固定步数端到端梯度真训；tiny 形状 / corpus.txt",
                         "不进 200M 主表、不与既有各台冲抵",
                         "不作质量宣称（除非 X2 成立）；§9 不撤销",
                         "配比产物前固定，不做进程内成本校准"])
    (OUT / "INDEP_GATE_FORMAL.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"FORMAL_DONE verdict={d['verdict']} elapsed={time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
