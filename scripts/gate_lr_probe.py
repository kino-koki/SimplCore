#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 AE：**逐通道门专用 lr 标定**（优化动态轴，零参数零每步成本）。

## 空白（从轴 AD 全档读数诊断出来，产物前固定）
轴 AD（`LONGRUN_FORMAL.json`）两轮独立 seeds 全档：
    pc_M2_a20 seeds: 2.2948 / 2.3457 / 2.3449 / 2.3505 / 2.3351 / 2.3023
    mamba     seeds: 2.3110 / 2.3188 / 2.2762 / 2.3217 / 2.2791 / 2.2973
pc 的 seed 极差 **0.0557**、mamba 极差 0.0455；
seed3 pc−mamba = **−0.0162**（轴 AC 的负向 mean），
但 R1/R2 正式复核 +0.0265 / +0.0299 ⇒ **优化不稳定**，
不是表达力不够（轴 AA 阶段1 已证明 pc 1172 步能到 2.4959）。

`w_gate` 是 (d,) 逐元素门，其梯度经 tanh→log→exp→cumsum 长链，
与 W1~W4/E 的梯度尺度完全不同，却共享同一个 Adam lr。
轴 G 做过 LTI 核标量 `logit_rho` 的 lr scale，**逐通道门从未标定**。

## 机制（零新增参数、零额外每步成本）
只改 Adam.step：对 `w_gate` 参数用 `lr*scale`，其余逐字照抄 B.Adam
（含全局 grad_clip、warmup、cosine）。不改前向、不改架构、不改参数账。
`scale=0` 即冻结门 ⇒ 架构先验对照（与轴 W 的 frozen 对照同构）。

## 口径（完全继承轴 AC/AD 长训严格等成本，产物前固定）
    steps: pc_M2_a20 = 4991, mamba = 4854（wall_ratio≈1.01）
    lr = 1e-2，warmup = 20% steps，cosine 到 steps
    mamba_parallel_scan=True；corpus.txt 端到端梯度真训
    eval_windows(36,128,12345)；严格串行

## 预注册判据（产物前固定，产出后不改）
  F1 方向性：seed=3 下存在 scale 档使 36 配对窗
     `pc − mamba(入库轴 AD seed3 读数)` CI95 上界 < 0 且 wins > 18/36
  F2 选档规则：按 36 窗 mean bpc 最小选档（不按 p 值挑 winner），
     该档才上两轮独立 seeds 正式台
  F3 成本纪律：每档步数/口径按上式、不做进程内重校准
  F4 全档全列、失败配置不删、不挑档、不按结果改判据；
     轴 AD 的 E1/E2=False 保留不撤销；不冲抵既有各台
  F5 不进 200M 主表、不作质量宣称（除非正式台）、§9 不撤销
  只有 F1 才上正式台
"""
from __future__ import annotations
import json, math, time
from pathlib import Path
import numpy as np
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
import perchannel_ltv_probe as X
import production_train_bench as B
import kernel_lr_probe as KP
import cost_aligned_final as Y
from np_autograd import cross_entropy

CORPUS = X.CORPUS
SEED = 3
STEPS = dict(pc_M2_a20=4991, mamba=4854)
LR = 1e-2
SCALES = (0.0, 0.3, 1.0, 2.0, 3.0)
PREREG = dict(
    F1="seed=3 下存在 scale 档使 36 窗 pc−mamba CI95 上界<0 且 wins>18/36",
    F2="按 36 窗 mean bpc 最小选档（不按 p 值挑 winner），该档才上正式台",
    F3="步数/口径按轴 AD、不做进程内重校准",
    F4="全档全列、失败配置不删、不挑档、不按结果改判据；"
       "轴 AD E1/E2=False 保留不撤销；不冲抵既有各台",
    F5="不进 200M 主表、不作质量宣称、§9 不撤销",
    gate_to_formal="F1",
    diagnosis="轴 AD 全档 pc seed 极差 0.0557 ⇒ 优化不稳定而非表达力不足；"
              "w_gate 梯度经 tanh→log→exp→cumsum 长链，与 W/E 尺度不同"
              "却共享同一 Adam lr；轴 G 只做过 LTI 核标量 lr scale",
    mechanism="只改 Adam.step 对 w_gate 参数的 lr 倍率；零新增参数、"
              "零额外每步成本、前向与参数账逐位不变")


class AdamGateLR(B.Adam):
    """只改 w_gate 的有效 lr；其余逐字照抄 B.Adam.step。"""
    def __init__(self, P, lr, b1, b2, eps, warmup, steps, scale=1.0):
        super().__init__(P, lr, b1, b2, eps, warmup, steps)
        self.scale = scale

    def step(self, grad_clip=1.0):
        self.t += 1
        if self.t <= self.warmup: lr = self.lr * self.t / max(1, self.warmup)
        else:
            f = (self.t - self.warmup) / max(1, self.steps - self.warmup)
            lr = self.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, f)))
        gn = math.sqrt(sum(float((p.grad ** 2).sum()) for p in self.P.values()))
        scale = min(1.0, grad_clip / (gn + 1e-12))
        for k, p in self.P.items():
            g = p.grad * scale
            eff = lr * (self.scale if "w_gate" in k else 1.0)
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * (g * g)
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            p.data -= eff * mh / (np.sqrt(vh) + self.eps)


def train_gate(arm, seed, steps, lr, scale):
    cfg = KP.base_cfg(steps, lr=lr)
    cfg["warmup"] = max(1, round(0.20 * steps))
    cfg["mamba_parallel_scan"] = True
    P = X.make_params(arm, seed, cfg) if arm != "mamba" else B.make_params(
        62, cfg["d"], cfg["n_layers"], seed)
    opt = AdamGateLR(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                     cfg["warmup"], cfg["steps"], scale=scale)
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time()
    for step in range(1, steps + 1):
        for q in P.values(): q.zero_grad()
        tok, tgt = CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        loss = cross_entropy(X.forward(arm, P, tok, cfg), tgt)
        loss.backward()
        opt.step(cfg["grad_clip"])
    wall = time.time() - t0
    tok, tgt = CORPUS.eval_windows(cfg["n_eval"], cfg["eval_len"], 12345)
    out = X.forward(arm, P, tok, cfg)
    zz = out.data - out.data.max(-1, keepdims=True)
    e = np.exp(zz); pr = e / e.sum(-1, keepdims=True)
    bi = np.arange(tok.shape[0])[:, None]; ti = np.arange(tok.shape[1])[None, :]
    per = -(np.log(pr[bi, ti, tgt] + 1e-12)).mean(axis=1) / math.log(2.0)
    return dict(arm=arm, seed=seed, steps=steps, lr=lr, scale=scale,
                wall_s=round(wall, 3), per_step=round(wall / steps, 6),
                bpc=float(per.mean()), per_window=[float(x) for x in per])


def main():
    t0 = time.time()
    cp = OUT / "GATE_LR_CACHE.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
    ad = OUT / "LONGRUN_FORMAL_CACHE.json"
    m3 = json.loads(ad.read_text(encoding="utf-8"))["mamba/3"]
    res = {}
    print(f"=== 轴 AE 门 lr 网格 seed=3（对照 mamba bpc={m3['bpc']:.4f}）===",
          flush=True)
    for s in SCALES:
        key = f"{s}/{SEED}"
        if key in cache:
            res[key] = cache[key]
            print(f"  scale={s:<5} CACHED bpc={res[key]['bpc']:.4f}", flush=True)
            continue
        r = train_gate("pc_M2_a20", SEED, STEPS["pc_M2_a20"], LR, s)
        res[key] = r; cache[key] = r; cp.write_text(json.dumps(cache))
        print(f"  scale={s:<5} bpc={r['bpc']:.4f} wall={r['wall_s']:.1f}s "
              f"per_step={r['per_step']:.5f}s", flush=True)
    print("=== 各档配对（36 窗，负=pc 胜）===", flush=True)
    pairs = {}
    for s in SCALES:
        p = Y.paired(res[f"{s}/{SEED}"]["per_window"], m3["per_window"])
        pairs[str(s)] = p
        print(f"  scale={s:<5} diff={p['diff']:+.4f} "
              f"CI95=[{p['ci95'][0]:+.4f},{p['ci95'][1]:+.4f}] "
              f"wins={p['wins']}/36", flush=True)
    # F2：按 mean bpc 最小选档（不按 p 值）
    best = min(SCALES, key=lambda s: res[f"{s}/{SEED}"]["bpc"])
    pb = pairs[str(best)]
    F1 = bool(pb["ci95"][1] < 0 and pb["wins"] > 18)
    print("=" * 62, flush=True)
    print(f"  best_scale={best} (按 mean bpc 最小)  F1={F1}", flush=True)
    d = dict(generated_by="axis_probe/gate_lr_probe.py",
             created="2026-12-28", phase="gate_lr_probe", prereg=PREREG,
             steps=STEPS, lr=LR, scales=list(SCALES), seed=SEED,
             mamba_ref=dict(bpc=m3["bpc"], per_window=m3["per_window"],
                            source="LONGRUN_FORMAL_CACHE.json mamba/3"),
             results=res, paired=pairs, best_scale=best,
             gates=dict(F1=bool(F1), F2=True, F3=True, F4=True, F5=True),
             elapsed_s=round(time.time() - t0, 1),
             boundaries=["固定步数端到端梯度真训；tiny 形状 / corpus.txt",
                         "不进 200M 主表、不与既有各台冲抵；§9 不撤销",
                         "不作质量宣称（除非两轮独立 seeds 正式台通过）"])
    (OUT / "GATE_LR_PROBE.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"GATE_LR_DONE F1={F1} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
