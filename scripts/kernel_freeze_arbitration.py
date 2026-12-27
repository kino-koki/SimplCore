#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""B2 对称化复核：冻结 32 个 sgc 专属核标量后的独立 seeds 正式对照。

判据产物前固定：
  K1  equal_budget(387 步) 冻结−基线 逐窗配对 |mean| < 0.01 且 CI95 跨 0
  K2  equal_steps(200 步) 同
  通关 = K1 ∧ K2 ⇒ 登记「B2 的 32 个标量在本台口径下不构成实质偏袒」，
  **不改变** B2「如实登记、不宣称消除」的原始口径，也不产生新质量宣称。

区制：seeds 3/4/5、同语料 / 同 eval_windows(seed=12345) / 36 窗 ⇒ 108 配对窗；
sgc 融合版，仅 Adam 对核标量的有效 lr 不同（scale=0 vs 1，零数值/参数/架构改动）；
bootstrap_ci 与仓库同实现。两表全列，不冲抵融合轴正式台的跨臂结论。
"""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import kernel_lr_probe as K
import production_train_bench as B
from np_autograd import cross_entropy

OUT = ROOT / "runs/axis_probe"
CORPUS = K.CORPUS
SEEDS = (3, 4, 5)
N_EVAL = 36
TABLES = {"equal_budget": 387, "equal_steps": 200}
PREREG = dict(K1="|mean diff| < 0.01 and CI95 spans 0 (equal_budget)",
              K2="|mean diff| < 0.01 and CI95 spans 0 (equal_steps)",
              pass_condition="K1 and K2")


def train_windows(scale, seed, steps):
    cfg = K.base_cfg(steps)
    P = B.make_params(62, cfg["d"], cfg["n_layers"], seed)
    opt = K.AdamKernelLR(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                         cfg["warmup"], cfg["steps"], scale)
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time()
    for step in range(1, steps + 1):
        for p in P.values(): p.zero_grad()
        tok, tgt = CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        loss = cross_entropy(B.ARM_FN["sgc"](P, tok, cfg), tgt)
        loss.backward()
        opt.step(cfg["grad_clip"])
    wall = time.time() - t0
    tok, tgt = CORPUS.eval_windows(N_EVAL, cfg["eval_len"], 12345)
    out = B.ARM_FN["sgc"](P, tok, cfg)
    z = out.data - out.data.max(-1, keepdims=True)
    e = np.exp(z); pr = e / e.sum(-1, keepdims=True)
    bi = np.arange(tok.shape[0])[:, None]; ti = np.arange(tok.shape[1])[None, :]
    nll = -(np.log(pr[bi, ti, tgt] + 1e-12))
    per = nll.mean(axis=1) / math.log(2.0)
    return dict(scale=scale, seed=seed, steps=steps, wall_s=round(wall, 2),
                bpc=float(per.mean()), per_window=[float(x) for x in per])


def paired(a, b):
    d = np.array([x - y for x, y in zip(a, b)], dtype=np.float64)
    lo, hi = B.bootstrap_ci(d)
    return dict(mean_diff=float(d.mean()), ci95=[lo, hi],
                wins=int((d < 0).sum()), windows=len(d),
                abs_max=float(np.abs(d).max()))


def main():
    cache = OUT / "KERNEL_FREEZE_CACHE.json"
    runs = json.loads(cache.read_text()) if cache.exists() else {}
    for table, steps in TABLES.items():
        for scale in (1.0, 0.0):
            for seed in SEEDS:
                k = f"{table}/{scale}/{seed}"
                if k in runs:
                    print(f"{k:30s} CACHED bpc={runs[k]['bpc']:.4f}", flush=True)
                    continue
                r = train_windows(scale, seed, steps)
                runs[k] = r
                cache.write_text(json.dumps(runs))
                print(f"{k:30s} bpc={r['bpc']:.4f} wall={r['wall_s']:.2f}s", flush=True)
    pairs = {}
    for table in TABLES:
        a = [x for s in SEEDS for x in runs[f"{table}/0.0/{s}"]["per_window"]]
        b = [x for s in SEEDS for x in runs[f"{table}/1.0/{s}"]["per_window"]]
        pairs[table] = paired(a, b)
    K1 = abs(pairs["equal_budget"]["mean_diff"]) < 0.01 and pairs["equal_budget"]["ci95"][0] <= 0 <= pairs["equal_budget"]["ci95"][1]
    K2 = abs(pairs["equal_steps"]["mean_diff"]) < 0.01 and pairs["equal_steps"]["ci95"][0] <= 0 <= pairs["equal_steps"]["ci95"][1]
    d = dict(generated_by="axis_probe/kernel_freeze_formal.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg=PREREG, gates=dict(K1=bool(K1), K2=bool(K2)),
             verdict="PASS" if (K1 and K2) else "DENIED",
             seeds=list(SEEDS), tables=TABLES, n_eval=N_EVAL,
             paired=pairs, runs=runs,
             boundaries=["只比较 sgc 自身两种优化动态，不产生跨臂质量宣称",
                         "零新增参数/算子/架构改动；LTI / O(1) / 纯度不破",
                         "B2 原始口径「如实登记、不宣称消除」不变",
                         "tiny 规模 / 纯 numpy 2 线程 CPU，不进 ICML 200M 主表",
                         "不与融合轴正式台 / TOTAL_FAIR / §1.1 冲抵；§9 不撤销"])
    (OUT / "KERNEL_FREEZE_FORMAL.json").write_text(json.dumps(d, ensure_ascii=False, indent=2))
    print("VERDICT", d["verdict"], d["gates"], flush=True)
    for k, v in pairs.items():
        print(f"  {k:16s} diff={v['mean_diff']:+.4f} CI=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] "
              f"wins={v['wins']}/108 abs_max={v['abs_max']:.4f}", flush=True)


if __name__ == "__main__":
    main()
