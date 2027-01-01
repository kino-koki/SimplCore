#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 K：低基档的**全臂同构 lr / warmup 网格**（此前从没攻过的口子）。

物理理由：融合轴正式台与基组向下正式台都沿用 `base_cfg` 的
`lr=3e-3`、`warmup=round(20*steps/200)`（步数 10%）、`grad_clip=1.0`，
这是 **200 步 tiny 探路台**的标定值。轴 H 把 sgc 的同算力步数从 387
抬到 773（M=2）/ 833（M=1），训练步数翻 2 倍、cosine 衰减慢一倍、
基组自由度从 8 压到 2 —— 优化动态完全变了，但 lr/warmup 从未重新标定。
仓库的 `PRODUCTION_TRAIN_LRGRID*` 是 V4 生产训练台的网格，
不是同算力仲裁台的，不能拿来冲抵。

对称性纪律（关键，**避免 B4 挑 winner**）：
  **每个 (lr, warmup_frac) 档对所有臂同构施加**，不单独给 sgc 调参；
  判据看的是「配对差」随 lr 的变化，不是「挑一个让 sgc 最好的 lr」。
  全档如实登记、不挑档、不冲抵既有台。

区制（产物前固定）：
  臂 = sgc_M2 / mamba（parallel_scan）；步数 = 串行标定 773 / 809
  lr ∈ {1e-3, 3e-3, 6e-3, 1e-2}
  warmup_frac ∈ {0.05, 0.10, 0.20}（0.10 为既有默认值）
  seed=3、n_eval=36、eval_len=128、同语料同 windows(12345)
  24 组合全列；判据 = 存在某全臂同构档使 36 窗配对
  `sgc_M2 − mamba` 均值 ≤ 0 且 bootstrap CI95 上界 < 0
  ⇒ 值得进正式 3 seeds 仲裁；否则判负。
"""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bases_scale_probe as BP
import kernel_lr_probe as KP
import production_train_bench as B
from np_autograd import cross_entropy

OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
CORPUS = BP.CORPUS
LRS = (1e-3, 3e-3, 6e-3, 1e-2)
WARM_FRACS = (0.05, 0.10, 0.20)
ARMS = ("sgc_M2", "mamba")
STEPS = {"sgc_M2": 773, "mamba": 809}
SEED = 3
N_EVAL = 36


def cfg_for(arm, lr, warm_frac):
    steps = STEPS[arm]
    c = KP.base_cfg(steps, lr=lr)
    c["warmup"] = max(1, round(warm_frac * steps))
    if arm == "mamba": c["mamba_parallel_scan"] = True
    return c


def forward(arm, P, tok, c):
    if arm.startswith("sgc_M"):
        return BP.arm_fn(P, tok, c, int(arm.split("M")[1]))
    return B.ARM_FN[arm](P, tok, c)


def train(arm, lr, warm_frac, seed=SEED):
    c = cfg_for(arm, lr, warm_frac)
    steps = STEPS[arm]
    P = B.make_params(62, c["d"], c["n_layers"], seed)
    opt = B.Adam(P, c["lr"], c["b1"], c["b2"], c["eps"], c["warmup"], c["steps"])
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time()
    for step in range(1, steps + 1):
        for p in P.values(): p.zero_grad()
        tok, tgt = CORPUS.batch(rng, c["seq"], c["batch"])
        loss = cross_entropy(forward(arm, P, tok, c), tgt)
        loss.backward()
        opt.step(c["grad_clip"])
    wall = time.time() - t0
    tok, tgt = CORPUS.eval_windows(N_EVAL, c["eval_len"], 12345)
    out = forward(arm, P, tok, c)
    z = out.data - out.data.max(-1, keepdims=True)
    e = np.exp(z); pr = e / e.sum(-1, keepdims=True)
    bi = np.arange(tok.shape[0])[:, None]; ti = np.arange(tok.shape[1])[None, :]
    nll = -(np.log(pr[bi, ti, tgt] + 1e-12))
    per = nll.mean(axis=1) / math.log(2.0)
    return dict(arm=arm, lr=lr, warm_frac=warm_frac, seed=seed, steps=steps,
                warmup=c["warmup"], wall_s=round(wall, 2),
                bpc=float(per.mean()), per_window=[float(x) for x in per])


def paired(a, b):
    d = np.array([x - y for x, y in zip(a, b)], dtype=np.float64)
    lo, hi = B.bootstrap_ci(d)
    return dict(mean_diff=float(d.mean()), ci95=[lo, hi],
                wins=int((d < 0).sum()), windows=len(d))


def main():
    cache = OUT / "LR_SYMMETRIC_CACHE.json"
    runs = json.loads(cache.read_text()) if cache.exists() else {}
    combos = [(lr, w) for lr in LRS for w in WARM_FRACS]
    for lr, w in combos:
        for arm in ARMS:
            k = f"{lr}/{w}/{arm}"
            if k in runs:
                print(f"  {k:28s} CACHED bpc={runs[k]['bpc']:.4f}", flush=True)
                continue
            r = train(arm, lr, w)
            runs[k] = r
            cache.write_text(json.dumps(runs))
            print(f"  {k:28s} bpc={r['bpc']:.4f} warmup={r['warmup']:3d} "
                  f"wall={r['wall_s']:.1f}s", flush=True)
    table = []
    for lr, w in combos:
        s = runs[f"{lr}/{w}/sgc_M2"]; m = runs[f"{lr}/{w}/mamba"]
        v = paired(s["per_window"], m["per_window"])
        table.append(dict(lr=lr, warm_frac=w, sgc_bpc=s["bpc"], mamba_bpc=m["bpc"],
                          **v))
        print(f"  DIFF lr={lr:<6g} warm={w:<5.2f} sgc={s['bpc']:.4f} "
              f"mamba={m['bpc']:.4f} diff={v['mean_diff']:+.4f} "
              f"CI=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] "
              f"wins={v['wins']}/36", flush=True)
    hits = [t for t in table if t["mean_diff"] <= 0 and t["ci95"][1] < 0]
    best = min(table, key=lambda t: t["mean_diff"])
    base = [t for t in table if t["lr"] == 3e-3 and t["warm_frac"] == 0.10][0]
    print("  base diff", base["mean_diff"], " best diff", best["mean_diff"], flush=True)
    print(f"  GATE(存在全臂同构档 mean<=0 且 CI_hi<0): {bool(hits)}", flush=True)
    (OUT / "LR_SYMMETRIC.json").write_text(json.dumps(dict(
        prereg=dict(lrs=list(LRS), warm_fracs=list(WARM_FRACS), arms=list(ARMS),
                    steps=STEPS, seed=SEED, n_eval=N_EVAL,
                    gate="存在某全臂同构 (lr,warmup_frac) 档使 36 窗配对差 mean<=0 且 CI95_hi<0",
                    symmetry="每档对所有臂同构施加，不单独给 sgc 调参（避免 B4 挑 winner）",
                    note="全档如实登记、不挑档、不冲抵既有台"),
        table=table, hits=[dict(lr=t["lr"], warm_frac=t["warm_frac"],
                                mean_diff=t["mean_diff"], ci95=t["ci95"]) for t in hits],
        base=dict(lr=3e-3, warm_frac=0.10, mean_diff=base["mean_diff"],
                  ci95=base["ci95"]),
        best=dict(lr=best["lr"], warm_frac=best["warm_frac"],
                  mean_diff=best["mean_diff"], ci95=best["ci95"]),
        gate_pass=bool(hits),
        runs={k: {kk: vv for kk, vv in v.items() if kk != "per_window"}
              for k, v in runs.items()}), ensure_ascii=False, indent=2))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
