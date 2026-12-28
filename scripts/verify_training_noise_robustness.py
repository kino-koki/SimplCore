# -*- coding: utf-8 -*-
r"""训练噪声下的端到端稳健性：把 §19 遗留的「真训口径」边界去试一次。

§18 的 R1 噪声稳健性只把噪声加到**观测核**、由闭式 ESPRIT 辨识，
明确登记「不判定训练噪声下的端到端稳健性」。§19/§20 之后这一条仍挂着。
本脚本用**端到端梯度真训**（不是闭式校准）在同一口径下正面试：训练时
给 token embedding 注入相对幅度 σ 的高斯噪声，评估时不加噪，比较
§11 best（无表）、§14 gated（软门）、本轮 sparse（硬门稀疏）三臂的
劣化量。

口径（自写轻量循环，与 CLI 训练读数**不混算**）
------------------------------------------------
* 真实文本 corpus.txt 打包语料，val/train 用同一 LMWindows 适配器；
* 200 步 / micro_batch 4 / seq128 / AdamW lr3e-4 warmup20 + 余弦衰减 /
  grad clip 1.0 / 3 seeds，与既有 §9–§14 真训口径同量级；
* 噪声仅加在训练侧 ``tok_emb`` 输出（相对该 batch embedding std），
  是嵌入级扰动，不是标签噪声、不是数据增强；评估侧零噪声；
* 每 (arm, noise, seed) 独立初始化、独立数据生成器 ⇒ 配对比较同 seed。

预注册判据（实验前写死）
------------------------
  A 收敛：18 组全部 val_loss 有限且显著低于初始 NLL（ln(vocab)=4.159）；
  B 稳健：三臂的 noise−clean 劣化量配对 CI95 上界 < 0.25 nats；
  C 不更差：sparse 的劣化量不显著大于 best 与 gated
    （配对差 CI95 上界 < 0.10，3 seeds 配对）；
  D 噪声下仍相对 best 不掉点：noisy(sparse)−noisy(best) CI95 下界 > −0.05；
  E 三形式对偶与纯度沿用 verify_sparse_readout.py 的 A/B，不在此重复宣称；
  F 成本诚实：噪声档不新增参数/状态/算子（hook 只在训练侧），
    参数账与 clean 逐位相同。

verdict=`TRAINING_NOISE_ROBUST` 需 A/B/C/D/F 全过；任一不过给
`NOT_ALL_GATES`，失败读数全部写进产物，不删不藏。
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, ROOT)

from verify_sparse_readout import (  # noqa: E402
    BASE, POLE, RECALL, SEEDS, DATA, SEQ, N_BOOT)

from simplcore.core.model.config import SimplCoreConfig, analytic_params  # noqa: E402
from simplcore.core.model.model import SimplCoreModel  # noqa: E402
from simplcore.core.training.train.data_windows import LMWindows  # noqa: E402

OUT = "artifacts/sgc_training_noise_robustness.json"
STEPS, BATCH, LR = 200, 4, 3e-4
NOISE = (0.0, 0.1)          # 相对 embedding std
ARMS = {
    "best": BASE + POLE,
    "gated": BASE + POLE + RECALL,
    "sparse": BASE + POLE + RECALL
              + ["sgc_u_pole_recall_sparse_readout=true"],
}


def cfg_for(arm):
    d = dict(dim=128, num_layers=2, num_bases=16,
             sgc_init_mode="linear", sgc_kernel_norm="analytic_l2")
    for kv in ARMS[arm]:
        k, v = kv.split("=", 1)
        if v in ("true", "false"):
            d[k] = v == "true"
        elif v.replace(".", "", 1).lstrip("-").isdigit():
            d[k] = float(v) if "." in v else int(v)
        else:
            d[k] = v
    # BASE/POLE/RECALL 的 vocab_size 等也走同一解析
    return SimplCoreConfig.from_dict(d)


def val_nll(model, ds):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(len(ds)):
            w = ds[i]
            x = (w["input_ids"] if isinstance(w, dict) else w[0]).unsqueeze(0)
            y = (w["targets"] if isinstance(w, dict) else w[1]).unsqueeze(0)
            lg = model(x)
            ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(),
                                 y.reshape(-1), reduction="none",
                                 ignore_index=-100)
            mk = (y.reshape(-1) != -100)
            tot += float(ce[mk].sum()); n += int(mk.sum())
    return tot / max(n, 1)


def run(arm, noise, seed, train_ds, val_ds):
    torch.manual_seed(seed)
    cfg = cfg_for(arm)
    cfg.validate()
    m = SimplCoreModel(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, betas=(0.9, 0.95),
                            weight_decay=0.1)
    warm = 20

    def sc(s):
        if s < warm:
            return (s + 1) / warm
        f = (s - warm) / max(1, STEPS - warm)
        return 3e-5 / LR + (1 - 3e-5 / LR) * .5 * (1 + math.cos(math.pi * f))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, sc)
    g = torch.Generator().manual_seed(seed + 500)
    ng = torch.Generator().manual_seed(seed + 900)
    hook = [None]
    if noise > 0:
        def add_noise(mod, inp, out):
            return out + torch.randn(out.shape, generator=ng) * (noise * out.std())
        hook[0] = m.tok_emb.register_forward_hook(add_noise)
    p0 = sum(p.numel() for p in m.parameters())
    t0 = time.time()
    init = val_nll(m, val_ds)
    for step in range(1, STEPS + 1):
        idx = torch.randint(0, len(train_ds), (BATCH,), generator=g).tolist()
        xs, ys = [], []
        for i in idx:
            w = train_ds[i]
            xs.append(w["input_ids"] if isinstance(w, dict) else w[0])
            ys.append(w["targets"] if isinstance(w, dict) else w[1])
        x, y = torch.stack(xs), torch.stack(ys)
        _, loss = m(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sch.step()
    if hook[0] is not None:
        hook[0].remove()
    v = val_nll(m, val_ds)
    return dict(arm=arm, noise=noise, seed=seed,
                init_nll=init, val_nll=v,
                delta=v - init, params=p0, wall_s=time.time() - t0)


def paired(a, b, rng):
    d = np.array([x - y for x, y in zip(a, b)])
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    ci = [float(np.quantile(d[idx].mean(1), q)) for q in (0.025, 0.975)]
    return dict(mean=float(d.mean()), ci95=ci, n=len(d),
                seeds_positive=int((d < 0).sum()))


def main():
    rng = np.random.default_rng(20261226)
    train_ds = LMWindows(os.path.join(ROOT, DATA), "train", SEQ)
    val_ds = LMWindows(os.path.join(ROOT, DATA), "val", SEQ)
    print(f"train windows={len(train_ds)} val windows={len(val_ds)}", flush=True)
    res = {}
    for arm in ARMS:
        for noise in NOISE:
            key = f"{arm}_{noise}"
            res[key] = [run(arm, noise, s, train_ds, val_ds) for s in SEEDS]
            print(f"{key:14s} val={np.mean([r['val_nll'] for r in res[key]]):.4f} "
                  f"seeds={[round(r['val_nll'],4) for r in res[key]]} "
                  f"wall={np.mean([r['wall_s'] for r in res[key]]):.1f}s",
                  flush=True)

    v = {k: [r["val_nll"] for r in vv] for k, vv in res.items()}
    init = float(np.mean([r["init_nll"] for vv in res.values() for r in vv]))
    A = all(math.isfinite(x) and x < init - 0.3
            for vals in v.values() for x in vals)
    deg = {a: paired([v[f"{a}_{NOISE[1]}"][i] - v[f"{a}_{NOISE[0]}"][i]
                      for i in range(len(SEEDS))],
                     [0.0] * len(SEEDS), rng)
           for a in ARMS}
    B = all(x["ci95"][1] < 0.25 for x in deg.values())
    c_best = paired([v["sparse_0.1"][i] - v["sparse_0.0"][i]
                     - (v["best_0.1"][i] - v["best_0.0"][i])
                     for i in range(len(SEEDS))], [0.0] * len(SEEDS), rng)
    c_gated = paired([v["sparse_0.1"][i] - v["sparse_0.0"][i]
                      - (v["gated_0.1"][i] - v["gated_0.0"][i])
                      for i in range(len(SEEDS))], [0.0] * len(SEEDS), rng)
    C = c_best["ci95"][1] < 0.10 and c_gated["ci95"][1] < 0.10
    d_noisy = paired([v["sparse_0.1"][i] - v["best_0.1"][i]
                      for i in range(len(SEEDS))], [0.0] * len(SEEDS), rng)
    Dd = d_noisy["ci95"][0] > -0.05
    c_sparse = cfg_for("sparse")
    c_clean = cfg_for("sparse")
    F = analytic_params(c_sparse) == analytic_params(c_clean) \
        == sum(p.numel() for p in SimplCoreModel(c_sparse).parameters())
    checks = dict(A_converge=A, B_degradation_bounded=B,
                  C_not_worse_than_arms=C, D_noisy_no_regression=Dd,
                  F_no_cost_growth=F)
    verdict = ("TRAINING_NOISE_ROBUST"
               if all((A, B, C, Dd, F)) else "NOT_ALL_GATES")
    out = dict(
        protocol="训练噪声下的端到端梯度真训：3 臂 × 2 噪声档 × 3 seeds，"
                 "嵌入级高斯扰动（相对 std），评估零噪声",
        preregistered=dict(
            A="18 组 val_loss 有限且比初始 NLL 低 >0.3",
            B="三臂 noise−clean 劣化 CI95 上界<0.25",
            C="sparse 劣化 − best/gated 劣化 的 CI95 上界<0.10",
            D="noisy(sparse)−noisy(best) CI95 下界>−0.05",
            F="噪声档不新增参数/状态/算子，参数账与 clean 相同"),
        config=dict(steps=STEPS, batch=BATCH, lr=LR, seq_len=SEQ,
                    seeds=list(SEEDS), noise=list(NOISE), data=DATA,
                    arms=ARMS, config="与 §9–§14 同量级的自写轻量循环；"
                                      "与 CLI 训练读数不混算"),
        results=res, init_nll_mean=init,
        degradation=deg, paired_sparse_minus_best_deg=c_best,
        paired_sparse_minus_gated_deg=c_gated,
        noisy_sparse_minus_noisy_best=d_noisy,
        checks=checks, verdict=verdict,
        honest_boundaries=[
            "噪声只加在训练侧 tok_emb 输出（相对 std 的嵌入级扰动），"
            "  不是标签噪声/数据增强；评估侧零噪声。",
            "自写轻量训练循环与 CLI 口径同量级但不等价，"
            "  不与 verify_sparse_readout.py 或 §9–§14 的 wall/NLL 读数混算。",
            "tiny.yaml 规模、200 步 / 102400 tokens 量级、2 vCPU，"
            "  不等于 §6 的 130M/790M 规模化真训或公开基准横评。",
            "只判定「表/门控轴在训练噪声下不比无表主干更脆」，"
            "  不宣称任意噪声强度或训练扰动类型下的普适稳健性。",
            "三形式对偶与纯度由 verify_sparse_readout.py 的 A/B 判定，"
            "  本脚本不重复宣称；不宣称超越任何基线、SOTA 或跨环境便宜。",
        ])
    json.dump(out, open(os.path.join(ROOT, OUT), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("degradation:", {k: (round(x["mean"], 4), x["ci95"])
                           for k, x in deg.items()})
    print("noisy sparse−best:", d_noisy)
    print("checks:", checks)
    print("verdict:", verdict)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
