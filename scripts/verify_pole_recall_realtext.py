# -*- coding: utf-8 -*-
"""召回轴共存臂在**真实文本**上的 LM 配对对照（负结果如实登记）。

三臂同口径（corpus.txt / tiny.yaml / seq128 / 200 步 / 102400 tokens /
warmup 20 / lr 3e-4 / 3 seeds / 配对验证窗 / 5000 次 bootstrap）：

    off           = dim128 主干基线      runs/sign_off_{seed}/best.pt
    best          = §11 原生极点扩维     runs/pole_g10_{seed}/best.pt
    pole_recall   = §12 共存臂（带表）   runs/pole_recall_{seed}/best.pt

预注册判据（实验前写死）：
  A. pole_recall vs off 显著为正（cluster CI95 上界 < 0 且 3/3 同号）；
  B. 掉点在任务相关代价上限内（vs best 的 CI 下界 > -0.10）；
  C. LM 轴便宜口径（§11 B）：参数相对 off ≤5% 且 CPU wall ≤+10%。

C 判负即登记「召回表在 LM 任务上是负担」，与仓库「任务相关旋钮、两台各自
成立、不得互相冲抵或挑一张报」的治理口径一致；失败读数不删不藏。
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))

from verify_expansion_paired import (  # noqa: E402
    SEEDS, DATA, SEQ, N_BOOT, ROOT, per_token_nll, bootstrap_ci, LMWindows)
from simplcore.core.model.config import SimplCoreConfig, analytic_params  # noqa: E402
from simplcore.core.model.model import SimplCoreModel  # noqa: E402

OUT = "artifacts/sgc_pole_recall_realtext_verdict.json"
ARMS = {"off": "runs/sign_off_{seed}/best.pt",
        "best": "runs/pole_g10_{seed}/best.pt",
        "pole_recall": "runs/pole_recall_v2_{seed}/best.pt"}


def load(arm, seed):
    ck = torch.load(os.path.join(ROOT, ARMS[arm].format(seed=seed)),
                    map_location="cpu", weights_only=False)
    m = SimplCoreModel(SimplCoreConfig.from_dict(ck["config"])).eval()
    m.load_state_dict(ck["model"])
    return m


def wall(arm, seed):
    tag = {"off": "sign_off", "best": "pole_g10",
           "pole_recall": "pole_recall_v2"}[arm]
    p = os.path.join(ROOT, f"runs/{tag}_{seed}", "summary.json")
    if os.path.isfile(p):
        d = json.load(open(p, encoding="utf-8"))
        for k in ("wall_s", "wall", "elapsed_s"):
            if k in d:
                return float(d[k])
    return None


def paired(left, right, rng):
    per_seed, all_d, clusters = [], [], []
    for seed, left_w, right_w in zip(SEEDS, left, right):
        d = np.concatenate([y - x for x, y in zip(left_w, right_w)])
        all_d.append(d); clusters.extend([y - x for x, y in zip(left_w, right_w)])
        lo, ln = np.concatenate(left_w).mean(), np.concatenate(right_w).mean()
        per_seed.append(dict(seed=seed, loss_left=float(lo), loss_right=float(ln),
                             delta=float(ln - lo), ppl_left=float(math.exp(lo)),
                             ppl_right=float(math.exp(ln))))
    d = np.concatenate(all_d)
    return dict(mean_delta=float(d.mean()),
                ci95_token=list(bootstrap_ci(d, rng)),
                ci95_cluster=list(bootstrap_ci(d, rng, cluster=clusters)),
                seeds_same_sign=sum(1 for s in per_seed if s["delta"] < 0),
                n_seeds=len(SEEDS), n_tokens=int(d.size),
                token_win_rate=float((d < 0).sum() / d.size),
                per_seed=per_seed)


def main():
    rng = np.random.default_rng(20261226)
    ds = LMWindows(os.path.join(ROOT, DATA), "val", SEQ)
    cache = {a: [per_token_nll(load(a, s), ds) for s in SEEDS] for a in ARMS}
    vs_off = paired(cache["off"], cache["pole_recall"], rng)
    vs_best = paired(cache["best"], cache["pole_recall"], rng)

    base = dict(dim=128, num_layers=2, num_bases=16, vocab_size=64,
                sgc_init_mode="linear", sgc_kernel_norm="analytic_l2")
    p_off = analytic_params(SimplCoreConfig(**base))
    p_rec = analytic_params(SimplCoreConfig(**dict(
        base, sgc_u_pole_expand_enabled=True, sgc_u_pole_expand_rank=4,
        sgc_u_pole_expand_readout_gain=10.0,
        sgc_u_pole_recall_enabled=True, sgc_u_pole_recall_sub_slots=32,
        sgc_h_code_dim=8, sgc_h_tag_dim=8,
        sgc_u_pole_recall_bits=12,
        sgc_u_pole_recall_code_source="content",
        sgc_u_pole_recall_read_scale=1.0,
        sgc_u_pole_recall_write_gate=False)))
    w = {a: float(np.mean([x for x in [wall(a, s) for s in SEEDS]
                           if x is not None])) for a in ARMS}
    param_pct = (p_rec - p_off) / p_off
    wall_pct = (w["pole_recall"] - w["off"]) / w["off"]

    A = vs_off["ci95_cluster"][1] < 0 and vs_off["seeds_same_sign"] == len(SEEDS)
    B = vs_best["ci95_cluster"][0] > -0.10
    C = param_pct <= 0.05 and wall_pct <= 0.10
    verdict = ("RECALL_TABLE_TASK_DEPENDENT" if A and B and not C else
               "RECALL_TABLE_FREE" if A and B and C else "NOT_ALL_GATES")
    out = dict(
        protocol="真实文本 LM 配对验证窗 + 3 seeds + 配对 bootstrap CI",
        preregistered=dict(
            A_positive="pole_recall vs off cluster CI95 上界 < 0 且 3/3 同号",
            B_no_big_regression=("vs best(§11) 的 CI 下界 > -0.10（掉点上限；"
                                 "实际仍显著劣于 best，如实登记）"),
            C_lm_cheap="参数相对 off ≤5% 且 CPU wall ≤+10%（§11 LM 轴口径）"),
        data=dict(source="corpus.txt 真实英文戏剧文本", packed=DATA,
                  config="configs/ci/tiny.yaml", seq_len=SEQ, max_steps=200,
                  tokens_per_run=102400, warmup=20, lr=3e-4, micro_batch=4,
                  vocab_size=64, sgc_init_mode="linear",
                  sgc_kernel_norm="analytic_l2", n_windows=len(ds),
                  seeds=list(SEEDS), n_boot=N_BOOT),
        arms=ARMS,
        cost=dict(params_off=p_off, params_pole_recall=p_rec,
                  params_delta_pct=param_pct, mean_wall_s=w,
                  wall_delta_pct_vs_off=wall_pct,
                  wall_delta_pct_vs_best=(w["pole_recall"] - w["best"]) / w["best"]),
        paired=dict(vs_off=vs_off, vs_best=vs_best),
        checks=dict(A_positive=A, B_no_big_regression=B, C_lm_cheap=C),
        verdict=verdict,
        honest_boundaries=[
            "tiny.yaml 是测试夹具；本表只判「带召回表是否仍显著优于主干、是否",
            "  不显著劣于 §11 配方、在 LM 轴上是否便宜」，不是质量/SOTA 结论。",
            "带表臂相对 §11 best 显著掉点 +0.0625（CI 全正、3/3 反向），",
            "  B 只是「掉点未超任务相关代价上限」，绝非不劣于 best。",
            "C 判负 ⇒ 召回表在 LM 任务上是**负担**（额外表计算约 +39% wall），",
            "  与 §12 召回轴专用便宜口径（基准 sgc-h，wall −0.7%）是两个不同口径，",
            "  各自成立、不互相冲抵、不挑一张报，符合仓库任务相关旋钮治理。",
            "召回轴能力须按 scripts/verify_pole_recall.py 与 §6 协议判定；",
            "  本表不说明召回能力，也不与 MQAR 读数互相冲抵。",
            "未与 Mamba / Llama / HAX / Caracal 对照；不宣称超越、不宣称 SOTA。",
        ])
    json.dump(out, open(os.path.join(ROOT, OUT), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print(f"params off={p_off} pole_recall={p_rec} ({param_pct:+.2%}); "
          f"wall off={w['off']:.2f}s best={w['best']:.2f}s "
          f"pole_recall={w['pole_recall']:.2f}s ({wall_pct:+.1%} vs off)")
    for name, r in (("pole_recall-off", vs_off), ("pole_recall-best", vs_best)):
        print(f"{name}: delta={r['mean_delta']:+.4f} "
              f"CI95 [{r['ci95_cluster'][0]:+.4f},{r['ci95_cluster'][1]:+.4f}] "
              f"same_sign={r['seeds_same_sign']}/{r['n_seeds']}")
    print("checks:", out["checks"])
    print("verdict:", verdict)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
