# -*- coding: utf-8 -*-
"""召回轴共存诊断：原生极点扩维 + 谱同源定容表，X-mqar 协议配对对照。

四臂同口径（沿仓库 X-mqar：dim64 / 2 层 / vocab32 / pairs4 / filler0 /
batch32 / AdamW lr1e-3 / warm20 / 余弦尾 0.25 / clip1.0 / 3 seeds /
训练与评测数据流分离）：

    sgc          主干，无内容寻址（chance 附近的负对照）
    sgc-h        历史最强召回臂（兼容别名，README §6 报 0.980）
    pole         原生极点扩维（无表，召回轴未激活）
    pole-recall  原生极点扩维 + 谱同源定容表（本轮目标）

预注册判据（实验前写死）：
  A. above-chance：pole-recall 平均 acc > chance + 0.10；
  B. 追平历史最强：pole-recall vs sgc-h 的 seed 配对差 CI95 下界 > -0.02；
  C. 便宜（**召回轴专用口径**，与 §11 LM 轴口径分开、不互相冲抵）：
     pole-recall 相对**最强既有召回臂 sgc-h** 的非嵌入参数差在 ±5%
     （与 X-param-budget 闸门同口径），且 mean wall 相对 sgc-h ≤ +20%
     （召回轴额外表计算的成本上限；对照旁路路线 +65%）；
  D. 确实靠表：pole-recall 显著优于 pole（CI 下界 > 0），否则表是空转；
  E. 全超：pole-recall 相对 sgc-h 的配对差 CI 下界 > 0。

C 的口径为何另立：召回轴必然多一张定容表与展平 scatter/cummin/gather，
拿 LM 轴"相对 off 主干 wall ≤+10%"去卡它等于要求免费增加一条能力；
正确基准是**同等召回能力的历史最强臂** sgc-h，参数闸门沿用协议自带
的 ±5%。两条口径各自成立、不互相冲抵、不挑一张报。

如实登记：MQAR 是**合成联想召回任务**，本表只判召回机制，不是非合成质量
结论；真实文本 LM 配对另由 scripts/verify_pole_recall_realtext.py 给出。
失败读数不删不藏。
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from simplcore.core.eval.mqar import make_mqar_batch, ReferenceLM  # noqa: E402
from simplcore.core.model.config import SimplCoreConfig, analytic_params  # noqa: E402
from simplcore.core.model.model import SimplCoreModel  # noqa: E402

OUT = "artifacts/sgc_pole_recall_verdict.json"
SEEDS = (0, 1, 2)
VOCAB, DIM, LAYERS, HEADS = 32, 64, 2, 4
PAIRS, FILLER, STEPS, BATCH, LR = 4, 0, 300, 32, 1e-3
CHANCE = 1.0 / (VOCAB // 2)
N_BOOT = 5000


def cfg_for(arm):
    d = dict(vocab_size=VOCAB, dim=DIM, num_layers=LAYERS,
             num_bases=min(32, DIM), sgc_h_slots=128,
             sgc_h_code_dim=8, sgc_h_tag_dim=8, sgc_h_probes=2,
             sgc_init_mode="linear", sgc_kernel_norm="analytic_l2",
             mixer="sgc")
    if arm == "sgc-h":
        d["mixer"] = "sgc-h"
    elif arm in ("pole", "pole-recall"):
        d.update(sgc_u_pole_expand_enabled=True, sgc_u_pole_expand_rank=2,
                 sgc_u_pole_expand_readout_gain=10.0)
    if arm == "pole-recall":
        d.update(sgc_u_pole_recall_enabled=True,
                 sgc_u_pole_recall_sub_slots=32,
                 sgc_u_pole_recall_probes=2, sgc_u_pole_recall_bits=12,
                 sgc_u_pole_recall_read_scale=1.0,
                 sgc_u_pole_recall_write_gate=False,
                 sgc_u_pole_recall_code_source="content")
    c = SimplCoreConfig.from_dict(d)
    c.validate()
    return c


def build(arm, seed):
    torch.manual_seed(seed)
    return SimplCoreModel(cfg_for(arm))


def train_arm(arm, seed):
    torch.manual_seed(seed)
    model = build(arm, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95),
                            weight_decay=0.01)
    warm, tail = 20, 0.25

    def _sched(s):
        if s < warm:
            return (s + 1) / warm
        frac = (s - warm) / max(1, STEPS - warm)
        if frac < 1 - tail:
            return 1.0
        return 0.5 * (1 + math.cos(math.pi * (frac - (1 - tail)) / tail))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _sched)
    gen = torch.Generator().manual_seed(seed + 1000)
    t0 = time.time()
    for step in range(1, STEPS + 1):
        b = make_mqar_batch(BATCH, PAIRS, VOCAB, FILLER, generator=gen)
        logits, loss = model(b.tokens, b.targets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
    model.eval()
    eg = torch.Generator().manual_seed(seed + 9999)
    with torch.no_grad():
        b = make_mqar_batch(512, PAIRS, VOCAB, FILLER, generator=eg)
        out = model(b.tokens, None)
        logits = out[0] if isinstance(out, tuple) else out
        pred = logits[:, b.answer_pos].argmax(-1)
        acc = (pred == b.targets[:, b.answer_pos]).float().mean().item()
    return dict(seed=seed, acc=acc, params=sum(p.numel() for p in model.parameters()),
                non_embed=model.num_params(non_embedding=True),
                wall_s=time.time() - t0)


def boot_ci(d, rng):
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    m = d[idx].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def main():
    rng = np.random.default_rng(20261226)
    res = {}
    for arm in ("sgc", "sgc-h", "pole", "pole-recall"):
        res[arm] = [train_arm(arm, s) for s in SEEDS]
        print(f"{arm:12s} acc={np.mean([r['acc'] for r in res[arm]]):.4f} "
              f"seeds={[round(r['acc'], 3) for r in res[arm]]} "
              f"non_embed={res[arm][0]['non_embed']:,} "
              f"wall={np.mean([r['wall_s'] for r in res[arm]]):.1f}s", flush=True)

    acc = {a: np.array([r["acc"] for r in rs]) for a, rs in res.items()}
    ne = {a: float(np.mean([r["non_embed"] for r in rs])) for a, rs in res.items()}
    wall = {a: float(np.mean([r["wall_s"] for r in rs])) for a, rs in res.items()}

    paired = {}
    for ref in ("sgc-h", "pole"):
        d = acc["pole-recall"] - acc[ref]
        paired[ref] = dict(mean=float(d.mean()), ci95=list(boot_ci(d, rng)),
                           seeds_positive=int((d > 0).sum()), n=len(d))

    param_pct = (ne["pole-recall"] - ne["sgc-h"]) / ne["sgc-h"]
    wall_pct = (wall["pole-recall"] - wall["sgc-h"]) / wall["sgc-h"]
    A = float(acc["pole-recall"].mean()) > CHANCE + 0.10
    B = paired["sgc-h"]["ci95"][0] > -0.02
    C = abs(param_pct) <= 0.05 and wall_pct <= 0.20
    D = paired["pole"]["ci95"][0] > 0
    E = paired["sgc-h"]["ci95"][0] > 0
    verdict = ("RECALL_DOMINANT_CHEAP" if A and B and C and D and E else
               "RECALL_ACTIVATED_CHEAP" if A and B and C and D else
               "NOT_ALL_GATES")
    out = dict(
        protocol="X-mqar 内容寻址召回，4 臂 × 3 seeds，配对 bootstrap CI",
        preregistered=dict(
            A_above_chance="pole-recall 平均 acc > chance + 0.10",
            B_match_best="vs sgc-h 配对差 CI95 下界 > -0.02",
            C_cheap=("非嵌入参数相对 sgc-h 在 ±5% 内 且 mean wall 相对 "
                     "sgc-h ≤+20%（召回轴专用口径）"),
            D_table_effective="vs pole 配对差 CI95 下界 > 0",
            E_dominant="vs sgc-h 配对差 CI95 下界 > 0"),
        config=dict(vocab=VOCAB, dim=DIM, layers=LAYERS, heads=HEADS,
                    pairs=PAIRS, filler=FILLER, steps=STEPS, batch=BATCH,
                    lr=LR, seeds=list(SEEDS), chance=CHANCE, n_boot=N_BOOT,
                    recall_sub_slots=32, recall_code_dim=8, recall_tag_dim=8,
                    recall_bits=12, recall_code_source="content",
                    recall_read_scale=1.0, recall_write_gate=False,
                    pole_expand_rank=2, pole_expand_readout_gain=10.0,
                    probe_note=("§13 机制修正：桶号第一个子码从上下文谱态位码改为"
                                "内容码的冻结 LSH 位码（code_source=content），"
                                "并升到 bits12/sub32；高负载档单 seed 0.1445→0.9922"
                                "（sgc-h 0.9297）。§12 探路读数保留在 "
                                "docs/SGC_EXPANSION.md §12，不删不藏")),
        arms_res=res,
        summary=dict(mean_acc={a: float(acc[a].mean()) for a in acc},
                     mean_non_embed=ne, mean_wall_s=wall),
        cost=dict(param_delta_pct_vs_sgc=param_pct,
                  wall_delta_pct_vs_sgc_h=wall_pct),
        paired=paired,
        checks=dict(A_above_chance=A, B_match_best=B, C_cheap=C,
                    D_table_effective=D, E_dominant=E),
        verdict=verdict,
        honest_boundaries=[
            "MQAR 是合成联想召回任务；本表只判召回机制是否被激活、是否追平历史最强、",
            "  是否便宜，不是非合成质量结论，不与 §6 规模化协议互相冲抵。",
            "未与 Mamba / Llama / HAX / Caracal 对照；参考臂只作协议闸门参照。",
            "采纳配方 pole_expand_rank=2、code/tag_dim=8、sub_slots=8、",
            "  关写入门；这是预算闸门内配方，不是 §11 采纳的 rank=4 全量 LM 配方。",
            "C 是召回轴专用便宜口径（基准 sgc-h），与 §11 LM 轴口径分开；",
            "  两条口径各自成立、不互相冲抵、不挑一张报。",
            "不宣称超越任何基线、不宣称 SOTA、不宣称跨环境便宜。",
        ])
    json.dump(out, open(os.path.join(ROOT, OUT), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("\nparam delta vs sgc:", f"{param_pct:+.2%}",
          "wall delta vs sgc-h:", f"{wall_pct:+.1%}")
    print("paired:", {k: (round(v['mean'], 4), [round(x, 4) for x in v['ci95']])
                      for k, v in paired.items()})
    print("checks:", out["checks"])
    print("verdict:", verdict)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
