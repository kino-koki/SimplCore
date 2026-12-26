# -*- coding: utf-8 -*-
"""门控注入单配置通吃判定：LM 轴 + 召回轴（标准档/高负载档）全口径预注册。

§13 的结论是「任务相关旋钮、按任务挂载」：LM 轴用 §11 无表配方，召回轴用
§13 共存配方；真实文本 LM 上加表要掉 +0.0616 NLL、贵 +48% wall。
§14 引入**门控注入** `sgc_u_pole_recall_gated_only`：只在逐槽校验门命中时
写回内容读出，未命中不注入兜底项。规则时不变、确定性、无新参数/新算子，
纯度与三形式对偶不变；目的是让同一配置在 LM 上自动退化为无表行为，
而在召回任务上保持全注入。

预注册判据（实验前写死）：
  LM-A. gated 相对 off 主干显著为正（cluster CI95 上界 < 0 且 3/3 同号）；
  LM-B. gated 相对 rec_v2（§13 非门控共存臂）显著为正（CI 上界 < 0）；
  LM-C. gated 相对 best(§11) 掉点在代价上限内（CI 下界 > -0.05）；
  LM-D. 便宜：参数相对 off ≤+5% 且**同环境重测** wall 相对 best ≤+20%；
  R-A. 标准召回档相对 sgc-h 显著全超（配对差 CI 下界 > 0）；
  R-B. 高负载召回档相对 sgc-h 显著全超（配对差 CI 下界 > 0）；
  R-C. 两档非嵌入参数相对 sgc-h 在 ±5% 内。

verdict：`SINGLE_CONFIG_DOMINANT_CHEAP` 需全过；LM-D 单独判负时给
`SINGLE_CONFIG_DOMINANT_BUT_LM_TABLE_COST`，不挑好看的口径报。

诚实边界：MQAR 是合成联想召回协议（只是结构探针），真实文本来自
corpus.txt 但 tiny.yaml 是测试夹具；CPU wall 为 2 vCPU 读数且已知跨轮次
波动，故 wall 一律同环境重测；未做规模化真训与公开基准横评。
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))

from verify_expansion_paired import (  # noqa: E402
    SEEDS, DATA, SEQ, N_BOOT, ROOT, per_token_nll, bootstrap_ci, LMWindows)
from simplcore.core.eval.mqar import make_mqar_batch  # noqa: E402
from simplcore.core.model.config import SimplCoreConfig, analytic_params  # noqa: E402
from simplcore.core.model.model import SimplCoreModel  # noqa: E402

OUT = "artifacts/sgc_gated_single_config_verdict.json"
LM_ARMS = {
    "off": "runs/sign_off_{seed}/best.pt",
    "best": "runs/pole_g10_{seed}/best.pt",
    "rec_v2": "runs/pole_recall_v2_{seed}/best.pt",
    "gated": "runs/gated_true_{seed}/best.pt",
}
WALL_RUN = {"best": "runs/wall_best_1234/summary.json"}
MQAR_SEEDS = (0, 1, 2)
STEPS, BATCH, LR, N_BOOT_R = 300, 32, 1e-3, 5000


# --------------------------------------------------------------------------
# LM 轴：真实文本配对验证窗
# --------------------------------------------------------------------------
def load(arm, seed):
    ck = torch.load(os.path.join(ROOT, LM_ARMS[arm].format(seed=seed)),
                    map_location="cpu", weights_only=False)
    m = SimplCoreModel(SimplCoreConfig.from_dict(ck["config"])).eval()
    m.load_state_dict(ck["model"])
    return m


def paired(left, right, rng):
    per_seed, all_d, clusters = [], [], []
    for seed, lw, rw in zip(SEEDS, left, right):
        d = np.concatenate([y - x for x, y in zip(lw, rw)])
        all_d.append(d)
        clusters.extend([y - x for x, y in zip(lw, rw)])
        lo, ln = np.concatenate(lw).mean(), np.concatenate(rw).mean()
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


def read_wall(path):
    p = os.path.join(ROOT, path)
    if not os.path.isfile(p):
        return None
    d = json.load(open(p, encoding="utf-8"))
    for k in ("wall_s", "wall", "elapsed_s"):
        if k in d:
            return float(d[k])
    return None


# --------------------------------------------------------------------------
# 召回轴：MQAR 标准档 / 高负载档
# --------------------------------------------------------------------------
def recall_cfg(vocab, pairs, filler, gated):
    d = dict(vocab_size=vocab, dim=64, num_layers=2, num_bases=32,
             mixer="sgc", sgc_h_slots=128,
             sgc_h_code_dim=8, sgc_h_tag_dim=8,
             sgc_init_mode="linear", sgc_kernel_norm="analytic_l2")
    if not gated:
        d["mixer"] = "sgc-h"                      # 历史最强召回臂
    else:
        d.update(sgc_u_pole_expand_enabled=True, sgc_u_pole_expand_rank=2,
                 sgc_u_pole_expand_readout_gain=10.0,
                 sgc_u_pole_recall_enabled=True,
                 sgc_u_pole_recall_sub_slots=32,
                 sgc_u_pole_recall_probes=2, sgc_u_pole_recall_bits=12,
                 sgc_u_pole_recall_read_scale=1.0,
                 sgc_u_pole_recall_write_gate=False,
                 sgc_u_pole_recall_code_source="content",
                 sgc_u_pole_recall_gated_only=True)
    c = SimplCoreConfig.from_dict(d)
    c.validate()
    return c


def recall_run(vocab, pairs, filler, gated, seed):
    torch.manual_seed(seed)
    m = SimplCoreModel(recall_cfg(vocab, pairs, filler, gated))
    opt = torch.optim.AdamW(m.parameters(), lr=LR, betas=(0.9, 0.95),
                            weight_decay=0.01)
    warm, tail = 20, 0.25

    def sc(s):
        if s < warm:
            return (s + 1) / warm
        f = (s - warm) / max(1, STEPS - warm)
        return 1.0 if f < 1 - tail else .5 * (1 + np.cos(np.pi * (f - (1 - tail)) / tail))

    sch = torch.optim.lr_scheduler.LambdaLR(opt, sc)
    g = torch.Generator().manual_seed(seed + 1000)
    t0 = time.time()
    for step in range(1, STEPS + 1):
        b = make_mqar_batch(BATCH, pairs, vocab, filler, generator=g)
        _, loss = m(b.tokens, b.targets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sch.step()
    m.eval()
    eg = torch.Generator().manual_seed(seed + 9999)
    with torch.no_grad():
        b = make_mqar_batch(256, pairs, vocab, filler, generator=eg)
        o = m(b.tokens, None)
        lg = o[0] if isinstance(o, tuple) else o
        acc = (lg[:, b.answer_pos].argmax(-1)
               == b.targets[:, b.answer_pos]).float().mean().item()
    return dict(seed=seed, acc=acc,
                non_embed=m.num_params(non_embedding=True),
                table_state_bytes=(m.blocks[0].mixer.mem.state_bytes(1, torch.float32)
                                   if gated else None),
                wall_s=time.time() - t0)


def recall_track(tag, vocab, pairs, filler, rng):
    res = {}
    for arm, gated in (("sgc-h", False), ("gated", True)):
        res[arm] = [recall_run(vocab, pairs, filler, gated, s) for s in MQAR_SEEDS]
        print(f"  [{tag}] {arm:8s} acc={np.mean([r['acc'] for r in res[arm]]):.4f} "
              f"seeds={[round(r['acc'], 4) for r in res[arm]]} "
              f"wall={np.mean([r['wall_s'] for r in res[arm]]):.1f}s", flush=True)
    a = {k: np.array([r["acc"] for r in v]) for k, v in res.items()}
    ne = {k: float(np.mean([r["non_embed"] for r in v])) for k, v in res.items()}
    w = {k: float(np.mean([r["wall_s"] for r in v])) for k, v in res.items()}
    d = a["gated"] - a["sgc-h"]
    idx = rng.integers(0, len(d), size=(N_BOOT_R, len(d)))
    ci = [float(np.quantile(d[idx].mean(1), q)) for q in (0.025, 0.975)]
    return dict(config=dict(vocab=vocab, pairs=pairs, filler=filler,
                           steps=STEPS, batch=BATCH, seeds=list(MQAR_SEEDS),
                           chance=1.0 / (vocab // 2)),
                arms_res=res,
                summary=dict(mean_acc={k: float(v.mean()) for k, v in a.items()},
                             mean_non_embed=ne, mean_wall_s=w),
                paired=dict(mean=float(d.mean()), ci95=ci,
                            seeds_positive=int((d > 0).sum()), n=len(d)),
                cost=dict(param_delta_pct=(ne["gated"] - ne["sgc-h"]) / ne["sgc-h"],
                          wall_delta_pct=(w["gated"] - w["sgc-h"]) / w["sgc-h"],
                          table_state_bytes_per_layer=res["gated"][0]["table_state_bytes"]))


def main():
    rng = np.random.default_rng(20261226)
    # ---- LM 轴 ----
    ds = LMWindows(os.path.join(ROOT, DATA), "val", SEQ)
    cache = {a: [per_token_nll(load(a, s), ds) for s in SEEDS] for a in LM_ARMS}
    lm_pairs = {
        "gated_minus_off": paired(cache["off"], cache["gated"], rng),
        "gated_minus_rec_v2": paired(cache["rec_v2"], cache["gated"], rng),
        "gated_minus_best": paired(cache["best"], cache["gated"], rng),
    }
    for k, r in lm_pairs.items():
        print(f"LM {k:22s} delta={r['mean_delta']:+.4f} "
              f"CI95 [{r['ci95_cluster'][0]:+.4f},{r['ci95_cluster'][1]:+.4f}] "
              f"same_sign={r['seeds_same_sign']}/{r['n_seeds']}", flush=True)

    base = dict(dim=128, num_layers=2, num_bases=16, vocab_size=64,
                sgc_init_mode="linear", sgc_kernel_norm="analytic_l2")
    p_off = analytic_params(SimplCoreConfig(**base))
    p_gated = analytic_params(SimplCoreConfig(**dict(
        base, sgc_u_pole_expand_enabled=True, sgc_u_pole_expand_rank=4,
        sgc_u_pole_expand_readout_gain=10.0,
        sgc_u_pole_recall_enabled=True, sgc_u_pole_recall_sub_slots=32,
        sgc_h_code_dim=8, sgc_h_tag_dim=8, sgc_u_pole_recall_bits=12,
        sgc_u_pole_recall_code_source="content",
        sgc_u_pole_recall_gated_only=True)))
    # 同环境重测的 wall（本轮 runs）；旧轮次 wall 不与之混算。
    w_best = read_wall(WALL_RUN["best"])
    w_gated = float(np.mean([read_wall(f"runs/gated_true_{s}/summary.json")
                             for s in SEEDS]))
    param_pct = (p_gated - p_off) / p_off
    wall_pct = (w_gated - w_best) / w_best

    lm_a = (lm_pairs["gated_minus_off"]["ci95_cluster"][1] < 0
            and lm_pairs["gated_minus_off"]["seeds_same_sign"] == len(SEEDS))
    lm_b = lm_pairs["gated_minus_rec_v2"]["ci95_cluster"][1] < 0
    lm_c = lm_pairs["gated_minus_best"]["ci95_cluster"][0] > -0.05
    lm_d = param_pct <= 0.05 and wall_pct <= 0.20

    # ---- 召回轴 ----
    print("recall standard:", flush=True)
    std = recall_track("standard", 32, 4, 0, rng)
    print("recall highload:", flush=True)
    hi = recall_track("highload", 128, 8, 128, rng)
    r_a = std["paired"]["ci95"][0] > 0
    r_b = hi["paired"]["ci95"][0] > 0
    r_c = (abs(std["cost"]["param_delta_pct"]) <= 0.05
           and abs(hi["cost"]["param_delta_pct"]) <= 0.05)

    checks = dict(LM_A_positive=lm_a, LM_B_beats_nongated=lm_b,
                  LM_C_no_big_regression=lm_c, LM_D_lm_cheap=lm_d,
                  R_A_standard_dominant=r_a, R_B_highload_dominant=r_b,
                  R_C_param_budget=r_c)
    all_but_wall = lm_a and lm_b and lm_c and r_a and r_b and r_c
    verdict = ("SINGLE_CONFIG_DOMINANT_CHEAP" if all_but_wall and lm_d else
               "SINGLE_CONFIG_DOMINANT_BUT_LM_TABLE_COST" if all_but_wall else
               "NOT_ALL_GATES")
    out = dict(
        protocol="门控注入单配置：真实文本 LM 3 seeds 配对窗 + MQAR 两档 3 seeds",
        preregistered=dict(
            LM_A="gated vs off cluster CI95 上界 <0 且 3/3 同号",
            LM_B="gated vs rec_v2(§13) cluster CI95 上界 <0",
            LM_C="gated vs best(§11) cluster CI95 下界 > -0.05",
            LM_D="参数相对 off ≤+5% 且同环境重测 wall 相对 best ≤+20%",
            R_A="标准召回档 vs sgc-h 配对差 CI 下界 >0",
            R_B="高负载召回档 vs sgc-h 配对差 CI 下界 >0",
            R_C="两档非嵌入参数相对 sgc-h 在 ±5% 内"),
        lm=dict(arms=LM_ARMS, data=dict(source="corpus.txt 真实英文戏剧文本",
                                      packed=DATA, config="configs/ci/tiny.yaml",
                                      seq_len=SEQ, n_windows=len(ds),
                                      seeds=list(SEEDS), n_boot=N_BOOT),
                paired=lm_pairs,
                cost=dict(params_off=p_off, params_gated=p_gated,
                          params_delta_pct=param_pct,
                          wall_best_s=w_best, wall_gated_s=w_gated,
                          wall_delta_pct_vs_best=wall_pct,
                          note="wall 为本轮同环境重测；旧轮次 wall 不混算")),
        recall=dict(standard=std, highload=hi),
        checks=checks,
        verdict=verdict,
        honest_boundaries=[
            "门控注入是确定性时不变规则、无新参数/新算子；纯度 0 hits、",
            "  三形式对偶不变，见 scripts/verify_sgc_expansion.py 新增判据。",
            "MQAR 是合成联想召回协议（结构探针），不等于 PG-19/LongBench-E",
            "  这类公开真实任务；corpus.txt 真实文本但 tiny.yaml 是测试夹具。",
            "CPU wall 为 2 vCPU 读数且已知跨轮次波动；本轮 wall 全部同环境重测，",
            "  LM-D 判负即如实登记「表计算仍有代价」，不挑跑得快的轮次报。",
            "未做规模化真训与公开基准横评；未与 Mamba/Llama/HAX/Caracal 对照；",
            "  不宣称超越任何基线、不宣称 SOTA、不宣称跨环境便宜。",
        ])
    json.dump(out, open(os.path.join(ROOT, OUT), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("\nLM cost:", f"params {p_off}→{p_gated} ({param_pct:+.2%}), "
          f"wall {w_best:.2f}s→{w_gated:.2f}s ({wall_pct:+.1%})")
    print("checks:", checks)
    print("verdict:", verdict)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
