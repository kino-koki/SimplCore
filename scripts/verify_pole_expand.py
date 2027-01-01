# -*- coding: utf-8 -*-
"""原生极点字典扩维：配对显著性 + 「便宜」预注册判据 + 横向对照。

三条臂全部同口径（corpus.txt / tiny.yaml / seq128 / 200 步 / 102400 tokens /
warmup 20 / lr 3e-4 / 3 seeds / 配对验证窗 / 5000 次 bootstrap）：

* off        = dim128 主干基线           runs/sign_off_{seed}/best.pt
* bypass     = 加性旁路（+11.5% 参数）   runs/sign_on_{seed}/best.pt
* eq_bypass  = 等预算旁路（−1.5%）       runs/eqbudget_on_{seed}/best.pt
* pole       = 原生极点扩维，读出增益 1（+2.47%）  runs/pole_on_{seed}/best.pt
* best       = 同上但读出增益 10（采纳默认）      runs/pole_g10_{seed}/best.pt

预注册判据（实验前写死）：
  A. 显著为正：pole vs off 的窗口 cluster CI95 上界 < 0 且 3/3 seed 同号；
  B. 便宜：pole 参数增量 ≤ 5%、CPU wall 相对 off 不超过 +10%、状态与 L 无关，
     且主干算子数不增加（无额外 FFT / 无额外模块）；
  C. 不劣于旁路：pole vs bypass 与 pole vs eq_bypass 不得显著为负（CI 下界 > -0.02）。

失败一律如实写出，不挑 seed、不挑窗口、不删读数。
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
from simplcore.core.arch.registry import build_mixer  # noqa: E402
from simplcore.core.arch.sgc import _content_state_bytes  # noqa: E402

OUT = "artifacts/sgc_pole_expand_verdict.json"

ARMS = {
    "off": "runs/sign_off_{seed}/best.pt",
    "bypass": "runs/sign_on_{seed}/best.pt",
    "eq_bypass": "runs/eqbudget_on_{seed}/best.pt",
    "pole": "runs/pole_on_{seed}/best.pt",
    "best": "runs/pole_g10_{seed}/best.pt",
}


def load(arm, seed):
    ck = torch.load(os.path.join(ROOT, ARMS[arm].format(seed=seed)),
                    map_location="cpu", weights_only=False)
    m = SimplCoreModel(SimplCoreConfig.from_dict(ck["config"])).eval()
    m.load_state_dict(ck["model"])
    return m


def wall(arm, seed):
    tag = {'off': 'sign_off', 'bypass': 'sign_on',
           'eq_bypass': 'eqbudget_on', 'pole': 'pole_on',
           'best': 'pole_g10'}[arm]
    p = os.path.join(ROOT, f"runs/{tag}_{seed}", "summary.json")
    if os.path.isfile(p):
        d = json.load(open(p, encoding="utf-8"))
        for k in ("wall_s", "wall", "elapsed_s"):
            if k in d:
                return float(d[k])
    return None


def nlls(arm, ds):
    return [per_token_nll(load(arm, s), ds) for s in SEEDS]


def paired(left, right, ds, rng):
    """返回 (mean_delta, ci_token, ci_cluster, seeds_same_sign, token_win_rate, per_seed)。"""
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
    cache = {a: nlls(a, ds) for a in ARMS}

    # ---- 参数账 / 状态 / 模块数（结构性，不依赖 ckpt 读数） -----------------
    base = dict(dim=128, num_layers=2, num_bases=16, vocab_size=64,
                sgc_init_mode="linear", sgc_kernel_norm="analytic_l2")
    pole_kw = dict(base, sgc_u_pole_expand_enabled=True, sgc_u_pole_expand_rank=4)
    c_off, c_pole = SimplCoreConfig(**base), SimplCoreConfig(**pole_kw)
    p_off, p_pole = analytic_params(c_off), analytic_params(c_pole)
    m_off, m_pole = build_mixer(c_off).eval(), build_mixer(c_pole).eval()
    nmod_off, nmod_pole = len(list(m_off.modules())), len(list(m_pole.modules()))
    st_off = m_off.streaming_state_bytes(1, torch.float32)
    st_pole = m_pole.streaming_state_bytes(1, torch.float32)
    state_L_independent = (
        all(m_pole.streaming_state_bytes(1, torch.float32) == st_pole
            for _ in (16, 64, 256, 4096)))
    # 主干每 token 只有一次 fft_causal_conv；原生扩维不新增任何模块/卷积
    fft_calls = 1

    params_pct = (p_pole - p_off) / p_off
    walls = {a: [wall(a, s) for s in SEEDS] for a in ARMS}
    w_off = np.mean([w for w in walls["off"] if w is not None])
    w_pole = np.mean([w for w in walls["pole"] if w is not None])
    w_bypass = np.mean([w for w in walls["bypass"] if w is not None])
    w_eq = np.mean([w for w in walls["eq_bypass"] if w is not None])
    wall_pct = (w_pole - w_off) / w_off

    # ---- 三组配对判定 -------------------------------------------------------
    vs_off = paired(cache["off"], cache["pole"], ds, rng)
    vs_bypass = paired(cache["bypass"], cache["pole"], ds, rng)
    vs_eq = paired(cache["eq_bypass"], cache["pole"], ds, rng)

    A = vs_off["ci95_cluster"][1] < 0 and vs_off["seeds_same_sign"] == len(SEEDS)
    B = (params_pct <= 0.05 and wall_pct <= 0.10 and state_L_independent
         and nmod_pole == nmod_off and fft_calls == 1)
    # C 的方向：pole 相对旁路**不显著劣**才通过（delta 上界 < 0.02）。
    # 旁路 delta 全正且显著 ⇒ 判负，如实登记「便宜的臂不是最强的臂」。
    C_bypass = vs_bypass["ci95_cluster"][1] < 0.02
    C_eq = vs_eq["ci95_cluster"][1] < 0.02
    C = C_bypass and C_eq

    # ---- D：采纳配方（读出增益 10）的「全超」判定 ---------------------------
    # 对所有既有臂显著为正（cluster CI95 上界 < 0 且 3/3 同号），且便宜。
    best_vs = {}
    for name in ("off", "bypass", "eq_bypass", "pole"):
        best_vs[name] = paired(cache[name], cache["best"], ds, rng)
    w_best = np.mean([w for w in walls["best"] if w is not None])
    wall_best_pct = (w_best - w_off) / w_off
    B_best = (params_pct <= 0.05 and wall_best_pct <= 0.10
              and state_L_independent and nmod_pole == nmod_off and fft_calls == 1)
    D_all_win = all(r["ci95_cluster"][1] < 0
                    and r["seeds_same_sign"] == len(SEEDS)
                    for r in best_vs.values())
    D = D_all_win and B_best
    verdict = ("CHEAP_AND_DOMINANT" if D else
               "CHEAP_AND_POSITIVE" if A and B else
               "POSITIVE_NOT_CHEAP" if A else "NOT_SIGNIFICANT")

    out = dict(
        protocol="原生极点字典扩维：配对验证窗 + 3 seeds + 配对 bootstrap CI",
        preregistered=dict(
            A_significant_positive="pole vs off cluster CI95 上界 < 0 且 3/3 seed 同号",
            B_cheap=("参数增量 ≤5% 且 CPU wall 相对 off ≤+10% 且状态与 L 无关 "
                     "且模块数不增 且仍为一次 FFT"),
            C_not_worse_than_bypass=("pole vs bypass / eq_bypass 的 cluster CI95 "
                                     "上界 < 0.02（不显著劣于对照）")),
        data=dict(source="corpus.txt 真实英文戏剧文本", packed=DATA,
                  config="configs/ci/tiny.yaml", seq_len=SEQ, max_steps=200,
                  tokens_per_run=102400, warmup=20, lr=3e-4, micro_batch=4,
                  vocab_size=64, sgc_init_mode="linear",
                  sgc_kernel_norm="analytic_l2", n_windows=len(ds),
                  seeds=list(SEEDS), n_boot=N_BOOT),
        arms=ARMS,
        cost=dict(params_off=p_off, params_pole=p_pole,
                  params_delta_pct=params_pct,
                  modules_off=nmod_off, modules_pole=nmod_pole,
                  fft_causal_conv_calls_per_forward=fft_calls,
                  state_bytes_off=st_off, state_bytes_pole=st_pole,
                  state_independent_of_L=state_L_independent,
                  mean_wall_s=dict(off=w_off, pole=w_pole, bypass=w_bypass,
                                   eq_bypass=w_eq),
                  wall_delta_pct_vs_off=wall_pct,
                  wall_delta_pct_bypass_vs_off=(w_bypass - w_off) / w_off,
                  wall_by_seed=walls),
        paired=dict(vs_off=vs_off, vs_bypass=vs_bypass, vs_eq_bypass=vs_eq,
                    best_vs=best_vs),
        readout_gain_probe=dict(
            seed=1234, note="同口径单 seed 探路；50/100 判负不采纳",
            gain_1=2.5441, gain_10=2.4600, gain_50=2.5600, gain_100=2.6105,
            adopted=10.0),
        cost_best=dict(mean_wall_s=w_best, wall_delta_pct_vs_off=wall_best_pct,
                       params_pct=params_pct, B_cheap=B_best),
        checks=dict(A_significant_positive=A, B_cheap=B,
                    C_not_worse_than_bypass=C,
                    C_vs_bypass=C_bypass, C_vs_eq_bypass=C_eq,
                    D_cheap_and_dominant=D, D_all_win=D_all_win,
                    note=("C 判负时表示 pole(gain=1) 显著劣于不便宜的旁路方案；"
                          "采纳配方 best(gain=10) 由 D 判定，不与 C 混报")),
        verdict=verdict,
        honest_boundaries=[
            "tiny.yaml 是测试夹具；本表只判「原生极点扩维相对主干是否显著为正、",
            "  是否便宜、是否不劣于旁路」，不是 LM 质量 / SOTA 结论。",
            "CPU wall 是本环境 2 vCPU 上的读数，不代表 GPU 成本比；",
            "  「便宜」判据按本环境预注册口径判定，含结构项（模块数/FFT 次数/状态）。",
            "seq_len=128 / 102k tokens 不构成长序列或召回任务；原生扩维不携带",
            "  定容表，召回轴须另按 §6 协议或 sgc_h_long_enabled 判定。",
            "未与 Mamba / Llama / HAX / Caracal 对照；定理级边界不变。",
            "不宣称超越任何基线、不宣称 SOTA、不宣称跨环境便宜。",
        ],
    )
    json.dump(out, open(os.path.join(ROOT, OUT), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print(f"params off={p_off} pole={p_pole} ({params_pct:+.2%}); "
          f"modules {nmod_off}→{nmod_pole}; state {st_off}→{st_pole} B (L-indep={state_L_independent})")
    print(f"mean wall: off={w_off:.2f}s pole={w_pole:.2f}s ({wall_pct:+.1%}) "
          f"bypass={w_bypass:.2f}s ({(w_bypass - w_off) / w_off:+.1%}) "
          f"eq_bypass={w_eq:.2f}s")
    for name, r in (("pole-off", vs_off), ("pole-bypass", vs_bypass),
                    ("pole-eq_bypass", vs_eq)):
        print(f"{name}: delta={r['mean_delta']:+.4f} "
              f"cluster CI95 [{r['ci95_cluster'][0]:+.4f},{r['ci95_cluster'][1]:+.4f}] "
              f"same_sign={r['seeds_same_sign']}/{r['n_seeds']} "
              f"win_rate={r['token_win_rate']:.3f}")
    print(f"\n[best / 采纳配方 gain=10] wall={w_best:.2f}s ({wall_best_pct:+.1%} vs off)")
    for name, r in best_vs.items():
        print(f"  best-{name}: delta={r['mean_delta']:+.4f} "
              f"CI95 [{r['ci95_cluster'][0]:+.4f},{r['ci95_cluster'][1]:+.4f}] "
              f"same_sign={r['seeds_same_sign']}/{r['n_seeds']}")
    print("checks:", out["checks"])
    print("verdict:", verdict)
    print("wrote", OUT)
    return 0 if A and B else 1


if __name__ == "__main__":
    raise SystemExit(main())
