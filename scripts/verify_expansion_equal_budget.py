# -*- coding: utf-8 -*-
"""等参数预算对照：扩容臂削宽到与主干 ±5% 内，配对验证窗 + bootstrap CI。

仓库治理口径（同参数量 ±5% / 同 token 预算 / 配对验证窗 / 多 seed 配对
bootstrap CI / 预注册判据）在这里落地：

* off = dim=128 主干基线（505,794 params，runs/sign_off_{seed}/best.pt）；
* on  = dim=120 + rank=4 谱态扩维（498,066 params，−1.5%，
        runs/eqbudget_on_{seed}/best.pt）；
* 两臂 token 预算、语料、优化器、warmup、lr、seeds、验证窗完全相同；
* 参数差 −1.5% 在 ±5% 带内 ⇒ 增益不能由"多给 11.5% 参数"解释。

预注册判据：**参数差在 ±5% 内、窗口 cluster CI95 上界 < 0、3/3 seed 配对差同号，
且同 dim(120) 控制臂 3/3 配对差为负（排除降宽混杂）** ⇒
`SIGNIFICANT_POSITIVE_EQUAL_BUDGET`；否则判负/未定，如实写出。
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))

from verify_expansion_paired import (  # noqa: E402
    SEEDS, DATA, SEQ, N_BOOT, ROOT, load_arm, per_token_nll,
    bootstrap_ci, LMWindows)

OUT = "artifacts/sgc_expansion_equal_budget_verdict.json"


def load_eq(seed):
    path = os.path.join(ROOT, f"runs/eqbudget_on_{seed}", "best.pt")
    import torch
    from simplcore.core.model.config import SimplCoreConfig
    from simplcore.core.model.model import SimplCoreModel
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = SimplCoreConfig.from_dict(ck["config"])
    model = SimplCoreModel(cfg).eval()
    model.load_state_dict(ck["model"])
    return model


def main():
    rng = np.random.default_rng(20261226)
    ds = LMWindows(os.path.join(ROOT, DATA), "val", SEQ)
    from simplcore.core.model.config import SimplCoreConfig, analytic_params
    p_off = analytic_params(SimplCoreConfig(dim=128, num_layers=2,
        num_bases=16, vocab_size=64, sgc_init_mode="linear",
        sgc_kernel_norm="analytic_l2"))
    p_on = analytic_params(SimplCoreConfig(dim=120, num_layers=2,
        num_bases=16, vocab_size=64, num_heads=4, sgc_init_mode="linear",
        sgc_kernel_norm="analytic_l2", sgc_u_expansion_enabled=True,
        sgc_u_expansion_rank=4, sgc_u_expansion_sub_slots=4,
        sgc_h_code_dim=16, sgc_h_tag_dim=16, sgc_u_expansion_probes=2,
        sgc_u_expansion_bits=8))
    within = abs(p_on - p_off) / p_off <= 0.05
    print(f"params off={p_off} on={p_on} delta={(p_on - p_off) / p_off:+.3%} "
          f"within_5pct={within}")

    per_seed, all_d, clusters = [], [], []
    for seed in SEEDS:
        m_off, m_on = load_arm(seed, "off"), load_eq(seed)
        a, b = per_token_nll(m_off, ds), per_token_nll(m_on, ds)
        d = np.concatenate([y - x for x, y in zip(a, b)])
        all_d.append(d); clusters.extend([y - x for x, y in zip(a, b)])
        lo, ln = np.concatenate(a).mean(), np.concatenate(b).mean()
        per_seed.append(dict(seed=seed, loss_off=float(lo), loss_on=float(ln),
                             delta=float(ln - lo), ppl_off=float(math.exp(lo)),
                             ppl_on=float(math.exp(ln)), tokens=int(d.size)))
        print(f"seed {seed}: off={lo:.4f} on={ln:.4f} delta={ln - lo:+.4f} "
              f"ppl {math.exp(lo):.3f}->{math.exp(ln):.3f}")

    d_all = np.concatenate(all_d)
    mean = float(d_all.mean()); n = int(d_all.size)
    ci_tok, ci_clu = bootstrap_ci(d_all, rng), bootstrap_ci(d_all, rng, cluster=clusters)
    same = sum(1 for s in per_seed if s["delta"] < 0)
    win = int((d_all < 0).sum())

    # -- 混杂排除控制：同 dim(120)、同主干，只差扩容旋钮 --------------------
    # 若降宽本身才是原因，dim120_off 应接近 eqbudget_on；若扩容轴才是原因，
    # dim120_off 应明显更差，且 (dim120_on − dim120_off) 配对差显著为负。
    ctrl_d, ctrl_clusters, ctrl_per_seed = [], [], []
    ctrl_root = os.path.join(ROOT, "runs/dim120_off_1234", "best.pt")
    if os.path.isfile(ctrl_root):
        import torch
        from simplcore.core.model.config import SimplCoreConfig
        from simplcore.core.model.model import SimplCoreModel
        for seed in SEEDS:
            ck = torch.load(os.path.join(ROOT, f"runs/dim120_off_{seed}", "best.pt"),
                            map_location="cpu", weights_only=False)
            m = SimplCoreModel(SimplCoreConfig.from_dict(ck["config"])).eval()
            m.load_state_dict(ck["model"])
            a = per_token_nll(m, ds)
            b = per_token_nll(load_eq(seed), ds)
            d = np.concatenate([y - x for x, y in zip(a, b)])
            ctrl_d.append(d); ctrl_clusters.extend([y - x for x, y in zip(a, b)])
            ctrl_per_seed.append(dict(seed=seed, loss_dim120_off=float(np.concatenate(a).mean()),
                                      loss_dim120_on=float(np.concatenate(b).mean()),
                                      delta=float(d.mean())))
        print("\n[control] 同 dim=120，仅差扩容旋钮：")
        for s in ctrl_per_seed:
            print(f"  seed {s['seed']}: off={s['loss_dim120_off']:.4f} "
                  f"on={s['loss_dim120_on']:.4f} delta={s['delta']:+.4f}")
    cd = np.concatenate(ctrl_d) if ctrl_d else None
    ctrl_ci = bootstrap_ci(cd, rng, cluster=ctrl_clusters) if cd is not None else None
    ctrl_ok = bool(cd is not None and ctrl_ci[1] < 0
                   and all(s["delta"] < 0 for s in ctrl_per_seed))
    verdict = ("SIGNIFICANT_POSITIVE_EQUAL_BUDGET"
               if within and ci_clu[1] < 0 and same == len(SEEDS) and ctrl_ok
               else "NOT_SIGNIFICANT")
    out = dict(
        protocol="等参数预算对照（±5%）+ 配对验证窗 + 3 seeds + 配对 bootstrap CI",
        preregistered_criterion=("参数差在 ±5% 内 且 cluster CI95 上界 < 0 且 3/3 seed 同号 "
                                 "且同 dim 控制臂 3/3 配对差为负（排除降宽混杂）"),
        data=dict(source="corpus.txt 真实英文戏剧文本", packed=DATA,
                  config_off="configs/ci/tiny.yaml (dim=128)",
                  config_on="同夹具 + dim=120 + 扩容旋钮", seq_len=SEQ,
                  max_steps=200, tokens_per_run=102400, warmup=20, lr=3e-4,
                  micro_batch=4, vocab_size=64, sgc_init_mode="linear",
                  sgc_kernel_norm="analytic_l2", n_windows=len(ds),
                  seeds=list(SEEDS)),
        arms=dict(off="mixer=sgc 主干基线 dim=128", on="dim=120 + rank=4 谱态 LTI 扩维"),
        params=dict(off=p_off, on=p_on, delta_pct=(p_on - p_off) / p_off,
                    within_5pct=within),
        on_knobs=dict(sgc_u_expansion_enabled=True, sgc_u_expansion_rank=4,
                      sgc_u_expansion_sub_slots=4, sgc_u_expansion_probes=2,
                      sgc_u_expansion_bits=8, sgc_h_code_dim=16,
                      sgc_h_tag_dim=16, dim=120),
        per_seed=per_seed,
        paired=dict(n_tokens=n, mean_delta=mean,
                    se=float(d_all.std(ddof=1) / math.sqrt(n)),
                    ci95_token=list(ci_tok), ci95_cluster=list(ci_clu),
                    n_boot=N_BOOT, tokens_won_by_on=win, token_win_rate=win / n,
                    seeds_same_sign=same, n_seeds=len(SEEDS),
                    mean_ppl_off=float(np.mean([s["ppl_off"] for s in per_seed])),
                    mean_ppl_on=float(np.mean([s["ppl_on"] for s in per_seed]))),
        control_same_dim120=dict(
            purpose="排除 dim 变化混杂：同 dim=120 / 同主干，仅差扩容旋钮",
            off="无扩容 dim=120 (445,386 params)",
            on="等预算扩容臂 (498,066 params)",
            per_seed=ctrl_per_seed,
            mean_delta=float(cd.mean()) if cd is not None else None,
            ci95_cluster=list(ctrl_ci) if ctrl_ci else None,
            all_seeds_negative=bool(ctrl_per_seed and all(s["delta"] < 0 for s in ctrl_per_seed)),
            supports_knob_attribution=ctrl_ok,
            dim120_off_vs_dim128_off=(
                float(np.mean([s["loss_dim120_off"] for s in ctrl_per_seed])
                      - np.mean([s["loss_off"] for s in per_seed])) if ctrl_per_seed else None)),
        verdict=verdict,
        honest_boundaries=[
            "tiny.yaml 是测试夹具；本表只判「等参数预算下扩容臂是否显著优于主干」，",
            "  不是 LM 质量 / SOTA 结论，也不与 §6 规模化协议互相冲抵。",
            "两臂 dim 不同（128 vs 120）⇒ 主干不逐位一致，这是「重新分配容量」的",
            "  等预算对照，不是「同一主干加旁路」对照；后者见 §9（参数 +11.5%）。",
            "CPU wall 仍不对齐（约 +70%），本对照只对齐参数量与 token 预算。",
            "seq_len=128 / 102k tokens 不构成长序列或召回任务；召回轴未激活。",
            "sub_slots=4 使定容表仅 16 槽；由 §9 消融已知 mem 轴在 LM 上基本不贡献，",
            "  预算集中给 bank 是有意分配，不是隐藏削弱。",
            "未与 Mamba / Llama / HAX / Caracal 对照；不宣称超越、不宣称 SOTA、不宣称便宜。",
        ],
    )
    json.dump(out, open(os.path.join(ROOT, OUT), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print(f"\npaired mean delta = {mean:+.4f}  CI95 token [{ci_tok[0]:+.4f},{ci_tok[1]:+.4f}]"
          f"  cluster [{ci_clu[0]:+.4f},{ci_clu[1]:+.4f}]")
    print(f"token win rate = {win}/{n} = {win / n:.3f}; seeds same sign {same}/{len(SEEDS)}")
    print("verdict:", verdict)
    print("wrote", OUT)
    return 0 if verdict == "SIGNIFICANT_POSITIVE_EQUAL_BUDGET" else 1


if __name__ == "__main__":
    raise SystemExit(main())
