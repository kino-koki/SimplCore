# -*- coding: utf-8 -*-
"""扩容轴 vs 主干：配对验证窗 + 多 seed 配对 bootstrap CI。

口径对齐仓库治理要求（配对验证窗 / 多 seed 配对 bootstrap CI / 预注册判据）：
* 每 seed 加载 off / on 两条臂的 best.pt（--restore-best 后 last.pt 同权重）；
* **完全相同的 held-out 窗口**上算逐 token NLL，配对差 d_i = nll_on - nll_off；
* 对 token 级配对差做 5000 次 bootstrap 重采样，给 CI95；
* 另按窗口分组做 cluster bootstrap（窗口内 token 相关，cluster 口径更保守）；
* 预注册判据：CI95 上界 < 0 且 seed 级配对差 3/3 同号 ⇒ 判「显著为正」。

判负/未定一律如实写出，不挑 seed、不挑窗口、不删失败读数。
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from simplcore.core.model.config import SimplCoreConfig  # noqa: E402
from simplcore.core.model.model import SimplCoreModel  # noqa: E402
from simplcore.core.training.train.data_windows import LMWindows  # noqa: E402

SEEDS = (1234, 1235, 1236)
DATA = "data/processed/expansion_demo"
SEQ = 128
N_BOOT = 5000
OUT = "artifacts/sgc_expansion_paired_verdict.json"


def load_arm(seed, arm):
    path = os.path.join(ROOT, f"runs/sign_{arm}_{seed}", "best.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = SimplCoreConfig.from_dict(ck["config"])
    model = SimplCoreModel(cfg).eval()
    model.load_state_dict(ck["model"])
    return model


@torch.no_grad()
def per_token_nll(model, ds):
    """返回 (各窗口逐 token NLL 列表, 有效 token 数列表)。"""
    out = []
    for i in range(len(ds)):
        w = ds[i]
        x = (w["input_ids"] if isinstance(w, dict) else w[0]).unsqueeze(0)
        y = (w["targets"] if isinstance(w, dict) else w[1]).unsqueeze(0)
        logits = model(x)
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                              y.reshape(-1), reduction="none", ignore_index=-100)
        mask = (y.reshape(-1) != -100)
        out.append(nll[mask].numpy().astype(np.float64))
    return out


def bootstrap_ci(d, rng, cluster=None):
    """cluster=None → token 级；否则按窗口 cluster 重采样（更保守）。"""
    if cluster is None:
        n = len(d)
        idx = rng.integers(0, n, size=(N_BOOT, n))
        means = d[idx].mean(1)
    else:
        groups = [np.asarray(g, dtype=np.float64) for g in cluster]
        k = len(groups)
        pick = rng.integers(0, k, size=(N_BOOT, k))
        means = np.array([np.concatenate([groups[j] for j in row]).mean()
                          for row in pick])
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main():
    rng = np.random.default_rng(20261226)
    ds = LMWindows(os.path.join(ROOT, DATA), "val", SEQ)
    print(f"val windows = {len(ds)}")

    per_seed, all_d, clusters, win_tables = [], [], [], []
    for seed in SEEDS:
        m_off, m_on = load_arm(seed, "off"), load_arm(seed, "on")
        a, b = per_token_nll(m_off, ds), per_token_nll(m_on, ds)
        d = np.concatenate([y - x for x, y in zip(a, b)])
        all_d.append(d)
        clusters.extend([y - x for x, y in zip(a, b)])
        loss_off = np.concatenate(a).mean()
        loss_on = np.concatenate(b).mean()
        per_seed.append(dict(seed=seed, loss_off=float(loss_off),
                             loss_on=float(loss_on),
                             delta=float(loss_on - loss_off),
                             ppl_off=float(math.exp(loss_off)),
                             ppl_on=float(math.exp(loss_on)),
                             tokens=int(d.size),
                             window_deltas=[float((y - x).mean())
                                            for x, y in zip(a, b)]))
        win_tables.append(dict(seed=seed, n_windows=len(a)))
        print(f"seed {seed}: off={loss_off:.4f} on={loss_on:.4f} "
              f"delta={loss_on - loss_off:+.4f} ppl {math.exp(loss_off):.3f}->{math.exp(loss_on):.3f}")

    d_all = np.concatenate(all_d)
    mean = float(d_all.mean())
    ci_tok = bootstrap_ci(d_all, rng)
    ci_clu = bootstrap_ci(d_all, rng, cluster=clusters)
    seeds_same_sign = sum(1 for s in per_seed if s["delta"] < 0)
    win = int((d_all < 0).sum())
    n = int(d_all.size)

    # 预注册判据（本文件写死于实验前，不随结果调整）
    verdict = ("SIGNIFICANT_POSITIVE" if ci_clu[1] < 0 and seeds_same_sign == len(SEEDS)
               else "NOT_SIGNIFICANT")
    se = float(d_all.std(ddof=1) / math.sqrt(n))
    out = dict(
        protocol="配对验证窗 + 3 seeds + 配对 bootstrap CI（token 级 / 窗口 cluster 级）",
        preregistered_criterion="cluster CI95 上界 < 0 且 3/3 seed 配对差同号",
        data=dict(source="corpus.txt 真实英文戏剧文本", packed=DATA,
                  config="configs/ci/tiny.yaml", seq_len=SEQ,
                  max_steps=200, tokens_per_run=102400, warmup=20,
                  lr=3e-4, micro_batch=4, vocab_size=64,
                  sgc_init_mode="linear", sgc_kernel_norm="analytic_l2",
                  n_windows=len(ds), seeds=list(SEEDS)),
        arms=dict(off="mixer=sgc 主干基线 (505,794 params)",
                  on="sgc_u_expansion_enabled=true rank=4 sub_slots=16 (563,978 params)"),
        per_seed=per_seed,
        paired=dict(n_tokens=n, mean_delta=mean,
                    se=se, ci95_token=list(ci_tok), ci95_cluster=list(ci_clu),
                    n_boot=N_BOOT,
                    tokens_won_by_on=win, token_win_rate=win / n,
                    seeds_same_sign=seeds_same_sign, n_seeds=len(SEEDS),
                    mean_ppl_off=float(np.mean([s["ppl_off"] for s in per_seed])),
                    mean_ppl_on=float(np.mean([s["ppl_on"] for s in per_seed]))),
        verdict=verdict,
        honest_boundaries=[
            "tiny.yaml 是测试夹具（README：任何质量数字都不能用它声称）；本表只判",
            "  「扩容轴相对主干是否显著为正」这一机制对照，不是 LM 质量/SOTA 结论。",
            "seq_len=128 / 102k tokens × 3 seeds 不构成长序列或召回任务；",
            "  长序列与召回两轴仍未激活，读数不得与 §6 非合成协议互相冲抵。",
            "两臂参数量不对齐（+11.5%）、CPU wall 不对齐（+~75%），",
            "  本对照只判「开启该旋钮是否变正」，不判等预算优越性。",
            "未与 Mamba / Llama / HAX / Caracal 做任何对照。",
            "不宣称超越任何基线、不宣称 SOTA、不宣称便宜。",
        ],
    )
    os.makedirs(os.path.join(ROOT, "artifacts"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, OUT), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print(f"\npaired mean delta = {mean:+.4f}  CI95 token [{ci_tok[0]:+.4f},{ci_tok[1]:+.4f}]"
          f"  cluster [{ci_clu[0]:+.4f},{ci_clu[1]:+.4f}]")
    print(f"token win rate = {win}/{n} = {win / n:.3f}; seeds same sign {seeds_same_sign}/{len(SEEDS)}")
    print("verdict:", verdict)
    print("wrote", OUT)
    return 0 if verdict == "SIGNIFICANT_POSITIVE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
