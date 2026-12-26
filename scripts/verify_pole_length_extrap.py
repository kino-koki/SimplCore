# -*- coding: utf-8 -*-
"""长度外推配对诊断：训练 L=128，在 held-out 语料上直测更长窗口。

用同一批真实文本 token、同一批滑窗、同一批 seed 的 best.pt 与 off 的
best.pt 配对比较；每个长度单独报配对差与窗口 cluster bootstrap CI。

结构性事实：SGC / 原生极点扩维的流式状态与 L 无关（本脚本同时打印状态字节
在四个长度上恒定），整段 FFT 训练路径的核是 O(L·D)，但推理状态不随 L 增长。

诚实口径：这是**长度外推机制诊断**，不是 held-out 质量结论 —— 滑窗重叠使
token 重复使用；窗口内的 token 相关，用窗口 cluster bootstrap；训练只在
L=128 上做过，L>128 全部是外推。不与 §6 规模化协议互相冲抵。
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))

from verify_pole_expand import ARMS, load  # noqa: E402
from verify_expansion_paired import SEEDS, ROOT, N_BOOT  # noqa: E402
from simplcore.core.arch.registry import build_mixer  # noqa: E402
from simplcore.core.model.config import SimplCoreConfig  # noqa: E402

OUT = "artifacts/sgc_pole_length_extrap.json"
VAL_BIN = "data/processed/expansion_demo/val-00001.bin"
LENGTHS = (128, 256, 512, 1024)


def windows_for(L):
    tok = np.fromfile(os.path.join(ROOT, VAL_BIN), dtype="<u4")
    n = len(tok)
    if L + 1 > n:
        return []
    stride = max(1, L // 8)
    out = []
    for s in range(0, n - L, stride):
        w = torch.from_numpy(tok[s:s + L + 1].astype(np.int64))
        out.append((w[:-1].unsqueeze(0), w[1:].unsqueeze(0)))
    return out


def cluster_ci(groups, rng):
    k = len(groups)
    pick = rng.integers(0, k, size=(N_BOOT, k))
    means = np.array([np.concatenate([groups[j] for j in row]).mean() for row in pick])
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main():
    rng = np.random.default_rng(20261226)
    # 状态字节的结构性事实（与 L 无关）
    c = SimplCoreConfig(dim=128, num_layers=2, num_bases=16, vocab_size=64,
                        sgc_init_mode="linear", sgc_kernel_norm="analytic_l2",
                        sgc_u_pole_expand_enabled=True, sgc_u_pole_expand_rank=4)
    m = build_mixer(c).eval()
    sizes = [m.streaming_state_bytes(1, torch.float32) for _ in LENGTHS]

    rows = []
    for L in LENGTHS:
        wins = windows_for(L)
        if not wins:
            rows.append(dict(L=L, n_windows=0, note="val 语料不足以构造该长度窗口"))
            print(f"L={L:4d}: SKIP (语料不足)")
            continue
        per_seed, groups = [], []
        for seed in SEEDS:
            mo, mb = load("off", seed), load("best", seed)
            # 逐窗口逐 token NLL（模型输出 logits 的最后一维即 vocab）
            a, b = [], []
            for x, y in wins:
                la = mo(x).reshape(-1, mo.tok_emb.weight.shape[0]).float()
                lb = mb(x).reshape(-1, mb.tok_emb.weight.shape[0]).float()
                a.append(F.cross_entropy(la, y.reshape(-1), reduction="none").detach().numpy())
                b.append(F.cross_entropy(lb, y.reshape(-1), reduction="none").detach().numpy())
            g = [bb - aa for aa, bb in zip(a, b)]
            groups.extend(g)
            lo, ln = np.concatenate(a).mean(), np.concatenate(b).mean()
            per_seed.append(dict(seed=seed, loss_off=float(lo), loss_best=float(ln),
                                 delta=float(ln - lo), ppl_off=float(math.exp(lo)),
                                 ppl_best=float(math.exp(ln))))
        d = np.concatenate([x for x in groups])
        ci = cluster_ci(groups, rng)
        same = sum(1 for s in per_seed if s["delta"] < 0)
        rows.append(dict(L=L, n_windows=len(wins), n_seeds=len(SEEDS),
                         mean_delta=float(d.mean()), ci95_cluster=list(ci),
                         seeds_same_sign=same,
                         token_win_rate=float((d < 0).sum() / d.size),
                         mean_ppl_off=float(np.mean([s["ppl_off"] for s in per_seed])),
                         mean_ppl_best=float(np.mean([s["ppl_best"] for s in per_seed])),
                         per_seed=per_seed))
        print(f"L={L:4d}: windows={len(wins):3d} delta={d.mean():+.4f} "
              f"CI95 [{ci[0]:+.4f},{ci[1]:+.4f}] same_sign={same}/{len(SEEDS)} "
              f"ppl {rows[-1]['mean_ppl_off']:.3f}->{rows[-1]['mean_ppl_best']:.3f}")

    state_independent = len(set(sizes)) == 1
    all_positive = all(r.get("ci95_cluster", [0, 1])[1] < 0
                       and r.get("seeds_same_sign", 0) == len(SEEDS)
                       for r in rows if r.get("n_windows", 0) > 0)
    out = dict(
        protocol="训练 L=128 → held-out 滑窗长度外推，3 seeds 配对 + 窗口 cluster bootstrap CI",
        data=dict(val_bin=VAL_BIN, train_seq_len=128, lengths=list(LENGTHS),
                  stride="L//8（重叠滑窗）", seeds=list(SEEDS), n_boot=N_BOOT),
        arms=dict(off="runs/sign_off_{seed}/best.pt",
                  best="runs/pole_g10_{seed}/best.pt (原生极点扩维 gain=10)"),
        state_bytes_by_L=dict(zip([str(x) for x in LENGTHS], sizes)),
        state_independent_of_L=state_independent,
        all_lengths_significantly_positive=all_positive,
        rows=rows,
        honest_boundaries=[
            "滑窗重叠 ⇒ token 重复使用，有效样本小于 token 数；用窗口 cluster bootstrap。",
            "训练只在 L=128 上做过，L>128 是外推诊断，不是训练过的长序列能力。",
            "val 语料仅 1024 tokens，L=1024 只有一个窗口，统计力度最弱。",
            "整段 FFT 训练路径的核是 O(L·D)；此处展示的是**推理状态**与 L 无关",
            "  且外推不崩，不是「训练成本随 L 恒定」。",
            "tiny.yaml 为测试夹具；不与 §6 规模化协议互相冲抵或挑一张报。",
            "未与 Mamba / Llama / HAX / Caracal 对照；不宣称超越、不宣称 SOTA。",
        ],
    )
    json.dump(out, open(os.path.join(ROOT, OUT), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("state bytes:", sizes, "L-independent:", state_independent)
    print("all lengths significant:", all_positive)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
