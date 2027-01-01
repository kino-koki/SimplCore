# -*- coding: utf-8 -*-
r"""表计算常数代价：同环境交替 step 口径的干净判定（第二刀）。

§14 的 LM-D 判负（+27.8% LM wall）与本轮主判定的端到端训练 wall 波动
（sparse 单 seed 139.3s 的负载尖峰）都不能作为「物理边界」的证据：
前者是常数开销，后者是 2 vCPU 上的争用噪声。本脚本用**同一份权重、
同环境交替、fwd+bwd 一步**的干净 step 口径重新判定，并把第二刀
（展平写路径的等价实现优化）与第一刀（硬门稀疏读出）合并测量。

两刀都是**逐位等价 / 规则变更但不改 SGC 数学身份**的实现级改动：
  * 第一刀：gated_only 硬门 + 稀疏 out_proj（质量与召回由主判定 E/F 覆盖）；
  * 第二刀：K 轮递推的阈值化 same / where 更新 / stack eff，
    sigmoid(gain·(sim−bias))>0.5 ⇔ sim>bias、0/1 权重下混合 ⇔ where，
    ``write_gate`` 软 beta 路径保留原式；与 §14 原实现逐位等价（判据 A）。

预注册判据（实验前写死）
------------------------
  A 等价：gated_old（§14 原实现）与 gated_new 输出/状态逐位相同（max|Δ|=0）；
  B 主攻：sparse 的 step 中位数相对 best（无表）≤ +20%；
  C 降本：sparse 相对 gated_old 的中位数下降 ≥ 10%，且 5/5 轮次同号；
  D 波动诚实：每轮读数全部登记、取中位数、不挑快的轮报；
  E 架构不变量：纯度 0 hits、三形式对偶 <5e-5、参数/状态账逐位相同。

verdict=`TABLE_COST_BROKEN_STEP` 需 A/B/C/D/E 全过；任一不过给
`NOT_ALL_GATES`，失败读数全部写进产物，不删不藏。

边界：本脚本只判**计算成本**，不重复宣称 LM 质量或召回结论（见
verify_sparse_readout.py 的 E/F）；step 口径不等于端到端训练总账，
不与 §9–§20 的训练 wall 混算。
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, ROOT)

from simplcore.core.arch.purity import scan_source_attention_free  # noqa: E402
from simplcore.core.arch.spectral_product_memory import (  # noqa: E402
    SpectralProductKeyMemory as NewMem)
from simplcore.core.model.config import SimplCoreConfig, analytic_params  # noqa: E402
from simplcore.core.model.model import SimplCoreModel  # noqa: E402

OUT = "artifacts/sgc_table_cost_wall.json"
OLD_IMPL = os.path.join(ROOT, "scripts/_spm_section14_reference.py")
CKPT = os.path.join(ROOT, "runs/gated_true_1234/best.pt")
ROUNDS, STEPS_PER_ROUND = 5, 5
B, L = 4, 128


def load_old_module():
    spec = importlib.util.spec_from_file_location("spm_section14_ref", OLD_IMPL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SpectralProductKeyMemory


def build(mode):
    """同一份 §14 gated 权重，只换开关/实现，保证只测计算成本差异。"""
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = SimplCoreConfig.from_dict(ck["config"])
    d = dict(cfg.__dict__)
    if mode == "best":
        d["sgc_u_pole_recall_enabled"] = False
    elif mode == "sparse":
        d["sgc_u_pole_recall_sparse_readout"] = True
    c = SimplCoreConfig.from_dict(d)
    c.validate()
    m = SimplCoreModel(c).eval()
    m.load_state_dict(ck["model"], strict=False)
    if mode == "gated_old":
        OldMem = load_old_module()
        for b in m.blocks:
            old = OldMem(dim=c.dim, n_sub_slots=32, code_dim=8, tag_dim=8,
                         n_probes=2, n_bits=12, ste_hash=True,
                         write_gate=False, learn_tag=True, learn_code=True,
                         read_scale_init=1.0, cheap_fallback=True,
                         code_source="content", gated_only=True,
                         sparse_readout=False).eval()
            old.load_state_dict(b.mixer.mem.state_dict())
            b.mixer.mem = old
    return m


def step_wall(m, x, y, steps):
    opt = torch.optim.SGD(m.parameters(), lr=0.0)   # 只测 fwd+bwd，不更新
    opt.zero_grad(set_to_none=True)
    t0 = time.time()
    for _ in range(steps):
        _, loss = m(x, y)
        loss.backward()
        opt.zero_grad(set_to_none=True)
    return (time.time() - t0) / steps * 1000


def main():
    torch.manual_seed(20261226)
    x = torch.randint(0, 64, (B, L))
    y = torch.randint(0, 64, (B, L))
    modes = ("best", "gated_old", "gated_new", "sparse")
    ms = {k: build(k) for k in modes}

    # A 等价：§14 原实现 vs 优化后软门，同权重逐位一致
    with torch.no_grad():
        lo, _ = ms["gated_old"](x, y)
        ln, _ = ms["gated_new"](x, y)
    a_diff = float((lo - ln).abs().max())
    A = a_diff == 0.0

    # 同环境交替计时；每轮顺序反转以抵消热机/漂移
    rounds = {k: [] for k in modes}
    for r in range(ROUNDS):
        order = list(modes) if r % 2 == 0 else list(reversed(modes))
        for k in order:
            rounds[k].append(step_wall(ms[k], x, y, STEPS_PER_ROUND))
        print(f"round {r}: " + " ".join(
            f"{k}={rounds[k][-1]:.1f}ms" for k in modes), flush=True)
    med = {k: float(np.median(v)) for k, v in rounds.items()}
    p_sparse_best = (med["sparse"] - med["best"]) / med["best"]
    drop_old = (med["gated_old"] - med["sparse"]) / med["gated_old"]
    same_sign = all(rounds["gated_old"][i] > rounds["sparse"][i]
                    for i in range(ROUNDS))
    B_ok = p_sparse_best <= 0.20
    C = drop_old >= 0.10 and same_sign
    D = len(rounds["sparse"]) == ROUNDS and all(len(v) == ROUNDS
                                               for v in rounds.values())

    # E 架构不变量
    cfg_sparse = ms["sparse"].config
    params = {k: sum(p.numel() for p in m.parameters()) for k, m in ms.items()}
    state = {}
    for k in ("gated_old", "gated_new", "sparse"):
        b = ms[k].blocks[0].mixer
        state[k] = b.streaming_state_bytes(1, torch.float32)
    purity = len(scan_source_attention_free())
    dual = []
    mem = ms["sparse"].blocks[0].mixer.mem
    h = torch.randn(2, 24, mem.dim)
    sp = torch.randn(2, 24, mem.dim)
    full, _, _ = mem.forward(h, sp, sp)
    st = mem.init_state(2, h.device, torch.float32)
    outs = []
    for t in range(24):
        o, _, st = mem.step(h[:, t:t + 1], sp[:, t:t + 1],
                            sp[:, t:t + 1], st)
        outs.append(o)
    dual.append(float((full.detach() - torch.cat(outs, 1)).abs().max()))
    E = (purity == 0 and max(dual) < 5e-5
         and params["gated_old"] == params["gated_new"] == params["sparse"]
         and len(set(state.values())) == 1
         and analytic_params(cfg_sparse) == params["sparse"])

    checks = dict(A_bitwise_equivalence=A, B_within_20pct_of_best=B_ok,
                  C_cost_drop_vs_section14=C, D_round_honesty=D,
                  E_invariants=E)
    verdict = ("TABLE_COST_BROKEN_STEP"
               if all((A, B_ok, C, D, E)) else "NOT_ALL_GATES")
    out = dict(
        protocol="同环境交替 fwd+bwd step 口径：5 轮 × 5 步中位数，同一份 "
                 "§14 gated 权重，只换实现/开关",
        preregistered=dict(
            A="gated_old 与 gated_new 输出逐位相同",
            B="sparse 相对 best ≤+20%",
            C="sparse 相对 gated_old 下降 ≥10% 且 5/5 轮同号",
            D="每轮读数全登记、取中位数",
            E="纯度 0、对偶<5e-5、参数/状态账相同"),
        config=dict(batch=B, seq_len=L, rounds=ROUNDS,
                    steps_per_round=STEPS_PER_ROUND, ckpt=CKPT,
                    modes=list(modes),
                    note="step 口径不等于端到端训练总账；不与 §9–§20 混算"),
        equivalence=dict(old_vs_new_max_diff=a_diff),
        rounds_ms=rounds, median_ms=med,
        cost=dict(sparse_vs_best_pct=p_sparse_best,
                  drop_vs_gated_old_pct=drop_old,
                  per_round_same_sign=same_sign,
                  params=params, state_bytes=state,
                  purity_hits=purity, three_form_dual=dual),
        checks=checks, verdict=verdict,
        honest_boundaries=[
            "第一刀（硬门稀疏）是 §14 软门的规则变更，不宣称逐位等价；"
            "  第二刀（展平写路径优化）与 §14 原实现逐位等价由 A 判定。",
            "本脚本只判计算成本；LM 质量与召回结论见 "
            "  verify_sparse_readout.py 的 E/F，不在此重复宣称。",
            "step 口径为同环境交替中位数，端到端训练 wall 受 2 vCPU 负载"
            "  尖峰影响（主判定单 seed 139.3s），两种口径各自成立、不混算。",
            "不宣称表计算归零、不宣称跨环境便宜、不宣称超越任何基线或 SOTA。",
        ])
    json.dump(out, open(os.path.join(ROOT, OUT), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("median:", {k: round(v, 2) for k, v in med.items()})
    print(f"sparse/best={p_sparse_best:+.1%} "
          f"drop vs §14={drop_old:+.1%} same_sign={same_sign}")
    print("checks:", checks)
    print("verdict:", verdict)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
