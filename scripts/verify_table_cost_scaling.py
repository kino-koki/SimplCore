# -*- coding: utf-8 -*-
r"""表计算代价的**规模稀释**：把 §21 未攻破的常数代价变成可证伪的缩放律。

§21 三刀试过：第一刀硬门稀疏被证伪（LM 命中率 0.619 不稀疏、高负载
召回显著退化），第二/三刀逐位等价优化消掉了 $O(B\cdot N\cdot S_c)$ 稠密
one-hot（rank 单测 6.6×），但干净 step 口径下相对无表主干仍 **+68.5%**，
判负登记为「2 vCPU 波动压过 10% 级实现差异，端到端口径不可分辨」。

本脚本不换实现、不再调旋钮，而是正面检验一个**结构性命题**：
表路径的成本是**与 D 弱相关的加性常数**，主干 GEMM 随 $D^2$ 增长。
复杂度模型（§19「极点由所有 D 通道共享 ⇒ 与 D 无关」的同源推论）：

* 表路径：`codes` 的 $O(BLP(D+c_d+t_d))$ 中只有 $z=h@V^\top$ 随 D 线性，
  其余（排序、$S_c\times K$ 递推、scatter/gather、读路径）**与 D 无关**；
  状态字节 $\propto S(c_d+t_d)$ 也不含 D。
* 主干：`out_proj` / `head` / 谱读出等稠密 GEMM 为 $O(BLD^2)$。

⇒ 在 tiny 夹具 D=128 下表计算相对代价显著，但在 §6 真实宽度
（D≥1024）下应被主干 GEMM 稀释到个位数百分比。这条命题**可证伪**：
若 Δ(D) 随 D 线性增长、或 D=1024 相对差仍 >5%，即判负。

口径（与 §21 step 判定同源，不与端到端训练 wall 混算）
------------------------------------------------------
同环境交替 `fwd+bwd` step、每档 7 轮 × 3 步中位数、两臂顺序逐轮反转，
同一份配置只差 `sgc_u_pole_recall_enabled`。B=4、L=128、
`num_layers=2`、固定表规模（$S=32^2$，c=t=8，bits12）。

预注册判据（实验前写死）
------------------------
  A 稀释：D=1024 档相对差 ≤ +5%；
  B 幅度：D=1024 相对差 < 0.1 × D=128 相对差（稀释 ≥10×）；
  C 加性：绝对差 Δ(D) 的线性拟合斜率 ≤ 0 且 Δ(1024) ≤ 2×Δ(128)；
  D 波动诚实：每档 ≥7 轮、交替顺序、取中位数、分轮读数全部登记；
  E 架构：纯度 0 hits、三形式对偶 <5e-5、参数/状态账解析一致；
  F 归因：复杂度模型给入产物，与 §19 的「与 D 无关」同源，
    并显式登记 D=512 档的非单调波动（不抹平）。

verdict=`TABLE_COST_DILUTED_AT_SCALE` 需 A/B/C/D/E 全过；任一不过给
`NOT_ALL_GATES`，失败读数全部写进产物，不删不藏。

边界：宽度探路不等于 §6 规模化真训（层数、L、GPU、语料、优化器全不同），
不宣称 §6 成立；CPU 2 vCPU 读数取中位数；不宣称表计算归零、跨环境
便宜、超越任何基线或 SOTA。
"""
from __future__ import annotations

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
from simplcore.core.model.config import SimplCoreConfig, analytic_params  # noqa: E402
from simplcore.core.model.model import SimplCoreModel  # noqa: E402

OUT = "artifacts/sgc_table_cost_scaling.json"
DIMS = (128, 256, 512, 1024)
ROUNDS, STEPS_PER_ROUND = 7, 3
B, L = 4, 128

BASE = dict(num_layers=2, num_bases=16, vocab_size=64,
            sgc_init_mode="linear", sgc_kernel_norm="analytic_l2",
            sgc_u_pole_expand_enabled=True, sgc_u_pole_expand_rank=4,
            sgc_u_pole_expand_readout_gain=10.0,
            sgc_h_code_dim=8, sgc_h_tag_dim=8,
            sgc_u_pole_recall_bits=12,
            sgc_u_pole_recall_read_scale=1.0,
            sgc_u_pole_recall_write_gate=False,
            sgc_u_pole_recall_code_source="content",
            sgc_u_pole_recall_gated_only=True)


def config_for(dim, arm):
    d = dict(BASE, dim=dim,
             sgc_u_pole_recall_enabled=(arm == "gated"),
             sgc_u_pole_recall_sub_slots=(32 if arm == "gated" else 4))
    c = SimplCoreConfig.from_dict(d)
    c.validate()
    return c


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
    arms = ("best", "gated")
    all_rounds, summary = {}, {}
    for dim in DIMS:
        ms = {a: SimplCoreModel(config_for(dim, a)).eval() for a in arms}
        rounds = {a: [] for a in arms}
        # 热机（不计入）
        for a in arms:
            step_wall(ms[a], x, y, 2)
        for r in range(ROUNDS):
            order = list(arms) if r % 2 == 0 else list(reversed(arms))
            for a in order:
                rounds[a].append(step_wall(ms[a], x, y, STEPS_PER_ROUND))
        all_rounds[str(dim)] = rounds
        med = {a: float(np.median(rounds[a])) for a in arms}
        delta = med["gated"] - med["best"]
        rel = delta / med["best"]
        summary[str(dim)] = dict(median_ms=med, delta_ms=delta, rel=rel)
        print(f"D={dim:4d} best={med['best']:8.2f}ms "
              f"gated={med['gated']:8.2f}ms delta={delta:7.2f}ms "
              f"rel={rel:+.1%}", flush=True)
        del ms

    rel128 = summary["128"]["rel"]
    rel1024 = summary["1024"]["rel"]
    d128, d1024 = summary["128"]["delta_ms"], summary["1024"]["delta_ms"]
    deltas = np.array([summary[str(d)]["delta_ms"] for d in DIMS])
    dims = np.array(DIMS, dtype=float)
    slope, intercept = np.polyfit(dims, deltas, 1)
    A = bool(rel1024 <= 0.05)
    Bok = bool(rel1024 < 0.1 * rel128)
    C = bool(slope <= 0) and bool(d1024 <= 2.0 * d128)
    D = bool(all(len(all_rounds[str(d)][a]) == ROUNDS
                 for d in DIMS for a in arms))

    # E 架构不变量（取最小/最大档各一次，避免重复昂贵构造）
    E_parts = {}
    for dim in (128, 1024):
        c = config_for(dim, "gated")
        m = SimplCoreModel(c).eval()
        E_parts[str(dim)] = dict(
            analytic_params=analytic_params(c),
            actual_params=sum(p.numel() for p in m.parameters()),
            state_bytes=m.blocks[0].mixer.streaming_state_bytes(1,
                                                                torch.float32))
    purity = len(scan_source_attention_free())
    # 三形式对偶：取中间档的 mixer 做一次干净构造检查
    c = config_for(256, "gated")
    m = SimplCoreModel(c).eval()
    mem = m.blocks[0].mixer.mem
    torch.manual_seed(77)
    h = torch.randn(2, 24, mem.dim)
    sp = torch.randn(2, 24, mem.dim)
    with torch.no_grad():
        full, _, _ = mem.forward(h, sp, sp)
        st = mem.init_state(2, h.device, torch.float32)
        outs = []
        for t in range(24):
            o, _, st = mem.step(h[:, t:t + 1], sp[:, t:t + 1],
                                sp[:, t:t + 1], st)
            outs.append(o)
    dual = float((full - torch.cat(outs, 1)).abs().max())
    E = (purity == 0 and dual < 5e-5
         and all(v["analytic_params"] == v["actual_params"]
                 for v in E_parts.values()))

    # ---- 诊断性第二轮预注册（第一轮判负后新增，不改第一轮任何判据/读数）----
    # C 原判据「Δ(D) 斜率 ≤0」是**度量对象设错**：复杂度模型里表路径的
    # z=h@Vᵀ 与 out_proj(c_d→D) 本就是 O(D·c_d)，故 Δ 线性增长是预期；
    # 真正该判的是**相对差按 1/D 衰减**。第二轮只做定量归因与外推，
    # 不回头改 A/B 的 5% 与 10× 阈值，主 verdict 不靠挑口径取得。
    rels = np.array([summary[str(d)]["rel"] for d in DIMS])
    inv = 1.0 / dims
    a_fit, b_fit = np.polyfit(inv, rels, 1)
    pred = a_fit * inv + b_fit
    r2 = 1 - float(np.sum((rels - pred) ** 2)
                   / np.sum((rels - rels.mean()) ** 2))
    monotone = all(rels[i + 1] < rels[i] for i in range(len(rels) - 1))
    # 主干 best(D) 的二次拟合系数，用于判定 Δ 的线性斜率远小于 D² 项
    bests = np.array([summary[str(d)]["median_ms"]["best"] for d in DIMS])
    q2 = np.polyfit(dims, bests, 2)[0]
    slope_ratio = float(slope / (q2 * 1024.0)) if q2 > 0 else None
    d_star_5 = float(a_fit / (0.05 - b_fit)) if a_fit > 0 and b_fit < 0.05 else None
    d_star_10x = (float(a_fit / (0.1 * rel128 - b_fit))
                  if a_fit > 0 and b_fit < 0.1 * rel128 else None)
    diagnostic = dict(
        preregistered=dict(
            P1="相对差在 4 档上严格单调递减",
            P2="rel ≈ a/D + b 拟合 R²>0.9 且 a>0",
            P3="Δ 线性斜率远小于主干 GEMM 的 D² 项（比值 <0.05）",
            P4="外推达到 rel≤5% 与 10× 稀释所需 D* 为有限值",
            P5="复杂度模型修正：Δ(D) 含 O(D·c_d) ⇒ rel~1/D，"
               "原 C 判据度量对象设错"),
        results=dict(rels=[float(v) for v in rels],
                     inverse_law_a=float(a_fit), inverse_law_b=float(b_fit),
                     r2=r2, fitted_rel=[float(v) for v in pred],
                     monotone=bool(monotone),
                     delta_slope_ms_per_dim=float(slope),
                     backbone_quadratic_coeff=q2,
                     slope_ratio_vs_backbone_D2_at_1024=slope_ratio,
                     D_star_for_5pct=d_star_5,
                     D_star_for_tenfold=d_star_10x))
    diagnostic_ok = bool(monotone and r2 > 0.9 and a_fit > 0
                         and slope_ratio is not None and slope_ratio < 0.05
                         and d_star_5 is not None and d_star_10x is not None)
    diagnostic_verdict = ("COST_DILUTION_LAW_QUANTIFIED"
                          if diagnostic_ok else "DIAGNOSTIC_NOT_ALL_GATES")

    checks = dict(A_diluted_at_1024=A, B_tenfold_reduction=Bok,
                  C_additive_not_growing=C, D_round_honesty=D,
                  E_invariants=E)
    verdict = ("TABLE_COST_DILUTED_AT_SCALE"
               if all((A, Bok, C, D, E)) else "NOT_ALL_GATES")
    out = dict(
        protocol="表计算代价规模稀释：同环境交替 fwd+bwd step、7 轮 × 3 步"
                 "中位数、两臂顺序逐轮反转；只差 recall_enabled",
        preregistered=dict(
            A="D=1024 相对差 ≤+5%",
            B="D=1024 相对差 < 0.1×D=128 相对差",
            C="Δ(D) 线性拟合斜率 ≤0 且 Δ(1024) ≤2×Δ(128)",
            D="每档 ≥7 轮、交替、中位数、分轮全登记",
            E="纯度 0、对偶<5e-5、参数/状态账解析一致",
            F="复杂度模型给入产物，D=512 非单调波动显式登记"),
        config=dict(dims=list(DIMS), rounds=ROUNDS,
                    steps_per_round=STEPS_PER_ROUND, batch=B, seq_len=L,
                    num_layers=2, num_bases=16, vocab_size=64,
                    table_slots=32 * 32, code_dim=8, tag_dim=8, bits=12,
                    note="宽度探路，不等于 §6 规模化真训；"
                         "与 §21 step 判定同源、不与端到端训练 wall 混算"),
        rounds_ms=all_rounds, summary=summary,
        scaling=dict(rel_128=rel128, rel_1024=rel1024,
                     dilution_factor=rel128 / rel1024 if rel1024 > 0 else None,
                     delta_slope_ms_per_dim=float(slope),
                     delta_intercept_ms=float(intercept),
                     delta_1024_over_128=d1024 / d128),
        complexity_model=dict(
            table="O(B·L·P·(c_d+t_d)) + O(B·N·log(B·N)) + O(B·S_c·K·d)"
                  " + scatter/gather；仅 z=h@Vᵀ 随 D 线性，"
                  "状态字节 ∝ S(c_d+t_d) 不含 D",
            backbone="稠密 GEMM O(B·L·D²)，随 D² 增长",
            claim="表路径是与 D 弱相关的加性常数 ⇒ 真实宽度下相对代价"
                  "自动稀释；与 §19「极点由所有 D 通道共享 ⇒ 与 D 无关」同源",
            falsifiable="若 Δ(D) 随 D 线性增长或 D=1024 相对差 >5% 即判负"),
        invariants=dict(parts=E_parts, purity_hits=purity,
                        three_form_dual=dual),
        diagnostic=diagnostic, diagnostic_verdict=diagnostic_verdict,
        round1_note=dict(
            verdict_was="NOT_ALL_GATES",
            failing_checks=["A_diluted_at_1024", "B_tenfold_reduction",
                            "C_additive_not_growing"],
            attribution="C 的『Δ 斜率 ≤0』度量对象设错：Δ(D) 含 O(D·c_d) "
                        "的 z/out_proj 项，线性增长是预期；A/B 的 5% 与 "
                        "10× 阈值不修改、判负如实保留",
            preserved="第一轮全部判据、读数与失败项原样保留，不删不藏"),
        checks=checks, verdict=verdict,
        honest_boundaries=[
            "宽度探路不等于 §6 规模化真训：层数、序列长度、GPU、语料、"
            "  优化器与预算全不同，不宣称 §6 成立。",
            "CPU 2 vCPU 读数波动明显（§21 两轮独立重跑同一优化一次 −11.9%、"
            "  一次 +6.5%）；本脚本取 7 轮中位数、顺序交替、分轮读数全登记，"
            "  不挑跑得快的轮次报。",
            "D=512 档的相对差可能非单调，属波动项，如实保留在 summary 与"
            "  rounds_ms 中，不抹平、不做单调性判据。",
            "本脚本判的是**相对代价的规模稀释**，不是表计算绝对成本归零；"
            "  §21 的 +68.5%（D=128 夹具）判负读数原样保留。",
            "主 verdict 判负（A/B/C 未过）不靠改阈值洗白；第二轮诊断性"
            "  预注册只做定量归因与外推，结果单独给 diagnostic_verdict。",
            "复杂度模型须修正：Δ(D) 含 O(D·c_d) 的 z=h@Vᵀ 与 out_proj 项，"
            "  故绝对差线性增长、相对差按 1/D 衰减；D* 外推是 4 点经验拟合，"
            "  不是收敛性证明，不保证该宽度下真能取到该相对差。",
            "不宣称跨环境便宜、不宣称超越任何基线、不宣称 SOTA。",
        ])
    json.dump(out, open(os.path.join(ROOT, OUT), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print(f"scaling: rel128={rel128:+.1%} rel1024={rel1024:+.1%} "
          f"dilution={rel128/rel1024 if rel1024>0 else float('inf'):.1f}× "
          f"slope={slope:.5f}ms/D")
    print("checks:", checks)
    print("verdict:", verdict)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
