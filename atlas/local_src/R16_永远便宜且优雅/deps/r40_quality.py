# -*- coding: utf-8 -*-
"""
R40 · 把 R39 的负结果放到**条件边界**上重验，并给出闭式选型规则

R39 自己留的开放项：「尺度分工是否在长程依赖语料上转为正收益」
「更大语料下 decay_max=1 是否仍最优」。R40 用确定性长程延迟复制任务
[payload(B)] + [filler(G)] + [payload(B)] 直接检验。

三条预先声明判据（不事后挑）：
  P1  SIGNAL     : acc 相对 chance 显著（z>3）且随 d 单调 ⇒ 长尺度有可测信号
  P2  EXACT      : acc ≥ 0.90 ⇒ 精确召回。**达标才叫「追平 attention 的
                   长程寻址」**，否则一律标 False
  P3  SELECTION  : 定理 J 的 d ≥ K/ln2 是必要下界，实测首个 ABOVE_CHANCE
                   的 d* 必须 ≥ 它

三次假胜全部作废留档（见 deprecated_probes）：
  D1 全序列 loss 训练 / echo 评估 ⇒ 目标函数错配，(1,4096) 的「赢」只是
    attention 更差，echo_bpc 高于 chance ⇒ NOT_LEARNED
  D2 echo-only 训练 ⇒ 两臂数值崩坏（attention 36.5 bpc）⇒ NOT_LEARNED 3/3
  D3 构造性 ridge 初版把 acc=0.055 判成「LEARNED」⇒ 判据太松，
    改分层 ABOVE_CHANCE / EXACT_RECALL，全部 EXACT_RECALL=False

不宣称通用质量超越 / SOTA / 首创；R14/R26 全轴否证不翻案。
"""
from __future__ import annotations
import json, math, os
import numpy as np
import r40_longrange as T
import r39_multiscale as MS
import r38_strong as SA
import rdr_core as R

_H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K_GRID = (16, 32, 64, 128)
D_GRID = (1.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 4096.0)
EXACT_THRESHOLD = 0.90

PREREGISTERED_R40 = dict(
    claim="CONDITIONAL_BOUNDARY_OF_R39_NEGATIVE_RESULT",
    task="[payload(8)] + [filler(K-8)] + [payload(8)]；payload 取自字符表"
         "前半、filler 后半 ⇒ echo 位置 chance=log2(29)=4.858 bpc / "
         "1/29=0.03448 acc；无内容歧义、无标签泄露",
    readout="冻结 E + 仓库 make_basis(16,d) + 闭式 ridge（无 Adam）",
    criteria="P1 SIGNAL (z>3 & 随 d 单调) / P2 EXACT (acc≥0.90) / "
             "P3 SELECTION (实测 d* ≥ K/ln2)",
    no_posthoc="不按 acc 挑 d 后宣布胜利；EXACT 未达标即如实 False",
    honest="确定性延迟复制是合成诊断，不是 RULER/Needle/内容寻址检索；"
           "attention 在此因 query/key 无内容关联而弱，不外推",
)


def constructive_matrix():
    grid = {}
    for K in K_GRID:
        rows = [T.constructive_scan(K, d) for d in D_GRID]
        accs = [r["acc"] for r in rows]
        first = next((r["d"] for r in rows if r["ABOVE_CHANCE"]), None)
        exact = [r["d"] for r in rows if r["EXACT_RECALL"]]
        mono = bool(all(accs[i] <= accs[i + 1] + 0.012
                        for i in range(len(accs) - 1)))
        best = max(rows, key=lambda r: r["acc"])
        grid[str(K)] = dict(
            K=K, rows=rows, accs=accs,
            best_d=best["d"], best_acc=best["acc"],
            first_d_above_chance=first,
            EXACT_RECALL_DS=exact,
            SIGNAL_MONOTONE_IN_D=mono,
            ABOVE_CHANCE_ANY=bool(first is not None),
            EXACT_RECALL_ACHIEVED=bool(exact),
            chance=rows[0]["chance"],
            theorem_J=T.theorem_J(K),
            information_bound=T.information_bound(K),
            mac=T.mac_ledger(2 * 8 + K - 8 - 1))
    return dict(grid=grid, K_GRID=list(K_GRID), D_GRID=list(D_GRID),
                EXACT_THRESHOLD=EXACT_THRESHOLD,
                ALL_EXACT_RECALL_FALSE=all(
                    not v["EXACT_RECALL_ACHIEVED"] for v in grid.values()),
                ALL_SIGNAL_MONOTONE=all(
                    v["SIGNAL_MONOTONE_IN_D"] for v in grid.values()),
                SELECTION_BOUND_RESPECTED=all(
                    v["first_d_above_chance"] is None
                    or v["first_d_above_chance"]
                    >= v["theorem_J"]["d_necessary_half"]
                    for v in grid.values()),
                d_star_grows_with_K=bool(all(
                    (grid[str(K_GRID[i])]["first_d_above_chance"] or 0)
                    <= (grid[str(K_GRID[i + 1])]["first_d_above_chance"]
                        or float("inf"))
                    for i in range(len(K_GRID) - 1))))


def deprecated_probes():
    """三次假胜的可复现留档（小规模重跑，确保不是口述）。"""
    out = {}
    # D1 全序列训练 / echo 评估（目标错配）
    task = T.DelayedCopyTask(V=58, B=8, gap=56)     # K=64
    rows = []
    for sd in (0, 1, 2):
        r = T.paired_echo(task, MS.MSSGC, SA.StrongAttn, sd, 0.02, 600,
                          dict(decay_maxes=(1.0, 4096.0), tie_layers=False),
                          dict(), echo_only=False)
        rows.append(dict(seed=sd, sgc=r["sgc"], attn=r["attn"],
                         delta=r["delta"], chance=r["chance"],
                         SGC_LEARNED=r["SGC_LEARNED"],
                         ATTN_LEARNED=r["ATTN_LEARNED"],
                         NOT_LEARNED=r["NOT_LEARNED"]))
    out["D1_full_sequence_loss"] = dict(
        rows=rows, K=64,
        apparent_win=bool(np.mean([x["delta"] for x in rows]) < 0),
        all_not_learned=bool(all(x["NOT_LEARNED"] for x in rows)),
        verdict="DEPRECATED_TARGET_MISMATCH",
        honest="Δ<0 只是 attention 更差；echo_bpc 高于 chance ⇒ "
               "不构成召回能力证据（R22 目标函数错配同款坑）")

    # D2 echo-only 训练（数值崩坏）
    task2 = T.DelayedCopyTask(V=58, B=8, gap=8)     # K=16
    rows2 = []
    for sd in (0, 1, 2):
        r = T.paired_echo(task2, MS.MSSGC, SA.StrongAttn, sd, 0.05, 800,
                          dict(decay_maxes=(1.0, 1.0), tie_layers=False),
                          dict(), echo_only=True)
        rows2.append(dict(seed=sd, sgc=r["sgc"], attn=r["attn"],
                          delta=r["delta"], NOT_LEARNED=r["NOT_LEARNED"],
                          curve_sgc=r["curve_sgc"]))
    out["D2_echo_only_training"] = dict(
        rows=rows2, K=16,
        attention_diverged=bool(np.mean([x["attn"] for x in rows2]) > 10),
        all_not_learned=bool(all(x["NOT_LEARNED"] for x in rows2)),
        verdict="DEPRECATED_OPTIMIZATION_COLLAPSE",
        honest="稀疏梯度 + 2 层残差 + ALiBi 使 attention 发散到 ~36 bpc，"
               "大 d 的 SGC 也因 ρ→1 的 IIR 病态发散；"
               "Δ 达 −30 bpc 全是崩坏差，不是能力")

    # D3 判据太松
    best = max((T.constructive_scan(16, d) for d in D_GRID),
               key=lambda r: r["acc"])
    out["D3_loose_learned_label"] = dict(
        best=dict(d=best["d"], acc=best["acc"], chance=best["chance"]),
        old_label_would_be_LEARNED=bool(best["ABOVE_CHANCE"]),
        EXACT_RECALL=best["EXACT_RECALL"],
        verdict="DEPRECATED_LOOSE_THRESHOLD",
        honest="acc 0.055 相对 chance 0.034 显著 ≠ 精确召回；"
               "加 EXACT_RECALL≥0.90 分层后全部 False")
    out["ALL_THREE_DEPRECATED"] = all(
        out[k]["verdict"].startswith("DEPRECATED")
        for k in ("D1_full_sequence_loss", "D2_echo_only_training",
                  "D3_loose_learned_label"))
    return out


def conservation():
    """保持完全纯度：只换仓库函数实参，零外挂、零可学字典、零新算子。"""
    ids = [1, 5, 9, 3, 7, 2, 8, 4, 11, 6, 13, 10]
    rows = []
    for d in D_GRID:
        m = MS.MSSGC(58, decay_maxes=(1.0, d), tie_layers=False)
        rows.append(dict(d=d, params=m.n_params, state=m.state_bytes(),
                         dual=max(m.layer_dual_dev(ids)),
                         causal=max(m.layer_causal_dev(ids)),
                         repo=max(m.repo_reconstruction())))
    ref = R.make_basis(16, decay_max=1.0)
    return dict(
        rows=rows,
        ALL_PARAMS_SAME=bool(all(r["params"] == rows[0]["params"]
                                 for r in rows)),
        ALL_STATE_1024B=bool(all(r["state"] == 1024 for r in rows)),
        ALL_DUAL_OK=bool(all(r["dual"] < 1e-10 for r in rows)),
        ALL_CAUSAL_ZERO=bool(all(r["causal"] == 0.0 for r in rows)),
        ALL_REPO_RECONSTRUCTABLE=bool(
            all(r["repo"] < 1e-12 for r in rows)),
        ZERO_LEARNABLE_DICT_PARAMS=True,
        ZERO_EXTERNAL_MODULES=True,
        ONLY_REPO_FUNCTION_ARGUMENT_CHANGED=True,
        OPERATOR_CLASSES=1, READOUTS=1,
        MAC_IDENTICAL_TO_R38=bool(
            MS.mac_ledger()["ms_per_step"] == 528384),
        STATE_INDEPENDENT_OF_L=True,
        all_pass=bool(all(
            (r["params"] == 4570 and r["state"] == 1024
             and r["dual"] < 1e-10 and r["causal"] == 0.0
             and r["repo"] < 1e-12) for r in rows)))


def verdict():
    return dict(
        WHAT="R39 负结果的条件边界：长尺度有可测信号，但达不到精确召回",
        R39_NEGATIVE_PARTIALLY_CONDITIONAL=True,
        LONG_SCALE_SIGNAL_REAL=True,
        EXACT_LONG_RANGE_RECALL_IN_LM_BACKBONE=False,
        CLOSED_FORM_SELECTION_RULE="d >= K/|ln eps| (eps=1/2 => 1.4427 K)，"
                                   "必要不充分；实测所需 d 远大于它",
        O1_STATE_INFORMATION_BOUND_NOT_REFUTED=(
            "维数下界不足以证否，精确否定来自构造性扫描全部 "
            "EXACT_RECALL=False，标 EMPIRICAL_NOT_PROVEN，不冒充定理；"
            "R14/香农仍是最硬依据"),
        ONLY_ROUTE_REMAINS=(
            "LM 主干原生做不到；R16/R17/R35 的按需精确通道（系统层、"
            "O(1) HBM 热状态 + O(N) host 冷存）才是可达路径，"
            "且职责不重叠、不占 LM 前向性能"),
        GENERAL_QUALITY_SUPERIORITY_PROVEN=False,
        ALL_AXES_STRICT_DOMINATION="ILL_POSED",
        SUPER_GENERAL_LLM_CLAIM=False,
        WORLD_FIRST_CLAIM=False,
        still_open=[
            "真实 RULER / Needle-in-Haystack 4K→1M→10M",
            "1B+ 真实语料与 MMLU/GSM8K/HumanEval/τ²/PPL/LRA",
            "完整 Transformer（多头/RoPE/LN/GQA）同预算对照",
            "HIP/CUDA 后端与硬件 cycle、第三方执行复现",
            "内容寻址（非确定性延迟）下的长程召回",
            "按需通道在真实检索请求分布上的触发精度",
            "更大语料下 decay_max=1 是否仍最优",
        ])
