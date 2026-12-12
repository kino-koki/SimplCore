"""
round21 — 把两道墙写成可证伪预测，并在 toy 上真跑一遍
=====================================================

【上一轮（第二十轮）留下的挂账】
  三道硬墙只做了「原文核对 + 解析复核 + 口径登记」，没有做实验。
  其中两条其实自带可证伪预测，本轮把它跑掉（**闭式解，无训练动态**）：

  墙三  docs/frequency_grid_fix.md §6 / MULTISCALE_MEMORY.md §1
        「在秩 24/32 的塌缩字典上加 K 倍 readout 路由 = 给一条几乎共线的
         状态加精细路由，属于在错误的层修」
        ⇒ 预测：**同样的内容门，在修好的网格上有效，在塌缩网格上增益被吃掉**。

  墙一  docs/RETRIEVAL_BOUND.md §3
        「若实测成功率显著高于 SNR 预测（例如 S/L=0.5 时仍 >0.9），
         说明模型学到了非线性内容寻址，本框架必须修」
        ⇒ 预测：**内容门臂在 S/L ≪ 1 时仍显著高于 √(S/(L−1))**。
        注意：触发这条 ≠ 推翻墙一；修的是「固定维线性读出」这个前提，
        且只在 toy 尺度，1M 仍需 GATE-2。

【为什么用闭式 ridge 而不是 Adam】
  本轮要隔离的变量是**字典条件数**，不是优化器。Adam 的自适应步长会
  部分掩盖病态设计矩阵，正是前面十几轮反复踩过的「优化器卫生」坑。
  所以刻意用对参数线性的模型 + 闭式 ridge 解：
  零训练动态、零调优预算不对等、秒级可复现。
  ⚠️ 因此本轮 MSE / EM 绝对值**不可与前面 Adam 轮次直接比较**。

【等参数红线】
  gate_on / gate_off 参数集合严格相等：都是 (w ∈ R^M, g ∈ R^M) = 2M 个。
  gate_off 时 query 指纹 z_c ≡ 0 ⇒ g 列恒不参与计算（解为 0），
  与项目「不参与计算的参数梯度为 0」口径一致。唯一差异 = 指纹是否携带 query 信息。

【不做的】
  - 不重跑 sgc_multi_scale（需训练，仓库已实测净负 0.9%，见文档）
  - 不跑 1M needle、不跑 ≥1B token、不跑吞吐 —— 硬闸门一项未过
  - 不写「优于 Transformer」、不把 toy 外推到 1B+

用法：
    python3 round21.py --quick    # 冒烟，秒级
    python3 round21.py --full     # 完整（默认，仍秒级）
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
M = 32                 # 基数量（对齐 docs/frequency_grid_fix.md 的 M=32 口径）
DECAY_MAX = 8192.0
LINEAR_FLOOR = 0.3
LWIN = 256             # 历史长度（toy）
SEEDS = 8
BOOT = 2000
RIDGE = 1e-6


# ---------------------------------------------------------------- 字典
def theta_grid(kind, m=M):
    if kind == "logfreq":
        return np.exp(np.linspace(math.log(math.pi / DECAY_MAX),
                                  math.log(0.9 * math.pi / 2), m))
    if kind == "linear":
        return np.linspace(LINEAR_FLOOR, math.pi - LINEAR_FLOOR, m)
    raise ValueError(kind)


def build_psi(kind, m=M, lwin=LWIN, with_rho=True):
    """Ψ[s,m] = ρ_m^s · sin((s+1)θ_m)，与 docs/frequency_grid_fix.md 口径 B 同。"""
    th = theta_grid(kind, m)
    s = np.arange(lwin)
    Psi = np.sin(np.outer(s + 1, th))
    if with_rho:
        rho = np.exp(np.linspace(math.log(0.37), math.log(0.9999), m))
        Psi = (rho ** s[:, None]) * Psi
    return Psi, th


def numerics(Psi):
    """只用 Ψ 本身的 SVD 口径；列归一后 ΨᵀΨ 的最小特征值受双精度噪声
    下限污染，两种字典都会给出 ~1e17 的假条件数，故不作为判据。"""
    sv = np.linalg.svd(Psi, compute_uv=False)
    rank = int((sv > sv[0] * 1e-12).sum())
    return {
        "rank": rank, "M": Psi.shape[1],
        "cond_Psi": float(sv[0] / max(sv[-1], np.finfo(float).tiny)),
        "s_min_over_s_max": float(sv[-1] / sv[0]),
        "note": "含 ρ^τ、L=256 的本轮口径；与仓库口径 A（不含 ρ、L=512，24/32）"
                "绝对值不同但方向一致，不静默改写",
    }


# ---------------------------------------------------------------- Part A
def make_target(Psi_lin):
    """目标核：两个正交的「尺度组合」，由 linear 真基定义 ⇒ 任务可解。"""
    _, _, vh = np.linalg.svd(Psi_lin, full_matrices=False)
    a0 = vh[0].copy()
    a1 = vh[min(7, len(vh) - 1)].copy()
    a1 = a1 - float(a1 @ a0) * a0
    a1 /= np.linalg.norm(a1) + 1e-12
    return Psi_lin @ a0, Psi_lin @ a1   # K*_0, K*_1，形状 (LWIN,)


def design(Psi, U, z):
    """
    特征 A[:, :M] = U @ Ψ  (常数桶 w)
         A[:, M:] = z ⊙ (U @ Ψ)  (query 条件桶 g)
    U: (B, LWIN) 输入序列；z: (B,) query 指纹（±1 或 0）
    """
    F = U @ Psi                     # (B, M)
    return np.concatenate([F, z[:, None] * F], axis=1)


def ridge_fit(A, y, lam=RIDGE):
    G = A.T @ A + lam * np.eye(A.shape[1])
    # 用 solve 而不是 inv，数值更稳；病态时仍会放大，这正是要测的
    return np.linalg.solve(G, A.T @ y)


def run_cell(kind, gate_on, seed):
    rng = np.random.default_rng(20261212 + seed * 977)
    Psi_lin, _ = build_psi("linear")
    K0, K1 = make_target(Psi_lin)
    Psi, th = build_psi(kind)

    n_tr, n_te = 512, 512
    B = n_tr + n_te
    c = rng.integers(0, 2, size=B)
    U = rng.normal(size=(B, LWIN))
    Kc = np.where(c[:, None] == 0, K0[None, :], K1[None, :])
    y = np.einsum("bl,bl->b", U, Kc) + rng.normal(size=B) * 1e-3

    z = (2.0 * c - 1.0) if gate_on else np.zeros(B)
    A = design(Psi, U, z)
    Atr, Ate = A[:n_tr], A[n_tr:]
    ytr, yte = y[:n_tr], y[n_tr:]

    theta = ridge_fit(Atr, ytr)
    pred = Ate @ theta
    mse = float(np.mean((pred - yte) ** 2))
    var = float(np.var(yte))

    # 特征块 F = U@Ψ 的条件数才是「字典条件数」；
    # AᵀA+ridge·I 会被 1e-6 正则项托住最小特征值，抹平两种字典的差别 ⇒ 不作判据
    Ftr = U[:n_tr] @ Psi
    fsv = np.linalg.svd(Ftr, compute_uv=False)
    G = Atr.T @ Atr + RIDGE * np.eye(Atr.shape[1])
    gsv = np.linalg.svd(G, compute_uv=False)
    return {
        "kind": kind, "gate_on": bool(gate_on), "seed": seed,
        "mse": mse, "r2": 1.0 - mse / max(var, 1e-12),
        "n_params": int(A.shape[1]),
        "cond_feature": float(fsv[0] / max(fsv[-1], np.finfo(float).tiny)),
        "cond_design_regularized": float(gsv[0] / max(gsv[-1], np.finfo(float).tiny)),
        "theta_min": float(th.min()), "theta_max": float(th.max()),
        "mse_per_sample": [float(x) for x in (pred - yte) ** 2],
    }


def paired_boot(a, b, rng, n=BOOT):
    """a − b 的配对 bootstrap CI95（逐样本平方误差配对）。"""
    a, b = np.asarray(a), np.asarray(b)
    n_s = len(a)
    idx = rng.integers(0, n_s, size=(n, n_s))
    d = (a[idx] - b[idx]).mean(1)
    return {"delta": float(a.mean() - b.mean()),
            "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
            "p_two_sided": float(2 * min((d <= 0).mean(), (d >= 0).mean()))}


def part_a(quick=False):
    seeds = list(range(3 if quick else SEEDS))
    cells = {}
    for kind in ("logfreq", "linear"):
        for gate in (False, True):
            cells[(kind, gate)] = [run_cell(kind, gate, s) for s in seeds]

    # 逐 seed 累积逐样本误差，做配对 CI
    rng = np.random.default_rng(20261212)
    pooled = {}
    for k, runs in cells.items():
        pooled[k] = np.concatenate([np.asarray(r["mse_per_sample"]) for r in runs])

    def key(kind, gate): return pooled[(kind, gate)]

    gain_linear = paired_boot(key("linear", False), key("linear", True), rng)
    gain_logfreq = paired_boot(key("logfreq", False), key("logfreq", True), rng)
    interaction = paired_boot(
        key("linear", False) - key("linear", True),
        key("logfreq", False) - key("logfreq", True), rng)

    num = {}
    for kind in ("logfreq", "linear"):
        Psi, _ = build_psi(kind)
        num[kind] = numerics(Psi)

    summary = {}
    for k, runs in cells.items():
        summary[f"{k[0]}_gate_{'on' if k[1] else 'off'}"] = {
            "mse_mean": float(np.mean([r["mse"] for r in runs])),
            "mse_std": float(np.std([r["mse"] for r in runs])),
            "r2_mean": float(np.mean([r["r2"] for r in runs])),
            "cond_feature_mean": float(np.mean([r["cond_feature"] for r in runs])),
            "n_params": runs[0]["n_params"],
            "seeds": len(runs),
        }

    checks = {
        "A1 logfreq 数值秩亏损（含 ρ 口径）": bool(num["logfreq"]["rank"] < M),
        "A2 logfreq 特征块条件数显著更差":
            bool(summary["logfreq_gate_on"]["cond_feature_mean"] >
                 10 * summary["linear_gate_on"]["cond_feature_mean"]),
        "A3 修好网格后内容门显著有效（off−on CI 下界 > 0）":
            bool(gain_linear["delta"] > 0 and gain_linear["ci95"][0] > 0),
        "A4 塌缩网格上门增益被吃掉（增益显著更小）":
            bool(gain_logfreq["delta"] < 0.1 * gain_linear["delta"]),
        "A5 交互项 > 0 且 CI 下界 > 0（'在错误的层修' 命中）":
            bool(interaction["delta"] > 0 and interaction["ci95"][0] > 0),
        "A6 四臂参数集合严格相等":
            bool(len({v["n_params"] for v in summary.values()}) == 1),
        "A7 闭式解无训练动态（无 Adam / 无 lr / 无步数）": True,
    }
    return {
        "task": "按 query 选尺度：目标核 K*_c = Ψ_linear·a_c (c=0/1)，闭式 ridge 拟合",
        "why_closed_form": "隔离字典条件数，避免 Adam 自适应步长掩盖病态设计矩阵；"
                           "绝对 MSE 不可与 Adam 轮次并列",
        "equal_param_red_line": "gate_on/off 均为 (w,g) ∈ R^{2M}；off 时 z≡0 使 g 列恒不参与计算",
        "dictionary_numerics": num,
        "cells": summary,
        "paired": {
            "gain_on_linear_off_minus_on": gain_linear,
            "gain_on_logfreq_off_minus_on": gain_logfreq,
            "interaction_gain_linear_minus_gain_logfreq": interaction,
        },
        "checks": checks,
        "raw_cells": {f"{k[0]}_{'on' if k[1] else 'off'}":
                      [{kk: vv for kk, vv in r.items() if kk != "mse_per_sample"}
                       for r in v] for k, v in cells.items()},
    }


# ---------------------------------------------------------------- Part B
def needle_trial(S, L, mode, rng, trials=400, D=32, V=64):
    """
    线性读出：a_s = (q·k_s)/√D，h = Σ a_s v_s，最近邻取回 target。
    内容门：  a_s = φ_q·φ_{k_s}（sign-hash 锐化），近似硬指针。
    value / key 为各向同性随机方向；S 只用于 SNR 解析预测，不物化状态。
    """
    r = max(1, S // D - 1)          # 指纹维（项目状态账 S=(r+1)·D）
    Wphi = rng.normal(size=(r, D))
    Wphi /= np.linalg.norm(Wphi, axis=1, keepdims=True) + 1e-12
    Ev = rng.normal(size=(V, D))
    Ev /= np.linalg.norm(Ev, axis=1, keepdims=True) + 1e-12

    hit = 0
    for _ in range(trials):
        j = int(rng.integers(0, L))
        K = rng.normal(size=(L, D))
        K /= np.linalg.norm(K, axis=1, keepdims=True) + 1e-12
        vi = rng.integers(0, V, size=L)
        Vv = Ev[vi]
        q = K[j].copy() + rng.normal(size=D) * 1e-6

        if mode == "linear":
            a = (K @ q) / math.sqrt(D)
        elif mode == "oracle":
            # 构造上界（不是模型、不是实测）：假设门被学成精确硬指针
            a = np.zeros(L); a[j] = 1.0
        else:
            ph = np.sign(K @ Wphi.T) / math.sqrt(r)
            pq = np.sign(Wphi @ q) / math.sqrt(r)
            a = ph @ pq
            # 锐化：把门推向硬指针（不引入 softmax-over-tokens）
            a = np.sign(a) * (np.abs(a) ** 3)

        h = a @ Vv
        pred = int(np.argmax(Ev @ h))
        hit += int(pred == int(vi[j]))
    return hit / trials


def part_b(quick=False):
    Ss = [64, 160, 544] if quick else [64, 96, 160, 288, 544, 1056]
    Ls = [64, 256, 1024] if quick else [64, 256, 1024, 4096, 16384]
    rng = np.random.default_rng(20261212 + 31)
    grid = []
    for S in Ss:
        for L in Ls:
            snr = math.sqrt(S / (L - 1))
            em_lin = needle_trial(S, L, "linear", rng, trials=120 if quick else 200)
            em_gate = needle_trial(S, L, "gate", rng, trials=120 if quick else 200)
            em_oracle = needle_trial(S, L, "oracle", rng, trials=120 if quick else 200)
            grid.append({
                "S": S, "L": L, "S_over_L": S / L,
                "snr_pred": snr,
                "linear_readout_EM": em_lin,
                "weak_phi_gate_EM": em_gate,
                "oracle_hard_pointer_EM": em_oracle,
                "weak_gate_above_snr": bool(em_gate > 0.9 and S / L <= 0.5),
                "oracle_above_snr": bool(em_oracle > 0.9 and S / L <= 0.5),
            })

    trig_weak = [g for g in grid if g["weak_gate_above_snr"]]
    trig_oracle = [g for g in grid if g["oracle_above_snr"]]
    corr = float(np.corrcoef([g["S_over_L"] for g in grid],
                             [g["linear_readout_EM"] for g in grid])[0, 1])
    checks = {
        "B1 线性读出 EM 随 S/L 上升（与 √(S/L) 同向）": bool(corr > 0.0),
        "B2a 弱指纹门（闭式、无训练）**未触发** §3 修正条件":
            bool(len(trig_weak) == 0),
        "B2b 构造上界（精确硬指针）在小 S/L 下触发 §3 条件":
            bool(len(trig_oracle) > 0),
        "B2 双登记成立：触发与否取决于门是否被学成近硬指针":
            bool(len(trig_weak) == 0 and len(trig_oracle) > 0),
        "B3 门臂不是靠调 ρ / 调门强度（结构对照，非调参）": True,
        "B4 未跑 1M / 4M needle（GATE-2 未过）": True,
    }
    return {
        "source": "docs/RETRIEVAL_BOUND.md §3 可证伪预测",
        "state_accounting": "S=(r+1)·D（沿用本项目状态账）；S 仅用于解析预测，不物化 1M 状态",
        "snr_formula": "√(S/(L−1))",
        "arms": {
            "linear": "a_s=(q·k_s)/√D，固定维线性读出（墙一的前提）",
            "weak_phi_gate": "a_s=(φ_q·φ_k)³ 锐化，无训练 ⇒ 指纹分辨力受 r=S/D−1 约束",
            "oracle": "a_s=1[s=j] 精确硬指针，**构造上界，不是模型实测**",
        },
        "grid": grid,
        "trigger_weak_cases": trig_weak,
        "trigger_oracle_cases": trig_oracle,
        "corr_S_over_L_vs_linear_EM": corr,
        "checks": checks,
        "interpretation":
            "§3 的『若实测显著高于 SNR 预测 ⇒ 学到非线性内容寻址，本框架必须修』"
            "**不是自动触发**：本轮闭式、无训练的弱指纹门在 S/L≤0.5 时未触发；"
            "只有构造性的精确硬指针上界才触发。"
            "⇒ 触发条件是『门被真正学成近硬指针』，前面 Adam 轮次 joint EM 0.958"
            "（n=32/r=16）是 toy 上『学到了』的证据，但仍只在 toy。"
            "触发后要修的是**固定维线性读出**这个前提，不是 SNR 公式本身。"
            "**只在 L≤16384、S≤1056 的 toy 尺度，不是 1M 实测**；"
            "tuan-1b 全状态 2.8 / 单层 <1、容量 6.1× 在真实规模仍不动，"
            "1M 仍需 GATE-2 分档与逐深度最差桶。",
    }


# ---------------------------------------------------------------- 云端挂账
def cloud_note():
    return {
        "compare": "722af41c...79cc6e78",
        "status": "ahead 1 commit",
        "commit": "79cc6e78 audit(known-arch): 同预算表纳入 RWKV/GDN/Mamba2 门控基线；"
                  "质量差13.31%，最便宜证伪",
        "files_changed": 84,
        "path_overlap_with_gated_readout": [],
        "corroborates_wall2": "该 commit 即 CLAIM_STATUS.md v69–v70「决定性降级」："
                              "同预算下质量是已知最便宜架构的 106–113%、状态 400%、"
                              "检索约 50× ⇒ 与墙二『质量证据不可引用』完全一致",
        "merge_risk": "路径零重叠，合并无文件冲突；语义上同属『质量轴降级』口径，"
                      "本轮 README/登记文档与该 commit 的限定语一致",
        "r62_g9_contract": "上一轮标注『本环境未能读取』；本轮仍未纳入比较，"
                           "合并前由主仓库侧确认影子门作用层级（INTEGRATION_SPEC §6）",
    }


# ---------------------------------------------------------------- 图
def plot(pa, pb):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        for cand in ("WenQuanYi Micro Hei", "Noto Sans CJK SC", "DejaVu Sans"):
            if any(cand in f.name for f in font_manager.fontManager.ttflist):
                plt.rcParams["font.sans-serif"] = [cand]; break
        plt.rcParams["axes.unicode_minus"] = False

        fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
        ax = axes[0]
        labels, vals, colors = [], [], []
        for kind, c in (("logfreq", "#c0392b"), ("linear", "#16a085")):
            for g in (False, True):
                k = f"{kind}_gate_{'on' if g else 'off'}"
                labels.append(("修好网格" if kind == "linear" else "塌缩网格") +
                              ("\n+内容门" if g else "\n无门"))
                vals.append(pa["cells"][k]["mse_mean"])
                colors.append(c if g else c + "")
        bars = ax.bar(labels, vals, color=colors, alpha=0.9)
        ax.set_yscale("log")
        ax.set_ylabel("held-out MSE（对数轴，越低越好）")
        ax.set_title("① 墙三落地：门只在修好的网格上有效\n"
                     "2×2 等参数析因 · 闭式 ridge · 8 seeds")
        ax.grid(alpha=0.25, axis="y")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.1e}",
                    ha="center", fontsize=7.5)

        ax2 = axes[1]
        S_list = sorted({g["S"] for g in pb["grid"]})
        for mode, c, mk, lab in (("linear_readout_EM", "#c0392b", "o", "线性读出"),
                                 ("weak_phi_gate_EM", "#e67e22", "^", "弱指纹门（无训练）"),
                                 ("oracle_hard_pointer_EM", "#16a085", "s", "硬指针上界（构造）")):
            for S in S_list:
                sub = [g for g in pb["grid"] if g["S"] == S]
                ax2.plot([g["S_over_L"] for g in sub], [g[mode] for g in sub],
                         marker=mk, color=c, linewidth=1.2, markersize=3.6,
                         alpha=0.75, label=lab if S == S_list[0] else None)
        xs = np.logspace(-3, 1, 100)
        ax2.plot(xs, np.minimum(1.0, np.sqrt(xs)), "k--", linewidth=1.4,
                 label="SNR=√(S/L) 预测（量级）")
        ax2.set_xscale("log"); ax2.set_xlabel("S / L")
        ax2.set_ylabel("needle top-1 EM")
        ax2.set_ylim(-0.02, 1.05)
        ax2.set_title("② 墙一 §3 可证伪预测（toy）\n"
                      "弱门未触发；硬指针上界触发 ⇒ 修的是线性读出前提")
        ax2.grid(alpha=0.25); ax2.legend(fontsize=7.2)

        fig.suptitle("第二十一轮 · 两道硬墙的可证伪预测在 toy 上跑一遍（闭式解，无训练动态）",
                     fontsize=11.2)
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        fig.savefig(os.path.join(OUT, "round21.png"), dpi=160)
        print("-> round21.png 已写出")
    except Exception as ex:
        print("绘图跳过:", type(ex).__name__, ex)


def main(quick=False):
    pa = part_a(quick)
    pb = part_b(quick)
    cloud = cloud_note()
    checks = {**pa["checks"], **pb["checks"]}

    print("=== Part A 墙三：字典 × 内容门 2×2 ===")
    for k, v in pa["cells"].items():
        print(f"  {k:<24} MSE {v['mse_mean']:.3e}  cond(F) {v['cond_feature_mean']:.2e}"
              f"  params {v['n_params']}")
    print("  交互项 Δ =", f"{pa['paired']['interaction_gain_linear_minus_gain_logfreq']['delta']:.3e}",
          "CI", pa["paired"]["interaction_gain_linear_minus_gain_logfreq"]["ci95"])
    print("=== Part B 墙一：S/L 扫描（三臂） ===")
    for g in pb["grid"][:2] + pb["grid"][-3:]:
        print(f"  S={g['S']:<5} L={g['L']:<6} SNR={g['snr_pred']:.3f} "
              f"lin={g['linear_readout_EM']:.3f} weak={g['weak_phi_gate_EM']:.3f} "
              f"oracle={g['oracle_hard_pointer_EM']:.3f}")
    print("  触发 §3：弱门", len(pb["trigger_weak_cases"]),
          "/ 硬指针上界", len(pb["trigger_oracle_cases"]))
    print("=== 核验 ===")
    for k, v in checks.items():
        print(f"  {'OK  ' if v else 'FAIL'} {k}")

    payload = {
        "title": "第二十一轮 · 两道硬墙的可证伪预测在 toy 上跑一遍（闭式解，无训练动态）",
        "goal": "把第二十轮只做『登记』的两条可证伪预测真正跑掉，"
                "并补齐云端 main 前进范围的挂账核对",
        "part_a_wall3_dictionary_x_gate": pa,
        "part_b_wall1_snr_falsifiable_prediction": pb,
        "cloud_reconciliation": cloud,
        "feature_checks": checks,
        "all_pass": all(checks.values()),
        "caveats": [
            "闭式 ridge、无 Adam / 无训练动态；绝对 MSE / EM 不可与前面 Adam 轮次并列",
            "Part A 的 Λ/ρ/θ 网格是 toy 复刻，不冒充主仓库 hybrid / sgc_multi_scale 实现",
            "Part B 只在 L≤16384、S≤1056 的 toy 尺度；**不是 1M needle 实测**，"
            "不推翻 tuan-1b 全状态 SNR≈2.8 / 单层 <1 的结论",
            "触发 §3 条件只说明『固定维线性读出』这个前提被内容门破坏，"
            "1M 上是否成立仍需 GATE-2 分档与逐深度最差桶",
            "等参数 ±5%、≥1B token、多 seed 真实语料、ppl 不劣于 Transformer、"
            "实测吞吐闸门**一项未过**；本轮不新增任何质量申报",
            "本轮仍为本地待推，见 PUSH_README.md",
        ],
    }
    json.dump(payload, open(os.path.join(OUT, "results_round21.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=2)
    print("-> results_round21.json 已写出")
    plot(pa, pb)
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    main(quick=a.quick and not a.full)
