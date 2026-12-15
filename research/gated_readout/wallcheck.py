"""
wallcheck — 三道结构性硬墙的本地解析复核（纯 NumPy，无新实验）
================================================================

这不是第二十轮实验，不产生任何新的「赢/输」结论。
目的：把外部页面快照三道硬墙里**能解析复现**的两条独立算一遍，
并把第三条（质量证据不可引用）写成结构化口径清单。

墙 1  检索捞不出来   docs/RETRIEVAL_BOUND.md
       tuan-1b 全状态 7.96M floats 对 L=1M：SNR≈2.8；单层 524k：SNR<1
       容量比 ≈6.1×（比特数够），瓶颈是固定维线性读出没法按 key 定位槽位
墙 2  质量证据不能引用 判据：等参数 ±5%、≥1B token、多 seed、真实语料、
       ppl 不劣于 Transformer 且吞吐过闸门；仓库 competitiveness_gate.py G3–G5
       与 docs/MULTISCALE_MEMORY.md L0–L4 是同族硬闸门
墙 3  数值缺陷        docs/frequency_grid_fix.md / docs/MULTISCALE_MEMORY.md
       logfreq M=32 数值秩 24/32、cond≈1.9e16；多尺度等参数净负 0.9%
       推荐 single + linear init + analytic_l2 + num_bases=32

★ 口径消歧（必须随结果一起报）
  - 本报告第十二轮起的 `0.617×` 是**状态元素比** RWKV-4（D=2048 时
    (2D+960)/(4D)=5056/8192），**不是 ppl 比**，也从未作为质量证据。
  - 用户口径「参数偏差 5.69%」：仓库可核到的 `5.693` 是
    docs/EXPRESSIVITY_BOUNDARIES.md §4 里 static 臂的 held-out L2 上界
    （ridge 在 256 样本/576 维下数值不适定放大），不是参数偏差。
  - 用户口径「rank 25/32、cond 1.2e16」：仓库守护口径是 **24/32、1.92e16**
    （docs/frequency_grid_fix.md §0/§3 口径 A）；用户报告另有 Gram 口径
    1.35e36 → 3.97e3。绝对值按口径分开登记，不静默改写。

用法：python3 wallcheck.py
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- 墙 1
def wall1_snr():
    S_full = 7.96e6          # tuan-1b 全 15 层状态 floats
    S_layer = 524e3          # 单层 2·M·D floats
    L = 1_000_000
    V = 32000

    snr_full = math.sqrt(S_full / (L - 1))
    snr_layer = math.sqrt(S_layer / (L - 1))

    state_bits = S_full * 24                       # fp32 有效尾数 24 bit
    need_bits_log2 = L * 2 * math.log2(V)         # 1M 个 (key,value)，各 log2(V) bit
    need_bits_repo = 3.14e7                       # 仓库原文口径（各 15 bit 上取整）
    cap_log2 = state_bits / need_bits_log2
    cap_repo = state_bits / need_bits_repo

    # S/L 扫线：仓库 §3 的可证伪预测用同一公式
    ratios = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 7.96]
    curve = [{"S_over_L": x, "snr": math.sqrt(x)} for x in ratios]

    return {
        "source": "docs/RETRIEVAL_BOUND.md §1–§3",
        "inputs": {"state_floats_full": S_full, "state_floats_layer": S_layer,
                   "L": L, "V": V, "bits_per_float": 24},
        "snr_full_15layers": snr_full,
        "snr_single_layer": snr_layer,
        "matches_repo": {
            "full_approx_2_8": abs(snr_full - 2.8) < 0.15,
            "single_layer_below_1": snr_layer < 1.0,
        },
        "state_bits": state_bits,
        "need_bits_log2V": need_bits_log2,
        "need_bits_repo_15bit": need_bits_repo,
        "capacity_ratio_log2V": cap_log2,
        "capacity_ratio_repo": cap_repo,
        "capacity_ratio_repo_is_6_1x": abs(cap_repo - 6.1) < 0.3,
        "snr_curve": curve,
        "bottleneck": "容量够；固定维线性读出 y=Σ(q·k_i)v_i 没有按 key 定位槽位的能力",
        "note": "SNR 是条件界（key 各向同性 + value 需 log2 V bit + 线性读出），"
                "不是定理，也不预测具体成功率",
    }


# ---------------------------------------------------------------- 墙 3
def grid_theta(kind, M=32, decay_max=8192.0, floor=0.3):
    if kind == "logfreq":
        return np.exp(np.linspace(math.log(math.pi / decay_max),
                                  math.log(0.9 * math.pi / 2), M))
    if kind == "linear":
        return np.linspace(floor, math.pi - floor, M)
    raise ValueError(kind)


def dict_psi(kind, M=32, Lwin=512, with_rho=False, decay_max=8192.0):
    theta = grid_theta(kind, M, decay_max)
    tau = np.arange(Lwin)
    Psi = np.sin(np.outer(tau + 1, theta))
    if with_rho:
        rho = np.exp(np.linspace(math.log(0.37), math.log(0.9999), M))
        Psi = (rho ** tau[:, None]) * Psi
        # 列归一化，隔离条件数于列尺度
        Psi = Psi / (np.linalg.norm(Psi, axis=0, keepdims=True) + 1e-300)
    return Psi, theta


def rank_cond(Psi, tol=None):
    s = np.linalg.svd(Psi, compute_uv=False)
    if tol is None:
        tol = s[0] * 1e-12
    rank = int((s > tol).sum())
    cond = float(s[0] / max(s[-1], np.finfo(float).tiny))
    return {"rank": rank, "M": Psi.shape[1], "cond": cond,
            "s_max": float(s[0]), "s_min": float(s[-1]),
            "sv_head": [float(x) for x in s[:6]],
            "sv_tail": [float(x) for x in s[-6:]]}


def wall3_dictionary():
    out = {"source": ["docs/frequency_grid_fix.md §0/§3",
                      "docs/MULTISCALE_MEMORY.md §1/§3"]}
    for kind in ("logfreq", "linear"):
        Psi, th = dict_psi(kind, M=32, Lwin=512, with_rho=False)
        out[f"口径A_{kind}"] = {
            **rank_cond(Psi),
            "theta_min": float(th.min()), "theta_max": float(th.max()),
            "L_window": 512,
        }
        Psi2, _ = dict_psi(kind, M=32, Lwin=1024, with_rho=True)
        # 含 ρ 口径用 Gram 特征值比（列已归一）
        G = Psi2.T @ Psi2
        ev = np.linalg.eigvalsh(G)
        ev = ev[ev > 0]
        out[f"口径B_{kind}_含rho"] = {
            "gram_cond": float(ev[-1] / max(ev[0], np.finfo(float).tiny)),
            "L_window": 1024,
        }

    a = out["口径A_logfreq"]; b = out["口径A_linear"]
    out["checks"] = {
        "logfreq_rank_deficient": a["rank"] < 32,
        "logfreq_cond_ill": a["cond"] > 1e14,
        "linear_full_rank": b["rank"] == 32,
        "linear_well_conditioned": b["cond"] < 3.0,
        "repo_rank_24_of_32": a["rank"] in (24, 25),
        "repo_cond_1e16_scale": 1e15 < a["cond"] < 1e18,
    }
    out["user_vs_repo"] = {
        "user": {"rank": "25/32", "cond": "≈1.2e16", "multiscale": "净负 ~1%"},
        "repo_guard": {"rank": "24/32", "cond": "1.92e16 (口径A) / 2.95e10 (口径B 含ρ)",
                       "multiscale": "等参数慢 0.9%（4.8573 vs 4.8143 val loss）"},
        "repo_user_report": {"cond": "1.35e36 → 3.97e3（Gram 口径，差一个平方量级）"},
        "disposition": "方向与机制一致；绝对值按口径分开登记，不静默改写用户数字",
    }
    out["recommended_config"] = {
        "route": "single", "init_mode": "linear",
        "kernel_norm": "analytic_l2", "num_bases": 32,
        "multiscale": "opt-in 保留，不进推荐迁移路径",
        "why": "多尺度读门学成 α≈0.91/0.09 把慢段关掉 ⇒ 只剩半套基，等参数净负",
    }
    return out


# ---------------------------------------------------------------- 墙 2
def wall2_governance():
    return {
        "source": ["competitiveness_gate.py G3/G4/G5",
                   "docs/MULTISCALE_MEMORY.md §4 L0–L4",
                   "CLAIM_STATUS.md v69–v70 决定性降级"],
        "hard_gate_user": {
            "equal_params": "±5%",
            "tokens": "≥1B",
            "seeds": "多 seed",
            "corpus": "真实语料（非合成）",
            "quality": "ppl 不劣于 Transformer",
            "throughput": "过实测吞吐闸门",
        },
        "repo_gates": {
            "G3": "标准 MQAR / Zoology 协议，同参数 ≥5 seed 配对 CI",
            "G4": "≥10M token 等算力语言建模，ppl 差距不可由 B 预算解释",
            "G5": "fused kernel + 与 FlashAttention-2 同场实测吞吐",
            "L1": "等参数、等 token，一次只改一件事，held-out ppl 不劣化且至少一项显著更好",
            "L4": "tokens/s、MFU、峰值显存、长上下文稳定性，成本账与吞吐可复现",
        },
        "unverified_literally": {
            "ppl_ratio_0_617": "本环境在 main 公开可读文件中未检索到字面 `0.617` 的 ppl 比条目",
            "literal_不可引用": "未检索到字面「不可引用」；仓库实际做法是 CLAIM_STATUS.md "
                              "多级降级 + 「必须带限定语 / 禁止 / 证伪」表",
            "param_bias_5_69_percent": "未检索到「参数偏差 5.69%」；可核到的 5.693 是 "
                                       "docs/EXPRESSIVITY_BOUNDARIES.md §4 的 held-out L2 上界"
                                       "（ridge 数值不适定放大），不是参数偏差",
        },
        "our_report_disambiguation": {
            "our_0_617": "状态元素比 (2D+960)/(4D) @D=2048 = 5056/8192 = 0.617× RWKV-4，"
                         "第十二轮起只用于状态字节账，**不是 ppl 比、不是质量证据**",
            "our_quality_claims": "全部是 toy 等参配对的 ΔNLL（≤900 步、D=32、L=32、"
                                  "字符级语料），从未引用仓库 ppl 数字，也从未申报过闸门",
            "verdict": "墙 2 不改变本报告任何一条既有结论，但把『真实规模验证一项未补』"
                       "从一句 caveat 升级为**可执行硬闸门清单**：今后要申报质量轴，"
                       "必须逐条过 G3/G4/G5 或 L0–L4，否则不得写『质量不劣于』",
        },
        "no_new_experiment": True,
    }


# ---------------------------------------------------------------- 对齐裁决
def alignment(w1, w3):
    return {
        "wall1_vs_round18_19": {
            "repo_claim": "1M needle 必输，瓶颈在固定维线性读出，不靠调参解决",
            "our_round18_19": "把寻址器并入递推（谱指纹桶 + φ_q 门），正是改读出结构；"
                              "toy n=32/r=16 joint EM 0.958，§36 的适用范围被收窄",
            "not_conflicting": "方向一致：我们改的就是墙 1 指出的瓶颈，不是调参",
            "still_true": "tuan-1b 1M/1B 规模实测一项未补；SNR 2.8 与 <1 在真实规模仍成立；"
                          "docs/RETRIEVAL_BOUND.md §3 的可证伪预测（实测显著高于 SNR ⇒ "
                          "学到非线性内容寻址 ⇒ 框架必须修）尚未在 1M 上被检验",
            "action": "不把 toy 的 0.958 外推成 1M needle 成功；GATE-2 分档口径照旧",
        },
        "wall3_vs_our_toy": {
            "our_kernel": "round18/19 用单个标量核 ks=ρ^u（等价 M=1），"
                          "没有 logfreq 多基字典 ⇒ 字典塌缩缺陷在本 toy **不触发**",
            "cannot_extrapolate": "README §1 已声明 M=1,D=32 是研究性压缩配置，"
                                  "主架构默认 M=64；不能把 toy 结论外推到默认多基",
            "interface_action": "若把 φ_q 门 / 谱指纹桶移植到主架构，必须同时 "
                                "init_mode=linear + kernel_norm=analytic_l2 + "
                                "num_bases=32 + single，否则就是 "
                                "docs/frequency_grid_fix.md §6 说的「在几乎共线的状态上"
                                "加精细路由 = 在错误的层修」",
            "multiscale": "sgc_multi_scale 等参数净负 0.9%，保持 opt-in，不进推荐路径",
        },
        "wall2_vs_our_claims": "见 wall2_governance.our_report_disambiguation",
        "net": "三道墙都没有推翻前 19 轮的 toy 结论；它们把『可申报范围』"
               "从『toy 等参配对』钉死在 toy 内，并给出今后上规模的硬闸门与"
               "默认字典的必修配置。",
    }


def plot(w1, w3):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        for cand in ("WenQuanYi Micro Hei", "Noto Sans CJK SC", "DejaVu Sans"):
            if any(cand in x.name for x in font_manager.fontManager.ttflist):
                plt.rcParams["font.sans-serif"] = [cand]; break
        plt.rcParams["axes.unicode_minus"] = False

        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))

        ax = axes[0]
        xs = [c["S_over_L"] for c in w1["snr_curve"]]
        ys = [c["snr"] for c in w1["snr_curve"]]
        ax.plot(xs, ys, "o-", color="#2980b9", linewidth=1.8, label="SNR=√(S/(L−1))")
        ax.axhline(1.0, color="#c0392b", linestyle="--", linewidth=1.2,
                   label="SNR=1 干扰淹没")
        ax.axvline(w1["inputs"]["state_floats_full"] / w1["inputs"]["L"],
                   color="#16a085", linestyle=":", linewidth=1.6,
                   label=f"tuan-1b 全状态 S/L≈7.96 → SNR≈{w1['snr_full_15layers']:.2f}")
        ax.axvline(w1["inputs"]["state_floats_layer"] / w1["inputs"]["L"],
                   color="#e67e22", linestyle=":", linewidth=1.6,
                   label=f"单层 S/L≈0.52 → SNR≈{w1['snr_single_layer']:.2f}")
        ax.set_xlabel("S / L（状态维 / key 数）"); ax.set_ylabel("SNR")
        ax.set_title("① 容量够（≈6.1×），瓶颈是线性读出\n1M needle 不靠调参解决")
        ax.grid(alpha=0.25); ax.legend(fontsize=7.4)

        ax2 = axes[1]
        for kind, c, lab in (("logfreq", "#c0392b", "logfreq（默认，塌缩）"),
                             ("linear", "#16a085", "linear（推荐）")):
            Psi, _ = dict_psi(kind, M=32, Lwin=512)
            s = np.linalg.svd(Psi, compute_uv=False)
            ax2.semilogy(np.arange(1, 33), s / s[0], "o-", color=c,
                         linewidth=1.6, markersize=3.2, label=lab)
        ax2.axhline(1e-12, color="#7f8c8d", linestyle="--", linewidth=1.0,
                    label="数值秩 tol = 1e-12·σmax")
        ax2.set_xlabel("基序号 m"); ax2.set_ylabel("σ_m / σ_max")
        ax2.set_title("② logfreq 字典近共线\n秩 24/32、cond≈1e16~1e17 → linear 秩满、cond≈1")
        ax2.grid(alpha=0.25, which="both"); ax2.legend(fontsize=7.6)

        fig.suptitle("三道结构性硬墙 · 本地解析复核（无新实验）", fontsize=11.5)
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        fig.savefig(os.path.join(OUT, "wallcheck.png"), dpi=160)
        print("-> wallcheck.png 已写出")
    except Exception as ex:
        print("绘图跳过:", type(ex).__name__, ex)


def main():
    w1 = wall1_snr()
    w3 = wall3_dictionary()
    w2 = wall2_governance()
    al = alignment(w1, w3)

    checks = {
        "① 全 15 层 SNR≈2.8 复现": w1["matches_repo"]["full_approx_2_8"],
        "② 单层 SNR<1 复现": w1["matches_repo"]["single_layer_below_1"],
        "③ 容量比≈6.1× 复现": w1["capacity_ratio_repo_is_6_1x"],
        "④ logfreq 数值秩亏损": w3["checks"]["logfreq_rank_deficient"],
        "⑤ logfreq cond 达 1e16 量级": w3["checks"]["logfreq_cond_ill"],
        "⑥ linear 秩满且良条件": bool(w3["checks"]["linear_full_rank"] and
                                    w3["checks"]["linear_well_conditioned"]),
        "⑦ 与仓库守护口径 24/32 对齐": w3["checks"]["repo_rank_24_of_32"],
        "⑧ 质量轴无新实验、仅口径登记": w2["no_new_experiment"],
    }
    print("=== 墙 1 ===")
    print(f"  SNR 全状态 {w1['snr_full_15layers']:.3f} | 单层 {w1['snr_single_layer']:.3f}")
    print(f"  容量比 log2(V)口径 {w1['capacity_ratio_log2V']:.2f}× | "
          f"仓库口径 {w1['capacity_ratio_repo']:.2f}×")
    print("=== 墙 3 ===")
    for k in ("口径A_logfreq", "口径A_linear"):
        d = w3[k]
        print(f"  {k}: rank {d['rank']}/{d['M']}  cond {d['cond']:.3e}  "
              f"θ∈[{d['theta_min']:.5f},{d['theta_max']:.4f}]")
    print("=== 核验 ===")
    for k, v in checks.items():
        print(f"  {'OK  ' if v else 'FAIL'} {k}")

    payload = {
        "title": "三道结构性硬墙 · 本地解析复核与口径对齐（无新实验）",
        "goal": "把外部页面快照三道硬墙里能解析复现的两条独立算一遍，"
                "第三条写成可执行硬闸门清单，并逐条对齐前 19 轮结论",
        "wall1_retrieval": w1,
        "wall2_evidence_governance": w2,
        "wall3_numerical": w3,
        "alignment": al,
        "feature_checks": checks,
        "caveats": [
            "本文件不产生任何新的训练 / 质量 / 检索结论，只做解析复核与口径登记",
            "SNR 是条件界（各向同性 key + log2(V) bit value + 线性读出），不是定理",
            "字典 cond 绝对值随 L、是否含 ρ、是否列归一化而变；"
            "仓库列了口径 A(1.92e16)/B(2.95e10)/用户 Gram(1.35e36)，"
            "本复核对齐的是口径 A 的量级与方向",
            "用户口径 25/32、1.2e16、参数偏差 5.69%、ppl 比 0.617 与 "
            "仓库可核原文存在数字/语义差异，已在 wall3.user_vs_repo 与 "
            "wall2.unverified_literally 逐条登记，未静默改写",
            "本报告 0.617× 是状态元素比，不是 ppl 比；两者不可混用",
            "真实语料 equal_budget 闸门、1B token、多 seed、吞吐实测一项未补",
        ],
    }
    json.dump(payload, open(os.path.join(OUT, "results_wallcheck.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=2)
    print("-> results_wallcheck.json 已写出")
    plot(w1, w3)
    return payload


if __name__ == "__main__":
    main()
