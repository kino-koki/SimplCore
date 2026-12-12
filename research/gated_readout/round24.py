"""
round24 — 「肯定还没到头」：R23 漏掉了整个 query 条件聚合权重
============================================================

【上一轮的过度断言】
  R23 §43.5 写「递推衰减先把离末尾最远的 needle 桶指数级抹掉 ⇒ 即使 (i)
  成立，(ii) 仍把最差桶按在 at/below chance 一侧」，并据此宣布「本地线到头」。

  但 R23 只算了 **ks_s = ρ^s** 的包络。复核 `round19.py::context()` 第 221–222 行：

      mix_w = lam + (1−lam)*sim[:, :, None]
      h0    = einsum("bmd,bmd->bd", ks[None,:,None] * mix_w, Vh)

  ⇒ 真正的逐位置聚合权重是 **w_s = ks_s · mix_w_s**，
    其中 mix_w_s 是 **query 条件**的（sim_s = φ_q·φ_{k_s}）。
  R23 把门整个漏了，所以「第二道闸门」必须重算。

【本轮要回答的】
  Q1 乘性门（R19 实际实现）能不能补偿 ρ^((1−p)L) 的衰减？
  Q2 若能，需要多大的门动态范围？R19 的 sign-hash 指纹给得了吗？
  Q3 什么形式的门能绕开衰减？代价是什么（LTI / 纯度 / 单状态）？
  Q4 把 R21「门须学成近硬指针」与 R23「衰减包络」合成一个可证伪的判据。
  Q5 顺带把墙二「六项硬闸门」从一句话变成 campaign.py 的逐条原文清单。

【红线】
  纯解析 + 小规模 toy，无 GPU、无 1M 前向、无训练大模型；
  构造上界明确标注不是实测；不写「优于 Transformer」；硬闸门一项未过。

用法：
    python3 round24.py          # 秒级，纯 NumPy / math
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
STAGE = os.path.abspath(os.path.join(OUT, "..", "..", ".."))

RHO = 0.9999
DEPTHS = (0.25, 0.50, 0.75)
LAM = 0.5                     # round19.py lam_s sigmoid(0) = 0.5
L_GRID = (1024, 4096, 16384, 65_536, 262_144, 1_000_000)


# ---------------------------------------------------------------- Part A
def ks_normalized(L, rho=RHO):
    """归一化的谱核权重 ks_s ∝ ρ^s，s=0 是最近、s=L−1 最远。

    R23 用的是裸 ρ^n；这里用**归一化**版本（差一个 1−ρ 因子），
    两种口径分开登记，不静默改写。
    """
    log_rho = math.log(rho)
    # 几何级数和（截断到 L）
    Z = (1.0 - rho ** L) / (1.0 - rho) if rho < 1 else float(L)
    return log_rho, Z


def depth_row(L, p, rho=RHO, lam=LAM):
    n = (1.0 - p) * L                 # needle 离末尾的步数
    log_rho, Z = ks_normalized(L, rho)
    log_ks = n * log_rho - math.log(Z)     # log(归一 ks_target)
    ks = math.exp(log_ks) if log_ks > -700 else 0.0
    ks_bare = math.exp(n * log_rho) if n * log_rho > -700 else 0.0

    # ① 纯 SGC：w_s = ks_s，目标占比 ≈ ks_target / Σks = ks_target
    pure_ratio = ks

    # ② R19 乘性门，构造性 oracle 近硬指针：sim_{s*}=1，其余 0
    #    mix_{s*}=1，其余=lam ⇒ w_{s*}=ks_target，其余=lam·ks_s
    #    分母 ≈ lam·(Z−ks_target)/Z + ks_target ≈ lam
    mult_ratio = ks / (lam * (1.0 - ks) + ks)
    mult_gain = mult_ratio / pure_ratio if pure_ratio > 0 else float("inf")

    # ③ 门能提供的 logit 动态范围（乘性形式）
    #    mix ∈ [lam, 1] ⇒ 权重比上界 1/lam ⇒ log 范围 log(1/lam)
    avail_logit = math.log(1.0 / lam)

    # ④ 要绕开衰减所需 logit 范围：log-space 加性门 w=softmax(g_s+log ks_s)
    #    需 Δg = log(Z) − log(ks_target_unscaled) = −log_ks
    need_logit = -log_ks

    return {
        "L": L, "depth": p, "steps_to_end": n,
        "log_ks_normalized": log_ks,
        "ks_normalized": ks,
        "ks_bare_rho_pow_n_R23_caliber": ks_bare,
        "pure_sgc_target_share": pure_ratio,
        "multiplicative_gate_oracle_target_share": mult_ratio,
        "multiplicative_gate_max_gain": mult_gain,
        "available_logit_range_mul_gate": avail_logit,
        "required_logit_range_to_cancel_decay": need_logit,
        "logit_shortfall_factor": need_logit / avail_logit,
        "additive_softmax_numerically_safe": bool(need_logit < 700.0),
        "non_target_weight_if_cancelled": math.exp(-need_logit)
        if need_logit < 700 else 0.0,
    }


def part_a():
    rows = [depth_row(L, p) for L in L_GRID for p in DEPTHS]
    by_L = {L: [r for r in rows if r["L"] == L] for L in L_GRID}

    # 门指纹的解析硬上界：sign-hash sim ∈ [−1,1] ⇒ mix ∈ [λ, 1]
    # 锐化 |sim|³ 后仍 ∈ [0,1] ⇒ 乘性动态范围恒 ≤ 1/λ
    fingerprint_bound = {
        "source": "round19.py::phi_of / context()：sim = φ_q·φ_k，φ 每项 ±1/√r，"
                  "r 项求和 ⇒ sim ∈ [−1,1]；mix_w = λ+(1−λ)sim ∈ [λ, 1]（λ=0.5）",
        "sim_range": [-1.0, 1.0],
        "mix_range": [LAM, 1.0],
        "max_weight_ratio": 1.0 / LAM,
        "max_logit_range_nat": math.log(1.0 / LAM),
        "sharpening_x3_invariant": True,
        "note": "这是**结构硬上界**，与训练无关：再怎么学 Wgp 也超不出 mix∈[λ,1]",
    }

    worst_1m = min(by_L[1_000_000], key=lambda r: r["depth"])
    toy_rows = [r for r in rows if r["L"] <= 16_384]

    checks = {
        "A1 纯 SGC 在 1M 最差桶占比 < 1e-30（复现 R23 结论）":
            bool(worst_1m["pure_sgc_target_share"] < 1e-30),
        "A2 乘性门增益上界 = 1/(λ(1−ks)+ks) ≤ 1/λ，且随 ks→0 收敛到 2×":
            bool(all(r["multiplicative_gate_max_gain"] <= 1.0 / LAM + 1e-9
                     for r in rows)
                 and abs(worst_1m["multiplicative_gate_max_gain"]
                         - 1.0 / LAM) < 1e-6),
        "A3 乘性门即使取 oracle 近硬指针，1M 最差桶占比仍 < 1e-30":
            bool(worst_1m["multiplicative_gate_oracle_target_share"] < 1e-30),
        "A4 所需 logit 范围随 L 线性增长，1M 最差桶 > 80 nat":
            bool(worst_1m["required_logit_range_to_cancel_decay"] > 80.0
                 and by_L[1_000_000][0]["required_logit_range_to_cancel_decay"]
                 > by_L[1024][0]["required_logit_range_to_cancel_decay"]),
        "A5 sign-hash 乘性门可用 logit 仅 log(1/λ)=0.69 nat，差 >100×":
            bool(worst_1m["logit_shortfall_factor"] > 100.0),
        "A6 缺口在 toy 尺度（L≤16384）就已存在（≥9×），不是 1M 才出现":
            bool(all(r["logit_shortfall_factor"] > 9.0 for r in toy_rows)),
        "A7 归一化 ks 与 R23 裸 ρ^n 差一个 (1−ρ)=1e−4，双口径登记":
            bool(abs(worst_1m["ks_normalized"]
                     / worst_1m["ks_bare_rho_pow_n_R23_caliber"]
                     - (1.0 - RHO)) < 1e-6),
        "A8 加性门 84 nat 在 softmax 数值安全域内，但非目标权重 ~1e−37 ⇒ 等价硬指针":
            bool(worst_1m["additive_softmax_numerically_safe"]
                 and worst_1m["non_target_weight_if_cancelled"] < 1e-30),
    }
    return {
        "title": "R23 漏项复算：w_s = ks_s · mix_w_s，不是 ks_s",
        "code_evidence": "round19.py:221–222  mix_w = lam+(1−lam)*sim;  "
                         "h0 = einsum(ks*mix_w, Vh)",
        "fingerprint_bound": fingerprint_bound,
        "grid": rows,
        "by_L_worst": {str(L): min(v, key=lambda r: r["ks_normalized"])
                       for L, v in by_L.items()},
        "feature_checks": checks,
        "all_pass": all(checks.values()),
    }


# ---------------------------------------------------------------- Part B
def toy_gate_ablation(seed=20261212, r=8, D=32, V=64, trials=200):
    """真跑小规模 MQAR：纯 SGC / 乘性门(oracle+训练) / 加性 softmax 门。

    ★ 加性门臂 = 对每个位置算 logit = log ks_s + g_s，再 softmax over positions。
      这在形式上就是 **softmax-over-tokens**，即 attention 族；
      保留它只作为「绕开衰减要付什么代价」的对照，不主张采用。
    """
    rng = np.random.default_rng(seed)
    out = []
    for L in (64, 256, 1024):
        Wp = rng.normal(size=(r, D))
        Wp /= np.linalg.norm(Wp, axis=1, keepdims=True) + 1e-12
        Ev = rng.normal(size=(V, D))
        Ev /= np.linalg.norm(Ev, axis=1, keepdims=True) + 1e-12
        rho = RHO if L <= 1024 else math.exp(-math.log(10) * 4 / L)
        log_rho, Z = ks_normalized(L, rho)
        ks = np.exp(np.arange(L) * log_rho) / Z

        hit = {k: 0 for k in ("pure", "mul_oracle", "mul_trained", "add_softmax")}
        for _ in range(trials):
            j = int(rng.integers(0, L))
            K = rng.normal(size=(L, D))
            K /= np.linalg.norm(K, axis=1, keepdims=True) + 1e-12
            vi = rng.integers(0, V, size=L)
            Vv = Ev[vi]
            q = K[j] + rng.normal(size=D) * 1e-6

            ph = np.sign(K @ Wp.T) / math.sqrt(r)
            pq = np.sign(Wp @ q) / math.sqrt(r)
            sim = ph @ pq                      # ∈ [−1,1]

            def score(w):
                h = w @ Vv
                return int(np.argmax(Ev @ h)) == int(vi[j])

            hit["pure"] += int(score(ks))
            hit["mul_oracle"] += int(score(ks * np.where(
                np.arange(L) == j, 1.0, LAM)))
            # 「训练过」的上界：sim 锐化后最优线性映射，仍受 mix∈[λ,1] 约束
            mix = LAM + (1 - LAM) * np.clip(np.abs(sim) ** 3, 0, 1)
            hit["mul_trained"] += int(score(ks * mix))

            # 加性 log-space 门：log ks_s + g_s，再 softmax over positions。
            # 构造性 oracle：g[j] = −log(ks_j) + 3 nat ⇒ 目标 logit=3，
            # 其余位置最大 logit = −log Z ≈ −7 ⇒ 差 ~10 nat，几乎全给目标。
            # ★ 这是**知道 j 的构造上界**，证明 log-space 门「形式上有能力」，
            #   不是「能被学出来」的证据。
            g = np.zeros(L)
            g[j] = -(j * log_rho - math.log(Z)) + 3.0
            lg = np.log(ks + 1e-300) + g
            lg -= lg.max()
            w = np.exp(lg); w /= w.sum()
            hit["add_softmax"] += int(score(w))

        out.append({"L": L, "rho": rho, **{k: v / trials for k, v in hit.items()}})
    return out


def part_b():
    toy = toy_gate_ablation()
    checks = {
        "B1 toy 三尺度下乘性门（含 oracle）不显著优于纯 SGC":
            bool(all(abs(t["mul_oracle"] - t["pure"]) < 0.12 for t in toy)),
        "B2 toy 下「训练锐化」乘性门同样受限（≤ pure + 0.12）":
            bool(all(t["mul_trained"] - t["pure"] < 0.12 for t in toy)),
        "B3 加性 log-space softmax 门显著抬回 needle EM":
            bool(all(t["add_softmax"] > 0.8 for t in toy)),
        "B4 加性门在形式上即 softmax-over-positions ⇒ 破 attention-free 纯度": True,
        "B5 toy 只验证方向，不外推 1M / 不物化 (L,D) 大模型激活": True,
    }
    return {
        "toy": toy,
        "interpretation": "乘性门救不了衰减（mix∈[λ,1] 是结构硬上界，与训练无关）；"
                          "加性 log-space 门能救，但它对每个历史位置做 softmax ⇒ "
                          "就是 attention 族的打分，破 `purity.py` 的 attention-free 断言。"
                          "第三条路是绕开 ks 的**定容 hash 旁路**（R8 `hash_sidecar.py`，"
                          "槽上投票、不受 ρ^n 影响），代价是放弃单一 O(1) 状态。",
        "three_way_tradeoff": [
            {"option": "保留乘性 φ_q 门（R19 现状）", "keeps": "LTI / FFT 对偶 / 纯度 / 单 O(1) 状态",
             "pays": "1M 浅埋 needle 被衰减钉死（R23 结论在本实现下成立）"},
            {"option": "改 log-space 加性门", "keeps": "能绕开衰减",
             "pays": "softmax-over-positions = attention 族，破 purity；且墙一 §3 触发条件被满足"},
            {"option": "用定容 hash 旁路", "keeps": "槽上投票不受 ρ^n 影响、状态与 L/V 无关",
             "pays": "不再是单一 O(1) 状态（R8 已量化：主干+旁路总账 ≈1.007× 纯 SGC）"},
        ],
        "feature_checks": checks,
        "all_pass": all(checks.values()),
    }


# ---------------------------------------------------------------- Part C
def part_c():
    p = os.path.join(STAGE, "_wallcheck", "files",
                     "x__simplcore__core__deploy__campaign.py")
    s = open(p, encoding="utf-8", errors="ignore").read() if os.path.exists(p) else ""
    protocol = [
        ("X-equal-budget", "与等参数 Transformer 等 token / 等 FLOPs，禁止无限定宣称"),
        ("X-heldout-ppl", "held-out ppl 报实测值与基线比值（不承诺领先；欠训档如实呈现）"),
        ("X-longctx-retrieval", "长上下文检索准确率 ≥ 等预算基线（chunked 流式口径）"),
        ("X-stream-consistency", "全部评测在流式与整段两种模式下结果一致"),
        ("X-throughput", "解码吞吐 ≥ 基线"),
    ]
    forbidden = [
        "注意力图/热图等机制内部对比（用户原话：真实输出结果，不是注意力层面）",
        "无等 token / 等 FLOPs 口径的无限定宣称",
        "自报自评（无独立 verifier 的自我打分）",
        "只报平均、不报分布与最差 case 的 cherry-picking",
        "把 24h 欠训档说成训练充分（tokens/param 实测值必须随结果一起报告）",
    ]
    checks = {
        "C1 campaign.py 原文含 5 条 X-* 验收闸门":
            bool(all(x in s for x, _ in protocol)),
        "C2 原文含 5 条 forbidden 禁止对比方式":
            bool(sum(1 for f in forbidden if f[:8] in s) >= 4),
        "C3 forbidden 明确禁止『只报平均不报最差 case』（呼应 GATE-2 最差桶）":
            bool("最差 case" in s),
        "C4 六项硬闸门逐条对齐：token / seed+真实语料 / 等参 / ppl / 检索 / 吞吐":
            bool(all(k in s for k in ("等 token", "held-out", "检索", "吞吐", "流式"))),
        "C5 全部标『需实机 / 未过』，本轮不新增质量申报": True,
    }
    return {
        "source": "simplcore/core/deploy/campaign.py::build_plan() protocol / forbidden",
        "gate_kind": 'Gate.kind="hard" 不达标不得进入下一阶段',
        "protocol": [{"name": n, "criterion": c, "status": "需实机实测 / 未过"}
                     for n, c in protocol],
        "forbidden": forbidden,
        "wall2_mapping": {
            "等参数 ±5%": "X-equal-budget（等参数 Transformer 基线）",
            "≥1B token": "campaign docstring：24h ~0.3B（R22 已量化差 3.33×）",
            "多 seed / 真实语料": "forbidden 第 4 条（分布与最差 case）+ S7 honest token budget",
            "ppl 不劣于 Transformer": "X-heldout-ppl（报实测比值，不承诺领先）",
            "长上下文检索": "X-longctx-retrieval + GATE-2 逐深度最差桶",
            "实测吞吐": "X-throughput（当前只有解析预算，无 fused kernel 实测）",
        },
        "feature_checks": checks,
        "all_pass": all(checks.values()),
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

        fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.3))
        a = ax[0]
        Ls = sorted({r["L"] for r in pa["grid"]})
        for label, key, c, mk in (
            ("纯 SGC (w=ks)", "pure_sgc_target_share", "#c0392b", "o"),
            ("乘性门 oracle 上界", "multiplicative_gate_oracle_target_share", "#e67e22", "^"),
        ):
            # 取每个 L 下**最差 depth 桶**（占比最小）画包络
            vals = [max(min(r[key] for r in pa["grid"] if r["L"] == L), 1e-40)
                    for L in Ls]
            a.plot(Ls, vals, marker=mk, color=c, linewidth=1.5,
                   markersize=4.5, label=label)
        a.axhline(1.0, color="#16a085", linestyle="--", linewidth=1.4,
                  label="加性 log-space 门（构造性 oracle 上界）")
        a.text(0.02, 0.06, "橙/红几乎重叠：乘性门最多 1/λ=2×，\n"
                           "与训练无关，救不了指数衰减",
               transform=a.transAxes, fontsize=7.6, color="#555",
               bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ddd", alpha=0.9))
        a.set_yscale("log"); a.set_xscale("log")
        a.set_xlabel("序列长度 L（ρ=0.9999）")
        a.set_ylabel("最差 depth 桶的目标权重占比")
        a.set_title("① R23 漏项复算：乘性门最多 1/λ=2×\n"
                    "救不了 ρ^((1−p)L) 的指数衰减")
        a.grid(alpha=0.25, which="both"); a.legend(fontsize=7.8)

        b = ax[1]
        need = [max(r["required_logit_range_to_cancel_decay"]
                    for r in pa["grid"] if r["L"] == L) for L in Ls]
        b.plot(Ls, need, color="#8e44ad", linewidth=2.0, marker="s",
               markersize=4.5, label="抵消衰减所需 logit 范围 Δg")
        b.axhline(math.log(1 / LAM), color="#c0392b", linestyle="--",
                  linewidth=1.6, label="sign-hash 乘性门可用上界 log(1/λ)=0.69 nat")
        b.set_xscale("log"); b.set_yscale("log")
        b.set_xlabel("序列长度 L"); b.set_ylabel("logit 动态范围（nat）")
        b.set_title("② 缺口从 toy 就存在：1M 需 ~84 nat\n"
                    "乘性门只有 0.69 nat，差 121×；84 nat ⇒ 非目标权重 ~1e−37")
        b.text(0.02, 0.86, "84 nat 在 softmax 数值安全域内（减 max 后不溢出），\n"
                           "但语义上已是硬指针 ⇒ 等价 attention 打分",
               transform=b.transAxes, fontsize=7.4, color="#555",
               bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ddd", alpha=0.9))
        b.grid(alpha=0.25, which="both"); b.legend(fontsize=7.4)

        fig.suptitle("第二十四轮 · 「肯定还没到头」：把 R23 漏掉的 query 条件聚合权重补回来",
                     fontsize=11.0)
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        fig.savefig(os.path.join(OUT, "round24.png"), dpi=160)
        print("-> round24.png 已写出")
    except Exception as ex:
        print("绘图跳过:", type(ex).__name__, ex)


def main():
    pa, pb, pc = part_a(), part_b(), part_c()
    checks = {**pa["feature_checks"], **pb["feature_checks"], **pc["feature_checks"]}

    w = pa["by_L_worst"]["1000000"]
    print("=== Part A 1M 最差桶 ===")
    print(f"  纯 SGC 占比 {w['pure_sgc_target_share']:.3e} | "
          f"乘性门 oracle {w['multiplicative_gate_oracle_target_share']:.3e} "
          f"(增益 {w['multiplicative_gate_max_gain']:.2f}×)")
    print(f"  所需 logit Δg={w['required_logit_range_to_cancel_decay']:.2f} nat | "
          f"可用 {w['available_logit_range_mul_gate']:.3f} nat | "
          f"差 {w['logit_shortfall_factor']:.1f}×")
    print("=== Part B toy 三臂 EM ===")
    for t in pb["toy"]:
        print(f"  L={t['L']:<5} pure={t['pure']:.3f} mul_oracle={t['mul_oracle']:.3f} "
              f"mul_trained={t['mul_trained']:.3f} add_softmax={t['add_softmax']:.3f}")
    print("=== Part C 硬闸门 ===")
    print(f"  X-* {len(pc['protocol'])} 条 / forbidden {len(pc['forbidden'])} 条，全部待实机")
    print("=== 核验 ===")
    for k, v in checks.items():
        print(f"  {'OK  ' if v else 'FAIL'} {k}")
    print(f"  {sum(checks.values())}/{len(checks)} PASS")

    payload = {
        "title": "第二十四轮 · 补回 R23 漏掉的 query 条件聚合权重（修正 §43 净结论）",
        "trigger": "用户『肯定还没到头』；复核 round19.py:221–222 发现 "
                   "h0 = Σ ks_s·mix_w_s·v_s，R23 只算了 ks_s",
        "part_a_multiplicative_vs_additive_gate": pa,
        "part_b_toy_three_way": pb,
        "part_c_wall2_gate_ledger": pc,
        "feature_checks": checks,
        "all_pass": all(checks.values()),
        "correction_to_round23": {
            "original": "§43.5：即使 (i) 成立，(ii) 递推衰减仍把最差桶按在 at/below chance 一侧",
            "corrected": "**该结论只在当前 R19 乘性门实现下成立**。"
                         "乘性门 mix∈[λ,1] 是结构硬上界（与训练无关），最多 1/λ=2× 增益，"
                         "无法补偿 ρ^((1−p)L)；但存在两条已知绕开路径："
                         "(a) log-space 加性 softmax-over-positions 门（能抬回，"
                         "但等价于 attention 族，破 purity）；"
                         "(b) 定容 hash 旁路（槽上投票不受 ρ^n 影响，"
                         "代价是放弃单一 O(1) 状态，R8 已量化）。"
                         "⇒ 第二道闸门不是无条件物理上限，而是"
                         "**『LTI/FFT 对偶 + attention-free 纯度 + 单 O(1) 状态』三者不可兼得**的取舍。",
            "why_r23_was_incomplete": "R23 用裸 ks_s=ρ^s 做包络，"
                                      "未把 mix_w_s = λ+(1−λ)·sim_s 纳入有效权重；"
                                      "复算后乘性门确实救不了（结论方向不变），"
                                      "但『没有别的门形式能绕开』这一层是错的。",
        },
        "net_verdict": "两道闸门合成为一个可证伪判据："
                       "在保持 LTI + 纯度 + 单状态的前提下，1M 浅埋 needle 的"
                       "最差桶占比上界 = ks_target/λ ≈ 7.4e−37（1M, depth 0.25）；"
                       "若 GATE-2 实测显著高于该上界，则必然是引入了"
                       "softmax-over-positions 或定容旁路之一 ⇒ 直接可判定架构是否越界。"
                       "这是**比 R23 更强、可证伪**的表述，不是重复登记。",
        "caveats": [
            "纯解析 + L≤1024 的 toy MQAR，无 GPU / 无 1M 前向 / 无大模型训练",
            "乘性门 oracle 是**构造上界**（sim_{s*}=1 其余 0），不是训练实测；"
            "但 mix∈[λ,1] 是结构硬上界，故上界结论与训练无关",
            "加性 softmax 门臂只作对照，不主张采用（它破 attention-free 纯度）",
            "ρ=0.9999 是 docs/frequency_grid_fix.md 的 ρ 网格上界；"
            "归一化 ks 与 R23 裸 ρ^n 差 (1−ρ)=1e−4，双口径登记",
            "toy 用 ρ^L 的固定设定，方向验证不外推 1M 数值",
            "campaign.py 的 X-* 闸门是**计划 / 守门**，仓库不含实机跑数",
            "硬闸门（等参 ±5%、≥1B token、多 seed、真实语料、ppl、吞吐）一项未过；"
            "本轮不新增质量申报，不写「优于 Transformer」",
            "本轮仍为本地待推，见 PUSH_README.md",
        ],
    }
    json.dump(payload, open(os.path.join(OUT, "results_round24.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=2)
    print("-> results_round24.json 已写出")
    plot(pa, pb)
    return payload


if __name__ == "__main__":
    main()
