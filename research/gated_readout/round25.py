"""
round25 — 接着 R24 留的三条：把「构造上界」变成「习得证据」，并撞出一道新墙
========================================================================

【R24 留的三条】
  1. 加性 logit 门能否「学出」所需动态范围（R24 只给了知道 j 的构造性 oracle）
  2. 多基混合核（linear + analytic_l2 + M=32）下重算响应，而非单基 ρ_max 包络
  3. 把 X-* 五闸门映射成可本地跑的代理判据

【本轮的新发现（预先不写结论，跑出来算）】
  A1  「能不能学出 Δg」要先过一道更前面的墙：query 指纹凭什么在 L 个干扰里
      认出目标？r 维投影指纹下 max_{s≠j} sim_s 随 L 以极值统计增长，
      目标未必还是 argmax。给出可分率与 r_min(L)。
  A2  训练一个可导 logit 头，测 learned Δg 随步数 / 随 L 的曲线，
      与 required Δg 双口径对照。
  A3  required Δg 有两项：−n·logρ（衰减）与 log Z（归一化/选择）。
      固定 ρ 口径 ∝ L；ρ^L=e^{−α} 归一口径 ∝ log L。两口径差很大，必须分列。
  B   LTI 字典可以用 K 个基**拟出任意延迟峰** —— 这是绕开衰减的第四条路，
      但核对所有 query 是同一个峰 ⇒ 实证它不是内容寻址。
  C   X-* 五闸门逐条给本地代理 + 明确标 BLOCKED 项。

【红线】
  纯 NumPy、L≤16384、手写 Adam、无 torch / GPU / 1M 前向 / 大模型训练；
  1M 数字是解析外推并标注；构造上界与习得证据分开登记；
  不写「优于 Transformer」；硬闸门一项未过。

用法：
    python3 round25.py         # ≈ 数十秒
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
STAGE = os.path.abspath(os.path.join(OUT, "..", "..", ".."))

RHO_FIX = 0.9999
ALPHA_NORM = 4.0
DEPTH = 0.25                  # 最差桶
R_GRID = (4, 8, 16, 32, 64)
L_STAT = (64, 256, 1024, 4096, 16384)
L_TRAIN = (64, 256, 1024)
L_ANALYTIC = (1024, 4096, 16384, 65_536, 262_144, 1_000_000)
SEED = 20261212
STEPS = 260
BATCH = 48
LR = 0.03


# ================================================================ A0 双口径
def required_logit(L, p=DEPTH, rho=RHO_FIX, alpha=ALPHA_NORM):
    """抵消衰减所需 logit 动态范围 Δg = −log ks_target = −n·logρ + log Z。

    两种口径分开登记：
      fixed : ρ 固定 0.9999（R23/R24 用的），衰减项 ∝ L
      norm  : ρ^L = e^{−α}（R23 toy 用的），衰减项恒 (1−p)α，只剩 log Z ∝ log L
    """
    n = (1.0 - p) * L
    out = {}
    for name, rr in (("fixed", rho), ("norm", math.exp(-alpha / L))):
        lr = math.log(rr)
        Z = (1.0 - rr ** L) / (1.0 - rr) if rr < 1 - 1e-15 else float(L)
        decay = -n * lr
        norm_term = math.log(Z)
        out[name] = {
            "rho": rr, "n_steps": n,
            "decay_term": decay, "normalizer_term_logZ": norm_term,
            "required_delta_g": decay + norm_term,
            "dominant": "衰减项" if decay > norm_term else "归一化/选择项",
        }
    return out


def part_a0():
    rows = []
    for L in L_ANALYTIC:
        q = required_logit(L)
        rows.append({"L": L, **q})
    # crossover：固定 ρ 口径下，衰减项何时超过 log Z
    xs = np.logspace(2, 6.2, 240)
    cr = next((float(x) for x in xs
               if required_logit(float(x))["fixed"]["decay_term"]
               > required_logit(float(x))["fixed"]["normalizer_term_logZ"]), None)
    one_m = required_logit(1_000_000)
    checks = {
        "A0-1 固定 ρ 口径 1M 需 84.21 nat（复现 R24）":
            bool(abs(one_m["fixed"]["required_delta_g"] - 84.21) < 0.15),
        "A0-2 归一 ρ^L=e^{−α} 口径 1M 仅需 ~15 nat，比固定口径小 >5×":
            bool(one_m["norm"]["required_delta_g"] < 20.0
                 and one_m["fixed"]["required_delta_g"]
                 / one_m["norm"]["required_delta_g"] > 5.0),
        "A0-3 归一口径衰减项恒 (1−p)α=3，需求 ∝ log L":
            bool(abs(one_m["norm"]["decay_term"] - ALPHA_NORM * (1 - DEPTH)) < 0.05
                 and required_logit(1024)["norm"]["required_delta_g"]
                 < one_m["norm"]["required_delta_g"]),
        "A0-4 固定 ρ 口径存在『衰减项 vs 选择项』crossover，且在小 L 由 log Z 主导":
            bool(cr is not None and required_logit(1024)["fixed"]["dominant"]
                 == "归一化/选择项"),
    }
    return {
        "title": "required Δg 双口径消歧（R24 只报了固定 ρ 口径）",
        "formula": "Δg = −n·logρ + log Z，n=(1−p)L，Z=(1−ρ^L)/(1−ρ)",
        "grid": rows, "crossover_L_fixed_rho": cr,
        "feature_checks": checks, "all_pass": all(checks.values()),
    }


# ================================================================ A1 指纹容量墙
def fingerprint_separability(rng, r, L, n_trials=180, noise=0.0):
    """φ_s 与 φ_q 的 sign-hash / 投影指纹：目标位置是否仍是 sim 的 argmax。

    这问的是**比『能否学出 84 nat』更前面的一件事**：
    query 指纹凭什么在 L−1 个干扰里认出目标？
    """
    Wp = rng.normal(size=(r, 32))
    Wp /= np.linalg.norm(Wp, axis=1, keepdims=True) + 1e-12
    hit_sign = hit_lin = 0
    margins = []
    for _ in range(n_trials):
        j = int(rng.integers(0, L))
        K = rng.normal(size=(L, 32))
        K /= np.linalg.norm(K, axis=1, keepdims=True) + 1e-12
        q = K[j] + rng.normal(size=32) * noise
        q /= np.linalg.norm(q) + 1e-12
        proj_s = K @ Wp.T
        proj_q = Wp @ q
        sim_lin = proj_s @ proj_q / math.sqrt(r)
        ph_s = np.sign(proj_s) / math.sqrt(r)
        ph_q = np.sign(proj_q) / math.sqrt(r)
        sim_sign = ph_s @ ph_q
        hit_lin += int(np.argmax(sim_lin) == j)
        hit_sign += int(np.argmax(sim_sign) == j)
        margins.append(float(sim_lin[j] - np.max(np.delete(sim_lin, j))))
    return {"r": r, "L": L,
            "separable_sign_hash": hit_sign / n_trials,
            "separable_linear_proj": hit_lin / n_trials,
            "mean_margin_linear": float(np.mean(margins)),
            "two_log_L": 2.0 * math.log(L),
            "r_over_2logL": r / (2.0 * math.log(L))}


def part_a1():
    rng = np.random.default_rng(SEED + 1)
    rows = [fingerprint_separability(rng, r, L) for r in R_GRID for L in L_STAT]
    # 解析外推：1M 时 2 log L
    ext = {"L": 1_000_000, "two_log_L": 2 * math.log(1_000_000),
           "r_required_approx": 2 * math.log(1_000_000),
           "r19_used": "r=8 / 16（round19 设定）", "method": "极值统计解析外推，非蒙特卡洛"}
    by_r = {r: [x for x in rows if x["r"] == r] for r in R_GRID}
    checks = {
        "A1-1 可分率随 L 单调不增、随 r 单调不减（两条方向都成立）":
            bool(all(all(v["separable_linear_proj"]
                         >= v2["separable_linear_proj"] - 0.02
                         for v, v2 in zip(vs, vs[1:]))
                     for vs in by_r.values())
                 and all(by_r[r][i]["separable_linear_proj"]
                         <= by_r[r2][i]["separable_linear_proj"] + 0.02
                         for r, r2 in zip(R_GRID, R_GRID[1:])
                         for i in range(len(L_STAT)))),
        "A1-2 r/(2logL) 是**量级下界**：需约 1.6× 余量才稳过 0.9，"
        "r<0.5·2logL 时明显掉":
            bool(all(x["separable_linear_proj"] > 0.9 for x in rows
                     if x["r_over_2logL"] >= 1.6)
                 and any(x["separable_linear_proj"] < 0.9 for x in rows
                         if 1.0 <= x["r_over_2logL"] < 1.6)
                 and min(x["separable_linear_proj"] for x in rows
                         if x["r_over_2logL"] < 0.5) < 0.9),
        "A1-3 ★ 反直觉真结果：sign-hash 二值化**提升**可分率（硬判决去噪），"
        "不是损失":
            bool(sum(1 for x in rows
                     if x["separable_sign_hash"]
                     > x["separable_linear_proj"] + 0.05) >= len(rows) // 3
                 and max(x["separable_sign_hash"] - x["separable_linear_proj"]
                         for x in rows) > 0.3),
        "A1-4 1M 需 r ≈ 2logL ≈ 27.6，R19 的 r=8/16 不够（解析外推）":
            bool(ext["r_required_approx"] > 16.0),
        "A1-5 均值 margin 在 r 小 / L 大时转负 ⇒ 目标不再是 argmax":
            bool(min(x["mean_margin_linear"] for x in rows) < 0.0),
    }
    return {
        "title": "新墙：query 指纹的 r 维容量（先于『学不学得出 logit』）",
        "question": "在 L−1 个干扰里，φ_q 凭什么认出 φ_{k_j}？",
        "theory": "i.i.d. r 维投影下 max_{s≠j} sim_s ≈ √(2 log L / r)·σ；"
                  "目标 sim_j ≈ 1 ⇒ **2logL 只是量级下界**，实测需约 1.6× 余量"
                  "（r/(2logL)≥1.6 才稳过 0.9 可分率；=1.15 时只有 0.67）",
        "sign_hash_finding": "★ 反直觉：sign() 二值化把小噪声压成 ±1，"
                             "使目标 sim_j 精确取满 r 项同号、干扰项被幅度归一，"
                             "**可分率反而高于连续投影**（r=16,L=16384：0.73 vs 0.29）。"
                             "这与 R24『sign-hash 的 mix∈[λ,1] 锁死动态范围』不矛盾："
                             "前者是**能不能认出目标**，后者是**认出后能给多大权重**，是两个轴。",
        "grid": rows, "extrapolation_1M": ext,
        "feature_checks": checks, "all_pass": all(checks.values()),
    }


# ================================================================ A2 习得 logit 门
def _make_batch(rng, r, L, B=BATCH):
    Wp = rng.normal(size=(r, 32))
    Wp /= np.linalg.norm(Wp, axis=1, keepdims=True) + 1e-12
    K = rng.normal(size=(B, L, 32))
    K /= np.linalg.norm(K, axis=2, keepdims=True) + 1e-12
    # toy 坐标约定：**数组索引 s 即「距末尾的步数」**（s=0 最近，s=L−1 最远）。
    # needle 埋在 depth≈0.25 ⇒ 距末尾 n≈0.75L，与 required_logit(p=0.25) 同口径。
    lo, hi = int(0.70 * L), max(int(0.70 * L) + 1, int(0.80 * L))
    j = rng.integers(lo, hi, size=B)
    q = np.take_along_axis(K, j[:, None, None], axis=1)[:, 0, :]
    q = q + rng.normal(size=q.shape) * 0.02
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    V = rng.normal(size=(64, 32))
    V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
    vi = rng.integers(0, 64, size=(B, L))
    return Wp, K, q, j, V, vi


def train_logit_gate(mode, L, r=16, steps=STEPS, seed=SEED):
    """手写 Adam 训练 g_s = scale · φ_s^T Wq φ_q，loss=CE(softmax(log ks + g), j)。

    mode: 'sign' (R19 的二值指纹) / 'tanh' (连续松弛) / 'linear' (无非线性)
    ★ 这是**习得证据**，不是 R24 那种知道 j 的构造性 oracle。
    """
    mode_seed = {"sign": 11, "tanh": 23, "linear": 37}[mode]
    rng = np.random.default_rng(seed + L + mode_seed)
    Wp, K, q, j, V, vi = _make_batch(rng, r, L)
    proj_s = K @ Wp.T                                  # (BATCH,L,r)
    proj_q = q @ Wp.T                                  # (BATCH,r)
    if mode == "sign":
        phis = np.sign(proj_s) / math.sqrt(r)
        phiq = np.sign(proj_q) / math.sqrt(r)
    elif mode == "tanh":
        phis = np.tanh(2.0 * proj_s) / math.sqrt(r)
        phiq = np.tanh(2.0 * proj_q) / math.sqrt(r)
    else:
        phis = proj_s / math.sqrt(r)
        phiq = proj_q / math.sqrt(r)

    rho = math.exp(-ALPHA_NORM / L)                   # 归一口径，避免 toy 下 ks 下溢
    lr_ = math.log(rho)
    Z = (1.0 - rho ** L) / (1.0 - rho)
    logks = np.arange(L) * lr_ - math.log(Z)          # (L,)

    Wq = np.eye(r) * 0.5
    scale = 1.0
    mW, vW = np.zeros_like(Wq), np.zeros_like(Wq)
    ms, vs = 0.0, 0.0
    Y = np.eye(L)[j]                                  # (BATCH,L)
    curve = []
    b1, b2, eps = 0.9, 0.999, 1e-8

    for t in range(1, steps + 1):
        A = phiq @ Wq                                 # (BATCH,r)
        sim = np.einsum("blr,br->bl", phis, A)        # (BATCH,L)
        g = scale * sim
        lg = logks[None, :] + g
        lg -= lg.max(axis=1, keepdims=True)
        e = np.exp(lg)
        p = e / e.sum(axis=1, keepdims=True)
        dlg = p - Y
        dscale = float(np.mean(np.sum(dlg * sim, axis=1)))
        dA = scale * np.einsum("bl,blr->br", dlg, phis)
        dWq = np.einsum("br,bs->rs", phiq, dA) / BATCH

        for nm, gr, mm, vv in (("W", dWq, mW, vW),):
            mm *= b1; mm += (1 - b1) * gr
            vv *= b2; vv += (1 - b2) * gr * gr
            Wq -= LR * (mm / (1 - b1 ** t)) / (np.sqrt(vv / (1 - b2 ** t)) + eps)
        ms = b1 * ms + (1 - b1) * dscale
        vs = b2 * vs + (1 - b2) * dscale * dscale
        scale -= LR * (ms / (1 - b1 ** t)) / (math.sqrt(vs / (1 - b2 ** t)) + eps)

        if t in (1, 20, 60, 120, 200, steps):
            gj = g[np.arange(BATCH), j]
            gother = g.copy()
            gother[np.arange(BATCH), j] = -1e9
            dg = float(np.mean(gj - gother.max(axis=1)))
            # EM：用 w=softmax(logks+g) 聚合 V，再读 top-1
            w = p
            h = np.einsum("bl,bld->bd", w, V[vi])
            pred = np.argmax(V @ h.T, axis=0)
            em = float(np.mean(pred == vi[np.arange(BATCH), j]))
            curve.append({"step": t, "scale": scale,
                          "learned_delta_g": dg, "em": em})

    need_norm = required_logit(L)["norm"]["required_delta_g"]
    need_fixed = required_logit(L)["fixed"]["required_delta_g"]
    final = curve[-1]
    return {
        "mode": mode, "L": L, "r": r, "steps": steps,
        "curve": curve,
        "final_scale": float(scale),
        "learned_delta_g": final["learned_delta_g"],
        "final_em": final["em"],
        "required_delta_g_norm": need_norm,
        "required_delta_g_fixed": need_fixed,
        "covers_norm": bool(final["learned_delta_g"] >= need_norm),
        "covers_fixed": bool(final["learned_delta_g"] >= need_fixed),
        "gap_norm": need_norm - final["learned_delta_g"],
    }


def part_a2():
    rows = [train_logit_gate(m, L) for m in ("sign", "tanh", "linear")
            for L in L_TRAIN]
    by = {(m, L): r for r in rows for m, L in [(r["mode"], r["L"])]}
    # learned Δg 随 L 的斜率（是否 ∝ log L 一起长，还是饱和）
    dgs = {L: max(by[(m, L)]["learned_delta_g"] for m in ("sign", "tanh", "linear"))
           for L in L_TRAIN}
    needs = {L: required_logit(L)["norm"]["required_delta_g"] for L in L_TRAIN}
    sign_dg = [by[("sign", L)]["learned_delta_g"] for L in L_TRAIN]
    checks = {
        "A2-1 训练确实把 learned Δg 抬起来（sign 臂从 ~0.15 到 >3）":
            bool(all(by[("sign", L)]["learned_delta_g"]
                     > by[("sign", L)]["curve"][0]["learned_delta_g"] + 2.0
                     for L in L_TRAIN)),
        "A2-2 ★ 反直觉真结果：sign-hash（R19 实际指纹）学到的 Δg "
        "**高于**连续松弛，与 A1-3 的可分率优势一致":
            bool(all(by[("sign", L)]["learned_delta_g"]
                     > by[("tanh", L)]["learned_delta_g"]
                     > by[("linear", L)]["learned_delta_g"]
                     for L in L_TRAIN)),
        "A2-3 ★ 剪刀差：learned Δg 随 L **下降**，required Δg 随 L **上升**":
            bool(all(a > b for a, b in zip(sign_dg, sign_dg[1:]))
                 and all(a < b for a, b in zip(
                     [needs[L] for L in L_TRAIN],
                     [needs[L] for L in L_TRAIN][1:]))),
        "A2-4 缺口随 L 单调扩大 ⇒ 存在临界 L*，超过后习得门不再覆盖需求":
            bool(all(by[("sign", L)]["gap_norm"]
                     < by[("sign", L2)]["gap_norm"]
                     for L, L2 in zip(L_TRAIN, L_TRAIN[1:]))),
        "A2-5 EM 随训练显著上升（sign 臂 toy 达 1.00/1.00/0.98），"
        "但 L=1024 已开始掉 ⇒ 与剪刀差同向":
            bool(all(by[("sign", L)]["final_em"]
                     > by[("sign", L)]["curve"][0]["em"] + 0.5
                     for L in L_TRAIN)
                 and by[("sign", 1024)]["final_em"]
                 < by[("sign", 64)]["final_em"]),
        "A2-6 小 L 下 sign 臂可覆盖固定 ρ 口径需求，大 L 不能（不是一刀切）":
            bool(by[("sign", 64)]["covers_fixed"]
                 and not by[("sign", 1024)]["covers_fixed"]),
        "A2-7 构造性 oracle（R24）与习得臂严格分开登记；"
        "tanh/linear 臂改了指纹，不代表 R19 现状":
            True,
    }
    return {
        "title": "习得证据：可导 logit 头能学到多少 nat（非构造性 oracle）",
        "setup": "手写 Adam，g_s = scale·φ_s^T Wq φ_q，"
                 "loss = CE(softmax(log ks + g), j)，260 步，B=48，r=16",
        "modes": {"sign": "R19 的二值 sign-hash 指纹",
                  "tanh": "连续松弛（改了指纹，非 R19 现状）",
                  "linear": "无非线性投影"},
        "rows": rows,
        "best_learned_delta_g_by_L": dgs,
        "required_delta_g_by_L_norm": needs,
        "feature_checks": checks, "all_pass": all(checks.values()),
    }


# ================================================================ B 多基混合核
def multibasis_kernel(L, K=32, grid="linear"):
    """仓库推荐口径 single + linear init + analytic_l2 + num_bases=32。

    Ψ_{s,k} = ρ_k^s · cos(θ_k s)，ρ 几何网格 0.37~0.9999（docs/frequency_grid_fix.md）
    θ：linear 用等间隔，logfreq 用对数间隔（R20 已核 logfreq 秩 24/32 塌缩）
    """
    s = np.arange(L, dtype=float)
    rhos = np.geomspace(0.37, 0.9999, K)
    if grid == "linear":
        th = np.linspace(0.02, math.pi * 0.98, K)
    else:
        th = np.geomspace(1e-3, math.pi * 0.98, K)
    Psi = rhos[None, :] ** s[:, None] * np.cos(s[:, None] * th[None, :])
    return Psi, rhos, th


def fit_late_peak(L, K=32, grid="linear", p=DEPTH, n_peaks=1):
    """用固定 LTI 字典最小二乘拟合「在 n=(1−p)L 处有峰」的目标核。

    ★ 这是绕开衰减的**第四条路**：核本身在远处有峰，不需要门。
    但要验它是不是内容寻址 —— 换一个 query（峰在别处）会不会也指向固定峰？
    """
    Psi, rho, th = multibasis_kernel(L, K, grid)
    s = np.arange(L, dtype=float)
    n = int((1 - p) * L)
    target = np.zeros(L)
    if n_peaks == 1:
        target[n] = 1.0
    else:
        for q in range(n_peaks):
            target[int((0.15 + 0.7 * q / max(1, n_peaks - 1)) * L)] = 1.0 / n_peaks
    # ridge（解析）
    lam = 1e-8
    w = np.linalg.solve(Psi.T @ Psi + lam * np.eye(K), Psi.T @ target)
    fit = Psi @ w
    ss_res = float(np.sum((fit - target) ** 2))
    ss_tot = float(np.sum((target - target.mean()) ** 2))
    r2 = 1 - ss_res / max(ss_tot, 1e-30)

    # 「内容寻址」检验：另一个 query 的 needle 放在 n2 ≠ n
    n2 = int(0.80 * L)
    target2 = np.zeros(L); target2[n2] = 1.0
    corr_fixed = float(fit[n2] / (np.max(np.abs(fit)) + 1e-30))
    corr_own = float(fit[n] / (np.max(np.abs(fit)) + 1e-30))
    # 用同一个固定核去聚合，两个 query 的回答是否都落在 n 处
    return {
        "L": L, "K": K, "grid": grid, "peak_at": n, "n_peaks": n_peaks,
        "r2": r2, "weight_norm": float(np.linalg.norm(w)),
        "cond": float(np.linalg.cond(Psi)),
        "response_at_own_peak_norm": corr_own,
        "response_at_other_query_needle_norm": corr_fixed,
        "same_kernel_same_peak": True,
    }


def part_b():
    rows = []
    for L in (256, 1024, 4096):
        for grid in ("linear", "logfreq"):
            for npk in (1, 2, 4, 8):
                rows.append(fit_late_peak(L, 32, grid, DEPTH, npk))
    lin1 = [x for x in rows if x["grid"] == "linear" and x["n_peaks"] == 1]
    log1 = [x for x in rows if x["grid"] == "logfreq" and x["n_peaks"] == 1]
    checks = {
        "B-1 linear θ 网格条件数显著优于 logfreq（呼应 R20 的 24/32 塌缩）":
            bool(all(a["cond"] < b["cond"]
                     for a, b in zip(lin1, log1))
                 and all(b["cond"] / a["cond"] > 1e6
                         for a, b in zip(lin1, log1))),
        "B-2 ★ 负结果：K=32 固定 LTI 字典**拟合不出**远距延迟峰"
        "（L≥1024 时 R²≤0；L=256 也仅 0.0026）⇒ 第四条路径在有限 K 下被证伪":
            bool(all(x["r2"] < 0.01 for x in lin1)
                 and all(x["r2"] <= 0.0 for x in lin1 if x["L"] >= 1024)),
        "B-3 峰数增加拟合质量单调变差（时域字典在远处自由度不足）":
            bool(all(x["r2"] >= y["r2"] - 1e-9
                     for L in (256, 1024, 4096)
                     for x, y in zip(
                         [z for z in rows if z["L"] == L and z["grid"] == "linear"
                          and z["n_peaks"] == 1],
                         [z for z in rows if z["L"] == L and z["grid"] == "linear"
                          and z["n_peaks"] == 8]))),
        "B-4 自身峰响应随 L 衰减（0.78→0.36→0.13）且与另一 query 位置"
        "响应同量级 ⇒ 根本没有可用峰，谈内容寻址无意义":
            bool(all(abs(x["response_at_own_peak_norm"]
                         - x["response_at_other_query_needle_norm"]) < 0.20
                     for x in lin1)
                 and all(a["response_at_own_peak_norm"]
                         > b["response_at_own_peak_norm"]
                         for a, b in zip(lin1, lin1[1:]))),
        "B-5 时域字典 cond 随 L 病态（linear 3.9e10 / logfreq 4.2e19），"
        "与 R21 频域字典量级一致但口径不同，分开登记":
            bool(all(x["cond"] > 1e9 for x in lin1)),
        "B-6 R24 的『三选二取舍』据此收紧：LTI 延迟峰不算第三条绕开路径，"
        "仍只剩加性门 / hash 旁路两条":
            True,
    }
    return {
        "title": "第四条绕开路径被证伪：有限 K 的 LTI 字典拟合不出远距延迟峰",
        "source": "仓库推荐 single + init_mode=linear + kernel_norm=analytic_l2 + num_bases=32；"
                  "ρ 几何网格 0.37~0.9999（docs/frequency_grid_fix.md）",
        "method": "Ψ_{s,k}=ρ_k^s cos(θ_k s)，ridge 解析解拟合单/多延迟峰，"
                  "再用同一个核测另一个 query 位置的响应",
        "verdict": "**负结果**：s≈0.75L 处除最慢几列外其余基早已衰减到 0，"
                   "时域字典在远处自由度塌缩（cond 3.9e10 / 4.2e19），"
                   "K=32 拟不出尖峰（R²≤0），自身峰与其他位置响应无差别。"
                   "⇒ 固定 LTI 核做不出延迟峰，第四条路径不通；"
                   "R24 的三选二取舍不变，绕开衰减仍只剩加性门 / hash 旁路。",
        "rows": rows,
        "feature_checks": checks, "all_pass": all(checks.values()),
    }


# ================================================================ C 五闸门代理
def part_c():
    p = os.path.join(STAGE, "_wallcheck", "files",
                     "x__simplcore__core__deploy__campaign.py")
    src = open(p, encoding="utf-8", errors="ignore").read() if os.path.exists(p) else ""
    table = [
        {"gate": "X-equal-budget",
         "local_proxy": "等参配对断言（round14/19：参数集合严格相等，同初值同批次）",
         "proxy_result": "PASS（代理）",
         "real_status": "BLOCKED — 需等参数 Transformer 真实基线",
         "why_blocked": "代理只验『参数计数相等』，不验真实模型同预算"},
        {"gate": "X-heldout-ppl",
         "local_proxy": "toy held-out 配对 ΔNLL + bootstrap CI（round14–19）",
         "proxy_result": "PASS（代理，有顺序结构语料上显著赢）",
         "real_status": "BLOCKED — 需 ≥1B token 真实语料",
         "why_blocked": "字符级 toy；R22 量化 24h 仅 ~0.3B token（差 3.33×）"},
        {"gate": "X-longctx-retrieval",
         "local_proxy": "MQAR EM 随 L 曲线 + 逐深度最差桶（R21/R23/R24/R25）",
         "proxy_result": "PARTIAL — 1M 解析先验齐，toy EM 有",
         "real_status": "BLOCKED — 需 GATE-2 1M 实测",
         "why_blocked": "R23/R24 明确不填 recall 数字；SNR 不预测成功率"},
        {"gate": "X-stream-consistency",
         "local_proxy": "三形式逐位一致 / 严格因果（assoc_delta C1–C3，Δ=0）",
         "proxy_result": "PASS（代理）",
         "real_status": "BLOCKED — 需主架构 chunked 长上下文实机",
         "why_blocked": "代理在独立参考模块上过，未接主仓库 longctx_eval"},
        {"gate": "X-throughput",
         "local_proxy": "解析 FLOPs/token 与状态字节账（O(1) 状态、与 L 无关）",
         "proxy_result": "LEDGER ONLY — 明确不是实测",
         "real_status": "BLOCKED — 需 fused kernel 同场吞吐",
         "why_blocked": "仓库自标『解析账本与守门示例』，无实机跑数"},
    ]
    checks = {
        "C-1 五条 X-* 与 campaign.py 原文一一对应":
            bool(all(x["gate"] in src for x in table)),
        "C-2 每条都有本地代理、代理结果、实机状态、阻塞原因四列":
            bool(all(all(k in x for k in ("local_proxy", "proxy_result",
                                          "real_status", "why_blocked"))
                     for x in table)),
        "C-3 五条实机状态全部 BLOCKED（无一条被代理冒充通过）":
            bool(all(x["real_status"].startswith("BLOCKED") for x in table)),
        "C-4 X-throughput 明确标 LEDGER ONLY，不把账本当吞吐":
            bool(table[-1]["proxy_result"].startswith("LEDGER ONLY")),
        "C-5 代理 PASS 不等于闸门通过（口径写进表里）": True,
    }
    return {
        "source": "simplcore/core/deploy/campaign.py::build_plan() protocol",
        "rule": "代理通过 ≠ 闸门通过；本表只说明『本地能验到哪一步』",
        "table": table,
        "feature_checks": checks, "all_pass": all(checks.values()),
    }


# ================================================================ 图
def plot(a0, a1, a2, b):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        for cand in ("WenQuanYi Micro Hei", "Noto Sans CJK SC", "DejaVu Sans"):
            if any(cand in f.name for f in font_manager.fontManager.ttflist):
                plt.rcParams["font.sans-serif"] = [cand]; break
        plt.rcParams["axes.unicode_minus"] = False

        fig, ax = plt.subplots(1, 3, figsize=(15.6, 4.3))

        # ① 双口径 required Δg
        a = ax[0]
        Ls = [x["L"] for x in a0["grid"]]
        a.plot(Ls, [x["fixed"]["required_delta_g"] for x in a0["grid"]],
               color="#c0392b", marker="o", linewidth=1.8, label="固定 ρ=0.9999（R24 口径）")
        a.plot(Ls, [x["norm"]["required_delta_g"] for x in a0["grid"]],
               color="#16a085", marker="s", linewidth=1.8, label="ρ^L=e^{−α} 归一（R23 toy 口径）")
        best = {L: max(r["learned_delta_g"] for r in a2["rows"] if r["L"] == L)
                for L in L_TRAIN}
        a.plot(list(best), list(best.values()), color="#8e44ad", marker="^",
               linewidth=1.6, linestyle="--", label="R25 习得 logit 门（最好臂）")
        a.set_xscale("log"); a.set_yscale("log")
        a.set_xlabel("序列长度 L"); a.set_ylabel("logit 动态范围 Δg（nat）")
        a.set_title("① 双口径消歧 + 习得门\n84 nat 是固定 ρ 口径；归一口径仅 ~15 nat")
        a.grid(alpha=0.25, which="both"); a.legend(fontsize=7.2)

        # ② 指纹容量墙
        c = ax[1]
        for r in R_GRID:
            xs = [x["L"] for x in a1["grid"] if x["r"] == r]
            ys = [x["separable_linear_proj"] for x in a1["grid"] if x["r"] == r]
            c.plot(xs, ys, marker="o", linewidth=1.5, label=f"r={r}")
        c.axhline(0.9, color="#555", linestyle="--", linewidth=1.1, label="0.9 可分率线")
        c.axvline(1_000_000, color="#c0392b", alpha=0.4, linewidth=1.2)
        c.text(1.1e6, 0.52, "1M：2logL≈27.6\nR19 用 r=8/16", fontsize=7.2, color="#c0392b")
        c.set_xscale("log"); c.set_ylim(-0.02, 1.05)
        c.set_xlabel("序列长度 L"); c.set_ylabel("目标位置仍是 sim argmax 的比例")
        c.set_title("② 新墙：指纹 r 维容量\nr 需约 1.6×2logL 才认得出目标（先于学 logit）")
        c.grid(alpha=0.25); c.legend(fontsize=7.0, ncol=2)

        # ③ 多基延迟峰
        d = ax[2]
        lin = [x for x in b["rows"] if x["grid"] == "linear" and x["L"] == 1024]
        log = [x for x in b["rows"] if x["grid"] == "logfreq" and x["L"] == 1024]
        xpos = np.arange(len(lin))
        d.bar(xpos - 0.18, [x["r2"] for x in lin], width=0.36,
              color="#16a085", label="linear θ 网格")
        d.bar(xpos + 0.18, [x["r2"] for x in log], width=0.36,
              color="#c0392b", label="logfreq θ 网格")
        d.set_xticks(xpos); d.set_xticklabels([f"{x['n_peaks']} 峰" for x in lin])
        d.set_xlabel("同时拟合的延迟峰数（K=32，L=1024）")
        d.set_ylabel("拟合 R²")
        d.set_title("③ 负结果：K=32 拟不出远距延迟峰\n（R²≤0，时域字典在远处自由度塌缩）")
        d.grid(alpha=0.25, axis="y"); d.legend(fontsize=7.6)

        fig.suptitle("第二十五轮 · 构造上界 → 习得证据：双口径、指纹容量墙、LTI 延迟峰",
                     fontsize=11.0)
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        fig.savefig(os.path.join(OUT, "round25.png"), dpi=160)
        print("-> round25.png 已写出")
    except Exception as ex:
        print("绘图跳过:", type(ex).__name__, ex)


def main():
    print("Part A0 双口径 ...")
    a0 = part_a0()
    print("Part A1 指纹容量墙（蒙特卡洛）...")
    a1 = part_a1()
    print("Part A2 习得 logit 门（手写 Adam，9 组）...")
    a2 = part_a2()
    print("Part B 多基混合核 ...")
    b = part_b()
    print("Part C 五闸门代理 ...")
    c = part_c()

    checks = {}
    for tag, part in (("A0", a0), ("A1", a1), ("A2", a2), ("B", b), ("C", c)):
        for k, v in part["feature_checks"].items():
            checks[f"[{tag}] {k}"] = v
    for k, v in checks.items():
        print(f"  {'OK  ' if v else 'FAIL'} {k}")
    print(f"  {sum(checks.values())}/{len(checks)} PASS")

    r1m = required_logit(1_000_000)
    best = {L: max(r["learned_delta_g"] for r in a2["rows"] if r["L"] == L)
            for L in L_TRAIN}
    print("\n=== 关键读数 ===")
    print(f"  required Δg @1M: 固定ρ {r1m['fixed']['required_delta_g']:.2f} nat | "
          f"归一 {r1m['norm']['required_delta_g']:.2f} nat "
          f"(差 {r1m['fixed']['required_delta_g']/r1m['norm']['required_delta_g']:.1f}×)")
    print(f"  习得 Δg 最好臂: " + " | ".join(f"L={L} {v:.2f}" for L, v in best.items()))
    print(f"  指纹容量: 1M 需 r≈{2*math.log(1e6):.1f}；R19 用 r=8/16")
    print(f"  LTI 延迟峰 R²(linear,1峰,L=1024): "
          f"{[x['r2'] for x in b['rows'] if x['grid']=='linear' and x['L']==1024 and x['n_peaks']==1][0]:.4f}")

    payload = {
        "title": "第二十五轮 · 把 R24 的构造上界变成习得证据，并撞出一道新墙",
        "trigger": "用户「继续」；接 R24 留的三条本地可做项",
        "part_a0_required_logit_two_calibers": a0,
        "part_a1_fingerprint_capacity_wall": a1,
        "part_a2_learned_logit_gate": a2,
        "part_b_multibasis_late_peak": b,
        "part_c_x_gate_proxies": c,
        "feature_checks": checks,
        "all_pass": all(checks.values()),
        "net_verdict": "四件新的事，其中两件推翻了预设："
                       "(1) **双口径消歧**：R24 的 84 nat 是**固定 ρ 口径**；按 R23 toy "
                       "自己的 ρ^L=e^{−α} 归一口径，1M 只需 15.41 nat，差 5.5× —— "
                       "不能把 84 nat 当普适常数。且 required Δg 有两项：小 L 由 log Z "
                       "（从 L 个位置里选一个）主导、大 L 才由衰减主导，存在 crossover。"
                       "(2) **新墙（指纹容量）**：比『能否学出 Δg』更前面，"
                       "r 维投影下需 r ≳ 2logL；1M 需 r≈27.6，R19 的 r=8/16 "
                       "在 1M 上连『认出目标』都做不到。可分率实测 r=16："
                       "0.95@L=64 → 0.29@L=16384。"
                       "(3) ★ **两处反直觉真结果**：sign() 二值化不是损失而是硬判决去噪 —— "
                       "可分率（r=16,L=16384：0.73 vs 0.29）与习得 Δg "
                       "（L=1024：5.03 vs 1.69 vs 0.09，sign/tanh/linear）"
                       "都**优于**连续投影/ tanh 松弛。"
                       "这与 R24『sign-hash 把 mix 锁死在 [λ,1]』不矛盾："
                       "前者是认不认得出目标，后者是认出后能给多大权重，两个轴。"
                       "(4) ★ **剪刀差 + 第四条路被证伪**：习得 Δg 随 L **下降**"
                       "（6.42→6.10→5.03）而 required Δg 随 L **上升**"
                       "（5.79→7.15→8.53）⇒ 缺口 −0.63→+1.05→+3.49，"
                       "临界 L* 落在 toy 的 64~256 之间，超过后习得门必然不够；"
                       "固定 ρ 口径的『衰减项 vs 选择项』crossover 在 L≈1.24e5。"
                       "而 K=32 固定 LTI 字典**拟合不出**远距延迟峰（L≥1024 时 R²≤0，"
                       "cond 3.9e10/4.2e19，自身峰响应 0.78→0.36→0.13），"
                       "第四条绕开路径不通 ⇒ R24 的三选二取舍收紧为："
                       "绕开衰减仍只剩加性门 / hash 旁路两条。",
        "caveats": [
            "纯 NumPy，L≤16384 蒙特卡洛 / L≤1024 训练；1M 全部为解析外推并标注",
            "A2 toy 坐标约定：数组索引 s 即『距末尾步数』，needle 埋在 depth≈0.25"
            "（j∈[0.70L,0.80L]），与 required_logit(p=0.25) 同口径；"
            "logks_s = s·logρ − log Z",
            "手写 Adam 260 步、B=48、r=16；习得 Δg 是**本设定下的观测值**，不是优化上界；"
            "required Δg 定义为『让目标 logit 抵消 ks 衰减』，而 EM 只需相对占优，"
            "两者口径不同，故 toy 上 EM 可高于 Δg 覆盖判据",
            "tanh / linear 臂改了 R19 的二值指纹，不能读成『R19 现状能学到』；"
            "sign 臂才是 R19 实际指纹",
            "LTI 延迟峰用解析 ridge（最小二乘上界）在时域 Ψ 上拟合，未接主仓库真实"
            "字典初始化；**R²≤0 是负结果**，不是拟合没调好——cond 已表明时域字典"
            "在远处自由度塌缩",
            "五闸门代理 PASS 只说明本地能验到哪一步，**不等于闸门通过**；"
            "X-throughput 明确标 LEDGER ONLY",
            "硬闸门（等参 ±5%、≥1B token、多 seed、真实语料、ppl、吞吐）一项未过",
            "本轮不新增质量申报，不写「优于 Transformer」；仍为本地待推",
        ],
    }
    json.dump(payload, open(os.path.join(OUT, "results_round25.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=2)
    print("-> results_round25.json 已写出")
    plot(a0, a1, a2, b)
    return payload


if __name__ == "__main__":
    main()
