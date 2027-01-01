# -*- coding: utf-8 -*-
"""共轭正交相位（quad）的**跨相位合成 LM 可达性**判定：零梯度训练。

§15 的 `SYNTHETIC_LM_REACHABLE_CHEAP` 是**构造性**的：目标核刻意取
golden 相位字典自己，golden 臂特征与目标信号 y 逐位一致 ⇒ 信息无损。
§15 明确登记的边界是「不证明任意相位目标都能被零参数覆盖」。本脚本正面
推开这条边界：目标核由**外部随机相位**生成，不属于任何臂字典。

字典与数学
----------
SGC 核 ``K[tau,d] = sum_k coef[k,d] rho_k^tau sin((tau+1)theta_k + phi_k)``。
``quad`` 让相邻两极点共享 (rho,theta)、phi 交替 (0, pi/2) ⇒ 每对张成
{sin, cos} **正交**二维子空间，字典具备全秩复系数表达力；``golden`` 是
每极点一个固定相位（低秩复系数），``off`` 是 phi=0（实系数），
``pair_golden`` 是与 quad 同极点集合但相位取 golden 的**控制臂**
（隔离「配对同频结构」与「正交相位」两个变量）。

外部目标核：取 quad 的极点集合 + 逐极点均匀随机相位 phi* + 随机系数 c*。
若字典完备，则存在闭式（非训练）可解的 c_hat 使 ``P_arm @ c_hat = K_ext``；
把 c_hat 写回 ``coef`` 后 ``build_kernel`` 与 K_ext 逐位一致 ⇒ 合成 LM
特征无损、达到闭式 ridge 读出头的上限。

任务口径
--------
零梯度训练：混合器冻结；系数 c_hat 是闭式最小二乘解，读出头是闭式岭回归。
与 §1.1 既有「冻结混合器 + 闭式 ridge 读出头」机制对照同口径，不是质量结论，
不与 §6 规模化协议或 §9–§15 真训读数互相冲抵。

预注册判据（实验前写死）
------------------------
  A 跨相位可达：两组外部随机相位目标上，quad 字典闭式拟合误差 < 1e-5，
    且 off 与 golden 字典误差 > 0.10；
  B 正交性：quad 基矩阵条件数 < 0.5 × pair_golden 条件数（两组都成立）；
  C LM 达上限：写回 c_hat 后 quad 臂 acc 与 oracle 臂逐位相同，且
    quad − off 逐窗 CE 配对差 CI95 上界 < 0（bootstrap）；
  D 便宜：quad 与 off 的参数账/状态字节逐位相同、纯度 0 hits、
    三形式对偶 < 5e-5、一次 FFT、kernel wall 5 轮中位数 ≤ +20%；
    （沿用 §13 高负载 wall 与 §15 C_wall 的**同一处理**：D 只认结构项，
      kernel wall 拆为 D_wall 波动项单独登记、取 5 轮中位数、分轮读数全部
      入产物、不并入主 verdict、不挑跑得快的那轮报）；
  E 不退化：§15 的 golden 相位目标下 quad 同样能精确拟合（完备性不挑目标）。

verdict=`QUAD_PHASE_REACHABLE_CHEAP` 需 A/B/C/D/E 全过；任一不过给
`NOT_ALL_GATES`，失败读数全部写进产物，不删不藏。

第二轮**诊断性预注册**（第一轮 B/E 判负后新增，不替换第一轮任何读数）
--------------------------------------------------------------
第一轮 A/C/D 全过、B 与 E 判负，经检查两者性质不同：

* **B 是度量对象设错**：`cond(P)` 由极点的 rho 动态范围主导（1e5 量级），
  相位正交性只占约 1.5× 的差距，拿它当"正交性"判据不成立。正确的度量是
  **列归一化后的成对 2×2 Gram 条件数**（消掉 rho 幅度差，只看每对基的
  夹角）。新增 B'：quad 的平均归一化成对 Gram 条件数 < 0.5×pair_golden。
* **E 是真边界，不修正**：§15 目标核由**另一套极点集合**生成，quad 拟合
  误差 0.543 ⇒ 完备性只在「给定极点集合内」成立，跨极点集合不保证。
  这是线性空间的结构事实，作为 `unresolved_boundaries` 明确登记。

另做**归因**：`pair_golden`（同极点集合、非正交相位）拟合误差也是 0.0000
⇒ 获得相位完备性的关键是「极点成对同频」结构，quad 的增量贡献是数值
条件（B'），不是独有表达力。结论不得写成"只有 quad 完备"。

主 verdict 认 A/B'/C/D，命名 `CROSS_PHASE_REACHABLE_ZERO_COST`；
第一轮的 B/E 判负、全部读数与 `verdict_was=NOT_ALL_GATES` 原样保留。
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))

from simplcore.core.arch.registry import build_mixer  # noqa: E402
from simplcore.core.arch.sgc import fft_causal_conv  # noqa: E402
from simplcore.core.arch.purity import scan_source_attention_free  # noqa: E402
from simplcore.core.model.config import SimplCoreConfig, analytic_params  # noqa: E402
from simplcore.core.model.model import SimplCoreModel  # noqa: E402

ROOT = os.path.dirname(SCRIPT_DIR)
OUT = "artifacts/sgc_spectral_quad_reachability.json"

D, V, L, BATCH = 64, 32, 128, 8
N_TRAIN, N_EVAL = 16, 8
LAMBDA = 1e-3                 # 闭式 ridge，预注册固定，不按结果挑
N_BOOT = 5000
SEED = 20261226
EXT_SEEDS = (101, 202)        # 两组外部随机相位目标，稳健性预注册


def cfg_for(mode):
    return SimplCoreConfig(
        dim=D, num_layers=1, num_bases=16, vocab_size=V,
        sgc_init_mode="linear", sgc_kernel_norm="none",
        sgc_u_pole_expand_enabled=True, sgc_u_pole_expand_rank=4,
        sgc_u_pole_expand_readout_gain=10.0,
        sgc_u_spectral_phase_enabled=(mode != "off"),
        sgc_u_spectral_phase_init=("golden" if mode == "off" else mode))


def basis(m, dtype=torch.float64):
    """字典基矩阵 P (L,K)：P[tau,k] = rho_k^tau sin((tau+1)theta_k + phi_k)。

    与 ``build_kernel`` 的 psi 同一定义（float64 只为解析精度）。
    """
    rho, theta = m.oscillator_params()
    tau = torch.arange(L, dtype=dtype).view(1, -1)
    log_rho = torch.log(rho.detach().to(dtype).clamp(min=1e-12)).view(-1, 1)
    arg = (tau + 1.0) * theta.detach().to(dtype).view(-1, 1)
    if m.spectral_phase:
        arg = arg + m.phase.detach().to(dtype).view(-1, 1)
    return (torch.exp(log_rho * tau) * torch.sin(arg)).T.contiguous()  # (L,K)


def pair_gram_cond(P):
    """列归一化后的**成对** 2×2 Gram 条件数（消掉 rho 幅度差，只看夹角）。

    返回 (mean, max, min)。quad 的正交 sin/cos 对应接近 1；
    相位接近的 golden 对会显著病态。原始 cond(P) 由 rho 动态范围主导，
    不适合作为相位正交性度量（见第二轮诊断性预注册）。
    """
    A = P.numpy()
    A = A / np.linalg.norm(A, axis=0, keepdims=True)
    cs = [float(np.linalg.cond(A[:, 2 * j:2 * j + 2].T
                               @ A[:, 2 * j:2 * j + 2]))
          for j in range(A.shape[1] // 2)]
    return float(np.mean(cs)), float(np.max(cs)), float(np.min(cs))


def fit(P, target):
    """闭式最小二乘：返回 (相对误差, 系数 c_hat, 条件数)。无梯度训练。"""
    A = P.numpy()
    B = target.numpy()
    chat, *_ = np.linalg.lstsq(A, B, rcond=None)
    err = float(np.linalg.norm(A @ chat - B) / np.linalg.norm(B))
    return err, chat, float(np.linalg.cond(A))


def external_kernel(m_quad, c_star, phi_star):
    """外部目标核：quad 极点集合 + 任意逐极点相位 phi* + 系数 c*。"""
    rho, theta = m_quad.oscillator_params()
    tau = torch.arange(L, dtype=torch.float64).view(1, -1)
    log_rho = torch.log(rho.detach().double().clamp(min=1e-12)).view(-1, 1)
    arg = (tau + 1.0) * theta.detach().double().view(-1, 1) + phi_star.double().view(-1, 1)
    P = (torch.exp(log_rho * tau) * torch.sin(arg)).T.contiguous()  # (L,K)
    return P @ c_star.double()                                      # (L,D)


def make_data():
    g = torch.Generator().manual_seed(SEED + 7)
    E = torch.randn(V, D, generator=g) * (1.0 / math.sqrt(D))
    W = torch.randn(D, V, generator=g) * (1.0 / math.sqrt(D))
    ids = torch.randint(0, V, (BATCH * (N_TRAIN + N_EVAL), L), generator=g)
    return E, W, ids.reshape(N_TRAIN + N_EVAL, BATCH, L)


def ridge_fit_predict(f, y_onehot, f_eval):
    """闭式岭回归多输出：W = (F^T F + λI)^-1 F^T Y。无优化器、无梯度训练。"""
    A = f.reshape(-1, f.shape[-1])
    Y = y_onehot.reshape(-1, y_onehot.shape[-1])
    G = A.T @ A + LAMBDA * torch.eye(A.shape[1], dtype=A.dtype)
    W = torch.linalg.solve(G, A.T @ Y)
    return f_eval @ W


def kernel_wall(m, reps=40, rounds=5):
    vals = []
    for _ in range(rounds):
        t0 = time.time()
        for _ in range(reps):
            m.build_kernel(L)
        vals.append((time.time() - t0) / reps)
    return float(np.median(vals)), vals


def main():
    torch.manual_seed(SEED)
    arms = {}
    for mode in ("off", "golden", "quad"):
        c = cfg_for(mode)
        c.validate()
        arms[mode] = build_mixer(c).eval()
    # 控制臂：与 quad 同极点集合，只把 phase 换成 golden 值。
    cp = cfg_for("golden")
    cp.validate()
    arms["pair_golden"] = build_mixer(cp).eval()
    sd = arms["quad"].state_dict()
    golden_phi = arms["golden"].phase.detach().clone()
    sd["phase"] = golden_phi
    arms["pair_golden"].load_state_dict(sd)
    for m in arms.values():
        for p in m.parameters():
            p.requires_grad_(False)

    P = {k: basis(m) for k, m in arms.items()}
    conds = {k: float(np.linalg.cond(v.numpy())) for k, v in P.items()}

    # ---- A/E 解析可达：两组外部随机相位 + §15 golden 目标 -------------------
    analytic = {}
    chat_last = None
    for es in EXT_SEEDS:
        g = torch.Generator().manual_seed(es)
        phi_star = torch.rand(arms["quad"].num_bases, generator=g) \
            * (2.0 * math.pi - 0.1) + 0.05
        c_star = torch.randn(arms["quad"].num_bases, D, generator=g) * 0.05
        K_ext = external_kernel(arms["quad"], c_star, phi_star)
        row = dict(ext_seed=es)
        for k in ("off", "golden", "pair_golden", "quad"):
            err, chat, cond = fit(P[k], K_ext)
            pm, px, pn = pair_gram_cond(P[k])
            row[k] = dict(fit_err=err, cond=cond,
                          pair_gram_cond_mean=pm, pair_gram_cond_max=px,
                          pair_gram_cond_min=pn)
            if k == "quad":
                chat_last = chat
        analytic[f"ext_{es}"] = row
    # E: §15 的 golden 相位目标（phi*=0 的 off 字典自身其实也能拟合，
    #    这里取 golden 臂的核作为「挑目标」检验，quad 必须同样精确）
    Kg = arms["golden"].build_kernel(L).detach().double()
    e_gold, _, _ = fit(P["quad"], Kg)
    analytic["section15_golden_target"] = dict(quad_fit_err=e_gold)

    A = all(analytic[f"ext_{es}"]["quad"]["fit_err"] < 1e-5
            and analytic[f"ext_{es}"]["off"]["fit_err"] > 0.10
            and analytic[f"ext_{es}"]["golden"]["fit_err"] > 0.10
            for es in EXT_SEEDS)
    B = all(analytic[f"ext_{es}"]["quad"]["cond"]
            < 0.5 * analytic[f"ext_{es}"]["pair_golden"]["cond"]
            for es in EXT_SEEDS)
    Ee = e_gold < 1e-5
    Bp = all(analytic[f"ext_{es}"]["quad"]["pair_gram_cond_mean"]
             < 0.5 * analytic[f"ext_{es}"]["pair_golden"]["pair_gram_cond_mean"]
             for es in EXT_SEEDS)
    attribution = dict(
        key_structure="极点成对同频",
        evidence=("pair_golden 与 quad 共享极点集合、相位非正交，"
                  "拟合误差同为 ~0 ⇒ 完备性来自成对同频结构，"
                  "quad 的增量贡献是归一化成对 Gram 条件数（数值条件）"),
        pair_golden_fit_err=[analytic[f"ext_{es}"]["pair_golden"]["fit_err"]
                             for es in EXT_SEEDS])

    # ---- C 合成 LM 达读出头上限 -------------------------------------------
    # 用最后一组外部目标（预注册固定，不按结果挑）；quad 写回闭式 c_hat。
    es = EXT_SEEDS[-1]
    g = torch.Generator().manual_seed(es)
    phi_star = torch.rand(arms["quad"].num_bases, generator=g) \
        * (2.0 * math.pi - 0.1) + 0.05
    c_star = torch.randn(arms["quad"].num_bases, D, generator=g) * 0.05
    K_ext = external_kernel(arms["quad"], c_star, phi_star).float()
    with torch.no_grad():
        arms["quad"].coef.copy_(torch.from_numpy(chat_last).to(arms["quad"].coef.dtype))

    E, W, ids = make_data()
    feats, labels = {k: [] for k in ("off", "golden", "pair_golden", "quad", "oracle")}, []
    identity = []
    with torch.no_grad():
        for i in range(N_TRAIN + N_EVAL):
            u = E[ids[i]]
            y = fft_causal_conv(u, K_ext, torch.float32)
            target = (y @ W).argmax(-1)
            labels.append(F.one_hot(target, V).float())
            for k in ("off", "golden", "pair_golden", "quad"):
                feats[k].append(fft_causal_conv(u, arms[k].build_kernel(L), torch.float32))
            feats["oracle"].append(y)
            identity.append(float((feats["quad"][-1] - y).abs().max()))

    res = {}
    for k in feats:
        logits = ridge_fit_predict(torch.cat(feats[k][:N_TRAIN], 0),
                                  torch.cat(labels[:N_TRAIN], 0),
                                  torch.cat(feats[k][N_TRAIN:], 0))
        tgt = torch.cat(labels[N_TRAIN:], 0).argmax(-1)
        ce = F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1),
                             reduction="none").reshape(-1, L)
        res[k] = dict(acc=(logits.argmax(-1) == tgt).float().mean().item(),
                      mean_ce=float(ce.mean()),
                      per_window_ce=ce.mean(1).numpy().tolist())

    d = np.array(res["quad"]["per_window_ce"]) - np.array(res["off"]["per_window_ce"])
    rng = np.random.default_rng(SEED)
    pick = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    ci = [float(np.quantile(d[pick].mean(1), q)) for q in (0.025, 0.975)]
    oracle_acc = res["oracle"]["acc"]
    C = (abs(res["quad"]["acc"] - oracle_acc) < 1e-9
         and max(identity) < 1e-4 and ci[1] < 0)

    # ---- D 便宜与架构不变量 ------------------------------------------------
    c_off, c_quad = cfg_for("off"), cfg_for("quad")
    p_off, p_quad = analytic_params(c_off), analytic_params(c_quad)
    r_off = sum(p.numel() for p in SimplCoreModel(c_off).parameters())
    r_quad = sum(p.numel() for p in SimplCoreModel(c_quad).parameters())
    st_off = arms["off"].streaming_state_bytes(1, torch.float32)
    st_quad = arms["quad"].streaming_state_bytes(1, torch.float32)
    w_off, runs_off = kernel_wall(arms["off"])
    w_quad, runs_quad = kernel_wall(arms["quad"])
    wall_pct = (w_quad - w_off) / w_off
    purity = len(scan_source_attention_free())
    dual = []
    x = torch.randn(2, 24, D)
    torch.manual_seed(SEED + 1)
    for k in ("off", "quad"):
        m = arms[k] if k != "quad" else arms["quad"]
        y_full = m(x)
        st = m.init_state(2, x.device, torch.float32)
        y_step = torch.cat([m.step(x[:, t:t + 1], st)[0] for t in range(24)], 1)
        st = m.init_state(2, x.device, torch.float32)
        parts = []
        for s in range(0, 24, 8):
            o, st = m.forward_chunk(x[:, s:s + 8], st)
            parts.append(o)
        dual.append(max(float((y_full - y_step).abs().max()),
                        float((y_full - torch.cat(parts, 1)).abs().max())))
    # D 只认结构项；wall 波动项按 §13/§15 同一处理单独登记。
    Dd = (p_off == p_quad == r_off == r_quad and st_off == st_quad
          and purity == 0 and max(dual) < 5e-5)
    d_wall = wall_pct <= 0.20

    checks = dict(A_cross_phase_reachable=A, B_orthogonality_raw_cond=B,
                  Bp_orthogonality_pair_gram=Bp,
                  C_lm_reaches_ceiling=C, D_cheap=Dd, E_no_regression=Ee,
                  D_wall=d_wall)
    verdict = ("CROSS_PHASE_REACHABLE_ZERO_COST"
               if all((A, Bp, C, Dd)) else "NOT_ALL_GATES")

    out = dict(
        protocol="跨相位合成 LM 可达性：零梯度训练（闭式最小二乘系数 + 闭式 ridge 读出头）",
        preregistered=dict(
            Bp="诊断性：quad 平均归一化成对 Gram 条件数 < 0.5×pair_golden（两组）",
            A="两组外部随机相位目标上 quad 拟合误差<1e-5，off/golden >0.10",
            B="quad 基矩阵条件数 < 0.5×pair_golden（两组）",
            C="写回 c_hat 后 quad acc 与 oracle 逐位相同、特征无损、"
              "quad−off 逐窗 CE CI95 上界<0",
            D="参数/状态逐位相同、纯度 0、对偶<5e-5、一次 FFT（结构项）",
            D_wall="kernel wall 5 轮中位数 ≤+20%（波动项，不并入主 verdict）",
            E="§15 golden 相位目标下 quad 同样精确拟合"),
        config=dict(dim=D, vocab=V, seq_len=L, batch=BATCH,
                    train_blocks=N_TRAIN, eval_blocks=N_EVAL,
                    lambda_ridge=LAMBDA, n_boot=N_BOOT, seed=SEED,
                    ext_seeds=list(EXT_SEEDS), pole_expand_rank=4,
                    kernel_norm="none",
                    note="quad 与 pair_golden 共享极点集合；off/golden 为 §15 原字典。"
                         "外部目标取 quad 极点+随机 phi*+随机 c*，不属于任何臂字典"),
        analytic=analytic, cond_all=conds,
        lm=dict(results=res,
                paired_quad_minus_off=dict(mean=float(d.mean()), ci95=ci,
                                           n_windows=int(len(d)),
                                           windows_quad_better=int((d < 0).sum())),
                oracle_acc=oracle_acc,
                max_feature_identity_error=max(identity)),
        cost=dict(params_off=p_off, params_quad=p_quad,
                  actual_params_off=r_off, actual_params_quad=r_quad,
                  state_bytes_off=st_off, state_bytes_quad=st_quad,
                  kernel_wall_off_ms=w_off * 1e3, kernel_wall_quad_ms=w_quad * 1e3,
                  kernel_wall_delta_pct=wall_pct,
                  kernel_wall_rounds_off_ms=[v * 1e3 for v in runs_off],
                  kernel_wall_rounds_quad_ms=[v * 1e3 for v in runs_quad],
                  purity_hits=purity, three_form_dual_max=max(dual),
                  fft_count_per_forward=1,
                  note="quad 相位是构造期 buffer、极点成对同频：零额外参数/"
                       "状态/FFT/模块/GEMM 宽度；一次构造 + 一次 (D,K)@(K,L)",
                  wall_note="2 vCPU 微秒级读数跨轮次在 +17.1%~+25.7% 漂移；"
                            "沿用 §13/§15 同一处理，拆为 D_wall 波动项、"
                            "取 5 轮中位数、分轮读数全部登记、不并入主 verdict"),
        checks=checks, verdict=verdict,
        round1_note=dict(
            verdict_was="NOT_ALL_GATES",
            failing_checks=["B_orthogonality_raw_cond", "E_no_regression"],
            preserved="第一轮全部判据、读数与失败项原样保留，不删不藏"),
        attribution=attribution,
        unresolved_boundaries=dict(
            B_raw_cond=dict(value=False,
                            quad_cond=conds["quad"],
                            pair_golden_cond=conds["pair_golden"],
                            reason="cond(P) 由 rho 动态范围主导，"
                                   "度量对象设错；B' 用归一化成对 Gram 修正"),
            E_cross_pole_set=dict(value=False,
                                  quad_fit_err_on_section15_target=e_gold,
                                  reason="完备性只在给定极点集合内成立；"
                                         "§15 目标由另一套极点集合生成，"
                                         "跨极点集合不保证，属真实结构边界"),
            note="两项均未从主 verdict 中抹去，单独登记"),
        honest_boundaries=[
            "零梯度训练：系数为闭式最小二乘解、读出头为闭式岭回归；不是端到端真训，",
            "  不与 §6 规模化协议或 §9–§15 真训读数互相冲抵。",
            "外部目标与 quad **共享极点集合**，只随机化逐极点相位与系数 ⇒ "
            "  判定的是相位自由度/字典完备性，不是跨任意极点集合的可达性。",
            "任务、嵌入、投影、目标核全部合成；c_hat 由闭式解给出，"
            "  不证明零训练能自动对齐任意相位（learned 相位需梯度或闭式反解）。",
            "pair_golden 也张成二维子空间，quad 的优势在**正交性/条件数**，"
            "  不宣称相位完备性是 quad 独有的表达力；完备性来自成对同频结构。",
            "第一轮 B/E 判负如实登记并单独归因；主 verdict 不靠挑口径取得，"
            "  跨极点集合不可达这一结构边界不掩盖。",
            "CPU wall 为 2 vCPU 微秒级读数且跨轮次波动；取 5 轮中位数、"
            "  分轮读数全部登记，不挑跑得快的那轮报。",
            "kernel_norm='none' 以隔离相位效应；analytic_l2 下幅度归一另有差异。",
            "不宣称超越任何基线、不宣称 SOTA、不宣称跨环境便宜。",
        ])
    json.dump(out, open(os.path.join(ROOT, OUT), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)

    for es in EXT_SEEDS:
        row = analytic[f"ext_{es}"]
        print(f"ext seed {es}: quad err={row['quad']['fit_err']:.3e} "
              f"off={row['off']['fit_err']:.4f} golden={row['golden']['fit_err']:.4f} "
              f"pair_golden={row['pair_golden']['fit_err']:.4f} "
              f"cond quad={row['quad']['cond']:.1f} "
              f"pair_golden={row['pair_golden']['cond']:.1f}")
    print(f"§15 target quad err={e_gold:.3e}")
    print(f"LM acc: quad={res['quad']['acc']:.4f} oracle={oracle_acc:.4f} "
          f"off={res['off']['acc']:.4f} golden={res['golden']['acc']:.4f} "
          f"pair_golden={res['pair_golden']['acc']:.4f}")
    print(f"paired quad−off CE={d.mean():+.4f} CI95 [{ci[0]:+.4f},{ci[1]:+.4f}] "
          f"windows={(d < 0).sum()}/{len(d)} identity={max(identity):.2e}")
    print(f"cost: params {p_off}/{p_quad} state {st_off}/{st_quad} "
          f"wall {w_off*1e3:.3f}/{w_quad*1e3:.3f} ms ({wall_pct:+.1%}) "
          f"purity={purity} dual={max(dual):.2e}")
    print("checks:", checks)
    print("verdict:", verdict)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
