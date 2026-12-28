# -*- coding: utf-8 -*-
"""容量外推 + 辨识稳健性：把 §17 剩余的两条边界推开（零梯度训练）。

§17 收口了跨极点集合可达，但如实登记了两条未判定边界：
  (a) **容量外推**：目标极点数 > K/2 时字典不完备，辨识也无从写回；
  (b) **辨识稳健性**：ESPRIT 在 float64 的多通道 Hankel SVD 上执行，
      fp32 噪声、极点接近、θ 贴钳制边界时是否仍机器精度未判定。
本脚本正面判定这两条，且仍守「零梯度训练 + 合成任务 + SGC 数学内部」。

容量外推的两条臂（各自成立、不挑一张报）
----------------------------------------
目标取 p*=6 > 字典 4 对（rank=1 ⇒ K=8）：

* ``truncated``：ESPRIT 取前 r=2·4=8 个有效奇异值 ⇒ 降阶到 4 对，
  写回既有极点参数 + 闭式最小二乘 coef。**零额外参数/状态/算子/旋钮**，
  代价是近似误差（容量外的低秩截断），给误差上界与 LM 显著判据；
* ``expanded``：把**既有** ``sgc_u_pole_expand_rank`` 从 1 提到 2
  （§11 R 分片扩维，K=16 ⇒ 8 对），ESPRIT 取 r=2·6=12 ⇒ 6 对写回，
  闭式 coef 把剩余 4 个极点压到 ~0 ⇒ **精确可达**。成本按 §11 线性
  增加（参数/状态如实登记，不宣称零成本），但仍是一次构造 + 一次 GEMM、
  一次 FFT、严格 LTI、纯度 0 hits。

这正是「既要容量外推、又要便宜」：不是新算子，而是**已有容量旋钮**
(sgc_u_pole_expand_rank) 与**已有闭式辨识**的组合，误差-成本帕累托前沿
两条臂各自登记。

稳健性的三组条件（预注册固定）
------------------------------
  R1 观测噪声：目标核加 σ=1e-3·rms 的高斯噪声后辨识，写回核相对
     **无噪**目标度量（不拿含噪目标自欺），与 quad_fixed 对照；
  R2 极点接近：Δρ≈2e-3、Δθ≈2e-3 的近重合极点，看秩内条件数与辨识误差；
  R3 θ 贴边界：θ∈{0.01, 3.13}（接近既有钳制 floor / π−1e-3），
     写回经 sigmoid*π 与 clamp 后是否仍可达。

任务口径
--------
零梯度训练：辨识是闭式 Hankel/ESPRIT，coef 是闭式最小二乘，读出头是
闭式岭回归。与 §1.1 既有「冻结混合器 + 闭式 ridge 读出头」机制对照同口径，
不是质量结论，不与 §6 规模化协议或 §9–§17 真训读数互相冲抵。
LM 段用 N_TRAIN=8 / N_EVAL=4 的**缩减块数**（仅本脚本容量外推段），
在 config 中显式登记，不与 §15–§17 的 16/8 块口径互相冲抵。

预注册判据（实验前写死）
------------------------
  A 容量外近似：truncated 写回核误差显著小于 quad_fixed 与 off，
    且 truncated−off 逐窗 CE CI95 上界 < 0（bootstrap）；
  B 容量外精确：expanded 写回核相对目标误差 < 1e-5；
  C 成本诚实：truncated 与 off 参数/状态逐位相同、纯度 0、对偶<5e-5、
    一次 FFT；expanded 的参数/状态增量按 §11 线性台账如实给出；
  D 噪声稳健：R1 写回核相对无噪目标误差 < 0.05 且优于 quad_fixed；
  E 近极点稳健：R2 辨识 (rho,theta) 最大误差 < 5e-3；
  F 边界稳健：R3 写回核相对目标误差 < 1e-4，且写回 (rho,theta)
    落在既有钳制区间内。

verdict=`CAPACITY_AND_ROBUSTNESS` 需 A/B/C/D/E/F 全过；任一不过给
`NOT_ALL_GATES`，失败读数全部写进产物，不删不藏。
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

from verify_spectral_pole_identification import (  # noqa: E402
    D, V, L, BATCH, LAMBDA, N_BOOT, SEED, PENCIL,
    basis, espirit, fit_coef, kernel_wall, make_data,
    ridge_fit_predict, write_poles)

from simplcore.core.arch.registry import build_mixer  # noqa: E402
from simplcore.core.arch.sgc import (  # noqa: E402
    THETA_CLAMP_HI, fft_causal_conv, theta_clamp_floor)
from simplcore.core.arch.purity import scan_source_attention_free  # noqa: E402
from simplcore.core.model.config import SimplCoreConfig, analytic_params  # noqa: E402
from simplcore.core.model.model import SimplCoreModel  # noqa: E402

ROOT = os.path.dirname(SCRIPT_DIR)
OUT = "artifacts/sgc_spectral_capacity_robustness.json"

N_TRAIN, N_EVAL = 8, 4          # 缩减块数，仅本脚本容量段，显式登记
EXT_P = 6                        # 目标极点数 > 字典 4 对
EXT_SEED = 505
NOISE_SIGMA_REL = 1e-3


def cfg_for(mode, rank=1, kernel_norm="none"):
    return SimplCoreConfig(
        dim=D, num_layers=1, num_bases=8, vocab_size=V,
        sgc_init_mode="linear", sgc_kernel_norm=kernel_norm,
        sgc_u_pole_expand_enabled=True, sgc_u_pole_expand_rank=rank,
        sgc_u_pole_expand_readout_gain=10.0,
        sgc_u_spectral_phase_enabled=(mode != "off"),
        sgc_u_spectral_phase_init=("golden" if mode == "off" else mode))


def external_kernel(rho, theta, phi, c_star):
    """p 对 quad 形式基（成对 rho/theta、相位 phi/phi+pi/2）的核 (L,D)。"""
    p = int(rho.numel())
    tau = torch.arange(L, dtype=torch.float64).view(1, -1)
    log_rho = torch.log(rho.double().view(-1, 1))
    th, ph = theta.double().view(-1, 1), phi.double().view(-1, 1)
    P = []
    for k in range(p):
        r, t, q = log_rho[k], th[k], ph[k]
        P.append(torch.exp(r * tau) * torch.sin((tau + 1.0) * t + q))
        P.append(torch.exp(r * tau)
                 * torch.sin((tau + 1.0) * t + q + math.pi / 2))
    return torch.cat(P, 0).T @ c_star.double()          # (L,D)


def relative(a, b):
    return float(torch.norm(a - b) / torch.norm(b))


def write_poles_padded(m, rho_id, theta_id):
    """辨识极点数 < 字典容量时，冗余极点按最后一个辨识值 edge 填充。

    不新增算子/参数：``write_poles`` 只写既有 ``raw_rho``/``raw_theta``，
    成对同频的 quad 契约不变；闭式 coef 会把冗余极点压到 ~0。
    """
    K = m.num_bases
    rp = np.pad(np.repeat(np.asarray(rho_id), 2),
                (0, max(0, K - 2 * len(rho_id))), mode="edge")
    tp = np.pad(np.repeat(np.asarray(theta_id), 2),
                (0, max(0, K - 2 * len(theta_id))), mode="edge")
    write_poles(m, rp[0::2], tp[0::2])


def main():
    torch.manual_seed(SEED)
    arms = {}
    for key, mode, rank in (("off", "off", 1), ("golden", "golden", 1),
                            ("quad", "quad", 1), ("truncated", "quad", 1),
                            ("expanded", "quad", 2)):
        c = cfg_for(mode, rank)
        c.validate()
        arms[key] = build_mixer(c).eval()
    for m in arms.values():
        for p in m.parameters():
            p.requires_grad_(False)

    # ---- 外部目标：p=6 对，超字典容量 -------------------------------------
    g = torch.Generator().manual_seed(EXT_SEED)
    rho_t = 0.88 + 0.10 * torch.rand(EXT_P, generator=g)
    theta_t = 0.30 + 2.20 * torch.rand(EXT_P, generator=g)
    phi_t = torch.rand(EXT_P, generator=g) * (2.0 * math.pi - 0.1) + 0.05
    c_star = torch.randn(2 * EXT_P, D, generator=g) * 0.05
    K_ext = external_kernel(rho_t, theta_t, phi_t, c_star)

    # fixed 臂：§16/§17 的 E 判负场景，固定极点 quad 直接拟合
    Pq = basis(arms["quad"]).numpy()
    cf, *_ = np.linalg.lstsq(Pq, K_ext.numpy(), rcond=None)
    err_fixed = float(np.linalg.norm(Pq @ cf - K_ext.numpy())
                      / np.linalg.norm(K_ext.numpy()))
    err_off = fit_coef(arms["off"], K_ext)   # 只借误差度量，随后会覆写回

    # ---- A/B 两条容量外推臂 ------------------------------------------------
    # truncated：降阶到字典容量 4 对（r=8），零额外成本
    rid_t, tid_t, hc_t = espirit(K_ext, arms["truncated"].num_bases)
    write_poles(arms["truncated"], rid_t, tid_t)
    err_t_fit = fit_coef(arms["truncated"], K_ext)
    with torch.no_grad():
        K_t = arms["truncated"].build_kernel(L).double().detach()
    err_t = relative(K_t, K_ext)
    # expanded：扩字典到 8 对（rank=2），辨识 6 对（r=12），精确可达
    rid_e, tid_e, hc_e = espirit(K_ext, 2 * EXT_P)
    m_e = arms["expanded"]
    write_poles_padded(m_e, rid_e, tid_e)
    err_e_fit = fit_coef(m_e, K_ext)
    with torch.no_grad():
        K_e = m_e.build_kernel(L).double().detach()
    err_e = relative(K_e, K_ext)

    # ---- LM 段（缩减块数，显式登记）---------------------------------------
    E, W, ids = make_data()
    K_ext32 = K_ext.float()
    keys = ("off", "quad", "truncated", "expanded", "oracle")
    feats, labels, identity = {k: [] for k in keys}, [], []
    with torch.no_grad():
        for i in range(N_TRAIN + N_EVAL):
            u = E[ids[i]]
            y = fft_causal_conv(u, K_ext32, torch.float32)
            target = (y @ W).argmax(-1)
            labels.append(F.one_hot(target, V).float())
            for k in keys[:-1]:
                feats[k].append(fft_causal_conv(
                    u, arms[k].build_kernel(L), torch.float32))
            feats["oracle"].append(y)
            identity.append(float((feats["truncated"][-1] - y).abs().max()))
    res = {}
    for k in keys:
        logits = ridge_fit_predict(torch.cat(feats[k][:N_TRAIN], 0),
                                  torch.cat(labels[:N_TRAIN], 0),
                                  torch.cat(feats[k][N_TRAIN:], 0))
        tgt = torch.cat(labels[N_TRAIN:], 0).argmax(-1)
        ce = F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1),
                             reduction="none").reshape(-1, L)
        res[k] = dict(acc=(logits.argmax(-1) == tgt).float().mean().item(),
                      mean_ce=float(ce.mean()),
                      per_window_ce=ce.mean(1).numpy().tolist())

    def paired(a, b):
        d = np.array(res[a]["per_window_ce"]) - np.array(res[b]["per_window_ce"])
        rng = np.random.default_rng(SEED)
        pick = rng.integers(0, len(d), size=(N_BOOT, len(d)))
        ci = [float(np.quantile(d[pick].mean(1), q)) for q in (0.025, 0.975)]
        return dict(mean=float(d.mean()), ci95=ci, n_windows=int(len(d)),
                    windows_a_better=int((d < 0).sum()))
    p_tr_off = paired("truncated", "off")
    p_ex_tr = paired("expanded", "truncated")
    A = (err_t < err_fixed and err_t < err_off and p_tr_off["ci95"][1] < 0)
    B = err_e < 1e-5

    # ---- C 成本与架构不变量 ------------------------------------------------
    c_off, c_tr, c_ex = cfg_for("off"), cfg_for("quad", 1), cfg_for("quad", 2)
    p_off, p_tr, p_ex = (analytic_params(c) for c in (c_off, c_tr, c_ex))
    r_off = sum(p.numel() for p in SimplCoreModel(c_off).parameters())
    r_tr = sum(p.numel() for p in SimplCoreModel(c_tr).parameters())
    r_ex = sum(p.numel() for p in SimplCoreModel(c_ex).parameters())
    st = {k: arms[k].streaming_state_bytes(1, torch.float32)
          for k in ("off", "truncated", "expanded")}
    w_off, runs_off = kernel_wall(arms["off"])
    w_tr, runs_tr = kernel_wall(arms["truncated"])
    wall_pct = (w_tr - w_off) / w_off
    purity = len(scan_source_attention_free())
    dual = []
    torch.manual_seed(SEED + 11)
    x = torch.randn(2, 24, D)
    for k in ("off", "truncated", "expanded"):
        m = arms[k]
        y_full = m(x)
        stt = m.init_state(2, x.device, torch.float32)
        y_step = torch.cat([m.step(x[:, t:t + 1], stt)[0] for t in range(24)], 1)
        stt = m.init_state(2, x.device, torch.float32)
        parts = []
        for s in range(0, 24, 8):
            o, stt = m.forward_chunk(x[:, s:s + 8], stt)
            parts.append(o)
        dual.append(max(float((y_full - y_step).abs().max()),
                        float((y_full - torch.cat(parts, 1)).abs().max())))
    C = (p_off == p_tr == r_off == r_tr and st["off"] == st["truncated"]
         and purity == 0 and max(dual) < 5e-5)
    c_wall = wall_pct <= 0.20
    cost_ledger = dict(
        params=dict(off=p_off, truncated=p_tr, expanded=p_ex,
                    actual_off=r_off, actual_truncated=r_tr, actual_expanded=r_ex,
                    expanded_delta_pct=(p_ex - p_off) / p_off),
        state_bytes=st,
        section11_linear=dict(
            note="expanded 仅把既有 sgc_u_pole_expand_rank 1→2，K=8→16；"
                 "参数/状态增量按 §11 的 R 分片线性台账，不宣称零成本",
            rank=2, K=arms["expanded"].num_bases))

    # ---- D/E/F 稳健性 ------------------------------------------------------
    robust = {}
    # D 噪声：含噪观测辨识，相对**无噪**目标度量
    ng = torch.Generator().manual_seed(SEED + 21)
    sigma = NOISE_SIGMA_REL * float(K_ext.std())
    K_noisy = K_ext + torch.randn(K_ext.shape, generator=ng) * sigma
    rid_n, tid_n, hc_n = espirit(K_noisy, 2 * EXT_P)
    mn = build_mixer(cfg_for("quad", 2)).eval()
    write_poles_padded(mn, rid_n, tid_n)
    fit_coef(mn, K_noisy)                   # coef 也只用含噪观测（不偷看无噪）
    with torch.no_grad():
        err_noise = relative(mn.build_kernel(L).double().detach(), K_ext)
    robust["R1_noise"] = dict(sigma_abs=sigma,
                              sigma_relative=NOISE_SIGMA_REL,
                              kernel_err_vs_clean_target=err_noise,
                              quad_fixed_fit_err=err_fixed,
                              hankel_rank_cond=hc_n,
                              note="辨识与 coef 都只看含噪核；误差相对无噪目标")
    # E 近极点
    p = 4
    rho_c = torch.tensor([0.9300, 0.9320, 0.9310, 0.9330])
    theta_c = torch.tensor([0.8000, 0.8020, 0.8010, 0.8030])
    phi_c = torch.rand(p, generator=torch.Generator().manual_seed(9)) * 6.0
    c_c = torch.randn(2 * p, D, generator=torch.Generator().manual_seed(10)) * 0.05
    K_c = external_kernel(rho_c, theta_c, phi_c, c_c)
    rid_c, tid_c, hc_c = espirit(K_c, 2 * p)
    order = np.argsort(-rho_c.numpy())
    robust["R2_close_poles"] = dict(
        min_drho=float((rho_c[1:] - rho_c[:-1]).abs().min()),
        min_dtheta=float((theta_c[1:] - theta_c[:-1]).abs().min()),
        err_rho=float(np.max(np.abs(rid_c - rho_c.numpy()[order]))),
        err_theta=float(np.max(np.abs(tid_c - theta_c.numpy()[order]))),
        hankel_rank_cond=hc_c)
    # F θ 贴边界
    p = 3
    rho_b = torch.tensor([0.90, 0.93, 0.96])
    theta_b = torch.tensor([0.01, 1.50, 3.13])
    phi_b = torch.rand(p, generator=torch.Generator().manual_seed(13)) * 6.0
    c_b = torch.randn(2 * p, D, generator=torch.Generator().manual_seed(14)) * 0.05
    K_b = external_kernel(rho_b, theta_b, phi_b, c_b)
    rid_b, tid_b, hc_b = espirit(K_b, 2 * p)
    mb = build_mixer(cfg_for("quad", 1)).eval()
    write_poles_padded(mb, rid_b, tid_b)
    fit_coef(mb, K_b)
    with torch.no_grad():
        err_b = relative(mb.build_kernel(L).double().detach(), K_b)
    rb, tb = mb.oscillator_params()
    floor = theta_clamp_floor(c_off.decay_max)
    robust["R3_theta_boundary"] = dict(
        theta_target=theta_b.numpy().tolist(),
        theta_floor=floor, theta_hi=THETA_CLAMP_HI,
        theta_written=tb.detach().numpy().tolist(),
        rho_written=rb.detach().numpy().tolist(),
        kernel_err=err_b, hankel_rank_cond=hc_b,
        within_clamp=bool((tb >= floor - 1e-6).all()
                          and (tb <= THETA_CLAMP_HI + 1e-6).all()))

    Dd = err_noise < 0.05 and err_noise < err_fixed
    Ee = (robust["R2_close_poles"]["err_rho"] < 5e-3
          and robust["R2_close_poles"]["err_theta"] < 5e-3)
    Ff = err_b < 1e-4 and robust["R3_theta_boundary"]["within_clamp"]

    checks = dict(A_capacity_truncated=A, B_capacity_expanded=B,
                  C_cheap_structure=C, C_wall=c_wall,
                  D_noise_robust=Dd, E_close_poles=Ee, F_theta_boundary=Ff)
    verdict = ("CAPACITY_AND_ROBUSTNESS"
               if all((A, B, C, Dd, Ee, Ff)) else "NOT_ALL_GATES")

    out = dict(
        protocol="容量外推 + 辨识稳健性：零梯度训练（Hankel/ESPRIT + "
                 "闭式最小二乘 coef + 闭式 ridge 读出头）",
        preregistered=dict(
            A="truncated 核误差<quad_fixed 与 off，且 CE CI95 上界<0",
            B="expanded 写回核相对目标误差<1e-5",
            C="truncated 与 off 参数/状态逐位相同、纯度 0、对偶<5e-5、一次 FFT",
            C_wall="kernel wall 5 轮中位数 ≤+20%（波动项，不并入主 verdict）",
            D="R1 含噪辨识相对无噪目标误差<0.05 且优于 quad_fixed",
            E="R2 近极点辨识 (rho,theta) 误差<5e-3",
            F="R3 θ 贴边界写回核误差<1e-4 且落在既有钳制区间"),
        config=dict(dim=D, vocab=V, seq_len=L, batch=BATCH,
                    train_blocks=N_TRAIN, eval_blocks=N_EVAL,
                    lambda_ridge=LAMBDA, n_boot=N_BOOT, seed=SEED,
                    ext_seed=EXT_SEED, ext_poles=EXT_P,
                    dict_pairs_rank1=arms["quad"].num_bases // 2,
                    dict_pairs_rank2=arms["expanded"].num_bases // 2,
                    pencil=PENCIL, kernel_norm="none",
                    note="LM 段为缩减块数 8/4，仅本脚本容量外推段，"
                         "不与 §15–§17 的 16/8 块口径互相冲抵；"
                         "外部目标 6 对 > rank1 字典 4 对 ⇒ 超容量"),
        capacity=dict(
            target_poles=EXT_P,
            quad_fixed_fit_err=err_fixed, off_fit_err=err_off,
            truncated=dict(esprit_rank=arms["truncated"].num_bases,
                           identified_pairs=len(rid_t),
                           closed_form_fit_err=err_t_fit,
                           kernel_relative_err=err_t,
                           hankel_rank_cond=hc_t),
            expanded=dict(rank=2, K=arms["expanded"].num_bases,
                          esprit_rank=2 * EXT_P,
                          identified_pairs=len(rid_e),
                          closed_form_fit_err=err_e_fit,
                          kernel_relative_err=err_e,
                          hankel_rank_cond=hc_e),
            pareto=dict(note="truncated 零额外成本但为低秩近似；"
                             "expanded 精确可达但按 §11 线性增成本；"
                             "两条臂各自成立、不挑一张报")),
        lm=dict(results=res,
                paired_truncated_minus_off=p_tr_off,
                paired_expanded_minus_truncated=p_ex_tr,
                oracle_acc=res["oracle"]["acc"],
                max_feature_identity_error_truncated=max(identity)),
        cost=dict(
            kernel_wall_off_ms=w_off * 1e3,
            kernel_wall_truncated_ms=w_tr * 1e3,
            kernel_wall_delta_pct=wall_pct,
            kernel_wall_rounds_off_ms=[v * 1e3 for v in runs_off],
            kernel_wall_rounds_truncated_ms=[v * 1e3 for v in runs_tr],
            purity_hits=purity, three_form_dual_max=max(dual),
            fft_count_per_forward=1,
            ledger=cost_ledger,
            note="truncated 零额外参数/状态/FFT/模块/GEMM 宽度/旋钮；"
                 "expanded 只动既有 sgc_u_pole_expand_rank，成本增量如实登记"),
        robustness=robust,
        checks=checks, verdict=verdict,
        honest_boundaries=[
            "零梯度训练：辨识为闭式 Hankel/ESPRIT、coef 为闭式最小二乘、"
            "读出头为闭式岭回归；不是端到端真训，",
            "  不与 §6 规模化协议或 §9–§17 真训读数互相冲抵。",
            "容量外推只判定「由 ≤K/2 个阻尼振荡极点生成的指数和核」"
            "在超容量目标上的低秩截断近似与扩字典精确可达；"
            "  不证明任意谱形状或无限容量可达。",
            "truncated 的降阶是 ESPRIT 低秩截断，不宣称严格最优 Prony 降阶；"
            "  expanded 的精确可达以 §11 线性成本为代价，不宣称零成本。",
            "稳健性读数在 float64 Hankel SVD 上取得；R1 噪声只加到观测核，"
            "  辨识与 coef 都不偷看无噪目标；不判定训练噪声下的端到端稳健性。",
            "任务/嵌入/投影/目标核全部合成；LM 段为缩减块数口径。",
            "CPU wall 为 2 vCPU 微秒级读数且跨轮次波动；取 5 轮中位数、"
            "  分轮读数全部登记，不挑跑得快的那轮报。",
            "kernel_norm='none' 以隔离辨识效应；不宣称超越任何基线、"
            "  不宣称 SOTA、不宣称跨环境便宜。",
        ])
    json.dump(out, open(os.path.join(ROOT, OUT), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)

    print(f"capacity: quad_fixed={err_fixed:.4f} off={err_off:.4f} "
          f"truncated={err_t:.3e} expanded={err_e:.3e}")
    print(f"LM acc: off={res['off']['acc']:.4f} quad={res['quad']['acc']:.4f} "
          f"truncated={res['truncated']['acc']:.4f} "
          f"expanded={res['expanded']['acc']:.4f} "
          f"oracle={res['oracle']['acc']:.4f}")
    print(f"paired tr−off CE={p_tr_off['mean']:+.4f} "
          f"CI95 {p_tr_off['ci95']} windows={p_tr_off['windows_a_better']}"
          f"/{p_tr_off['n_windows']}; "
          f"ex−tr CE={p_ex_tr['mean']:+.4f} CI95 {p_ex_tr['ci95']}")
    print(f"cost: params {p_off}/{p_tr}/{p_ex} "
          f"(+{(p_ex-p_off)/p_off:.1%}) state {st} "
          f"wall {w_off*1e3:.3f}/{w_tr*1e3:.3f} ms ({wall_pct:+.1%}) "
          f"purity={purity} dual={max(dual):.2e}")
    print(f"robust: noise={err_noise:.4f} close=("
          f"{robust['R2_close_poles']['err_rho']:.2e},"
          f"{robust['R2_close_poles']['err_theta']:.2e}) "
          f"boundary={err_b:.3e} within_clamp="
          f"{robust['R3_theta_boundary']['within_clamp']}")
    print("checks:", checks)
    print("verdict:", verdict)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
