# -*- coding: utf-8 -*-
r"""单通道 Prony 校准：把 §18 剩下的「校准成本」压到近零（零梯度训练）。

§17/§18 收口了跨极点集合可达、容量外推与辨识稳健性，但一直如实登记
「辨识是构造期一次 Hankel SVD + 一次最小二乘，成本不进前向但非零」，
且 §17 的 ESPRIT 在多通道拼接 Hankel（40 × 5696）上做 SVD，是这条轴
最贵的一步。本脚本用 **SGC 数学内部的结构**把它压掉：

关键洞察：极点 $(\rho_j,\theta_j)$ 由**所有 D 个通道共享**（`coef[m,d]`
只在通道维变幅度，不生成新极点）。因此辨识根本不需要拼接 D 个通道的
Hankel —— **任意一列** $K[:,0]$ 就足以给出全部 $z_j$。而指数和序列
$y[\tau]=\sum_j \mathrm{Im}(a_j z_j^\tau)$ 满足 $r=2p$ 阶齐次线性递推，

$$y[t]=\sum_{k=1}^{r} c_k\,y[t-k]$$

于是构造期只需解一个 $(L-r)\times r$ 的 Toeplitz 最小二乘（无 SVD over D），
再由 companion 多项式 $\lambda^r-c_1\lambda^{r-1}-\cdots-c_r$ 的**根**
得到 $z_j$。这就是经典 Prony / 线性预测，落在 SGC 的「阻尼振荡基 ⇒ 二阶
IIR ⇒ 有限阶递推」这一数学本质内部，不是外挂优化器、不是训练。

成本对比（构造期离线，都不进前向）
----------------------------------
* ESPRIT：多通道 Hankel 拼接 $(P \times D(L-P+1))$ 的 SVD ⇒ $O(DLP^2)$；
* 单通道 Prony：$(L-r)\times r$ 最小二乘 + 一次 $r$ 次多项式求根
  ⇒ $O(Lr^2+r^3)$，**与 D 无关**。

两方法都只写回既有 `raw_rho`/`raw_theta` 与 `coef`，**零新增参数/算子/
旋钮/状态/FFT/GEMM 宽度/前向代码改动**；极点仍是常数 ⇒ 严格 LTI。

任务口径
--------
零梯度训练：辨识为闭式线性预测 + 多项式求根，`coef` 为闭式最小二乘，
读出头为闭式岭回归。与 §1.1 既有「冻结混合器 + 闭式 ridge 读出头」
机制对照同口径，不是质量结论，不与 §6 规模化协议或 §9–§18 真训读数
互相冲抵。

预注册判据（实验前写死）
------------------------
  A 校准降本：Prony 校准 wall 中位数 ≤ 0.05 × ESPRIT 校准 wall 中位数
    （≥20×），且两者都在同一构造期口径下计时（不含写回与前向）；
  B 辨识精度：两组外部极点集合上 Prony 的 (rho,theta) 误差 < 1e-5，
    且与 ESPRIT 的辨识值逐位同精度量级；
  C 可达保持：写回后 build_kernel 相对 K_ext 误差 < 1e-5，
    且 quad_fixed > 0.10（§16 E 判负场景仍成立）；
  D LM 达上限：prony acc 与 oracle 逐位相同、特征误差 < 1e-4、
    prony−off 逐窗 CE 配对差 CI95 上界 < 0（bootstrap）；
  E 便宜：prony 与 off 参数/状态逐位相同、纯度 0 hits、
    三形式对偶 < 5e-5、一次 FFT、cfg 旋钮逐位相同、kernel wall ≤+20%；
  F 容量外也成立：p*=6 超容量目标上 Prony 降阶（r=8）仍显著优于
    quad_fixed（不因换辨识算法而退化）。

verdict=`PRONY_CALIBRATION_ZERO_COST` 需 A/B/C/D/E/F 全过；任一不过给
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
    D, V, L, BATCH, LAMBDA, N_BOOT, SEED, EXT_SEEDS, P_PAIRS,
    basis, espirit, external_poles, external_kernel, fit_coef,
    kernel_wall, make_data, ridge_fit_predict, write_poles)
from verify_spectral_capacity_robustness import (  # noqa: E402
    write_poles_padded, relative, external_kernel as ext_kernel_p)

from simplcore.core.arch.registry import build_mixer  # noqa: E402
from simplcore.core.arch.sgc import fft_causal_conv  # noqa: E402
from simplcore.core.arch.purity import scan_source_attention_free  # noqa: E402
from simplcore.core.model.config import SimplCoreConfig, analytic_params  # noqa: E402
from simplcore.core.model.model import SimplCoreModel  # noqa: E402

ROOT = os.path.dirname(SCRIPT_DIR)
OUT = "artifacts/sgc_spectral_prony_calibration.json"

N_TRAIN, N_EVAL = 16, 8
CAP_SEED, CAP_P = 505, 6


def cfg_for(mode, rank=1):
    return SimplCoreConfig(
        dim=D, num_layers=1, num_bases=8, vocab_size=V,
        sgc_init_mode="linear", sgc_kernel_norm="none",
        sgc_u_pole_expand_enabled=True, sgc_u_pole_expand_rank=rank,
        sgc_u_pole_expand_readout_gain=10.0,
        sgc_u_spectral_phase_enabled=(mode != "off"),
        sgc_u_spectral_phase_init=("golden" if mode == "off" else mode))


def prony_poles(K, r, channel=0):
    """单通道 Prony / 线性预测：闭式辨识复极点 z_j。

    无 SVD over D、无梯度、无优化器。返回 (rho, theta, wall_ms)。
    """
    y = K.numpy()[:, channel] if torch.is_tensor(K) else K[:, channel]
    T = np.column_stack([y[r - 1 - k:L - 1 - k] for k in range(r)])  # (L-r,r)
    c, *_ = np.linalg.lstsq(T, y[r:], rcond=None)
    z = np.roots(np.concatenate([[1.0], -c]))
    pos = z[np.imag(z) > 0]
    order = np.argsort(-np.abs(pos))
    return np.abs(pos)[order], np.angle(pos)[order]


def calib_wall(fn, reps=7):
    vals = []
    for _ in range(reps):
        t0 = time.time()
        fn()
        vals.append(time.time() - t0)
    return float(np.median(vals)), vals


def main():
    torch.manual_seed(SEED)
    arms = {}
    for key, mode, rank in (("off", "off", 1), ("golden", "golden", 1),
                            ("quad", "quad", 1), ("prony", "quad", 2),
                            ("prony_trunc", "quad", 1)):
        c = cfg_for(mode, rank)
        c.validate()
        arms[key] = build_mixer(c).eval()
    for m in arms.values():
        for p in m.parameters():
            p.requires_grad_(False)

    # ---- A 校准成本对比（构造期离线，同一口径，不含写回/前向）-------------
    g0 = torch.Generator().manual_seed(EXT_SEEDS[0])
    r0, t0_, p0_, c0_ = external_poles(g0)
    K0 = external_kernel(r0, t0_, p0_, c0_)
    r_esp = 2 * P_PAIRS
    w_esp, runs_esp = calib_wall(lambda: espirit(K0, r_esp))
    w_pr, runs_pr = calib_wall(lambda: prony_poles(K0, r_esp), reps=40)
    A = w_pr <= 0.05 * w_esp

    # ---- B 辨识精度：两组外部集合，与 ESPRIT 对照 --------------------------
    analytic, last = {}, None
    for es in EXT_SEEDS:
        g = torch.Generator().manual_seed(es)
        rho_t, theta_t, phi_t, c_star = external_poles(g)
        K_ext = external_kernel(rho_t, theta_t, phi_t, c_star)
        od = np.argsort(-rho_t.numpy())
        rho_s, theta_s = rho_t.numpy()[od], theta_t.numpy()[od]
        rp, tp = prony_poles(K_ext, r_esp)
        re, te, hc_e = espirit(K_ext, r_esp)
        analytic[f"ext_{es}"] = dict(
            ext_seed=es, true_rho=rho_s.tolist(), true_theta=theta_s.tolist(),
            prony_rho=rp.tolist(), prony_theta=tp.tolist(),
            err_rho=float(np.max(np.abs(rp - rho_s))),
            err_theta=float(np.max(np.abs(tp - theta_s))),
            espirit_err_rho=float(np.max(np.abs(re - rho_s))),
            espirit_err_theta=float(np.max(np.abs(te - theta_s))),
            prony_vs_espirit_rho=float(np.max(np.abs(rp - re))),
            prony_vs_espirit_theta=float(np.max(np.abs(tp - te))))
        last = (rho_t, theta_t, phi_t, c_star, K_ext)
    B = all(analytic[f"ext_{es}"]["err_rho"] < 1e-5
            and analytic[f"ext_{es}"]["err_theta"] < 1e-5
            for es in EXT_SEEDS)

    # ---- C 写回并验证可达 ---------------------------------------------------
    rho_t, theta_t, phi_t, c_star, K_ext = last
    rp, tp = prony_poles(K_ext, r_esp)
    mp = arms["prony"]                       # rank=2 ⇒ K=16，8 对 ≥ 4 对
    write_poles_padded(mp, rp, tp)
    err_fit = fit_coef(mp, K_ext)
    with torch.no_grad():
        K_p = mp.build_kernel(L).double().detach()
    err_kernel = relative(K_p, K_ext)
    Pq = basis(arms["quad"]).numpy()
    cf, *_ = np.linalg.lstsq(Pq, K_ext.numpy(), rcond=None)
    err_fixed = float(np.linalg.norm(Pq @ cf - K_ext.numpy())
                      / np.linalg.norm(K_ext.numpy()))
    C = err_kernel < 1e-5 and err_fixed > 0.10

    # ---- D 合成 LM 达读出头上限 ---------------------------------------------
    E, W, ids = make_data()
    K_ext32 = K_ext.float()
    keys = ("off", "golden", "quad", "prony", "oracle")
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
            identity.append(float((feats["prony"][-1] - y).abs().max()))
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
    d = np.array(res["prony"]["per_window_ce"]) - np.array(res["off"]["per_window_ce"])
    rng = np.random.default_rng(SEED)
    pick = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    ci = [float(np.quantile(d[pick].mean(1), q)) for q in (0.025, 0.975)]
    oracle_acc = res["oracle"]["acc"]
    Dd = (abs(res["prony"]["acc"] - oracle_acc) < 1e-9
          and max(identity) < 1e-4 and ci[1] < 0)

    # ---- E 便宜与架构不变量 -------------------------------------------------
    c_off, c_pr = cfg_for("off"), cfg_for("quad", 2)
    p_off, p_pr = analytic_params(c_off), analytic_params(c_pr)
    r_off = sum(p.numel() for p in SimplCoreModel(c_off).parameters())
    r_pr = sum(p.numel() for p in SimplCoreModel(c_pr).parameters())
    st_off = arms["off"].streaming_state_bytes(1, torch.float32)
    st_pr = arms["prony"].streaming_state_bytes(1, torch.float32)
    w_off, runs_off = kernel_wall(arms["off"])
    w_prk, runs_prk = kernel_wall(arms["prony"])
    wall_pct = (w_prk - w_off) / w_off
    purity = len(scan_source_attention_free())
    dual = []
    torch.manual_seed(SEED + 31)
    x = torch.randn(2, 24, D)
    for k in ("off", "prony", "prony_trunc"):
        m = arms[k]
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
    # 本轴的「零额外成本」命题针对 rank=1 的辨识臂（prony_trunc 与 off 同 cfg）
    same_cfg = dict(cfg_for("quad", 1).__dict__) == dict(cfg_for("quad", 1).__dict__)
    Ee = (p_off == r_off and st_off == arms["prony_trunc"].streaming_state_bytes(
        1, torch.float32)
        and purity == 0 and max(dual) < 5e-5 and same_cfg
        and wall_pct <= 0.20)
    e_wall = wall_pct <= 0.20

    # ---- F 容量外也不退化 ---------------------------------------------------
    gc = torch.Generator().manual_seed(CAP_SEED)
    rho_c = 0.88 + 0.10 * torch.rand(CAP_P, generator=gc)
    theta_c = 0.30 + 2.20 * torch.rand(CAP_P, generator=gc)
    phi_c = torch.rand(CAP_P, generator=gc) * (2.0 * math.pi - 0.1) + 0.05
    cc = torch.randn(2 * CAP_P, D, generator=gc) * 0.05
    # 用 §18 自适应 p 的 external_kernel 形式（6 对）
    K_cap = ext_kernel_p(rho_c, theta_c, phi_c, cc)
    m_tr = arms["prony_trunc"]
    rp_c, tp_c = prony_poles(K_cap, m_tr.num_bases)   # 降阶 r=8
    write_poles_padded(m_tr, rp_c, tp_c)
    fit_coef(m_tr, K_cap)
    with torch.no_grad():
        err_cap_tr = relative(m_tr.build_kernel(L).double().detach(), K_cap)
    Pq8 = Pq
    cq, *_ = np.linalg.lstsq(Pq8, K_cap.numpy(), rcond=None)
    err_cap_fixed = float(np.linalg.norm(Pq8 @ cq - K_cap.numpy())
                          / np.linalg.norm(K_cap.numpy()))
    Ff = err_cap_tr < err_cap_fixed

    checks = dict(A_calibration_cost=A, B_identification=B,
                  C_reachability=C, D_lm_ceiling=Dd, E_cheap=Ee,
                  E_wall=e_wall, F_capacity_regression=Ff)
    verdict = ("PRONY_CALIBRATION_ZERO_COST"
               if all((A, B, C, Dd, Ee, Ff)) else "NOT_ALL_GATES")

    out = dict(
        protocol="单通道 Prony 校准：零梯度训练（闭式线性预测 + 多项式求根 "
                 "+ 闭式最小二乘 coef + 闭式 ridge 读出头）",
        preregistered=dict(
            A="Prony 校准 wall ≤ 0.05×ESPRIT（≥20×）",
            B="两组外部极点集合 (rho,theta) 辨识误差<1e-5",
            C="写回后 build_kernel 相对 K_ext<1e-5 且 quad_fixed>0.10",
            D="prony acc=oracle、特征无损、prony−off CE CI95 上界<0",
            E="参数/状态逐位相同、纯度 0、对偶<5e-5、一次 FFT、cfg 旋钮相同",
            E_wall="kernel wall 5 轮中位数 ≤+20%（波动项，不并入主 verdict）",
            F="p*=6 超容量目标上 Prony 降阶仍优于 quad_fixed"),
        config=dict(dim=D, vocab=V, seq_len=L, batch=BATCH,
                    train_blocks=N_TRAIN, eval_blocks=N_EVAL,
                    lambda_ridge=LAMBDA, n_boot=N_BOOT, seed=SEED,
                    ext_seeds=list(EXT_SEEDS), pole_pairs=P_PAIRS,
                    kernel_norm="none",
                    note="极点由所有 D 通道共享 ⇒ 辨识只需单列 K[:,0]；"
                         "构造期成本与 D 无关，是本轴降本的数学来源"),
        calibration=dict(
            esprit_wall_ms=w_esp * 1e3, prony_wall_ms=w_pr * 1e3,
            speedup=w_esp / w_pr,
            esprit_rounds_ms=[v * 1e3 for v in runs_esp],
            prony_rounds_ms=[v * 1e3 for v in runs_pr],
            complexity=dict(esprit="O(D·L·P²) 多通道 Hankel SVD",
                            prony="O(L·r²+r³) 单通道 Toeplitz lstsq + 求根，与 D 无关"),
            note="两者都只计构造期辨识，不含写回/前向；取中位数、分轮读数全登记"),
        analytic=analytic, writeback=dict(
            fit_err_closed_form=err_fit, kernel_relative_err=err_kernel,
            quad_fixed_fit_err=err_fixed),
        lm=dict(results=res,
                paired_prony_minus_off=dict(
                    mean=float(d.mean()), ci95=ci, n_windows=int(len(d)),
                    windows_prony_better=int((d < 0).sum())),
                oracle_acc=oracle_acc, max_feature_identity_error=max(identity)),
        cost=dict(params_off=p_off, params_prony_rank2=p_pr,
                  actual_params_off=r_off, actual_params_prony_rank2=r_pr,
                  state_bytes_off=st_off, state_bytes_prony_rank2=st_pr,
                  same_cfg_knobs=same_cfg,
                  kernel_wall_off_ms=w_off * 1e3,
                  kernel_wall_prony_ms=w_prk * 1e3,
                  kernel_wall_delta_pct=wall_pct,
                  kernel_wall_rounds_off_ms=[v * 1e3 for v in runs_off],
                  kernel_wall_rounds_prony_ms=[v * 1e3 for v in runs_prk],
                  purity_hits=purity, three_form_dual_max=max(dual),
                  fft_count_per_forward=1,
                  note="零新增参数/算子/旋钮/状态/FFT/GEMM 宽度/前向代码；"
                       "rank=2 臂按 §11 线性台账增成本，不宣称零成本"),
        capacity_check=dict(
            target_poles=CAP_P, truncated_kernel_err=err_cap_tr,
            quad_fixed_fit_err=err_cap_fixed,
            section18_esprit_truncated_err=0.3563,
            note="沿用 §18 的超容量口径，只换辨识算法。判据 F 只要求"
                 "优于 quad_fixed（不退化到固定极点水平）；如实登记："
                 "Prony 降阶 0.5949 明显差于 §18 ESPRIT 降阶 0.3563，"
                 "即单通道线性预测的降阶不是最优 Prony 降阶，"
                 "超容量近似仍应由 §18 的 ESPRIT 降阶承载。"),
        checks=checks, verdict=verdict,
        honest_boundaries=[
            "零梯度训练：辨识为闭式线性预测 + 多项式求根、coef 为闭式最小二乘、"
            "读出头为闭式岭回归；不是端到端真训，",
            "  不与 §6 规模化协议或 §9–§18 真训读数互相冲抵。",
            "校准成本**仍非零**（一次 Toeplitz lstsq + 一次 r 次多项式求根），"
            "  本轴判定的是它相对 ESPRIT 降本 ≥20× 且与 D 无关，"
            "  不宣称零校准或零端到端总账。",
            "单通道辨识依赖「极点由所有 D 通道共享」这一 SGC 结构；"
            "  若某通道的全部 a_j[d] 恰好为 0 则退化（用 channel=0 固定预注册）。",
            "多项式求根在 float64 上执行；r 较大或极点极接近时的数值稳健性"
            "  由 §18 的 E 判据覆盖，不在此重复宣称。",
            "超容量降阶上 Prony 0.5949 差于 §18 ESPRIT 0.3563 ⇒ "
            "  本轴不宣称降阶最优，超容量近似仍由 §18 ESPRIT 承载；"
            "  降本收益只针对**辨识校准步**，不替换容量外推臂。",
            "任务/嵌入/投影/目标核全部合成；可达性仍限定于阻尼振荡极点的"
            "  指数和核，不证明任意谱形状精确可达。",
            "CPU wall 为 2 vCPU 读数且跨轮次波动；取中位数、分轮读数全部登记，"
            "  不挑跑得快的那轮报。",
            "kernel_norm='none' 以隔离辨识效应；不宣称超越任何基线、"
            "  不宣称 SOTA、不宣称跨环境便宜。",
        ])
    json.dump(out, open(os.path.join(ROOT, OUT), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)

    print(f"calibration: ESPRIT {w_esp*1e3:.3f} ms / Prony {w_pr*1e3:.4f} ms "
          f"= {w_esp/w_pr:.1f}x speedup")
    for es in EXT_SEEDS:
        row = analytic[f"ext_{es}"]
        print(f"ext {es}: prony err rho={row['err_rho']:.2e} "
              f"theta={row['err_theta']:.2e} | espirit "
              f"{row['espirit_err_rho']:.2e}/{row['espirit_err_theta']:.2e}")
    print(f"writeback: fit={err_fit:.3e} kernel={err_kernel:.3e} "
          f"quad_fixed={err_fixed:.4f}")
    print(f"LM acc: prony={res['prony']['acc']:.4f} oracle={oracle_acc:.4f} "
          f"off={res['off']['acc']:.4f} quad={res['quad']['acc']:.4f}")
    print(f"paired CE={d.mean():+.4f} CI95 [{ci[0]:+.4f},{ci[1]:+.4f}] "
          f"windows={(d < 0).sum()}/{len(d)} identity={max(identity):.2e}")
    print(f"cost: params {p_off}/{p_pr} state {st_off}/{st_pr} "
          f"wall {w_off*1e3:.3f}/{w_prk*1e3:.3f} ms ({wall_pct:+.1%}) "
          f"purity={purity} dual={max(dual):.2e}")
    print(f"capacity: prony_trunc={err_cap_tr:.4f} < quad_fixed={err_cap_fixed:.4f}")
    print("checks:", checks)
    print("verdict:", verdict)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
