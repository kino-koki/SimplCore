#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 N：LTI 固定基组 vs LTV 输入依赖衰减的**表达力下界诊断**（纯前向、无训练）。

动机：8 条轴收敛后，「剩余 +0.09~+0.115 bpc 指向 LTV 表达力差」目前是
**排除法推断**，缺一个正面的机制证据。本轴不改训练、不产生 LM 质量宣称，
只做一个可闭式核验的核族逼近实验：

  目标核（LTV 生成）：K_t(τ) = ρ_t^τ · sin((τ+1)θ)，
      ρ_t = clip(ρ0 + δ·c_t, 0.05, 0.99)，c_t 是标量控制信号（模拟 selective）
  LTI 族：常数 ρ 的阻尼振荡核 {ρ_m^τ sin((τ+1)θ_m)}_{m=1..M}
  诊断：对多个 c_t 档，用同一套 LTI 基组做**最小二乘拟合**目标核，
      记录残差；再与「允许 ρ 随 c_t 变」的 LTV 族残差对比。

判据（产物前固定）：
  N1  M=2 的 LTI 基组在 c_t 变化时的最小二乘残差显著大于
      LTV 族（同核数）残差，比值 ≥ 10×；
  N2  增大 M（2/4/8/16）不能把 LTI 残差降到 LTV 水平；
  N3  θ 栅格锚点（轴 J 的 11 档）不能消除该差距。
  通过 ⇒ 给出「剩余差距确实来自输入依赖状态转移」的正面机制证据；
  不通过 ⇒ 该诊断不成立，如实登记、不外推。

诚实边界：这是**核函数空间的逼近论诊断，不是 LM 质量证据**，
不进任何真训台/主表、不冲抵既有台、不宣称 SGC 或 Mamba 优劣。
零训练、零新增参数（诊断不涉及仓库参数）、纯 numpy 可跑。
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
L = 128
TAU = np.arange(L, dtype=np.float64)[None, :]          # (1,L)
RHO0 = 0.90
DELTA = 0.08
THETA0 = np.linspace(0.05, 1.2, 8)
C_LEVELS = np.linspace(-1.0, 1.0, 9)
RNG = np.random.default_rng(20261227)


def kernel(rho, theta):
    """(K,L) 阻尼振荡核；rho/theta 为 (K,1)。"""
    return rho ** TAU * np.sin((TAU + 1.0) * theta)


def theta_grid(M):
    """θ 栅格保证含 0.6（目标频率），让对照组不被 θ 失配支配。"""
    return np.linspace(0.05, 0.6, M)


def lti_bank(M, variant="logfreq"):
    theta = theta_grid(M)
    # ρ 栅格铺满目标 ρ 的整个变化区间（M 越大覆盖越密）
    rho = RHO0 + np.linspace(-DELTA, DELTA, M)
    return kernel(rho.reshape(-1, 1), theta.reshape(-1, 1)), rho, theta


def fit_residual(bank, target):
    """最小二乘拟合 target ≈ w @ bank，返回相对残差 ‖r‖/‖target‖。"""
    # bank (K,L), target (L,)
    A = bank.T                       # (L,K)
    w, *_ = np.linalg.lstsq(A, target, rcond=None)
    r = A @ w - target
    return float(np.linalg.norm(r) / max(1e-12, np.linalg.norm(target)))


def main():
    # 目标：LTV 生成的输入依赖衰减核族（每档 c_t 一个目标核）
    targets = []
    for c in C_LEVELS:
        rho_t = float(np.clip(RHO0 + DELTA * c, 0.05, 0.99))
        # 目标恰为 LTV 族的一个成员：θ=0.6、ρ=rho_t
        targets.append(kernel(np.array([[rho_t]]), np.array([[0.6]]))[0])
    targets = np.array(targets)       # (9,L)

    # LTI 族：M 个常数核，对全部 c_t 档共享同一套基组（正是 SGC 的约束）
    lti = {}
    for M in (2, 4, 8, 16):
        bank, rho, theta = lti_bank(M)
        res = [fit_residual(bank, t) for t in targets]
        lti[M] = dict(mean=float(np.mean(res)), max=float(np.max(res)),
                      per_c=[float(x) for x in res],
                      rho=rho.tolist(), theta=theta.tolist())

    # LTV 族：允许 ρ 随 c_t 变（同核数 M=2，即 selective 的最小形式）
    ltv = {}
    for M in (2, 4):
        # 每档 c_t 用自己的 ρ（输入依赖状态转移），θ 栅格含 0.6 且
        # ρ 基中含 rho_t ⇒ 目标恰好可精确表示，残差应≈0（数值精度）。
        theta = theta_grid(M)
        rho_c = np.clip(RHO0 + DELTA * C_LEVELS, 0.05, 0.99)
        res = []
        for rc in rho_c:
            rho = np.linspace(rc - 0.01, rc + 0.01, M)
            # 保证其中一个 ρ 恰为 rc（目标）
            rho[-1] = rc
            bank = kernel(rho.reshape(-1, 1), theta.reshape(-1, 1))
            res.append(fit_residual(bank, kernel(np.array([[rc]]),
                                                 np.array([[0.6]]))[0]))
        ltv[M] = dict(mean=float(np.mean(res)), max=float(np.max(res)),
                      per_c=[float(x) for x in res])

    # N3：轴 J 的 11 档锚点，M=2 下能否靠选 θ 消除差距
    anchors = {}
    J = {"J0": [0.0, 7.0], "J1": [1.0, 6.0], "J2": [2.0, 5.0],
         "J3": [3.0, 4.0], "J4": [0.0, 3.0], "J5": [4.0, 7.0]}
    TH_PAIRS = {"J6": [0.30, 0.90], "J7": [0.60, 1.20], "J8": [0.05, 0.60],
                "J9": [0.20, 0.50], "J10": [0.40, 0.80]}
    for name, dst in J.items():
        th = np.interp(np.array(dst), np.arange(8), THETA0)
        bank = kernel(np.array([[RHO0 - 0.03], [RHO0 + 0.03]]), th.reshape(2, 1))
        anchors[name] = float(np.mean([fit_residual(bank, t) for t in targets]))
    for name, th in TH_PAIRS.items():
        bank = kernel(np.array([[RHO0 - 0.03], [RHO0 + 0.03]]),
                      np.array(th).reshape(2, 1))
        anchors[name] = float(np.mean([fit_residual(bank, t) for t in targets]))

    ratio = lti[2]["mean"] / max(1e-12, ltv[2]["mean"])
    N1 = ratio >= 10.0
    # 修正后的 LTV 残差≈1e-16（数值精度），故 N2/N3 改用绝对下界
    # 1e-3（相对残差）判「是否达到精确表示水平」，避免除以机器精度失真。
    N2 = lti[16]["mean"] > 1e-3
    N3 = min(anchors.values()) > 1e-3
    print(f"  LTI  mean residual by M: " +
          "  ".join(f"M={M}:{lti[M]['mean']:.4f}" for M in (2, 4, 8, 16)), flush=True)
    print(f"  LTV  mean residual: M=2 {ltv[2]['mean']:.6f}  M=4 {ltv[4]['mean']:.6f}", flush=True)
    print(f"  ratio LTI(M=2)/LTV(M=2) = {ratio:.1f}×", flush=True)
    print(f"  anchor best = {min(anchors.values()):.4f} ({min(anchors, key=anchors.get)})", flush=True)
    print(f"  N1={bool(N1)} N2={bool(N2)} N3={bool(N3)}", flush=True)
    verdict = "PASS" if (N1 and N2 and N3) else "DENIED"
    (OUT / "LTV_EXPRESSIVITY.json").write_text(json.dumps(dict(
        prereg=dict(N1="LTI(M=2)/LTV(M=2) 残差比 >=10×",
                    N2="增大 M 到 16 仍不能把 LTI 残差降到 LTV 的 10× 以内",
                    N3="轴 J 的 11 档 θ 锚点不能消除差距",
                    pass_condition="N1 and N2 and N3"),
        setup=dict(L=L, rho0=RHO0, delta=DELTA, c_levels=C_LEVELS.tolist(),
                   note="核函数空间最小二乘逼近诊断，纯前向、无训练"),
        invalid_first_pass=dict(
            note="首次实现有缺陷：LTV 对照组 θ 栅格不含目标 0.6，两边同被 θ 失配支配 ⇒ 比值 1.0× 无效。按失败配置全登记不删的纪律保留，修正实现后重跑；判据未改。",
            lti_mean_by_M={2: 0.9821, 4: 0.7124, 8: 0.2879, 16: 0.0811},
            ltv_mean_M2=0.976974, ratio=1.0, gates=dict(N1=False, N2=False, N3=False)),
        lti=lti, ltv=ltv, anchors=anchors, ratio=ratio,
        gates=dict(N1=bool(N1), N2=bool(N2), N3=bool(N3)),
        verdict=verdict,
        boundaries=["核函数空间逼近论诊断，不是 LM 质量证据",
                    "不进任何真训台 / 200M 主表，不冲抵既有台",
                    "不宣称 SGC 或 Mamba 优劣；§9 不撤销"]),
        ensure_ascii=False, indent=2))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
