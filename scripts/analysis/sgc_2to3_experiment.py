# -*- coding: utf-8 -*-
"""SGC 2→3 维卷积：白得能力窗口的数值实验（纯 NumPy fp64，可复现）。

对照的四个符号类（在正交 DCT 基下，depthwise 平移不变算子由符号 K 完全刻画）：
  A2      2 轴可加         K = f_t + f_h                     （2D 卷积/2 轴分解基线）
  A3      3 轴可加         K = f_t + f_h + f_w               （现有 SpectralConv3D）
  T1      秩-1 张量积      K = a ⊗ b ⊗ c                    （同参数预算的联合类）
  CP2     秩-2 CP          K = Σ_{r=1..2} λ_r a_r⊗b_r⊗c_r  （目标所在类）
  F       满联合 3D 卷积    K 任意

产出 sgc_2to3_results.json。
"""
from __future__ import annotations
import json, time
import numpy as np

RNG_SEED = 20260101


def dct_matrix(n: int) -> np.ndarray:
    """正交 DCT-II 矩阵，C @ C.T = I。"""
    j = np.arange(n, dtype=np.float64)[:, None]
    x = np.arange(n, dtype=np.float64)[None, :]
    C = np.cos(np.pi * (x + 0.5) * j / n)
    C *= np.sqrt(2.0 / n)
    C[0] *= 1.0 / np.sqrt(2.0)
    return C


def orthonormal_zero_mean_vectors(n: int, m: int, rng) -> np.ndarray:
    """在去掉常数方向(j=0)的低频子空间里取 m 个正交单位向量，按列返回。"""
    C = dct_matrix(n)
    Q = C[1:1 + m].T.copy()                  # (n, m) 已正交、零常数分量
    A = rng.normal(size=(m, m))
    Q, _ = np.linalg.qr(Q @ A)               # 随机正交旋转，仍在同子空间
    return Q


def additive_proj(K: np.ndarray, axes: tuple) -> np.ndarray:
    """ANOVA 主效应正交投影（A2 / A3 类的最佳逼近，闭式）。"""
    K = np.asarray(K)
    n3 = K.ndim
    means = []
    for a in range(n3):
        others = tuple(i for i in range(n3) if i != a)
        means.append(K.mean(axis=others))
    g = K.mean()
    out = np.zeros_like(K)
    cnt = 0
    for a in axes:
        shape = [1] * n3
        shape[a] = K.shape[a]
        out = out + means[a].reshape(shape)
        cnt += 1
    return out - (cnt - 1) * g


def best_rank1(K: np.ndarray, rng, restarts: int = 30, iters: int = 120):
    """ALS / 张量幂法求最佳秩-1 近似的解释能量 λ² 与相对误差。"""
    n = K.shape[0]
    best, bu, bv, bw = -1.0, None, None, None
    for _ in range(restarts):
        u = rng.normal(size=n); u /= np.linalg.norm(u)
        v = rng.normal(size=n); v /= np.linalg.norm(v)
        w = rng.normal(size=n); w /= np.linalg.norm(w)
        for _ in range(iters):
            u = np.einsum('ijk,j,k->i', K, v, w); nu = np.linalg.norm(u); u /= nu if nu > 1e-300 else 1.0
            v = np.einsum('ijk,i,k->j', K, u, w); nv = np.linalg.norm(v); v /= nv if nv > 1e-300 else 1.0
            w = np.einsum('ijk,i,j->k', K, u, v); nw = np.linalg.norm(w); w /= nw if nw > 1e-300 else 1.0
        lam = float(np.einsum('ijk,i,j,k->', K, u, v, w))
        if lam > best:
            best, bu, bv, bw = lam, u.copy(), v.copy(), w.copy()
    return best, (bu, bv, bw)


def cp2_fit(K: np.ndarray, rng, restarts: int = 8, iters: int = 300):
    """标准 CP-ALS（MTTKRP + 正规方程，含幅度），返回最佳相对误差。"""
    n = K.shape[0]
    best = np.inf
    for _ in range(restarts):
        U = rng.normal(size=(n, 2))
        V = rng.normal(size=(n, 2))
        W = rng.normal(size=(n, 2))
        for _ in range(iters):
            G = (V.T @ V) * (W.T @ W)
            U = np.einsum('ijk,jr,kr->ir', K, V, W) @ np.linalg.pinv(G)
            G = (U.T @ U) * (W.T @ W)
            V = np.einsum('ijk,ir,kr->jr', K, U, W) @ np.linalg.pinv(G)
            G = (U.T @ U) * (V.T @ V)
            W = np.einsum('ijk,ir,jr->kr', K, U, V) @ np.linalg.pinv(G)
        app = np.einsum('ir,jr,kr->ijk', U, V, W)
        err = np.linalg.norm(K - app) / np.linalg.norm(K)
        best = min(best, float(err))
    return best


def dct_axis_mul(y: np.ndarray, k: np.ndarray, axis: int, C: np.ndarray) -> np.ndarray:
    """沿某轴乘 DCT 域符号 k（正交基下的一维卷积），保持轴序不变。"""
    n = y.shape[axis]
    z = np.tensordot(C, y, axes=([1], [axis]))
    z = np.moveaxis(z, 0, axis)
    shape = [1, 1, 1]; shape[axis] = n
    z = z * k.reshape(shape)
    z = np.moveaxis(z, axis, 0)
    res = np.tensordot(C.T, z, axes=([1], [0]))
    return np.moveaxis(res, 0, axis)


def main():
    rng = np.random.default_rng(RNG_SEED)
    out = {"seed": RNG_SEED, "sections": {}}

    # ---------- 1. 严格性 / 白得量：ANOVA 与投影误差 ----------
    n, m = 12, 4
    A = orthonormal_zero_mean_vectors(n, m, rng)
    B = orthonormal_zero_mean_vectors(n, m, rng)
    Cc = orthonormal_zero_mean_vectors(n, m, rng)
    lam = np.array([0.6, 0.4])
    lam /= np.linalg.norm(lam)
    K = (lam[0] * np.einsum('i,j,k->ijk', A[:, 0], B[:, 0], Cc[:, 0])
         + lam[1] * np.einsum('i,j,k->ijk', A[:, 1], B[:, 1], Cc[:, 1]))
    Kn = np.linalg.norm(K)

    p2 = additive_proj(K, (0, 1))          # A2：t,h 两轴
    p3 = additive_proj(K, (0, 1, 2))       # A3：三轴
    err2 = float(np.linalg.norm(K - p2) / Kn)
    err3 = float(np.linalg.norm(K - p3) / Kn)
    # 混合差分：A3 上恒为 0，是"可加类 ⊊ 满联合类"的解析判别式
    D = K[1:, 1:, :] - K[:-1, 1:, :] - K[1:, :-1, :] + K[:-1, :-1, :]
    D3 = p3[1:, 1:, :] - p3[:-1, 1:, :] - p3[1:, :-1, :] + p3[:-1, :-1, :]
    # 第三轴主效应能量 = 2→3 白得的精确量（命题 2）
    Dw = np.linalg.norm(p3 - p2) ** 2

    l1, _ = best_rank1(K, rng)
    err_t1 = float(np.sqrt(max(Kn**2 - l1**2, 0.0)) / Kn)
    err_cp2 = cp2_fit(K, rng)
    analytic_t1 = float(np.sqrt(1.0 - lam[0]**2))   # 正交 CP 分解的最佳秩-1 误差闭式

    out["sections"]["expressivity"] = {
        "grid": [n, n, n],
        "target": "正交秩-2 张量积和，零主效应（纯交互 / 斜向联合依赖）",
        "lam": lam.tolist(),
        "norm_K2": float(Kn**2),
        "rel_err_A2": err2,
        "rel_err_A3": err3,
        "rel_err_T1": err_t1,
        "rel_err_T1_analytic": analytic_t1,
        "rel_err_CP2": err_cp2,
        "rank1_energy": float(l1**2),
        "best_rank1_energy_analytic": float(lam[0]**2),
        "mixed_diff_target": float(np.linalg.norm(D)),
        "mixed_diff_A3": float(np.linalg.norm(D3)),
        "gain_2to3_additive_squared": float(err2**2 - err3**2),
        "third_axis_main_effect_energy_squared": float(Dw / Kn**2),
        "params_A2": 2*n - 1,
        "params_A3": 3*n - 2,
        "params_T1": 3*n,
        "params_CP2": 6*n,
        "params_F": n**3,
    }

    # 多 seed 复核（5 seeds）
    multi = []
    for s in range(5):
        r = np.random.default_rng(RNG_SEED + 100 + s)
        A2 = orthonormal_zero_mean_vectors(n, m, r)
        B2 = orthonormal_zero_mean_vectors(n, m, r)
        C2 = orthonormal_zero_mean_vectors(n, m, r)
        K2 = (lam[0]*np.einsum('i,j,k->ijk', A2[:,0], B2[:,0], C2[:,0])
              + lam[1]*np.einsum('i,j,k->ijk', A2[:,1], B2[:,1], C2[:,1]))
        k2n = np.linalg.norm(K2)
        e3 = float(np.linalg.norm(K2 - additive_proj(K2, (0,1,2)))/k2n)
        l, _ = best_rank1(K2, r, restarts=10, iters=80)
        e1 = float(np.sqrt(max(k2n**2-l**2,0))/k2n)
        multi.append({"seed": RNG_SEED+100+s, "rel_err_A3": e3, "rel_err_T1": e1,
                      "analytic_T1": analytic_t1})
    out["sections"]["expressivity"]["multiseed"] = multi

    # ---------- 1b. 含主效应目标：2→3 可加类的白得量（命题 2 正结果） ----------
    p_w = orthonormal_zero_mean_vectors(n, 2, rng)[:, 0]
    beta = 0.7
    K_mix = K + beta * np.broadcast_to(p_w.reshape(1, 1, n), (n, n, n)).copy()
    kmn = np.linalg.norm(K_mix)
    e2 = float(np.linalg.norm(K_mix - additive_proj(K_mix, (0, 1))) / kmn)
    e3 = float(np.linalg.norm(K_mix - additive_proj(K_mix, (0, 1, 2))) / kmn)
    gain = e2**2 - e3**2
    analytic_gain = float((beta**2 * n**2) / kmn**2)
    out["sections"]["gain_additive"] = {
        "target": "秩-2 交互 + 仅 w 轴主效应 β·(1⊗1⊗p_w)",
        "beta": beta,
        "rel_err_A2": e2, "rel_err_A3": e3,
        "gain_squared": float(gain), "analytic_gain_squared": analytic_gain,
        "abs_gap": float(abs(gain - analytic_gain)),
        "note": "白得量 = 第三轴主效应能量 / ||K||²，闭式与实测一致"}

    # ---------- 2. 同预算频率覆盖窗口（计数定理） ----------
    cover = []
    for M in (8, 16, 32, 64):
        cover.append({"M_per_axis": M, "param_budget": 3*M,
                      "1d_distinguishable_freq": 3*M,
                      "3d_joint_triples": M**3,
                      "combination_gain": M**3/(3*M)})
    out["sections"]["frequency_cover"] = cover

    # ---------- 3. 复杂度实测（3D FFT，N=THW） ----------
    timing = []
    for nn in (8, 12, 16, 24, 32, 48):
        a = rng.normal(size=(nn, nn, nn))
        t0 = time.perf_counter()
        for _ in range(3):
            np.fft.fftn(a)
        dt = (time.perf_counter()-t0)/3
        timing.append({"n": nn, "N": nn**3, "fftn_seconds": float(dt),
                       "t_over_NlogN": float(dt / (nn**3 * np.log(nn**3)))})
    xs = np.log([t["N"] for t in timing]); ys = np.log([t["fftn_seconds"] for t in timing])
    slope = float(np.polyfit(xs, ys, 1)[0])
    out["sections"]["complexity"] = {"timings": timing, "loglog_slope_time_vs_N": slope,
        "note": "小数组常数/缓存主导，log-log 斜率非渐近判据；t/(N log N) 近似常数即与 1D O(L log L) 同阶"}

    # ---------- 4. 流式状态代价（边界面积下界） ----------
    states = []
    M_bases, D = 64, 1
    sgc_state = 2*M_bases*D*4                     # 1D 二阶 IIR：2M·D fp32
    for W in (8, 16, 32, 64):
        H = W; kt = kh = kw = 3
        buf = ((kt-1)*H*W + (kh-1)*W + (kw-1))*4   # 光栅序 3D 因果卷积最小缓冲(fp32)
        states.append({"W": W, "H": H, "sgc_1d_bytes": sgc_state,
                       "conv3d_causal_buffer_bytes": buf,
                       "ratio": buf/sgc_state})
    out["sections"]["streaming_state"] = {
        "formula": "buffer ≈ ((kt-1)·H·W + (kh-1)·W + (kw-1))·4B，随网格宽度增长",
        "rows": states}

    # ---------- 5. 可行性：张量积参数化 = 真 3D 卷积（频域逐轴等价） ----------
    C = dct_matrix(n)
    kt, kh, kw = A[:,0], B[:,0], Cc[:,0]          # DCT 系数向量
    Ks = np.einsum('i,j,k->ijk', kt, kh, kw)     # 符号张量（DCT 基对角）
    # 用 DCT 逐轴乘法实现可分离卷积，与直接符号乘法的参考逐位比较
    u = rng.normal(size=(n,n,n))
    Cu = np.einsum('ia,jb,kc,abc->ijk', C, C, C, u)
    y_ref = np.einsum('ia,jb,kc,ijk->abc', C, C, C, Cu*Ks)
    y_sep = u.copy()
    for axis, k in enumerate((kt, kh, kw)):
        y_sep = dct_axis_mul(y_sep, k, axis, C)
    eq = float(np.linalg.norm(y_sep-y_ref)/(np.linalg.norm(y_ref)+1e-300))
    out["sections"]["feasibility"] = {
        "separable_impl_vs_full_3d_symbol_rel_err": eq,
        "pass": bool(eq < 1e-10),
        "note": "秩-1/CP 张量积符号可由逐轴一维 IIR/FFT 精确实现，无近似"}

    with open(__import__('pathlib').Path(__file__).resolve().parents[2] / 'artifacts' / 'sgc_2to3_results.json','w',encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out["sections"]["expressivity"], ensure_ascii=False, indent=2))
    print('--- complexity slope', slope, '| feasibility rel err', eq)
    print('saved artifacts/sgc_2to3_results.json')


if __name__ == '__main__':
    main()
