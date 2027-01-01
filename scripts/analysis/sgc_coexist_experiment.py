# -*- coding: utf-8 -*-
"""SimplCore 共存路线数值台：1D 文本 SGC(LLM) ⊕ 视觉段 CP-R 多维卷积。

纯 NumPy fp64，seed=20260102。对应报告《SGC共存路线_形式化证明与实验报告.md》。

数值口径与仓库契约对齐：
  文本域  : simplcore/core/arch/sgc.py::SpectralGlobalConv（1D 因果，FFT/IIR 对偶，2M 状态）
  视觉域  : simplcore/mm/bidir.py::SpectralConv3D（(B,T*H*W,D) + grid=(T,H,W)）
  段隔离  : simplcore/mm/mot.py::SGCMoT + bidir.py::SegmentBidirectionalConv
  纯度    : simplcore/mm/purity.py::audit_purity（类名/参数名 hints）
"""
from __future__ import annotations
import json
import numpy as np

SEED = 20260102


# ---------------------------------------------------------------- 文本域：1D 因果谱卷积
def text_kernel(M: int, L: int, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """K[tau] = Σ_m c_m ρ_m^tau sin((tau+1)θ_m)；返回 (K, rho, theta)。"""
    rho = np.exp(-np.linspace(0.05, 1.2, M))              # (0,1)
    theta = np.linspace(0.3, np.pi - 0.3, M)
    c = rng.normal(0, 0.5 / M, size=M)
    tau = np.arange(L)[None, :]
    psi = rho[:, None] ** tau * np.sin((tau + 1.0) * theta[:, None])
    return (c @ psi), rho, theta


def text_fft(u: np.ndarray, K: np.ndarray) -> np.ndarray:
    L = len(u); N = 2 * L
    cX = np.fft.rfft(u, n=N)
    cK = np.fft.rfft(K, n=N)
    return np.fft.irfft(cX * cK, n=N)[:L]


def text_iir(u: np.ndarray, K: np.ndarray, rho: np.ndarray,
             theta: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, int]:
    """二阶 IIR 递推：y_m[t]=a_m y_m[t-1]+b_m y_m[t-2]+c_m u[t]；状态 2M。"""
    L = len(u); M = len(rho)
    a = 2 * rho * np.cos(theta)
    b = -(rho ** 2)
    y1 = np.zeros(M); y2 = np.zeros(M)
    out = np.empty(L)
    for t in range(L):
        y = a * y1 + b * y2 + np.sin(theta) * u[t]
        out[t] = c @ y
        y2, y1 = y1, y
    return out, 2 * M


def text_full(x_txt: np.ndarray, K: np.ndarray) -> np.ndarray:
    """完整的 SpectralGlobalConv 简化版：residual + 谱长程 + 瞬时项（feed=1）。"""
    return x_txt + text_fft(x_txt, K) + x_txt


# ---------------------------------------------------------------- 视觉域：3D lag 域卷积
def lag3d_conv(u: np.ndarray, K: np.ndarray) -> np.ndarray:
    """显式 lag 域线性卷积（零越界）。u:(T,H,W)；K:(2T-1,2H-1,2W-1)，原点居中。"""
    T, H, W = u.shape
    o = (T - 1, H - 1, W - 1)
    out = np.zeros_like(u)
    idx = np.argwhere(np.abs(K) > 0)
    for i, j, k in idx:
        lt, lh, lw = i - o[0], j - o[1], k - o[2]
        v = K[i, j, k]
        for t in range(T):
            tt = t - lt
            if tt < 0 or tt >= T: continue
            for h in range(H):
                hh = h - lh
                if hh < 0 or hh >= H: continue
                for w in range(W):
                    ww = w - lw
                    if ww < 0 or ww >= W: continue
                    out[t, h, w] += v * u[tt, hh, ww]
    return out


def seplag_axis(u: np.ndarray, k: np.ndarray, axis: int) -> np.ndarray:
    """沿单轴做一维 lag 卷积（k 原点居中），用于 CP-R 可分离实现验证。"""
    n = u.shape[axis]
    o = n - 1
    uu = np.moveaxis(u, axis, 0)
    out = np.zeros_like(uu)
    oo = np.zeros_like(uu)
    for i in np.nonzero(np.abs(k) > 0)[0]:
        lag = i - o
        s = slice(max(0, -lag), min(n, n - lag))
        d = slice(max(0, lag), min(n, n + lag))
        oo[d] += k[i] * uu[s]
    return np.moveaxis(oo, 0, axis)


def cp_kernel(factors: list[np.ndarray], lam: np.ndarray) -> np.ndarray:
    """Σ_r λ_r k_t,r ⊗ k_h,r ⊗ k_w,r（各因子为 1D lag 向量，长度 2n-1）。"""
    K = np.zeros(tuple(len(f) for f in factors[0]))
    for r, l in enumerate(lam):
        kt, kh, kw = factors[r]
        K += l * kt[:, None, None] * kh[None, :, None] * kw[None, None, :]
    return K


def additive_kernel(vs: list[np.ndarray]) -> np.ndarray:
    """三轴可加：k_t⊗δ⊗δ + δ⊗k_h⊗δ + δ⊗δ⊗k_w（SpectralConv3D 的 lag 域形态）。"""
    K = np.zeros(tuple(len(v) for v in vs))
    for a, v in enumerate(vs):
        sh = [1, 1, 1]; sh[a] = len(v)
        K += v.reshape(sh)
    return K


def additive_proj(K: np.ndarray) -> np.ndarray:
    """ANOVA 主效应正交投影（A3 类的最佳逼近）。"""
    return additive_kernel([K.mean(axis=(1, 2)),
                             K.mean(axis=(0, 2)),
                             K.mean(axis=(0, 1))]) - 2 * K.mean()


def resample_factor(v: np.ndarray, L: int) -> np.ndarray:
    """把 1D lag 因子线性插值到长度 L（核按段长物化的数值台口径）。"""
    xp = np.linspace(-1.0, 1.0, len(v))
    xq = np.linspace(-1.0, 1.0, L)
    return np.interp(xq, xp, v)


def causalize_t(factors: list[np.ndarray], n: int) -> list[np.ndarray]:
    """把 t 轴因子的负 lag 置 0（行波/rollout 语义：时间轴因果、空间轴双向）。"""
    out = []
    for kt, kh, kw in factors:
        k = kt.copy(); k[:n - 1] = 0.0
        out.append((k, kh, kw))
    return out


# ---------------------------------------------------------------- 共存块
def coexist_block(x: np.ndarray, Lt: int, K_txt: np.ndarray,
                  K_vis: np.ndarray, grid: tuple[int, int, int]) -> np.ndarray:
    """单流 [文本段 | 视觉段]，按段掩码分块作用：文本 1D 因果 ⊕ 视觉 3D。"""
    T, H, W = grid
    txt = x[:Lt]
    vis = x[Lt:].reshape(grid)
    y_txt = text_full(txt, K_txt)
    y_vis = vis + lag3d_conv(vis, K_vis)          # 视觉段双向（含 CP-R 联合项）
    return np.concatenate([y_txt, y_vis.ravel()])


def audit_purity_sim(param_names: list[str], class_names: list[str]) -> dict:
    """复刻 simplcore/mm/purity.py 的 hints 判据。"""
    ch = ("multiheadattention", "attention", "selfattention",
          "crossattention", "flashattention")
    ph = ("q_proj", "k_proj", "v_proj", "o_proj", "qkv",
          "to_q", "to_k", "to_v", "to_out", "attn.")
    v = [f"module {c}" for c in class_names if any(h in c.lower() for h in ch)]
    v += [f"param {p}" for p in param_names if any(h in p.lower() for h in ph)]
    return {"pure": not v, "violations": v}


def main():
    rng = np.random.default_rng(SEED)
    out = {"seed": SEED, "sections": {}}

    # ---------- 1. 文本域本性：FFT/IIR 对偶、严格因果、O(1) 状态 ----------
    Lt, M = 24, 16
    K_txt, rho, theta = text_kernel(M, Lt, rng)
    c = rng.normal(0, 0.5 / M, size=M)
    # 用同一组 c 重建核（text_kernel 内部自己抽了 c，这里显式覆盖）
    tau = np.arange(Lt)[None, :]
    psi = rho[:, None] ** tau * np.sin((tau + 1.0) * theta[:, None])
    K_txt = c @ psi
    xt = rng.normal(size=Lt)
    y_fft, state = text_iir(xt, K_txt, rho, theta, c)
    y_ref = text_fft(xt, K_txt)
    dual = float(np.linalg.norm(y_fft - y_ref) / (np.linalg.norm(y_ref) + 1e-300))
    # 因果性：扰动未来不改过去
    xt2 = xt.copy(); xt2[Lt // 2:] += 3.0
    y_causal, _ = text_iir(xt2, K_txt, rho, theta, c)
    past_diff = float(np.linalg.norm(y_causal[:Lt // 2] - y_fft[:Lt // 2]))
    # 状态与 L 无关：换长度重跑，状态计数相同
    _, state2 = text_iir(rng.normal(size=Lt * 3), K_txt, rho, theta, c)
    out["sections"]["text_domain"] = {
        "L": Lt, "M": M, "fft_iir_dual_rel_err": dual,
        "causal_past_diff_after_future_perturb": past_diff,
        "iir_state_floats": state, "iir_state_floats_at_3L": state2,
        "state_constant": bool(state == state2),
        "note": "主干 SpectralGlobalConv 本性：2M 状态、严格因果、FFT/IIR 对偶"}

    # ---------- 2. 视觉域：CP-R 联合核 vs 可加类（斜向依赖） ----------
    grid = (6, 6, 6); n = 6
    base = n - 1
    rng2 = np.random.default_rng(SEED + 7)
    # 两组成对正交的 lag 因子（近单位向量，去常数分量）
    def unit_lag():
        v = rng2.normal(size=2 * n - 1)
        v[base] = 0.0
        v /= np.linalg.norm(v)
        return v

    def ortho_pair():
        """两行严格正交、零常数(lag0)分量的 lag 因子（对齐正交 CP 分解前提）。"""
        v1 = unit_lag()
        v2 = rng2.normal(size=2 * n - 1); v2[base] = 0.0
        v2 -= (v1 @ v2) * v1
        v2 /= np.linalg.norm(v2)
        return np.stack([v1, v2])
    ft, fh, fw = ortho_pair(), ortho_pair(), ortho_pair()
    lam = np.array([0.6, 0.4]); lam /= np.linalg.norm(lam)
    fac = [(ft[0], fh[0], fw[0]), (ft[1], fh[1], fw[1])]
    K_star = cp_kernel(fac, lam)                 # 目标：秩-2 纯交互（斜向联合）
    kn = np.linalg.norm(K_star)
    err_A3 = float(np.linalg.norm(K_star - additive_proj(K_star)) / kn)
    # 秩-1 张量积最佳逼近（用第一个 CP 因子，λ_max 达到等号，见报告 P3）
    K_r1 = cp_kernel([fac[0]], np.array([lam[0]]))
    err_T1 = float(np.linalg.norm(K_star - K_r1) / kn)
    err_T1_analytic = float(np.sqrt(1 - lam[0] ** 2))
    # CP-2 精确拟合（构造已给出，验证可达）
    err_CP2 = float(np.linalg.norm(K_star - cp_kernel(fac, lam)) / kn)
    # P6：可分离逐轴实现 == 直接 3D lag 卷积
    u_vis = rng2.normal(size=grid)
    y_ref = lag3d_conv(u_vis, K_star)
    y_sep = np.zeros_like(u_vis)
    for r, l in enumerate(lam):
        kk = u_vis.copy()
        for a, k in enumerate(fac[r]):
            kk = seplag_axis(kk, k, a)
        y_sep += l * kk
    sep_err = float(np.linalg.norm(y_sep - y_ref) / (np.linalg.norm(y_ref) + 1e-300))
    out["sections"]["vision_domain"] = {
        "grid": list(grid), "target": "秩-2 CP 纯交互（斜向联合依赖）",
        "lam": lam.tolist(), "norm_K": float(kn),
        "rel_err_A3_additive": err_A3,
        "rel_err_T1_rank1": err_T1, "rel_err_T1_analytic": err_T1_analytic,
        "rel_err_CP2_exact": err_CP2,
        "separable_impl_rel_err": sep_err,
        "mixed_diff_target": float(np.linalg.norm(
            K_star[1:, 1:, :] - K_star[:-1, 1:, :] - K_star[1:, :-1, :] + K_star[:-1, :-1, :])),
        "mixed_diff_A3": float(np.linalg.norm(
            additive_proj(K_star)[1:, 1:, :] - additive_proj(K_star)[:-1, 1:, :]
            - additive_proj(K_star)[1:, :-1, :] + additive_proj(K_star)[:-1, :-1, :]))}

    # ---------- 3. 段隔离（共存路线核心：无回流泄漏） ----------
    # 视觉核取「可加 + CP-R 联合」，即落地推荐形态
    add_vs = [unit_lag(), unit_lag(), unit_lag()]
    K_vis = additive_kernel(add_vs) + 0.5 * K_star
    x = np.concatenate([xt, u_vis.ravel()])
    y0 = coexist_block(x, Lt, K_txt, K_vis, grid)
    # (a) 扰动视觉段全部 token → 文本段输出不变
    x2 = x.copy(); x2[Lt:] += 2.0
    y_a = coexist_block(x2, Lt, K_txt, K_vis, grid)
    leak_vis_to_txt = float(np.linalg.norm(y_a[:Lt] - y0[:Lt]))
    # (b) 扰动文本段全部 token → 视觉段输出不变
    x3 = x.copy(); x3[:Lt] += 2.0
    y_b = coexist_block(x3, Lt, K_txt, K_vis, grid)
    leak_txt_to_vis = float(np.linalg.norm(y_b[Lt:] - y0[Lt:]))
    # (c) 视觉段内部双向：改末尾影响开头（应 >0，这是设计而非 bug）
    x4 = x.copy(); x4[-1] += 2.0
    y_c = coexist_block(x4, Lt, K_txt, K_vis, grid)
    vis_bidir = float(np.linalg.norm(y_c[Lt:Lt + 1] - y0[Lt:Lt + 1]))
    # (d) 文本段严格因果：只扰动文本段未来半段，过去半段应逐位不变
    x6 = x.copy(); x6[Lt // 2:Lt] += 2.0
    y_e = coexist_block(x6, Lt, K_txt, K_vis, grid)
    txt_past_diff = float(np.linalg.norm(y_e[:Lt // 2] - y0[:Lt // 2]))
    # (e) 换视觉网格尺寸，文本段输出逐位不变（状态账分域）
    grid2 = (4, 8, 8)
    # 核按段长物化（bidir.py::SegmentBidirectionalConv 既有纪律）：同一组因子插值到新轴长
    v2 = [resample_factor(v, 2 * a - 1) for v, a in zip(add_vs, grid2)]
    fac2 = [(resample_factor(ft[r], 2 * grid2[0] - 1),
             resample_factor(fh[r], 2 * grid2[1] - 1),
             resample_factor(fw[r], 2 * grid2[2] - 1)) for r in range(2)]
    K_vis2 = additive_kernel(v2) + 0.5 * cp_kernel(fac2, lam)
    uv2 = rng2.normal(size=(4 * 8 * 8,))
    x5 = np.concatenate([xt, uv2])
    y_d = coexist_block(x5, Lt, K_txt, K_vis2, grid2)
    txt_invariance = float(np.linalg.norm(y_d[:Lt] - y0[:Lt]))
    out["sections"]["segment_isolation"] = {
        "leak_vis_to_txt": leak_vis_to_txt,
        "leak_txt_to_vis": leak_txt_to_vis,
        "vis_segment_bidirectional_response": vis_bidir,
        "text_segment_causal_past_diff": txt_past_diff,
        "text_output_invariance_when_grid_changes": txt_invariance,
        "grid_changed_to": list(grid2),
        "pass": bool(leak_vis_to_txt < 1e-12 and leak_txt_to_vis < 1e-12
                     and vis_bidir > 0 and txt_past_diff < 1e-12
                     and txt_invariance < 1e-12)}

    # ---------- 4. 时间轴因果 vs 全双向（omni 行波/rollout 边界） ----------
    fac_causal = causalize_t(fac, n)
    K_causal = cp_kernel(fac_causal, lam)
    u1 = u_vis.copy(); u1[-1, :, :] += 3.0        # 扰动最后一帧
    leak_bidir = float(np.linalg.norm(
        (lag3d_conv(u1, K_star) - lag3d_conv(u_vis, K_star))[:-1]))
    leak_causal = float(np.linalg.norm(
        (lag3d_conv(u1, K_causal) - lag3d_conv(u_vis, K_causal))[:-1]))
    out["sections"]["temporal_causality"] = {
        "full_bidirectional_CPR_past_frames_leak": leak_bidir,
        "t_causal_CPR_past_frames_leak": leak_causal,
        "note": "SGCWorldModel 行波/rollout 要求 t 轴因果；全双向 CP-R 会泄漏未来帧"}

    # ---------- 5. 状态账分域 ----------
    rows = []
    for W in (8, 16, 32, 64):
        H = W
        buf = ((3 - 1) * H * W + (3 - 1) * W + (3 - 1)) * 4
        rows.append({"W": W, "text_iir_bytes_fp32": 2 * M * 4,
                     "vision_buffer_bytes": buf,
                     "total_bytes": 2 * M * 4 + buf,
                     "text_part_constant": True})
    out["sections"]["state_ledger"] = {
        "formula": "文本 2M·D·4B 恒定；视觉 ((kt-1)HW+(kh-1)W+(kw-1))·4B",
        "rows": rows}

    # ---------- 6. 纯度审计（模拟 mm/purity.py） ----------
    cp_params = ["cp_lambda", "cp_factors_t", "cp_factors_h", "cp_factors_w",
                 "axes.0.coef", "axes.1.coef", "axes.2.coef",
                 "in_proj.weight", "out_proj.weight", "feed", "out_scale"]
    cp_classes = ["CPJointSpectralConv3D", "SpectralConv3D", "SwiGLU", "RMSNorm"]
    audit = audit_purity_sim(cp_params, cp_classes)
    neg = audit_purity_sim(cp_params + ["q_proj.weight"], cp_classes + ["MultiheadAttention"])
    out["sections"]["purity"] = {"new_component": audit,
        "negative_control": neg, "negative_control_detects": bool(not neg["pure"])}

    # ---------- 7. 契约与替换面（静态扫描本地仓库） ----------
    import os, re
    root = '/data/workspace/SimplCore/simplcore/mm'
    callers = []
    for dp, dn, fn in os.walk(root):
        if 'tests' in dp: continue
        for f in fn:
            if not f.endswith('.py'): continue
            p = os.path.join(dp, f)
            s = open(p, encoding='utf-8', errors='ignore').read()
            for m in re.finditer(r'SpectralConv3D\(', s):
                ln = s[:m.start()].count('\n') + 1
                callers.append({"file": p.replace(root + '/', ''), "line": ln})
    out["sections"]["contract"] = {
        "signature": "mixer(x:(B,T*H*W,D), grid:(T,H,W)) -> (B,T*H*W,D)",
        "SpectralConv3D_call_sites": callers,
        "n_call_sites": len(callers),
        "note": "替换面只落在 mm 包；主干 registry/_build_sgc 不在扫描结果内"}

    with open('/data/workspace/sgc_coexist_results.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    for k, v in out["sections"].items():
        if k in ("contract", "state_ledger"): continue
        print('---', k)
        print(json.dumps(v, ensure_ascii=False, indent=1)[:1400])
    print('saved artifacts/sgc_coexist_results.json')


if __name__ == '__main__':
    main()
