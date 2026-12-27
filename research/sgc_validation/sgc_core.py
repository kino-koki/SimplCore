"""
SGC 数学内核的最小可复现实现（纯 numpy / fp32 为主）。

内核契约（与 SimplCore README 一致，任何改进不得破坏）：
  * 核 = M 个阻尼振荡基（复极点 p_m = rho_m * exp(i*theta_m), rho<1）
        张成的因果 LTI 卷积；状态转移不含输入依赖 => 无 LTV / 无 selective SSM。
  * 训练/整段前向 = FFT 频域点乘；推理 = 二阶 IIR（复状态 = 2*M*D 个实数）。
  * 常驻状态 2*M*D，与 L 无关；无 QKV / 无 softmax 成对打分 / 无 KV cache /
    无 RoPE / 无位置表。
  * 内容门控只调制输入幅度，不改状态转移。

本文件另含 4 个"保持内核 + 便宜"的改进：
  I1 分层极点 + 解析 L2 归一化（固定 rho/theta，不加参数不加状态）
  I2 解析极点半径上界（rho <= exp(-1/L_ref)），把 FFT/IIR 对偶误差压到长 L
  I3 块式谱态自由衰减（Block-FFT + 解析尾项），严格等价，降 Python 循环 B 倍
  I4 低秩输入门控（rank r << D），内容依赖但状态转移仍 LTI
"""
from __future__ import annotations
import numpy as np

F32 = np.float32
C64 = np.complex64


# ---------------------------------------------------------------- 极点参数化
def make_poles(M: int, mode: str = "layered", L_ref: int = 4096,
               seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """返回 (rho, theta)，均为 float32、长度 M。rho 严格 < 1。"""
    rng = np.random.default_rng(seed)
    if mode == "random":
        rho = rng.uniform(0.50, 0.995, M).astype(F32)
        theta = rng.uniform(0.0, np.pi, M).astype(F32)
    elif mode == "layered":
        # I1: tau 对数分层 (快->慢), theta 均匀铺满 [0, pi]
        n_tau = int(np.sqrt(M))
        n_th = int(np.ceil(M / n_tau))
        tau = np.geomspace(2.0, float(L_ref), n_tau)
        th = np.linspace(0.0, np.pi, n_th, endpoint=False) + np.pi / (2 * n_th)
        TAU, TH = np.meshgrid(tau, th, indexing="ij")
        rho = np.exp(-1.0 / TAU).ravel()[:M].astype(F32)
        theta = TH.ravel()[:M].astype(F32)
    elif mode == "layered_i2":
        # I1 + I2: 解析半径上界，避免 rho -> 1 时长 L 递推漂移
        n_tau = int(np.sqrt(M))
        n_th = int(np.ceil(M / n_tau))
        tau = np.geomspace(2.0, float(L_ref), n_tau)
        th = np.linspace(0.0, np.pi, n_th, endpoint=False) + np.pi / (2 * n_th)
        TAU, TH = np.meshgrid(tau, th, indexing="ij")
        rho = np.exp(-1.0 / TAU).ravel()[:M].astype(F32)
        # I2: 解析半径上界 rho <= exp(-1/L_cap)，最慢基记忆时间常数不超过 L_cap。
        # 常数、无学习、无门控；仅用于抑制 rho->1 时 float32 递推误差随 L 累积。
        L_cap = max(2.0, L_ref / 4.0)
        rho = np.minimum(rho, np.float32(np.exp(-1.0 / L_cap))).astype(F32)
        theta = TH.ravel()[:M].astype(F32)
    else:
        raise ValueError(mode)
    assert np.all(rho < 1.0) and np.all(rho >= 0)
    return rho, theta


def analytic_energy(rho: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """解析计算 sum_{l>=0} (rho^l cos(theta l))^2，用于 I1 的 analytic_l2 归一化。

    cos^2 = (1+cos(2 theta l))/2;  sum rho^{2l} e^{i 2 theta l} = 1/(1-rho^2 e^{i2theta})
    """
    r = rho.astype(np.float64) ** 2
    return (0.5 * (1.0 / (1.0 - r) +
                   np.real(1.0 / (1.0 - r * np.exp(2j * theta.astype(np.float64)))))).astype(F32)


def kernel(rho, theta, a, L):
    """k[l, d] = sum_m a[m,d] rho_m^l cos(theta_m l)，a: (M,D) 实数读出系数。"""
    l = np.arange(L, dtype=np.float64)
    # (L, M)
    damp = np.exp(l[:, None] * np.log(rho.astype(np.float64))[None, :])
    phase = np.cos(l[:, None] * theta.astype(np.float64)[None, :])
    return (damp * phase).astype(F32) @ a.astype(F32)     # (L, D)


def kernel_recursive(rho, theta, a, L):
    """I2': 用与 IIR 状态递推同构的 complex64 累乘生成核。

    k[l,d] = Re(sum_m a[m,d] p_m^l)，p^l 由 z <- z*p 逐步累乘得到，
    与 iir_stepwise 的 s <- p*s + x 使用完全相同的浮点路径。
    这不改变算子、不增加状态/参数、不损失慢基记忆，只是让
    "FFT 视图的核"与"IIR 视图的核"数值表示对齐。
    """
    p = (rho.astype(C64) * np.exp(1j * theta.astype(np.float64))).astype(C64)
    z = np.ones((len(rho),), dtype=C64)
    out = np.empty((L, a.shape[1]), dtype=F32)
    for l in range(L):
        out[l] = np.real((a * z[:, None]).sum(axis=0))
        z = z * p
    return out


def normalize_a(a, rho, theta, enabled=True):
    """I1: 每基解析 L2 归一化，令注入幅度与 L 无关。"""
    if not enabled:
        return a
    return (a / np.sqrt(analytic_energy(rho, theta))[:, None]).astype(F32)


# ---------------------------------------------------------------- 三种等价前向
def fft_forward(x, rho, theta, a, L=None, dtype=F32, kernel_mode="recursive"):
    """整段训练视图：FFT 频域点乘。x: (L,D) -> (L,D)

    kernel_mode='recursive' 用 I2' 同构核（默认）；'analytic' 用闭式核作对照。
    """
    x = np.asarray(x, dtype=dtype)
    L = x.shape[0] if L is None else L
    k = kernel_recursive(rho, theta, a, L) if kernel_mode == "recursive" \
        else kernel(rho, theta, a, L)
    n = 2 * L
    X = np.fft.rfft(x, n=n, axis=0)
    K = np.fft.rfft(k, n=n, axis=0)
    y = np.fft.irfft(X * K, n=n, axis=0)[:L]
    return y.astype(dtype)


def iir_stepwise(x, rho, theta, a, s0=None, gate=None):
    """逐步二阶 IIR 递推（复状态 = 2*M*D 个实数），严格因果。

    gate: 可选 (L,D) 输入调制（只乘输入，不改状态转移）。
    """
    x = np.asarray(x, dtype=F32)
    L, D = x.shape
    M = len(rho)
    p = (rho.astype(C64) * np.exp(1j * theta.astype(np.float64))).astype(C64)
    s = np.zeros((M, D), dtype=C64) if s0 is None else s0.astype(C64).copy()
    out = np.empty((L, D), dtype=F32)
    for t in range(L):
        xt = x[t] if gate is None else x[t] * gate[t]
        s = p[:, None] * s + xt[None, :].astype(C64)
        out[t] = np.real(np.sum(a * s, axis=0))
    return out, s


def _block_matrices(p, B):
    l = np.arange(B, dtype=np.float64)
    P = np.exp(l[:, None] * np.log(p.astype(np.complex128))[None, :]).astype(C64)  # (B,M)
    Q = P[::-1]                                                                  # p^(B-1-j)
    pB = np.exp(B * np.log(p.astype(np.complex128))).astype(C64)
    return P, Q, pB


def iir_blockwise(x, rho, theta, a, B=32, s0=None, gate=None):
    """I3: 块式谱态自由衰减。严格等价的同一 LTI 算子，Python 循环降 B 倍。

    y[l] = Re( sum_m a[m,:] * ( p_m^l * s0_m + sum_{j<=l} p_m^{l-j} x[j] ) )
    第一项 = 解析自由衰减尾（一次矩阵乘）；第二项 = 块内 FFT 因果卷积。
    """
    x = np.asarray(x, dtype=F32)
    L, D = x.shape
    p = (rho.astype(C64) * np.exp(1j * theta.astype(np.float64))).astype(C64)
    P, Q, pB = _block_matrices(p, B)
    kb = kernel_recursive(rho, theta, a, B)            # (B,D)，与递推同构
    Kb = np.fft.rfft(kb, n=2 * B, axis=0)
    s = np.zeros((len(rho), D), dtype=C64) if s0 is None else s0.astype(C64).copy()
    out = np.empty((L, D), dtype=F32)
    for st in range(0, L, B):
        b = min(B, L - st)
        xb = x[st:st + b] if gate is None else x[st:st + b] * gate[st:st + b]
        # 自由衰减项: s 是"上一块最后一个 token 处理后"的状态，
        # 故块内第 l 步的自由响应为 p^(l+1) s（不是 p^l s）。
        z = (a * s).astype(C64)                       # (M,D)
        free = np.real(np.einsum('lm,md->ld', P[:b] * p[None, :], z))
        # 块内新输入引起的卷积项
        Xb = np.fft.rfft(xb, n=2 * B, axis=0)
        conv = np.fft.irfft(Xb * Kb, n=2 * B, axis=0)[:b]
        out[st:st + b] = free + conv
        # 块末状态: p^B s + sum_j p^{B-1-j} x[j]
        if b == B:
            s = pB[:, None] * s + Q.T @ xb.astype(C64)
        else:
            s = np.exp(b * np.log(p.astype(np.complex128))).astype(C64)[:, None] * s \
                + Q[B - b:].T @ xb.astype(C64)
    return out, s


# ---------------------------------------------------------------- I4 低秩门控
def lowrank_gate(x, U, V):
    """rank-r 输入门控；只调制输入，状态转移仍 LTI。"""
    return (1.0 / (1.0 + np.exp(-(x @ U) @ V))).astype(F32)


def full_gate(x, W):
    return (1.0 / (1.0 + np.exp(-x @ W))).astype(F32)


def make_gate(D, r, seed, mode="lowrank"):
    rng = np.random.default_rng(seed)
    if mode == "lowrank":
        U = (rng.standard_normal((D, r)) / np.sqrt(D)).astype(F32)
        V = (rng.standard_normal((r, D)) / np.sqrt(r)).astype(F32)
        return (U, V), 2 * D * r
    W = (rng.standard_normal((D, D)) / np.sqrt(D)).astype(F32)
    return (W,), D * D


def apply_gate(x, params, mode):
    if mode == "lowrank":
        return lowrank_gate(x, *params)
    return full_gate(x, params[0])
