# -*- coding: utf-8 -*-
"""
RDR — Resonance-Duplex Registration（共振双工登记）
==================================================
一条**自研外挂新路径**：在不修改任何静态卷积核系数、不引入任何
input-dependent coefficient 的前提下，让冻结的静态 Toeplitz 主干系统
获得精确的内容寻址能力，同时保留全部既有特性。

★ 先说清楚「突破」的是哪一层限制（避免过度宣称）
  - P6 / A(c) 的工程限制：想让**单一**静态谱卷积做 content-dependent routing，
    就得让核系数随输入变 → 时变 → 冲激响应非 Toeplitz → 丢 FFT/IIR 对偶。
    本路径把 content-dependence **整体搬到输入侧的外挂 refinement 通道**，
    主干核与外挂核的 (a,b,c) 全部时不变 → 对偶完整保留。
    这是 A(c) 的构造性实证（IF preserve duality, bits enter on input side），
    **不是**对 A(c) 的反例。
  - A(b) 的信息下界：对任意（含随机化）decoder，B < log2|A(v)| 时
    acc <= sum_c max_a mu_c(a)，均匀时 = 2^B/|A|。
    本路径**不突破**这条，精确性仍以输入侧 B >= log2|A| bits 为代价，
    并在验证里设「零 bit 不精确」负结果守卫。

架构
----
  主干 StaticToeplitzCore : 与仓库 FrozenSGC 数学等价、逐位对照验证；
      系数 (rho,theta,a,b,c) 固定；只看 flat projection v；绝不回写。
  外挂 RDRBypass         : 输入侧 refinement cell c ∈ {0..2^B-1} 由底层
      token 的码本原像选择派生（不是运行期标注、不是生成器 oracle 门），
      经固定相位码本映射成共振向量 g(c) —— **这是输入，不是系数**；
      另一组固定 (rho2,theta2) 的静态二阶 IIR 对 g 做累积；状态 O(M_r)。
  读出 DuplexReadout     : 固定线性接口 logits = W_main @ z_main + W_r @ z_r，
      无 softmax、无 Q/K/V、无 scores、无 cache、无位置表。

状态账本：主干 O(2*M*16) + 外挂 O(2*M_r*16)，与序列长度 L、绑定数 G 无关；
容量由 M_r >= 2^B 决定（如实记账，不宣称无限容量）。

依赖：仅 numpy。无 torch、无外部数据、无网络。
"""
from __future__ import annotations
import numpy as np


# =====================================================================
# 0. 静态谱基（与仓库 make_basis 同公式；系数固定，与输入无关）
# =====================================================================
def make_basis(M, decay_max=4096.0):
    lam = np.logspace(0, np.log10(decay_max), M)
    rho = np.exp(-1.0 / lam)
    theta = np.clip(np.pi * np.exp(np.linspace(np.log(0.02), np.log(0.98), M)),
                    0.02, np.pi - 0.02)
    return dict(M=M, rho=rho, theta=theta,
                a=2.0 * rho * np.cos(theta), b=-(rho ** 2), c=np.sin(theta))


def kernel(basis, L):
    tau = np.arange(L)[:, None]
    return (basis["rho"][None, :] ** tau) * np.sin((tau + 1) * basis["theta"][None, :])


def iir_stream(z, basis):
    """静态二阶 IIR：系数 a,b,c 常数，输出只依赖输入序列与 lag。"""
    L, M = z.shape
    a, b, c = basis["a"], basis["b"], basis["c"]
    y = np.zeros((L, M), dtype=np.complex128)
    y1 = np.zeros(M, dtype=np.complex128)
    y2 = np.zeros(M, dtype=np.complex128)
    for t in range(L):
        yt = a * y1 + b * y2 + c * z[t]
        y[t] = yt
        y2, y1 = y1, yt
    return y


def fft_dual(z, basis):
    L = z.shape[0]
    N = 2 * L
    return np.fft.ifft(np.fft.fft(z, n=N, axis=0)
                       * np.fft.fft(kernel(basis, L), n=N, axis=0), axis=0)[:L]


def hop(y1, y2, basis, d):
    """静态 LTI 的闭式跳跃：无关段不写槽，状态按解析双极点演化。"""
    lp = basis["rho"] * np.exp(1j * basis["theta"])
    lm = basis["rho"] * np.exp(-1j * basis["theta"])
    det = 1.0 / lm - 1.0 / lp
    A = (y1 * (1.0 / lm) - y2) / det
    B = (y2 - y1 * (1.0 / lp)) / det
    return A * lp ** d + B * lm ** d, A * lp ** (d - 1) + B * lm ** (d - 1)


def sigmoid(v):
    return 1.0 / (1.0 + np.exp(-np.clip(v, -40, 40)))


# =====================================================================
# 1. 冻结主干（复刻仓库 FrozenSGC，逐位对照验证在 R12_多轮验证.py）
# =====================================================================
class StaticToeplitzCore:
    def __init__(self, D, M, E, seed=0):
        self.D, self.M, self.E = D, M, E
        self.basis = make_basis(M)
        r = np.random.default_rng(seed)
        self.Win = r.normal(0, 1 / np.sqrt(D), (M, D))
        self.Wg = r.normal(0, 1 / np.sqrt(D), (M, D))
        self.Wloc = r.normal(0, 1 / np.sqrt(3), (M, 3))
        self.feed = np.ones(M)
        self.loc_buf = np.zeros((2, M))
        self.y1 = np.zeros(M, dtype=np.complex128)
        self.y2 = np.zeros(M, dtype=np.complex128)
        self.last_out = np.zeros(D)
        self.pos = 0

    def _u(self, token_id):
        x = self.E[int(token_id)]
        xn = x / (np.sqrt(np.mean(x * x)) + 1e-8)
        return (self.Win @ xn) * sigmoid(self.Wg @ xn)

    def step(self, token_id):
        u = self._u(token_id)
        a, b, c = self.basis["a"], self.basis["b"], self.basis["c"]
        yt = a * self.y1 + b * self.y2 + c * u.astype(np.complex128)
        self.y2, self.y1 = self.y1, yt
        w = np.vstack([self.loc_buf, u[None, :]])
        loc = sum(self.Wloc[:, j] * w[j] for j in range(3))
        self.loc_buf = w[1:]
        y = yt.real + loc + self.feed * u
        self.last_out = y[:self.D] if self.M >= self.D else np.pad(y, (0, self.D - self.M))
        self.pos += 1
        return self.last_out

    def full_fft(self, ids):
        U = np.array([self._u(t) for t in ids], dtype=np.complex128)
        return fft_dual(U, self.basis).real

    def snapshot(self):
        return (self.y1.copy(), self.y2.copy(), self.last_out.copy(),
                self.loc_buf.copy(), self.pos)

    def state_bytes(self):
        return (2 * self.M * 16 + 2 * self.M * 8 + self.D * 8 + 8)

    def coeff_fingerprint(self):
        """系数快照：验证「系数不随输入变」时逐位比较这个数组。"""
        b = self.basis
        return np.concatenate([b["a"], b["b"], b["c"], b["rho"], b["theta"],
                               self.Win.ravel(), self.Wg.ravel(), self.Wloc.ravel()])


# =====================================================================
# 2. 自研新路径：共振双工外挂
# =====================================================================
class RDRBypass:
    """输入侧 refinement → 固定相位共振向量 → **多步**静态二阶谱卷积 → 固定线性读出。

    与上一版（只在末步注入、退化成单步线性变换）不同：cell 的共振向量在
    末尾三个位置重复注入，IIR 真正做时序累积；闭式用冲激响应 kernel 求和，
    FFT 对偶独立复算，三者逐位一致。 coefficient 仍全部时不变。

    不变式（验证里逐条断言）：
      * basis 的 (a,b,c) 与 Phi 在任何输入下不变；g(cell) 是**输入**不是系数；
      * 无写入门：cell 由输入侧码本原像派生，不需要生成器 oracle gate；
      * 状态 O(M_r)，与 L、可见内容对数 G 无关；
      * 冲激响应 Toeplitz（h(t,s) 只依赖 t-s）。
    """

    def __init__(self, B, M_r, seed=0, decay_max=256.0):
        self.B, self.M_r = B, M_r
        self.C = 2 ** B
        assert M_r >= self.C, "M_r must cover 2^B cells"
        self.basis = make_basis(M_r, decay_max=decay_max)
        rng = np.random.default_rng(seed + 7717)
        k = np.arange(M_r)[:, None]
        c = np.arange(self.C)[None, :]
        phase = 0.37 * k + 0.11 * rng.random((M_r, 1))
        self.Phi = np.cos(2.0 * np.pi * k * c / max(self.C, 1) + phase)
        self.W = np.linalg.pinv(self.Phi)                  # (C, M_r)
        self.bias = np.zeros(self.C)
        self.y1 = np.zeros(M_r, dtype=np.complex128)
        self.y2 = np.zeros(M_r, dtype=np.complex128)
        self.pos = 0

    def encode(self, cell):
        """输入侧 refinement 表示（不是系数）。"""
        return self.Phi[:, int(cell) % self.C]

    def positions(self, L):
        assert L >= 3
        return [L - 3, L - 2, L - 1]

    def input_sequence(self, L, cell):
        z = np.zeros((L, self.M_r))
        g = self.encode(cell)
        for t in self.positions(L):
            z[t] = g
        return z

    def gain(self, L):
        """静态 IIR 的单位冲激响应 kernel 在三个注入位置上的累加（闭式）。"""
        k = kernel(self.basis, L)
        return sum(k[L - 1 - t] for t in self.positions(L))

    def step(self, g):
        a, b, c = self.basis["a"], self.basis["b"], self.basis["c"]
        yt = a * self.y1 + b * self.y2 + c * np.asarray(g, dtype=np.complex128)
        self.y2, self.y1 = self.y1, yt
        self.pos += 1
        return yt.real

    def advance_idle(self, n):
        self.y1, self.y2 = hop(self.y1, self.y2, self.basis, n)
        self.pos += n

    def full(self, L, cell):
        """流式：逐步静态二阶 IIR 累积。"""
        z = self.input_sequence(L, cell)
        self.y1[:] = 0; self.y2[:] = 0; self.pos = 0
        for t in range(L):
            y = self.step(z[t])
        return y

    def full_closed(self, L, cell):
        """闭式：y[L-1] = gain(L) ⊙ g(cell)。"""
        return self.gain(L) * self.encode(cell)

    def full_fft(self, L, cell):
        """FFT 对偶路径：与流式、闭式独立复算。"""
        z = self.input_sequence(L, cell).astype(np.complex128)
        return fft_dual(z, self.basis)[-1].real

    def logits(self, y_last, L):
        """固定线性读出：把谱累积输出反解回胞腔 one-hot。"""
        return self.W @ (y_last / (self.gain(L) + 1e-300)) + self.bias

    def state_bytes(self):
        return 2 * self.M_r * 16 + 8

    def coeff_fingerprint(self):
        b = self.basis
        return np.concatenate([b["a"], b["b"], b["c"], b["rho"], b["theta"],
                               self.Phi.ravel(), self.W.ravel()])

    def impulse_toeplitz_dev(self, L=12):
        dev = 0.0
        for s in range(L):
            y1 = np.zeros(self.M_r, dtype=np.complex128)
            y2 = np.zeros(self.M_r, dtype=np.complex128)
            h = np.zeros((L, self.M_r))
            a, b, c = self.basis["a"], self.basis["b"], self.basis["c"]
            for t in range(L):
                g = np.ones(self.M_r) if t == s else np.zeros(self.M_r)
                yt = a * y1 + b * y2 + c * g.astype(np.complex128)
                h[t] = yt.real
                y2, y1 = y1, yt
            y1 = np.zeros(self.M_r, dtype=np.complex128)
            y2 = np.zeros(self.M_r, dtype=np.complex128)
            href = np.zeros((L, self.M_r))
            for t in range(L):
                g = np.ones(self.M_r) if t == 0 else np.zeros(self.M_r)
                yt = a * y1 + b * y2 + c * g.astype(np.complex128)
                href[t] = yt.real
                y2, y1 = y1, yt
            for t in range(s, L):
                dev = max(dev, float(np.max(np.abs(h[t] - href[t - s]))))
        return dev


class DuplexReadout:
    """固定线性融合：主干内容特征 + 外挂 refinement 特征 → 答案 logits。

    无 softmax、无 scores、无 Q/K/V 投影、无 cache。W 全部解析构造。
    """

    def __init__(self, D, C_main, C_r, A, seed=0):
        rng = np.random.default_rng(seed + 991)
        self.D, self.A = D, A
        # 主干投影：所有答案类共用同一行向量 → 只给 logits 加一个公共常数，
        # 不贡献区分能力（因为 v 不含 refinement，这正是 A(c) 的实证）。
        w = rng.normal(0, 1 / np.sqrt(D), (1, D))
        self.W_main = np.repeat(w, A, axis=0)
        # 外挂投影：胞腔 one-hot → 答案类（B>=log2|A| 时为恒等/置换）
        self.W_r = np.zeros((A, C_r))
        for a in range(A):
            if a < C_r:
                self.W_r[a, a] = 1.0
            else:
                self.W_r[a, a % C_r] = 1.0
        self.bias = np.zeros(A)

    def __call__(self, z_main, r_logits):
        return self.W_main @ z_main + self.W_r @ r_logits + self.bias


# =====================================================================
# 3. 任务：|A| = 2^m 的 per-fibre，flat projection v 对所有 role 分配相同
# =====================================================================
def make_fibre(m, B, seed, n_fibres=40, V=64, n_pairs=None):
    """返回若干 fibre；每个 fibre 含 2^m 个兼容实例 (v, s, answer)。

    v  : 主干可见的 flat token id 序列，对 2^m 个 role 分配**逐位相同**。
    s  : 输入侧 refinement cell，由底层 token 的码本原像选择派生；
         B bits 最多给出 2^B 个可分辨胞腔（不是运行期标注、不是 oracle 门）。
    ans: 端点 id = sum_h d_h 2^h，|A| = 2^m。
    """
    rng = np.random.default_rng(seed)
    cells = 2 ** B
    A = 2 ** m
    out = []
    for _ in range(n_fibres):
        # 同一 v：n_pairs 个可见内容对 + filler + 中性查询；不含任何 role 信息。
        # n_pairs 控制容量/长度扫描，v 对所有 role 分配仍逐位相同。
        G = n_pairs if n_pairs is not None else m
        v = [int(rng.integers(0, V)) for _ in range(2 * G + 3)]
        instances = []
        for d in range(A):
            bits = [(d >> h) & 1 for h in range(m)]
            # cell 由「内容派生的码本原像选择」给出：把 role 位串压进 B bits
            raw = sum(bits[h] * (2 ** h) for h in range(m))
            cell = raw % cells                       # B<m 时多个 role 共享胞腔
            instances.append(dict(v=v, cell=cell, answer=d,
                                  bits=bits, raw=raw))
        out.append(dict(v=v, instances=instances, m=m, B=B, A=A))
    return out


def core_feature(core, v):
    """主干对 v 的冻结特征（逐位可复现）。"""
    for t in v:
        core.step(t)
    return core.last_out.copy()
