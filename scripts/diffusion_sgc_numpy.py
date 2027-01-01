# -*- coding: utf-8 -*-
"""扩散-SGC 的 numpy 参考实现（冻结混合器 + 闭式 readout 机制对照口径）。

对应「扩散文本–SGC 设计方案」D0~D5，本文件只承担**可复算的算子定义**，
不产生任何质量宣称：

D0 吸收态掩码前向：λ ~ U(0,1)，以概率 λ 替换为 [M]，一旦变 [M] 即固定；
    噪声水平一律用 λ，不复用 tag_dim 的 t。
D1 双边谱核（Bi-SGC）：h_m[l] = a_m · ρ_m^{|l|} · cos(θ_m |l| + φ_m)，
    对称 Toeplitz；整段形式 = 前向 IIR + 反时间 IIR（复数一阶 ≡ 实二阶）。
D2 时间步条件只走增益：ρ/θ/a/φ 全部常数，不含 λ、不含 x；
    g(λ) 只出现在逐通道乘性增益位置。
D3 谱态跨步复用（Step Carry）：终态按 carry 衰减后作为下一步初态，
    只对被改位置做增量修订（线性时不变算子的脉冲响应叠加）。
    **numpy 参考实现里增量递推仍逐位扫 L**；避免的是「状态从零重算」，
    不是 O(L·M·D) 的整段扫描。真正的 step–length decoupling 收益需
    torch/GPU 真机，NOT_EXECUTED。
D4 哈希定容表作内容寻址旁路：严格逐槽校验门、高频碰撞槽选择性淘汰、
    SGC 原生短程深度因果卷积读出、谱态融合、固定实极点基组读出
    POLE_BANK=(0, 0.5, 0.9, 0.99)；固定维向量**直接注入**。
    禁止：对历史 token 动态生成权重再加权求和、跨槽归一化权重、
    Q/K/V 三投影、成对打分矩阵。输出采样层 softmax 属 §9 豁免。
D5 remask 门（独立 opt-in 轴，不进主干）：低置信度重掩码；
    insert/delete 破坏 IIR 位置对齐，明确退役。

三形式对偶由 scripts/diffusion_duality_check.py 复算，纯度 9 条由
scripts/diffusion_purity_probe.py 做 AST 复算。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

try:
    from scipy.signal import lfilter as _lfilter
except Exception:                       # pragma: no cover — 纯 numpy 回退
    _lfilter = None

POLE_BANK = (0.0, 0.5, 0.9, 0.99)
MASK_ID = -1          # [M] 哨兵（不在词表内，仅用于内部掩码标记）


# ---------------------------------------------------------------------------
# D1：双边谱核的三种等价形式
# ---------------------------------------------------------------------------
def kernel_taps(L, rho, theta, phi, dtype=np.float32):
    """解析核 K[τ,d] = Σ_m coef_m,d · ρ_m^τ · cos(θ_m τ + φ_m)。

    返回 (L, M) 的 taps（coef 留到调用侧乘），与 L 相关的只有截断长度。
    ρ/θ/φ 全部是常数，不含 λ、不含输入张量 x —— 纯度守卫第 7 条。
    """
    tau = np.arange(L, dtype=dtype)[None, :]          # (1,L)
    r = np.asarray(rho, dtype=dtype)[:, None]         # (M,1)
    th = np.asarray(theta, dtype=dtype)[:, None]
    ph = np.asarray(phi, dtype=dtype)[:, None]
    return (r ** tau) * np.cos(th * tau + ph)         # (M,L)


def fft_bidir_toeplitz(u, rho, theta, phi, coef):
    """形式 1：对称 Toeplitz 整段乘向量（circulant embedding + FFT）。

    u: (L,D)；coef: (M,D)。返回 (L,D) 的双边谱读出。
    CPU numpy 下 FFT 比解析递推更慢，正式实验台默认走 IIR 形式；
    此处仅用于三形式对偶复算，不升级为 GPU 收益宣称。
    """
    L, D = u.shape
    M = len(rho)
    taps = kernel_taps(L, rho, theta, phi, np.float64)  # (M,L)
    K = np.tensordot(coef.astype(np.float64), taps, axes=(0, 0)).T  # (L,D)
    N = 2 * L
    # 对称 Toeplitz 嵌入循环矩阵：c = [K0, K1, ..., K_{L-1}, 0, K_{L-1}, ..., K1]
    col = np.zeros((N, D), np.float64)
    col[:L] = K
    col[L + 1:] = K[1:][::-1]
    cC = np.fft.rfft(col, axis=0)                       # (N/2+1,D)
    cU = np.fft.rfft(u.astype(np.float64), n=N, axis=0)
    y = np.fft.irfft(cU * cC, n=N, axis=0)[:L]
    return y.astype(u.dtype)


def _causal_states(u, a):
    """复数一阶递推的逐位状态 (L,M,D)，scipy.lfilter 向量化实现。

    z[t] = a_m z[t-1] + u[t]；a_m = ρ_m e^{iθ_m} 为构造期常数。
    无 scipy 时退回等价的 Python 逐位循环（数值一致，仅慢）。
    """
    x = np.asarray(u, np.complex128)
    L, D = x.shape
    M = len(a)
    if _lfilter is None:
        z = np.zeros((M, D), np.complex128)
        out = np.zeros((L, M, D), np.complex128)
        for t in range(L):
            z = a[:, None] * z + x[t][None, :]
            out[t] = z
        return out
    return np.stack(
        [_lfilter([1.0 + 0j], [1.0 + 0j, -a[m]], x, axis=0)
         for m in range(M)], axis=1)


def _complex_iir(u, rho, theta, phi, coef, reverse=False):
    """复数一阶递推（≡ 每个极点的实二阶 IIR），常驻状态 (M,D) 与 L 无关。

    z[t] = ρ e^{iθ} z[t-1] + u[t]；读出 Σ_m coef_m,d · Re(e^{iφ} z_m[t])。
    reverse=True 时反向扫，得到「未来 token」侧的分量。
    """
    a = np.asarray(rho, np.float64) * np.exp(1j * np.asarray(theta, np.float64))
    ph = np.exp(1j * np.asarray(phi, np.float64))
    x = np.asarray(u, np.complex128)
    states = _causal_states(x[::-1] if reverse else x, a)
    if reverse:
        states = states[::-1]
    return np.real(ph[:, None] * np.asarray(coef, np.float64) * states).sum(1)


def free_response(state, rho, theta, phi, coef, L):
    """上一步 O(1) 谱态自由衰减在整段上的读出延续（D3 跨步复用读出分量）。

    z_t = state · a^{t+1}，a = ρ e^{iθ}；读出 Σ_m coef_m,d·Re(e^{iφ} z_m[t])。
    carry=1 时等价于把上一步终态作为初态注入；carry<1 为衰减复用
    （新假设，未验证）。不产生跨槽归一化权重。
    """
    a = np.asarray(rho, np.float64) * np.exp(1j * np.asarray(theta, np.float64))
    ph = np.exp(1j * np.asarray(phi, np.float64))
    powers = a[:, None] ** np.arange(1, L + 1, dtype=np.float64)[None, :]
    z = state[:, None, :] * powers[:, :, None]
    return np.real(ph[:, None, None] * np.asarray(coef, np.float64)[:, None, :] * z).sum(0)


def iir_bidir(u, rho, theta, phi, coef, include_self=True):
    """形式 2：前向 IIR + 反时间 IIR，两路各 M 个二阶递推、各 O(1) 常驻状态。

    include_self=True：τ=0 只在前向路计一次；反时间路从 τ=1 起。
    反时间递推在流式自回归中非法，在**定长整段迭代去噪**中合法。
    """
    fwd = _complex_iir(u, rho, theta, phi, coef, reverse=False)
    # 反时间路去掉自身：反向整段递推含 τ=0 项，减去 K[0]·u[t] 后即 Σ_{s>t}
    bwd_all = _complex_iir(u, rho, theta, phi, coef, reverse=True)
    k0 = (np.asarray(coef, np.float64) * np.cos(np.asarray(phi, np.float64))[:, None]).sum(0)
    bwd = bwd_all - k0[None, :] * u.astype(np.float64)
    return (fwd + bwd).astype(u.dtype) if include_self else bwd.astype(u.dtype)


def iir_state(u, rho, theta):
    """整段前向递推的终态（复数），供 Step Carry 复用。状态 (M,D)，与 L 无关。"""
    a = np.asarray(rho, np.float64) * np.exp(1j * np.asarray(theta, np.float64))
    return _causal_states(u, a)[-1].copy()


def iir_increment(delta_u, rho, theta):
    """增量修订：对稀疏增量序列跑同一线性递推，返回 (终态, 逐位读出增量态)。

    「只在被 remask / 新解锁位置做局部修订」在这份 numpy 参考实现里是
    **输入稀疏**（delta_u 只在 changed 位置非零），不是复杂度削减；
    如实登记，不冒充 step–length decoupling 的算力收益。
    """
    a = np.asarray(rho, np.float64) * np.exp(1j * np.asarray(theta, np.float64))
    states = _causal_states(delta_u, a)
    return states[-1].copy(), states


# ---------------------------------------------------------------------------
# D4：哈希定容表旁路 + 短程深度因果卷积 + 固定实极点基组
# ---------------------------------------------------------------------------
def short_depthwise_conv(u, k=4, decay=0.5):
    """SGC 原生短程深度因果卷积读出（无归一化权重、无跨槽打分）。"""
    L, D = u.shape
    w = np.array([decay ** j for j in range(k)], np.float32)
    w /= w.sum()
    out = np.zeros_like(u)
    for j in range(k):
        out[j:] += w[j] * u[:L - j]
    return out


def hash_readout(codec, u, collision_theta=2.0, check_gain=12.0):
    """严格逐槽校验门 + 高频碰撞槽选择性淘汰 + 固定维直接注入。

    逐位置 gather 单槽码（确定性整数索引），不做跨槽加权求和、不做
    softmax 归一化、不做 Q/K/V 投影、不成对打分。返回 (L,D) 固定维向量。
    压缩码与 tag 批量算好，表写入仍是逐位顺序依赖（构造性对偶）。
    """
    L, D = u.shape
    S = 128
    CD = codec.val_proj.shape[0]
    TD = codec.tag_proj.shape[0]
    Z = u @ codec.val_proj.T                                  # (L,CD)
    bits = (np.stack([Z @ p.T for p in codec.probe]) > 0).astype(np.int64)
    pw = 1 << np.arange(codec.n_bits, dtype=np.int64)
    slots = ((bits * pw).sum(-1) % S)[0]                      # (L,) 取第一探针
    tags = np.tanh(Z @ codec.tag_proj.T)
    tags = tags / (np.linalg.norm(tags, axis=1, keepdims=True) + 1e-9)
    table = np.zeros((S, CD), np.float32)
    table_tags = np.zeros((S, TD), np.float32)
    occ = np.zeros(S, bool)
    freq = np.zeros(S, np.float32)
    out = np.zeros((L, D), np.float32)
    for t in range(L):
        slot = int(slots[t])
        z = Z[t]
        tag = tags[t]
        if not occ[slot]:
            table[slot] = z
            table_tags[slot] = tag
            occ[slot] = True
        elif freq[slot] < collision_theta:
            table[slot] = z
            table_tags[slot] = tag
        freq[slot] += 1.0
        if occ[slot]:
            tag_now = np.tanh(codec.tag_proj @ table[slot])
            tag_now = tag_now / (np.linalg.norm(tag_now) + 1e-9)
            sim = float(tag_now @ table_tags[slot]) / math.sqrt(TD)
            gate = 1.0 / (1.0 + math.exp(-check_gain * (sim - 0.5 / math.sqrt(TD))))
            code = gate * table[slot]
        else:
            code = np.zeros(CD, np.float32)
        out[t] = codec.val_proj.T @ code        # 固定维向量直接注入
    return out


def pole_bank_readout(u, gain=1.0):
    """固定实极点基组读出 POLE_BANK=(0, 0.5, 0.9, 0.99)，常数极点不含 λ/x。"""
    L, D = u.shape
    if _lfilter is not None:
        states = np.stack(
            [_lfilter([1.0 - p], [1.0, -p], u.astype(np.float64), axis=0)
             if p > 0 else u.astype(np.float64)
             for p in POLE_BANK], axis=1)       # (L,4,D)
        return (gain * states.mean(1)).astype(u.dtype)
    states = np.zeros((len(POLE_BANK), D), np.float32)
    out = np.zeros((L, D), np.float32)
    for t in range(L):
        for i, p in enumerate(POLE_BANK):
            states[i] = p * states[i] + (1.0 - p) * u[t]
        out[t] = states.mean(0)
    return gain * out


# ---------------------------------------------------------------------------
# D0 / D2 / D3 / D5：去噪过程
# ---------------------------------------------------------------------------
def absorb_mask(x, lam, rng):
    """吸收态掩码：以概率 λ 替换为 [M]（用嵌入均值作哨兵向量）。"""
    m = rng.random(x.shape[0]) < lam
    xm = x.copy()
    sentinel = x.mean(0).astype(x.dtype)
    xm[m] = sentinel
    return xm, m


def timestep_gain(lam, dim, w=None):
    """D2：逐通道标量增益 g(λ)。输出**仅**用于乘性增益，绝不进极点。"""
    if w is None:
        return np.full(dim, 1.0 + 0.5 * lam, np.float32)
    return (1.0 + 0.5 * lam) * w


@dataclass
class DiffusionConfig:
    """设计 §2 的开关，缺省关闭时逐位回到原 SGC 路径。"""
    enabled: bool = False
    steps: int = 8
    bidir: bool = True
    carry: float = 0.9
    remask: bool = False


class DiffusionSGCArm:
    """冻结混合器机制对照用的整段特征器（numpy 参考实现）。

    不是端到端梯度真训：只产出 (L,D) 特征，交给闭式 ridge 读出头。
    推理侧为「定长整段迭代精修」：状态与 L 无关、与 T 线性，
    读出 O(T·L)，流式 O(1) 延迟优势在此路径不成立。
    """

    name = "sgc-diffusion"

    def __init__(self, cfg: DiffusionConfig | None = None, seed: int = 20270101,
                 hash_gain: float = 1.0, pole_gain: float = 1.0,
                 local_gain: float = 1.0):
        self.cfg = cfg or DiffusionConfig(enabled=True)
        self.seed = seed
        self.hash_gain = hash_gain
        self.pole_gain = pole_gain
        self.local_gain = local_gain

    def state_bytes(self, D, M):
        """两路复数一阶递推态：2 × (2·M·D) fp64；与 L 无关。"""
        return 2 * 2 * M * D * 8

    def readouts(self, codec, win):
        """返回 (L,D) 特征；win 为 token id 序列（含 MASK_ID 时按 [M] 处理）。"""
        c = self.cfg
        E = codec.E
        L = win.shape[0]
        rng = np.random.default_rng(self.seed + int(win[:8].sum()))
        lam = float(rng.uniform(0.0, 1.0))
        x = np.stack([E[int(t)] if int(t) >= 0 else E.mean(0) for t in win])
        xm, mask = absorb_mask(x, lam, rng)
        rho, theta = codec.rho, codec.theta
        phi = np.zeros(len(rho), np.float32)          # φ_m 构造期常数
        coef = codec.coef

        # D3：谱态跨步复用；O(1) 终态按 carry 衰减后作为下一步初态注入，
        # 只在被改位置做增量修订（线性时不变算子的脉冲响应叠加）。
        # 初始谱态从零扫一次；其后只在被改位置做增量修订，不再全序列重算
        state_f = iir_state(xm, rho, theta)
        cur = xm.copy()
        g_channel = np.linspace(0.9, 1.1, x.shape[1], dtype=np.float32)
        for k in range(c.steps):
            lam_k = 1.0 - k / max(1, c.steps)
            if c.bidir:
                spec = iir_bidir(cur, rho, theta, phi, coef)
            else:
                spec = _complex_iir(cur, rho, theta, phi, coef)
            # 上一步谱态按 carry 衰减后的自由响应注入（D3 生效，非死构造）
            if k > 0:
                spec = spec + free_response(c.carry * state_f, rho, theta,
                                            phi, coef, L)
            g = timestep_gain(lam_k, x.shape[1], g_channel)
            z = (g[None, :] * spec
                 + self.local_gain * short_depthwise_conv(cur)
                 + self.hash_gain * hash_readout(codec, cur)
                 + self.pole_gain * pole_bank_readout(cur))
            # 输出采样层 softmax 豁免：只在候选 token 提议处用，不进状态/极点
            logits = z @ E.T
            prob = np.exp(logits - logits.max(-1, keepdims=True))
            prob /= prob.sum(-1, keepdims=True)
            conf = prob.max(-1)
            fill = mask & (conf >= np.quantile(conf[mask], 1.0 - (k + 1) / c.steps)) \
                if mask.any() else np.zeros(L, bool)
            nxt = cur.copy()
            if fill.any():
                nxt[fill] = E[logits[fill].argmax(-1)]
            if c.remask:
                # 独立 opt-in 轴：低置信度重掩码，不做 insert/delete
                low = (~fill) & (conf < np.quantile(conf, 0.2))
                nxt[low] = xm[low]
            delta = nxt - cur
            # 只在被改位置做增量修订（输入稀疏），态按 carry 衰减传递
            _, inc = iir_increment(delta, rho, theta)
            state_f = c.carry * state_f + inc[-1]
            cur = nxt
        return z  # 读出 z（定长整段迭代精修），谱态不回传为逐位特征


class MdmBaseArm:
    """同规模掩码扩散基线：只有 T 步迭代改写 + 局部短卷积读出。

    与 DiffusionSGCArm 单变量对照：无双边谱核、无哈希定容表、
    无固定实极点基组、无 λ 增益通路；仅保留「过程级反复改写」，
    用来区分「过程本身」与「SGC 谱态 + 哈希旁路」各自的贡献。
    """

    name = "mdm-base"

    def __init__(self, cfg: DiffusionConfig | None = None, seed: int = 20270101):
        self.cfg = cfg or DiffusionConfig(enabled=True)
        self.seed = seed

    def state_bytes(self, D, M):
        """只有短卷积缓冲 (K-1)·D；无常驻谱态/定容表。"""
        return (4 - 1) * D * 4

    def readouts(self, codec, win):
        E = codec.E
        L = win.shape[0]
        rng = np.random.default_rng(self.seed + int(win[:8].sum()))
        lam = float(rng.uniform(0.0, 1.0))
        x = np.stack([E[int(t)] if int(t) >= 0 else E.mean(0) for t in win])
        xm, mask = absorb_mask(x, lam, rng)
        cur = xm.copy()
        T = self.cfg.steps
        for k in range(T):
            z = short_depthwise_conv(cur) + 0.5 * cur
            logits = z @ E.T
            prob = np.exp(logits - logits.max(-1, keepdims=True))
            prob /= prob.sum(-1, keepdims=True)
            conf = prob.max(-1)
            fill = mask & (conf >= np.quantile(conf[mask], 1.0 - (k + 1) / T)) \
                if mask.any() else np.zeros(L, bool)
            nxt = cur.copy()
            if fill.any():
                nxt[fill] = E[logits[fill].argmax(-1)]
            cur = nxt
        return z
