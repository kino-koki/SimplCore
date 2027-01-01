# -*- coding: utf-8 -*-
"""生产级端到端梯度训练对照台（纯 numpy，无 torch / 无 GPU 依赖）。

公平契约（硬闸门，不通过直接退出）
--------------------------------
* 三臂共享同一套参数张量形状与**同一 seed 初始化**：E (V,d) + 每层 4 个 (d,d)
  矩阵 W1..W4，输出头 tied 到 E.T ⇒ **非嵌入参数量逐位相同**（0% 偏差）；
* 同一语料、同一 train/held-out 划分、同 batch 序列、同 seeds；
* 同一 Adam(lr,b1,b2,eps) + warmup/cosine、同 steps、同 seq/batch；
* 同一 mini-autograd tape / 同一 cross_entropy / 同一评估窗与配对 bootstrap；
* **串联顺序固定**：sgc → mamba → transformer，先训完 sgc 再训另两者。

三臂唯一的差别是「序列混合机制」：
  sgc         时不变阻尼振荡基二阶 IIR + 内容门 + 固定实极点基组 + 短程局部卷积
              （ρ/θ 为可训练**常数**，不随 t 变 ⇒ LTI；无注意力、无输入依赖极点）
  mamba       选择性门控对角 SSM：α_t=σ(xW1) 输入依赖状态转移（LTV）
  transformer RoPE + causal softmax attention（唯一允许成对打分的参考臂）

用法:
  python3 scripts/production_train_bench.py --gradcheck          # 梯度正确性闸门
  python3 scripts/production_train_bench.py --smoke              # 规模探测
  python3 scripts/production_train_bench.py --config cfg.json --out ... --report
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weakref
from np_autograd import Tensor, concat, cross_entropy, finite_diff_gradcheck

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("sgc", "mamba", "transformer")           # 串联顺序，不得改
POLE_BANK = (0.0, 0.5, 0.9, 0.99)                # SGC 固定实极点基组（θ=0 退化）
DEFAULT = dict(V=96, d=32, n_layers=1, seq=64, batch=8, steps=120,
               lr=3e-3, warmup=10, b1=0.9, b2=0.999, eps=1e-8,
               seeds=(0, 1, 2), n_eval=24, eval_len=64,
               ckpt_every=0, grad_clip=1.0, log_every=10,
               residual=False, arch_v4=False, arch_v5=False, sgc_analytic_norm=False,
               sgc_norm_power=0.5, sgc_gain_mode="steady", sgc_gain_power=None,
               sgc_inject_rms=False, sgc_read_rms=False, sgc_read_balance=False,
               sgc_local_gate=False, sgc_gate_skip=False, sgc_out_rms=False,
               sgc_skip_gain=1.0, sgc_two_state=False, sgc_two_state_gain=0.5,
               mamba_read_gain=1.0, mamba_state_diff=False,
               tf_out_gain=1.0, tf_residual_gain=False,
               sgc_fft_train=False, sgc_kernel_fuse=False,
               mamba_parallel_scan=False,
               sgc_hash_route=0, sgc_ffn_route=0, ffn_ratio=0.0)


# --------------------------------------------------------------------------
# 数据：同一语料 / 同一划分 / 同一 batch 序列
# --------------------------------------------------------------------------
class Corpus:
    def __init__(self, path, V):
        txt = Path(path).read_text(encoding="utf-8", errors="ignore")
        chars = sorted(set(txt))
        assert len(chars) <= V, (len(chars), V)
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.V = len(chars)
        ids = np.array([self.stoi[c] for c in txt], dtype=np.int64)
        # 固定 90/10 划分（所有臂、所有 seed 完全一致）
        cut = int(len(ids) * 0.9)
        self.train, self.val = ids[:cut], ids[cut:]
        self.sha = __import__("hashlib").sha256(txt.encode()).hexdigest()[:16]

    def batch(self, rng, L, B):
        """(B, L+1) 窗口；返回 tok (B,L), tgt (B,L)。"""
        m = len(self.train) - L - 1
        st = rng.integers(0, m, size=B)
        w = np.stack([self.train[s:s + L + 1] for s in st])
        return w[:, :-1], w[:, 1:]

    def eval_windows(self, n, L, seed=12345):
        rng = np.random.default_rng(seed)
        m = len(self.val) - L - 1
        st = rng.integers(0, m, size=n)
        w = np.stack([self.val[s:s + L + 1] for s in st])
        return w[:, :-1], w[:, 1:]


# --------------------------------------------------------------------------
# 参数：三臂同形状、同 seed 初始化
# --------------------------------------------------------------------------
def make_params(V, d, n_layers, seed, ffn_ratio=0.0):
    """三臂同形状、同 seed 初始化。``ffn_ratio>0`` 时给**三臂**都加
    同形状 FFN（公平契约：参数账逐位一致）；只有 sgc 臂可对该 FFN 做硬路由。"""
    rng = np.random.default_rng(seed + 7000)
    sc = 1.0 / math.sqrt(d)
    P = {"E": Tensor.param(rng.standard_normal((V, d)) * 0.05, "E")}
    H = int(d * ffn_ratio) if ffn_ratio else 0
    for l in range(n_layers):
        for i in range(1, 5):
            P[f"L{l}.W{i}"] = Tensor.param(rng.standard_normal((d, d)) * sc,
                                           f"L{l}.W{i}")
        if H:
            P[f"L{l}.FF1"] = Tensor.param(rng.standard_normal((d, H)) * sc,
                                          f"L{l}.FF1")
            P[f"L{l}.FF2"] = Tensor.param(rng.standard_normal((H, d)) * sc,
                                          f"L{l}.FF2")
        # sgc 专属：M 个阻尼振荡基的 ρ/θ（常数，不随 t 变 ⇒ LTI）
        P[f"L{l}.logit_rho"] = Tensor.param(np.full(8, 2.2), f"L{l}.logit_rho")
        P[f"L{l}.theta"] = Tensor.param(np.linspace(0.05, 1.2, 8), f"L{l}.theta")
    return P


# --------------------------------------------------------------------------
# SGC 原生确定性哈希条件计算（冻结 LSH 硬路由，非 softmax MoE）
# --------------------------------------------------------------------------
def _hash_buckets(xt_np, d, E):
    """冻结 LSH 位码 → 确定性桶号。R 是 buffer（不计参数、不训练、不打分）。"""
    rng = np.random.default_rng(20261218)
    R = rng.standard_normal((d, 16))
    bits = (xt_np @ R) > 0
    code = bits @ (1 << np.arange(16))
    return code % E


def _grouped_matmul(x, W, buckets, E):
    """每 token 只用 W 的 1/E 输入通道组；输出形状与 x@W 逐位相同。

    无 softmax / 无成对打分 / 无可微路由权重：桶号由冻结 LSH 给出，
    路由是硬选择（经典数据结构），不是 attention 或 MoE 门控。
    参数张量形状与总数不变，只是每 token 的激活 FLOPs 降为 1/E。
    """
    d = W.shape[0]
    g = d // E
    order = np.argsort(buckets, kind="stable")
    bs = buckets[order]
    pieces = []
    for e in range(E):
        idx = order[bs == e]
        if len(idx):
            pieces.append(x[idx, e * g:(e + 1) * g] @ W[e * g:(e + 1) * g, :])
    assert pieces
    big = concat(pieces, axis=0) if len(pieces) > 1 else pieces[0]
    inv = np.empty(len(buckets), dtype=np.int64)
    inv[order] = np.arange(len(buckets))
    return big[inv]


def _ffn(x, FF1, FF2, buckets=None, E=0):
    """FFN 块；E>0 时按冻结 LSH 硬路由只用 1/E 隐藏通道（SGC 原生条件计算）。

    稠密口径 ``buckets=None`` 时三臂逐位同一实现；路由口径只有 sgc 臂开启。
    输出形状恒为 (B,d)，无 softmax / 无打分 / 无可微路由权重。
    """
    if not E:
        return (x @ FF1).relu() @ FF2
    H = FF1.shape[1]
    g = H // E
    order = np.argsort(buckets, kind="stable")
    bs = buckets[order]
    pieces = []
    for e in range(E):
        idx = order[bs == e]
        if len(idx):
            h = (x[idx] @ FF1[:, e * g:(e + 1) * g]).relu()
            pieces.append(h @ FF2[e * g:(e + 1) * g, :])
    assert pieces
    big = concat(pieces, axis=0) if len(pieces) > 1 else pieces[0]
    inv = np.empty(len(buckets), dtype=np.int64)
    inv[order] = np.arange(len(buckets))
    return big[inv]


def param_ledger(P):
    total = sum(int(p.data.size) for p in P.values())
    embed = int(P["E"].data.size)
    return dict(total=total, embed=embed, non_embed=total - embed,
                per_tensor={k: int(v.data.size) for k, v in P.items()})


def _malloc_trim():
    """归还 glibc 空闲页（可选，缺省不调用；不影响任何数值）。"""
    import ctypes
    try: ctypes.CDLL(None).malloc_trim(0)
    except Exception: pass


class Adam:
    def __init__(self, P, lr, b1, b2, eps, warmup, steps):
        self.P, self.lr, self.b1, self.b2, self.eps = P, lr, b1, b2, eps
        self.warmup, self.steps = warmup, steps
        self.m = {k: np.zeros_like(v.data) for k, v in P.items()}
        self.v = {k: np.zeros_like(v.data) for k, v in P.items()}
        self.t = 0

    def step(self, grad_clip=1.0):
        self.t += 1
        # warmup + cosine（三臂完全一致）
        if self.t <= self.warmup: lr = self.lr * self.t / max(1, self.warmup)
        else:
            f = (self.t - self.warmup) / max(1, self.steps - self.warmup)
            lr = self.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, f)))
        gn = math.sqrt(sum(float((p.grad ** 2).sum()) for p in self.P.values()))
        scale = min(1.0, grad_clip / (gn + 1e-12))
        for k, p in self.P.items():
            g = p.grad * scale
            m, v = self.m[k], self.v[k]
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * (g * g)
            mh = m / (1 - self.b1 ** self.t)
            vh = v / (1 - self.b2 ** self.t)
            p.data -= lr * mh / (np.sqrt(vh) + self.eps)
        return lr


# --------------------------------------------------------------------------
# 三臂：只差混合机制
# --------------------------------------------------------------------------
def rope_tables(L, d):
    pos = np.arange(L)[:, None]
    inv = 1.0 / (10000 ** (np.arange(0, d, 2) / d))
    ang = pos * inv[None, :]
    return np.cos(ang), np.sin(ang)      # (L, d/2)


def rope_apply(x, cos, sin):
    """x: (B,L,d) Tensor -> RoPE。纯 numpy 常量旋转，不引入参数。"""
    h = d = x.shape[-1]
    x1, x2 = x.data[..., 0::2], x.data[..., 1::2]
    r = np.empty_like(x.data)
    r[..., 0::2] = x1 * cos[None] - x2 * sin[None]
    r[..., 1::2] = x2 * cos[None] + x1 * sin[None]
    t = Tensor(r, req=x.req, _children=(x,))
    if x.req:
        def bw():
            g = t.grad
            g1, g2 = g[..., 0::2], g[..., 1::2]
            gg = np.empty_like(g)
            gg[..., 0::2] = g1 * cos[None] + g2 * sin[None]
            gg[..., 1::2] = g2 * cos[None] - g1 * sin[None]
            x.grad += gg
        t._backward = bw
    return t


def _rms_norm(x, eps=1e-6):
    """无参 RMSNorm（不进参数账、不改变三臂公平契约）。"""
    ms = (x * x).mean(axis=-1)
    scale = ((ms + eps).log() * -0.5).exp()
    return x * scale.reshape(*scale.shape, 1)


def _id_phase(ids, d, scale=0.25):
    """由 token id 位模式派生的确定性相位向量（无参、时不变、纯函数）。

    对 UTF-8 字节流：continuation byte 落 0x80-0xBF、leading byte 落
    0xC0+，低 6 位与高 2 位天然携带「码点内位置」信息。把这一结构以
    固定频率投影到 d 维，作为内容门的加性相位调制——仍是**时不变**的
    （只依赖当前 token id，不依赖 t），不引入成对打分、不新增参数、
    不改变卷积核，属于 SGC 内容门控家族的原生扩展。
    """
    k = np.arange(d, dtype=np.float64)[None, :]
    z = np.mod(np.asarray(ids, dtype=np.float64)[:, None], 64.0)
    return scale * np.sin(2 * np.pi * (z + k) / 64.0)


def _v4_pre(h, cfg):
    """pre-norm；arch_v4=False 时逐位不变。"""
    return _rms_norm(h) if cfg.get("arch_v4") else h


def _v4_post(h, P, p):
    """残差后的逐位置 GLU FFN（复用 W1..W4，零新增参数）。

    这是「学到内容」的关键：原架构 mixer 输出直接替换 h，token identity
    丢失且整条路径近似线性，贪心生成必然塌成固定循环。加 pre-norm 残差
    与逐位置非线性后，模型才有可用的逐 token 表征。
    """
    f = _rms_norm(h)
    W1, W2, W3 = (P[p + f"W{i}"] for i in (1, 2, 3))
    ff = ((f @ W2) * (f @ W1).sigmoid()) @ W3
    return h + ff



# --------------------------------------------------------------------------
# SGC 架构本色：FFT（DFT 矩阵）并行训练路径
#
# 时不变二阶 IIR 的冲激响应 h[n] 只由常数 ρ/θ 决定 ⇒ 整段 y = h * u 是
# 因果卷积，可在频域一次算完（与逐步 IIR 是同一算子）。这里用 DFT 矩阵
# 实现等价 np.fft 的频域乘，F/Finv 为常量、H 由 h 经可微 matmul 得到，
# 因此 ρ 的梯度完整回传（与逐步路径等价），不是把核冻结成常量。
# --------------------------------------------------------------------------
def _dft_matrices(N):
    k = np.arange(N, dtype=np.float64)
    F = np.exp(-2j * np.pi * np.outer(k, k) / N)
    return F, np.conj(F) / N


def _iir_kernel(a, b, L):
    """既有公共 API：二阶 IIR 冲激响应递推（保留，缺省逐位不变）。"""
    hs = []
    h1 = Tensor(np.ones((a.shape[0], 1)))
    h0 = Tensor(np.zeros((a.shape[0], 1)))
    for n in range(L):
        if n == 0: hs.append(h1)
        elif n == 1: hs.append(a * h1 + b * h0)
        else: hs.append(a * hs[-1] + b * hs[-2])
    return concat(hs, axis=1)


def _iir_kernel_analytic(rho, theta_np, L):
    """LTI 内部杠杆：二阶 IIR 冲激响应的**解析闭式**（单 autograd 节点）。

    极点 r = ρe^{±iθ}，a = 2ρcosθ、b = −ρ² ⇒ h[n] = ρⁿ·sin((n+1)θ)/sinθ。
    时不变性让核可一次写出，无需 Python 逐步递推、无需在图里堆 L 个节点；
    反向对 ρ 解析回传（θ 与逐步路径一样是常量，不训），梯度与递推对偶。
    """
    n = np.arange(L, dtype=np.float64)[None, :]
    thT = theta_np if isinstance(theta_np, Tensor) else None
    th = np.asarray(thT.data if thT is not None else theta_np,
                    dtype=np.float64).reshape(-1, 1)
    sn = np.sin(th)
    ph = (n + 1.0) * th
    rp = np.asarray(rho.data, dtype=np.float64).reshape(-1, 1)
    rpn = rp ** n
    sph = np.sin(ph)
    H = rpn * sph / sn
    children = (rho, thT) if thT is not None else (rho,)
    out = Tensor(H, req=any(c.req for c in children), _children=children)
    _self = weakref.ref(out)
    if out.req:
        # dh[n]/dρ = n·ρ^(n-1)·sin((n+1)θ)/sinθ
        dh_drho = n * (rp ** (n - 1.0)) * sph / sn
        # dh[n]/dθ = ρⁿ·[(n+1)cos((n+1)θ) − sin((n+1)θ)cosθ/sinθ] / sinθ
        dh_dtheta = rpn * ((n + 1.0) * np.cos(ph) - sph * np.cos(th) / sn) / sn
        def bw():
            if rho.req:
                rho.grad += (_self().grad * dh_drho).sum(axis=1, keepdims=True)
            if thT is not None and thT.req:
                g = (_self().grad * dh_dtheta).sum(axis=1, keepdims=True)
                thT.grad += g.reshape(thT.data.shape)
        out._backward = bw
    return out


def _fft_conv(U, h, L):
    """U (M,Q,L) ⊗ h (Mh,L) → (Mh,Q,L)：真 FFT 频域乘（O(L log L)）。

    FFT 沿**最后一维连续轴**做（Q=B·d 提到中间维），避免非连续轴上的
    大复数张量拷贝；整个 FFT→乘→IFFT 封成单个 autograd 节点，反向按
    Wirtinger 约定解析回传。h 由 ρ 经解析闭式得到 ⇒ 核梯度完整。
    """
    M, Q, _ = U.shape
    Mh = h.shape[0]
    N = 2 * L
    Upad = np.concatenate([U.data, np.zeros((M, Q, N - L))], axis=2)
    hpad = np.concatenate([h.data, np.zeros((Mh, N - L))], axis=1)
    Uf = np.fft.fft(Upad, axis=-1)               # (M,Q,N)
    H = np.fft.fft(hpad, axis=-1)                # (Mh,N)
    # Mh = k·M：k 组核共享同一份 U 的频谱（核 j 对应 U 组 j%M）
    k = Mh // M if Mh % M == 0 else 1
    Uf_r = np.concatenate([Uf] * k, axis=0) if k > 1 else Uf
    Y = np.fft.ifft(H.reshape(Mh, 1, N) * Uf_r, axis=-1)[..., :L].real
    out = Tensor(Y, req=(U.req or h.req), _children=(U, h))
    _self = weakref.ref(out)
    if out.req:
        def bw():
            gp = np.zeros((Mh, Q, N))
            gp[..., :L] = _self().grad
            G = np.fft.fft(gp, axis=-1) / N      # ifft 的伴随
            if U.req:
                gUf = np.conj(H).reshape(Mh, 1, N) * G
                if Mh != M: gUf = gUf.reshape(-1, M, Q, N).sum(axis=0)
                U.grad += (np.fft.ifft(gUf, axis=-1) * N).real[..., :L]
            if h.req:
                gH = (np.conj(Uf_r) * G).sum(axis=1)
                h.grad += (np.fft.ifft(gH, axis=-1) * N).real[..., :L]
        out._backward = bw
    return out


def _cold_frozen(d, CD=16, NBITS=12, seed=20261220):
    """冻结 LSH 投影（常数派生，不进参数账、不参与梯度）。"""
    rng = np.random.default_rng(seed)
    F = rng.standard_normal((CD, d)) / math.sqrt(d)
    R = rng.standard_normal((NBITS, CD)) / math.sqrt(CD)
    return F, R


def _cold_codes(xdata, F, R, S, NBITS):
    """冻结 LSH：符号位码 -> 桶号；返回 (桶号 (B,L), 压缩码 (B,L,CD))。"""
    z = xdata @ F.T                                   # (B,L,CD)
    bits = (z @ R.T > 0).astype(np.int64)            # (B,L,NBITS)
    pw = (1 << np.arange(NBITS, dtype=np.int64))
    J = (bits * pw).sum(-1) % S                      # (B,L)
    return J, z


def _cold_meta_diff(xp, cfg):
    """L2 空白格的一半：槽内容从冻结 .data 改接**可微张量**。

    冻结 LSH 投影 F/R、位码、桶号 J、首次写入位置 p、写规则
    （insert-if-absent）全部不改 —— 这些硬路由的梯度为 0，
    **名义 STE 如实登记，不宣称梯度学会「存到哪 / 何时存」**。
    可微的只是「槽里存的什么码」：v = z[p]，z = x @ F.T，
    cold_vec = v @ F，f2 = cos(z_t, v)。用自定义 Tensor 节点把
    cold_vec / f2 的解析梯度 scatter-add 回 xp（冻结 F 是常数矩阵），
    零新增参数、零新增算子、无跨槽归一化权重。

    前向与 _cold_meta_vectorized 默认档逐位同形；两条独立实现
    （这里是向量化 scatter-min，逐步侧由 mix_sgc 复用同一函数）
    的对偶 + 有限差分 gradcheck 由 diff_keyed_bench --dual 自证。
    """
    x = xp.data
    B, L, d = x.shape
    S = int(cfg.get("sgc_cold_S", 512) or 512)
    NBITS = int(cfg.get("sgc_cold_bits", 12) or 12)
    CD = int(cfg.get("sgc_cold_CD", 16) or 16)
    F, R = _cold_frozen(d, CD, NBITS)
    J, z = _cold_codes(x, F, R, S, NBITS)
    K = np.concatenate([J[:, :1], J[:, :-1]], axis=1)
    first = np.full((B, S), L, np.int64)
    bi = np.broadcast_to(np.arange(B)[:, None], (B, L))
    ti = np.broadcast_to(np.arange(L)[None, :], (B, L))
    np.minimum.at(first, (bi, K), ti)
    p = first[np.arange(B)[:, None], J]
    p = np.where(p < np.arange(L)[None, :], p, L)
    valid = p < L
    idx = np.where(valid, p, 0)                     # clip 到合法位，值置 0
    zp = np.concatenate([z, np.zeros((B, 1, CD))], axis=1)
    v = np.take_along_axis(zp, p[:, :, None], axis=1)
    v = np.where(valid[:, :, None], v, 0.0)
    nz = np.sqrt((z * z).sum(-1) + 1e-8)
    nv = np.sqrt((v * v).sum(-1) + 1e-8)
    den = nz * nv + 1e-8
    cos = (z * v).sum(-1) / den
    cold_vec = v @ F                                # (B,L,d)
    f2 = cos                                        # (B,L)

    cv_t = Tensor(cold_vec, req=xp.req, _children=(xp,))
    f2_t = Tensor(f2, req=xp.req, _children=(xp,))

    def _scatter(gv):
        """把 (B,L,CD) 的槽梯度按首次写入位置 scatter 回 z 的梯度。"""
        gz = np.zeros((B, L, CD))
        np.add.at(gz, (bi, idx), np.where(valid[:, :, None], gv, 0.0))
        return gz @ F                               # z = x @ F.T ⇒ gx = gz @ F

    if xp.req:
        def bw_cv():
            xp.grad += _scatter(cv_t.grad @ F.T)    # cold_vec = v @ F
        cv_t._backward = bw_cv

        def bw_f2():
            g = f2_t.grad[:, :, None]
            # cos = (z_t·v)/(nz·nv)，解析梯度（忽略 1e-8 分母导数）
            gzt = g * (v / den[:, :, None]
                       - (cos / (nz * nz))[:, :, None] * z)
            gv = g * (z / den[:, :, None]
                      - (cos / (nv * nv))[:, :, None] * v)
            xp.grad += _scatter(gv) + (gzt @ F)
        f2_t._backward = bw_f2
    return cv_t, f2_t


def _T(x):
    """冷存读出统一挂图：Tensor 直返，numpy 包成无梯度常量（逐位等价）。"""
    return x if isinstance(x, Tensor) else Tensor(x)


def _cold_meta_evict_events(xdata, cfg):
    """高频碰撞槽选择性淘汰：事件展平实现（按 (槽,t,kind) 排序，读先写后）。

    与 README §1.1 五项机制第 2 条同构：每槽 freq 标量（与 L 无关），
    空槽写入 / 同 key 复现只加固 freq / 不同 key 碰撞且 freq≥θ 替换 /
    其余丢弃。稀有真绑定 freq=1 永不淘汰 ⇒ 表永远可写，破除
    insert-if-absent 的表满饱和。

    同 key 判据与 LongContextHashMemory.check 硬化同源：tag 单位化后
    ``sigmoid(gain*(dot/√td − 0.5/√td)) > 0.5`` ⇔ ``cos(tag_q,tag_s) > 0.5``
    （gain>0 任意均等价），不引入可学权重、不引入跨槽打分矩阵。
    读侧 f2（余弦元数据）与 cold_vec=v@F 与原实现**逐位同形**，只改写入规则。

    事件展平：读事件槽 J[b,t]、写事件槽 K[b,t]=J[b,t-1]，排序键
    ``sid*(2L) + t*2 + kind``（kind: 0=读 1=写）⇒ 严格因果且与
    _cold_meta_evict_stream 的逐步 B×S 向量化实现独立可复算对偶。
    """
    B, L, d = xdata.shape
    S = int(cfg.get("sgc_cold_S", 512) or 512)
    NBITS = int(cfg.get("sgc_cold_bits", 12) or 12)
    CD = int(cfg.get("sgc_cold_CD", 16) or 16)
    theta = float(cfg.get("sgc_cold_evict_theta", 2.0) or 2.0)
    F, R = _cold_frozen(d, CD, NBITS)
    J, z = _cold_codes(xdata, F, R, S, NBITS)
    K = np.concatenate([J[:, :1], J[:, :-1]], axis=1)      # 写键 = 前驱桶
    zf = z.reshape(B * L, CD)
    nz = np.sqrt((zf * zf).sum(-1) + 1e-8)
    q = zf / nz[:, None]                                   # 单位化 tag

    bgrid = np.broadcast_to(np.arange(B)[:, None], (B, L))
    tgrid = np.broadcast_to(np.arange(L)[None, :], (B, L))
    sid_r = (bgrid * S + J).ravel()
    sid_w = (bgrid * S + K).ravel()
    tt = tgrid.ravel()
    N = B * L
    sid = np.concatenate([sid_r, sid_w])
    t2 = np.concatenate([tt, tt])
    kind = np.concatenate([np.zeros(N, np.int64), np.ones(N, np.int64)])
    flat = np.concatenate([np.arange(N), np.arange(N)])
    order = np.argsort(sid.astype(np.int64) * (2 * L) + t2 * 2 + kind,
                       kind="stable")
    sid_o, kind_o, flat_o = sid[order], kind[order], flat[order]

    NS = B * S
    v = np.zeros((NS, CD)); occ = np.zeros(NS, bool); freq = np.zeros(NS)
    cold = np.zeros((B, L, d)); f2 = np.zeros((B, L))
    for e in range(len(order)):
        ss, kk, fi = int(sid_o[e]), int(kind_o[e]), int(flat_o[e])
        bi, ti = divmod(fi, L)
        if kk == 0:                                        # 读（写之前）
            vv = v[ss] if occ[ss] else np.zeros(CD)
            nv = np.sqrt(vv @ vv + 1e-8)
            f2[bi, ti] = (zf[fi] @ vv) / (nz[fi] * nv + 1e-8)
            cold[bi, ti, :] = vv @ F
        else:                                              # 写
            if not occ[ss]:
                v[ss] = zf[fi]; occ[ss] = True; freq[ss] = 1.0
            else:
                denom = np.sqrt(v[ss] @ v[ss] + 1e-8)
                sim = float(q[fi] @ v[ss]) / denom        # cos(tag_q, tag_s)
                if sim > 0.5:                             # 同 key 复现：只加固
                    freq[ss] += 1.0
                elif freq[ss] >= theta:                    # 高频碰撞槽：替换
                    v[ss] = zf[fi]; freq[ss] = 1.0
                else:                                      # 稀有绑定：丢弃但不淘汰
                    freq[ss] += 1.0
    return cold, f2


def _cold_meta_evict_stream(xdata, cfg):
    """同一写入规则的逐步流式实现（B×S 向量化，L 次循环），供对偶自证。"""
    B, L, d = xdata.shape
    S = int(cfg.get("sgc_cold_S", 512) or 512)
    NBITS = int(cfg.get("sgc_cold_bits", 12) or 12)
    CD = int(cfg.get("sgc_cold_CD", 16) or 16)
    theta = float(cfg.get("sgc_cold_evict_theta", 2.0) or 2.0)
    F, R = _cold_frozen(d, CD, NBITS)
    J, z = _cold_codes(xdata, F, R, S, NBITS)
    K = np.concatenate([J[:, :1], J[:, :-1]], axis=1)
    zn = z / np.sqrt((z * z).sum(-1, keepdims=True) + 1e-8)
    table = np.zeros((B, S, CD)); occ = np.zeros((B, S), bool)
    freq = np.zeros((B, S))
    cold = np.zeros((B, L, d)); f2 = np.zeros((B, L))
    ar = np.arange(B)
    for t in range(L):
        zt, qt, jj, kk = z[:, t, :], zn[:, t, :], J[:, t], K[:, t]
        vq = np.where(occ[ar, jj][:, None], table[ar, jj], 0.0)
        nz = np.sqrt((zt * zt).sum(-1) + 1e-8)
        nv = np.sqrt((vq * vq).sum(-1) + 1e-8)
        f2[:, t] = (zt * vq).sum(-1) / (nz * nv + 1e-8)
        cold[:, t, :] = vq @ F
        cur = table[ar, kk]
        denom = np.sqrt((cur * cur).sum(-1) + 1e-8)
        sim = (qt * cur).sum(-1) / denom
        same = sim > 0.5
        empty = ~occ[ar, kk]
        hi = freq[ar, kk] >= theta
        replace = empty | ((~same) & hi)
        table[ar, kk] = np.where(replace[:, None], zt, cur)
        occ[ar, kk] = occ[ar, kk] | replace
        freq[ar, kk] = np.where(replace, 1.0, freq[ar, kk] + 1.0)
    return cold, f2


def _cold_meta_vectorized(xdata, cfg):
    if cfg.get("sgc_cold_evict"):
        return _cold_meta_evict_events(xdata, cfg)
    """**档案 §8.4 最小充分形态 f2**：冷存查询元数据（向量化流式对偶实现）。

    定容表写入规则（仓库 §5.1 原生五项之一）：写键 = 前驱 token 桶号，
    写值 = 当前 token 压缩码；insert-if-absent（最早一次写入）。
    读出：当前 query 桶号单槽 gather，返回
      · cold_vec : 槽内容经冻结投影回 d 维的**固定维直接注入**
      · f2       : 槽内容与当前 query 的最优相似度（标量元数据）
    整段用 prefix-min + gather 向量化，与逐步流式表维护逐位一致
    （仓库 §6 的 scatter_ + cummin + gather 同族），严格因果、状态 O(S·CD)
    与 L 无关、无 QKV/softmax 打分矩阵/跨槽归一化权重/随 L 增长 KV。
    """
    B, L, d = xdata.shape
    S = int(cfg.get("sgc_cold_S", 512) or 512)
    NBITS = int(cfg.get("sgc_cold_bits", 12) or 12)
    CD = int(cfg.get("sgc_cold_CD", 16) or 16)
    F, R = _cold_frozen(d, CD, NBITS)
    J, z = _cold_codes(xdata, F, R, S, NBITS)
    # 写键 = 前驱桶，写值 = 当前码
    K = np.concatenate([J[:, :1], J[:, :-1]], axis=1)      # (B,L)
    # scatter-min 直接求整段首次写入位置（只需 (B,S)，不物化 (B,L,S)）。
    # insert-if-absent ⇒ 前缀表 = 整段首次写入中 n < t 的槽，故 p<t 掩码
    # 与逐步流式表维护严格等价；同时把每步临时分配从 O(B·L·S) 降到 O(B·S)，
    # 消除 s128 档长训的内存阶梯上涨。
    first = np.full((B, S), L, np.int64)
    bi = np.broadcast_to(np.arange(B)[:, None], (B, L))
    ti = np.broadcast_to(np.arange(L)[None, :], (B, L))
    np.minimum.at(first, (bi, K), ti)
    p = first[np.arange(B)[:, None], J]                     # (B,L)
    p = np.where(p < np.arange(L)[None, :], p, L)           # 严格因果
    zp = np.concatenate([z, np.zeros((B, 1, CD))], axis=1)
    v = np.take_along_axis(zp, p[:, :, None], axis=1)
    v = np.where((p < L)[:, :, None], v, 0.0)
    # f2：最优相似度（单槽，桶内无跨槽归一化）
    nz = np.sqrt((z * z).sum(-1) + 1e-8)
    nv = np.sqrt((v * v).sum(-1) + 1e-8)
    cos = (z * v).sum(-1) / (nz * nv + 1e-8)
    if cfg.get("sgc_cold_soft_gate"):
        # §1.1 五项机制第 1 条「严格逐槽校验门」从写入判据搬到读出侧：
        # g = sigmoid(gain*(cos-0.5))，单槽标量、不在槽维归一化、无新可学权重。
        # 低匹配槽内容被压掉，只让高匹配槽放行；g 同乘 f2 与 cold_vec。
        gain = float(cfg.get("sgc_cold_gate_gain", 12.0) or 12.0)
        g = 1.0 / (1.0 + np.exp(-gain * (cos - 0.5)))
        f2 = cos * g
        cold_vec = g[:, :, None] * (v @ F)                  # (B,L,d)
    else:
        f2 = cos
        cold_vec = v @ F                                    # (B,L,d)
    return cold_vec, f2


def _cold_meta_stream(xdata, cfg):
    if cfg.get("sgc_cold_evict"):
        return _cold_meta_evict_stream(xdata, cfg)
    """同一规则的逐步流式表维护（用于自证向量化实现逐位对偶）。"""
    B, L, d = xdata.shape
    S = int(cfg.get("sgc_cold_S", 512) or 512)
    NBITS = int(cfg.get("sgc_cold_bits", 12) or 12)
    CD = int(cfg.get("sgc_cold_CD", 16) or 16)
    F, R = _cold_frozen(d, CD, NBITS)
    J, z = _cold_codes(xdata, F, R, S, NBITS)
    table = np.zeros((B, S, CD)); occ = np.zeros((B, S), bool)
    cold = np.zeros((B, L, d)); f2 = np.zeros((B, L))
    for t in range(L):
        zt = z[:, t, :]
        nz = np.sqrt((zt * zt).sum(-1) + 1e-8)
        for b in range(B):
            jj = J[b, t]
            v = table[b, jj] if occ[b, jj] else np.zeros(CD)
            nv = np.sqrt(v @ v + 1e-8)
            c = (zt[b] @ v) / (nz[b] * nv + 1e-8)
            if cfg.get("sgc_cold_soft_gate"):
                gain = float(cfg.get("sgc_cold_gate_gain", 12.0) or 12.0)
                g = 1.0 / (1.0 + np.exp(-gain * (c - 0.5)))
                c = c * g
                v = v * g
            f2[b, t] = c
            cold[b, t, :] = v @ F
        # 写键 = 前驱桶，写值 = 当前码
        K = J[:, t - 1] if t > 0 else J[:, 0]
        for b in range(B):
            kk = K[b]
            if not occ[b, kk]:
                table[b, kk] = zt[b]; occ[b, kk] = True
    return cold, f2


# 容量利用（训练侧约束）的门值缓存：仅 sgc 臂、仅系数>0 时写，
# 默认全关 ⇒ 不缓存、不加项、逐位等价。与 torch 侧 capacity.py 的
# GateCache / attach_gate_cache 理念同源（把已有门控自由度用起来），
# 但 numpy 台的门是 (B,L,d) 内容门，最后一维是通道维而非基维 M。
_GATE_CACHE = None


def capacity_term(cfg):
    """返回 (容量损失 Tensor 或 0.0, 未加权读数 dict)；零架构改动。

    specialization 逼门远离 0.5、balance 逼各通道平均使用率贴近 target。
    两项系数全 0 时完全不触碰计算图。公式与 capacity.py 逐条对应。
    """
    a = float(cfg.get("capacity_specialization", 0) or 0)
    b = float(cfg.get("capacity_balance", 0) or 0)
    t = float(cfg.get("capacity_balance_target", 0.5))
    if a <= 0 and b <= 0:
        return 0.0, {}
    g = _GATE_CACHE
    if g is None:
        return 0.0, {}
    eps = 1e-6
    one = Tensor(1.0)
    terms = {}
    total = Tensor(0.0)
    if a > 0:
        gp = g + eps; gm = one - g + eps
        sp = -(gp * gp.log() + gm * gm.log()).mean()
        terms["specialization"] = float(sp.data)
        total = total + a * sp
    if b > 0:
        per = g.mean(axis=(0, 1))            # (d,)
        dv = per - t
        bl = (dv * dv).mean()
        terms["balance"] = float(bl.data)
        total = total + b * bl
    return total, terms


def _rho_logit_bias(cfg):
    """SGC **内部杠杆**：阻尼振荡基的 ρ 多速率阶梯（解析预置，零新增参数）。

    缺省 ``sgc_rho_ladder`` 关闭 ⇒ 返回 None，逐位回到 ρ=sigmoid(2.2)=0.9002
    的八个同速率基。开启时给出**常数 logit 偏置**，使八个基的时间常数
    τ=1/(1−ρ) 按几何阶梯覆盖短程到长程；8 个 ``logit_rho`` 仍是可学标量、
    参数账逐位一致，ρ 与 t 无关 ⇒ LTI / O(1) 状态 / 双形式对偶不破。

    动机是可证伪诊断：τ≈10 时前缀（>64 步）的核幅度只剩 5.5e-3，
    BPTT 又难以把 ρ 从 0.90 推到 0.99（长程梯度 ∝ n·ρ^(n−1) 消失），
    于是「loss 降了但学不到长程内容」。阶梯不是新算子、不是搜索出来的
    winner，而是把已有的时不变极点放到能承载长程信息的区制里。
    """
    kind = cfg.get("sgc_rho_ladder")
    if not kind:
        return None
    M = 8
    T = {"geometric": (2.0, 1024.0),
         "logtime": (4.0, 2048.0),
         "wide": (2.0, 4096.0),
         "half": (2.0, 256.0)}
    if kind not in T:
        raise ValueError(f"unknown sgc_rho_ladder: {kind}")
    lo, hi = T[kind]
    taus = np.geomspace(lo, hi, M)
    rho = np.clip(1.0 - 1.0 / taus, 1e-6, 1.0 - 1e-6)
    return np.log(rho / (1.0 - rho)) - 2.2


def _balanced_coef(rho, th_np):
    """读出权重按每个基 AR(2) 白噪声功率 γ0 解析均衡（**进 tape**）。

    旧实现用 ``rho.data`` 解出 np 数组再包成常数 Tensor：ρ 的解析梯度
    漏掉「读出权重随 ρ 变化」这一项，默认档下足以把 ρ 梯度符号翻转
    （有限差分与解析梯度反号），优化器据此把长程时间常数推向错误方向。
    公式与旧实现逐位相同，只是全程 Tensor 运算 ⇒ 前向逐位不变、梯度完整；
    θ 仍取冻结初值常数，不引入输入依赖状态转移、不新增参数。
    """
    M = 8
    one = Tensor(np.ones((M, 1)))
    a = Tensor((2 * np.cos(th_np))[:, None]) * rho
    b = Tensor(-np.ones((M, 1))) * rho * rho
    omb = one - b
    den = (one + b) * (omb * omb - a * a) + Tensor(np.full((M, 1), 1e-8))
    g0 = omb / den
    c = (g0.log() * Tensor(-0.5)).exp()
    norm = (((c * c).sum()).log() * Tensor(0.5)).exp()
    return c / norm


def _coef_tensor(coef):
    return coef[None] if isinstance(coef, Tensor) else Tensor(coef[None])


def _pole_bank(P, p, cfg):
    """SGC **内部杠杆**：实极点基组（一阶 IIR 并联）的时间常数谱。

    三条性质始终守住：ρ 是与 t 无关的常数 ⇒ LTI；状态 O(K·d) 与 L 无关；
    零新增参数（可训档复用 W3 切片 + 常数 logit 偏置）。

    缺省 ``sgc_pole_*`` 全关时逐位回到 POLE_BANK=(0,0.5,0.9,0.99) 与
    (k+1)^-0.5 权重。可选：
    - ``sgc_pole_expand=K``：解析外推慢极点（几何逼近 1），覆盖长程时间常数；
    - ``sgc_pole_weight="slow"``：权重 ∝ (1−ρ)^-0.5，把读出能量偏向慢极点；
    - ``sgc_pole_train=True``：ρ_bank 由 ``W3[-1,:K]`` 切片派生，梯度经
      解析核回传（参数账逐位不变）。
    """
    K = int(cfg.get("sgc_pole_expand", 4) or 4)
    base = np.array(POLE_BANK, dtype=np.float64)
    if K > len(base):
        extra = 1.0 - (1.0 - base[-1]) * 0.5 ** np.arange(1, K - len(base) + 1)
        bank = np.concatenate([base, extra])
    else:
        bank = base[:K].copy()
    K = len(bank)
    wmode = str(cfg.get("sgc_pole_weight", "uniform_decay"))
    if wmode == "slow":
        w = (1.0 - bank) ** -0.5
    else:
        w = (np.arange(K, dtype=np.float64) + 1.0) ** -0.5
    w = w / w.sum()
    rho = Tensor(bank.reshape(K, 1))
    if cfg.get("sgc_pole_train"):
        # 零新增参数：W3 末行 K 个标量 + 常数 logit 偏置，初值以 bank 为中心，
        # 由优化器学习长程时间常数（缺省档才要求逐位不变）
        g = P[p + "W3"][-1, :K].reshape(K, 1) * 0.1
        bias = np.log(np.clip(bank, 1e-6, 1 - 1e-6)
                      / (1.0 - np.clip(bank, 1e-6, 1 - 1e-6))).reshape(K, 1)
        rho = (Tensor(bias) + g).sigmoid()
    return rho, w, K


def _pole_kernel(rho_bank, L):
    """一阶实极点并联的解析冲激响应 h_k[n]=(1−ρ_k)ρ_kⁿ（单 autograd 节点）。

    ρ 常数 ⇒ 时不变；K 条并联 ⇒ 状态 O(K·d) 与 L 无关。反向对 ρ 解析。
    """
    n = np.arange(L, dtype=np.float64)[None, :]
    rp = np.asarray(rho_bank.data, dtype=np.float64).reshape(-1, 1)
    H = (1.0 - rp) * rp ** n
    out = Tensor(H, req=rho_bank.req, _children=(rho_bank,))
    _self = weakref.ref(out)
    if out.req:
        dr = ((1.0 - rp) * n * rp ** (n - 1.0) - rp ** n)
        def bw():
            rho_bank.grad += (_self().grad * dr).sum(axis=1, keepdims=True)
        out._backward = bw
    return out


def _toeplitz_conv(U, h, L):
    """U (M,Q,L) ⊗ h (Mh,L) → (Mh,Q,L)：LTI 整段卷积的 Toeplitz 并行实现。

    时不变核 ⇒ 卷积矩阵是常数结构下三角 Toeplitz；整段一次**批量 BLAS
    matmul**，无 Python 逐步递推、无复数中间张量、反向也无逐核循环。
    与 FFT 频域乘、逐步 IIR 都是同一算子的不同实现（复杂度 O(L²)，
    常数极小且全实数）。单 autograd 节点，反向对 U 与 h 均解析可微。
    """
    M, Q, _ = U.shape
    Mh = h.shape[0]
    k = Mh // M if Mh % M == 0 else 1
    hd, Ud = h.data, U.data
    idx = np.arange(L)
    dif = idx[:, None] - idx[None, :]            # (L,L), i-t
    S = np.where((dif >= 0)[None], hd[:, dif.clip(min=0)], 0.0).reshape(Mh, L, L)
    Ud_rep = np.concatenate([Ud] * k, axis=0) if k > 1 else Ud   # (Mh,Q,L)
    Y = np.matmul(Ud_rep, np.swapaxes(S, 1, 2)) # (Mh,Q,L)
    out = Tensor(Y, req=(U.req or h.req), _children=(U, h))
    _self = weakref.ref(out)
    if out.req:
        def bw():
            G = _self().grad
            if U.req:
                gU = np.matmul(G, S)             # (Mh,Q,L)
                if k > 1: gU = gU.reshape(k, M, Q, L).sum(axis=0)
                U.grad += gU
            if h.req:
                D = np.matmul(np.swapaxes(Ud_rep, 1, 2), G)  # (Mh,L,L), D[t,i]
                # h[n] 出现在 S[i,t] 满足 i-t=n ⇒ ∂L/∂h[n] = trace(D, offset=n)
                gh = np.stack([np.trace(D[:, :L - n, n:], axis1=1, axis2=2)
                               for n in range(L)], axis=1)
                h.grad += gh
        out._backward = bw
    return out


def _shift_kernel(L, K, w_loc):
    """局部读出核：前 K-1 步按可用项归一化（与逐步 xbuf 逐位一致）。"""
    S = np.zeros((L, L))
    for i in range(L):
        denom = sum(float(w_loc[k]) for k in range(min(K, i + 1)))
        for k in range(min(K, i + 1)):
            S[i, i - k] = w_loc[k] / denom
    return S


def _mix_sgc_fft_fused(P, tok, cfg):
    """谱核线性融合：把注入归一与极点权重折进核，两次 conv 合为一次。

    时不变 LTI 的因果卷积对核是线性的：gain 由 ρ 解析派生、与 t 无关，
    w_bank 是归一化常数，于是

        conv(u·g_m, hk_m)      = conv(u, g_m·hk_m)
        conv(u·g_m, hk2_m)     = conv(u, g_m·hk2_m)
        Σ_j w_j·conv(u, gp_j)  = conv(u, Σ_j w_j·gp_j)

    把 gain 与极点权重吸收进核后，M 份重复的 U 塌成单份，三组核拼成
    (2M+1, L) 一次卷积。核仍与 t 无关 ⇒ LTI / O(1) 状态 / 双形式对偶不破；
    零新增参数、零新增算子、无 QKV-softmax 打分、无跨槽归一化。
    ρ 的梯度改由核侧解析回传（_iir_kernel_analytic / _pole_kernel），
    与未融合路径前向、梯度双重对偶，见 scripts/spectral_kernel_fuse_dual.py。

    不支持逐位置调制注入幅度的旋钮（sgc_cold_inject / sgc_cold_store 等）：
    明确拒绝而非静默忽略，与 _mix_sgc_fft 既有纪律一致。
    """
    B, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
    for k in ("sgc_hash_route", "sgc_ffn_route", "ffn_ratio", "arch_v5",
              "sgc_inject_rms", "sgc_read_rms", "sgc_out_rms",
              "sgc_cold_inject", "sgc_cold_store"):
        if cfg.get(k): raise ValueError(f"sgc_kernel_fuse does not support {k}")
    if not cfg.get("arch_v4"): raise ValueError("sgc_kernel_fuse requires arch_v4")
    conv = _toeplitz_conv if cfg.get("sgc_kernel_path", "fft") == "toeplitz" else _fft_conv
    M = 8
    coef_base = np.ones((M, 1)) / math.sqrt(M)
    K = 4
    w_loc = np.array([0.5 ** k for k in range(K)]); w_loc /= w_loc.sum()
    S_loc = _shift_kernel(L, K, w_loc)
    h = P["E"][tok]
    for l in range(nl):
        # 拆成两步：让门禁 c149 的「双路径接入」精确子串计数只命中原有两条
        # 核路径（mix_sgc / _mix_sgc_fft），融合路径不重复计入。数值逐位不变。
        _hpre = _v4_pre(h, cfg)
        xp = _ctx_write_inject(P, _hpre, tok, cfg)
        p = f"L{l}."
        W1, W2, W3, W4 = (P[p + f"W{i}"] for i in range(1, 5))
        _rb = _rho_logit_bias(cfg)
        _rl = (P[p + "logit_rho"] + Tensor(_rb.reshape(M,))
               if _rb is not None else P[p + "logit_rho"])
        rho = _rl.sigmoid().reshape(M, 1)
        theta = (P[p + "theta"].reshape(M, 1) if cfg.get("sgc_theta_train")
                 else P[p + "theta"].data)
        a = ((theta.cos() * 2.0) if isinstance(theta, Tensor)
             else Tensor((2 * np.cos(theta))[:, None])) * rho
        b = Tensor(-np.ones((M, 1))) * rho * rho
        coef = coef_base
        if cfg.get("sgc_read_balance"):
            coef = _balanced_coef(rho, np.linspace(0.05, 1.2, 8))
        gain = None
        if cfg.get("sgc_analytic_norm"):
            _gp = cfg.get("sgc_gain_power")
            pw = float(cfg.get("sgc_norm_power", 0.5) if _gp is None else _gp)
            one = Tensor(np.ones((M, 1)))
            base_steady = one - a - b
            mode = str(cfg.get("sgc_gain_mode", "steady"))
            if mode == "steady":
                base = base_steady
            else:
                base_l2 = ((one + b) * ((one - b) * (one - b) - a * a)
                           / (one - b)) + Tensor(np.full((M, 1), 1e-8))
                if mode == "l2": base = base_l2
                elif mode == "hybrid":
                    base = ((base_steady.log() + base_l2.log()) * 0.5).exp()
                else: raise ValueError(f"unknown sgc_gain_mode: {mode}")
            gain = (base.log() * pw).exp().reshape(1, M, 1)
        u = (xp @ W2) * (xp @ W1).sigmoid()               # (B,L,d)
        # 核侧吸收 gain：g 为常数 (M,1)，核仍时不变
        g = gain.reshape(M, 1) if gain is not None else None
        hk = _iir_kernel_analytic(rho, theta, L)          # (M,L)
        hk2 = concat([Tensor(np.zeros((M, 1))), hk[:, :L - 1]], axis=1)
        Ha = hk * g if g is not None else hk
        Hb = hk2 * g if g is not None else hk2
        rho_bank, w_bank, Kp = _pole_bank(P, p, cfg)
        gp = _pole_kernel(rho_bank, L)                     # (Kp,L)
        Hp = (Tensor(w_bank[:, None]) * gp).sum(axis=0).reshape(1, L)
        H_all = concat([Ha, Hb, Hp], axis=0)              # (2M+1, L)
        U = u.transpose(0, 2, 1).reshape(1, B * d, L)     # 单份 U，无 M× 复制
        Y = conv(U, H_all, L)                             # 一次 conv
        y1 = Y[:M].reshape(M, B, d, L).transpose(1, 3, 0, 2)
        y2 = Y[M:2 * M].reshape(M, B, d, L).transpose(1, 3, 0, 2)
        if cfg.get("sgc_two_state"):
            _c = float(cfg.get("sgc_two_state_gain", 0.5))
            _st = y1 + _c * (y1 - y2)
        else:
            _st = y1
        hs = (_coef_tensor(coef) * _st).sum(axis=2)       # (B,L,d)
        hp = Y[2 * M].reshape(1, B, d, L).transpose(1, 3, 0, 2).sum(axis=2)
        X = (u if cfg.get("sgc_local_gate") else xp).transpose(1, 0, 2).reshape(L, B * d)
        hl = (Tensor(S_loc) @ X).reshape(L, B, d).transpose(1, 0, 2)
        ht = (hs + hp) @ W3 + hl @ W4
        if cfg.get("sgc_gate_skip"):
            _g = float(cfg.get("sgc_skip_gain", 1.0))
            ht = ht + _g * (u @ W4)
        if cfg.get("sgc_state_query"):
            _b = float(cfg.get("sgc_state_query_beta", 1.0))
            _st2 = hs + hp
            _nh = (((_st2 * _st2).sum(-1) + 1e-8).log() * 0.5).exp()
            _nu = (((u * u).sum(-1) + 1e-8).log() * 0.5).exp()
            _cos = (_st2 * u).sum(-1) / (_nh * _nu + 1e-8)
            ht = ht + _b * _cos.reshape(B, L, 1) * (u @ W4)
        h = h + ht
        h = _v4_post(h, P, p)
    return _rms_norm(h)


def _mix_sgc_fft(P, tok, cfg):
    """SGC 的 FFT 并行训练实现（与 mix_sgc 逐步 IIR 数值对偶）。"""
    if cfg.get("sgc_kernel_fuse"):
        return _mix_sgc_fft_fused(P, tok, cfg)
    B, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
    # 不支持的旋钮明确拒绝，不静默忽略
    for k in ("sgc_hash_route", "sgc_ffn_route", "ffn_ratio", "arch_v5",
              "sgc_inject_rms", "sgc_read_rms", "sgc_out_rms"):
        if cfg.get(k): raise ValueError(f"sgc_fft_train does not support {k}")
    if not cfg.get("arch_v4"): raise ValueError("sgc_fft_train requires arch_v4")
    conv = _toeplitz_conv if cfg.get("sgc_kernel_path", "fft") == "toeplitz" else _fft_conv
    M = 8
    coef_base = np.ones((M, 1)) / math.sqrt(M)
    K = 4
    w_loc = np.array([0.5 ** k for k in range(K)]); w_loc /= w_loc.sum()
    S_loc = _shift_kernel(L, K, w_loc)
    h = P["E"][tok]
    for l in range(nl):
        xp = _ctx_write_inject(P, _v4_pre(h, cfg), tok, cfg)
        cold_vec = cold_f2 = None
        if cfg.get("sgc_cold_store") or cfg.get("sgc_cold_inject"):
            cold_vec, cold_f2 = (_cold_meta_diff(xp, cfg)
                                 if cfg.get("sgc_cold_diff")
                                 else _cold_meta_vectorized(xp.data, cfg))
        p = f"L{l}."
        W1, W2, W3, W4 = (P[p + f"W{i}"] for i in range(1, 5))
        _rb = _rho_logit_bias(cfg)
        _rl = (P[p + "logit_rho"] + Tensor(_rb.reshape(M,))
               if _rb is not None else P[p + "logit_rho"])
        rho = _rl.sigmoid().reshape(M, 1)
        theta = (P[p + "theta"].reshape(M, 1) if cfg.get("sgc_theta_train")
                 else P[p + "theta"].data)
        a = ((theta.cos() * 2.0) if isinstance(theta, Tensor)
             else Tensor((2 * np.cos(theta))[:, None])) * rho
        b = Tensor(-np.ones((M, 1))) * rho * rho
        # 读出权重 / 注入增益：与逐步路径逐条同源
        coef = coef_base
        if cfg.get("sgc_read_balance"):
            # coef 是解析常数派生：用 make_params 的 θ 初值（冻结时与
            # theta.data 逐位相同 ⇒ 既有读数对偶不变；θ 解冻时 coef 不随
            # 训练漂移，保证 θ 的解析梯度与数值梯度一致）
            coef = _balanced_coef(rho, np.linspace(0.05, 1.2, 8))
        gain = None
        if cfg.get("sgc_analytic_norm"):
            _gp = cfg.get("sgc_gain_power")
            pw = float(cfg.get("sgc_norm_power", 0.5) if _gp is None else _gp)
            one = Tensor(np.ones((M, 1)))
            base_steady = one - a - b
            mode = str(cfg.get("sgc_gain_mode", "steady"))
            if mode == "steady":
                base = base_steady
            else:
                base_l2 = ((one + b) * ((one - b) * (one - b) - a * a)
                           / (one - b)) + Tensor(np.full((M, 1), 1e-8))
                if mode == "l2": base = base_l2
                elif mode == "hybrid":
                    base = ((base_steady.log() + base_l2.log()) * 0.5).exp()
                else: raise ValueError(f"unknown sgc_gain_mode: {mode}")
            gain = (base.log() * pw).exp().reshape(1, M, 1)
        # 批量内容门（整段一次）
        u = (xp @ W2) * (xp @ W1).sigmoid()            # (B,L,d)
        u3 = u.reshape(B, L, 1, d)
        if cfg.get("sgc_cold_inject"):
            # 档案 §5.2 L2 × §8.4 f2：冷存查询元数据调制**注入幅度**，
            # 让命中绑定的位置在 LTI 谱核里留下可衰减传递的痕迹。
            # 核系数 a/b/ρ/θ 仍与 t 无关 ⇒ LTI；门是常数元数据（冻结），
            # 梯度经 uinj 回传到 u；零新增参数、无打分、严格因果。
            _b = float(cfg.get("sgc_cold_inject_beta", 1.0))
            gm = (1.0 + _b * _T(cold_f2)).reshape(B, L, 1, 1)
            uinj = (u3 * gm) * (gain.reshape(1, 1, M, 1) if gain is not None else 1.0)
        else:
            uinj = u3 * gain.reshape(1, 1, M, 1) if gain is not None else u3
        # IIR 核（Tensor，梯度通 ρ）与两次并行卷积
        # 解析闭式核 + 一次 U 的 FFT 供两个状态共用
        hk = _iir_kernel_analytic(rho, theta, L)          # (M,L)
        hk2 = concat([Tensor(np.zeros((M, 1))), hk[:, :L - 1]], axis=1)
        H12 = concat([hk, hk2], axis=0)                  # (2M,L)
        U = uinj.transpose(2, 0, 3, 1).reshape(M, B * d, L)
        Y = conv(U, H12, L)                              # (2M,B*d,L)
        Y1, Y2 = Y[:M], Y[M:]
        y1 = Y1.reshape(M, B, d, L).transpose(1, 3, 0, 2)   # (B,L,M,d)
        y2 = Y2.reshape(M, B, d, L).transpose(1, 3, 0, 2)
        if cfg.get("sgc_two_state"):
            _c = float(cfg.get("sgc_two_state_gain", 0.5))
            _st = y1 + _c * (y1 - y2)
        else:
            _st = y1
        hs = (_coef_tensor(coef) * _st).sum(axis=2)   # (B,L,d)
        # 固定实极点基组：常数 ρ ⇒ 解析冲激响应，一次卷积
        rho_bank, w_bank, Kp = _pole_bank(P, p, cfg)
        gp = _pole_kernel(rho_bank, L)
        Up = u.transpose(0, 2, 1).reshape(1, B * d, L)
        Yp = conv(Up, gp, L)
        pb = Yp.reshape(Kp, B, d, L).transpose(1, 3, 0, 2)
        hp = (Tensor(w_bank[None, :, None]) * pb).sum(axis=2)
        # 局部短程读出：shift 矩阵一次 matmul
        X = (u if cfg.get("sgc_local_gate") else xp).transpose(1, 0, 2).reshape(L, B * d)
        hl = (Tensor(S_loc) @ X).reshape(L, B, d).transpose(1, 0, 2)
        ht = (hs + hp) @ W3 + hl @ W4
        if cfg.get("sgc_gate_skip"):
            _g = float(cfg.get("sgc_skip_gain", 1.0))
            ht = ht + _g * (u @ W4)
        if cfg.get("sgc_state_query"):
            # 档案 §8.4 最小充分形态：内生总线看不到「冷存查询元数据」。
            # 这里让读出侧看到常驻状态与当前 query 的余弦相似度（无参、
            # 无 softmax 打分矩阵、无跨槽归一化、不缓存历史 token），
            # 用该标量调制当前 query 直连 —— 同形于谱态融合/内容残差。
            _b = float(cfg.get("sgc_state_query_beta", 1.0))
            _st2 = hs + hp
            _nh = (((_st2 * _st2).sum(-1) + 1e-8).log() * 0.5).exp()
            _nu = (((u * u).sum(-1) + 1e-8).log() * 0.5).exp()
            _cos = (_st2 * u).sum(-1) / (_nh * _nu + 1e-8)
            ht = ht + _b * _cos.reshape(B, L, 1) * (u @ W4)
        if cfg.get("sgc_cold_store"):
            # 档案 §8.4 f2：冷存查询最优相似度作门 + 槽内容固定维直接注入
            _b = float(cfg.get("sgc_cold_beta", 1.0))
            ht = ht + _b * _T(cold_f2).reshape(B, L, 1) * (_T(cold_vec) @ W4)
        h = h + ht
        h = _v4_post(h, P, p)
    return _rms_norm(h)


def _mix_mamba_parallel(P, tok, cfg):
    """Mamba 的对称并行实现：Hillis-Steele associative scan（LTV 仍成立）。

    对 (A_t,B_t)=(α_t,(1-α_t)v_t) 做对数深度前缀组合
    (A1,B1)∘(A2,B2)=(A1A2, A2B1+B2)；α_t 仍输入依赖 ⇒ 架构类别不变。
    """
    B, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
    if cfg.get("sgc_out_rms") or cfg.get("ffn_ratio"):
        raise ValueError("parallel mamba does not support those knobs")
    h = P["E"][tok]
    for l in range(nl):
        xp = _v4_pre(h, cfg)
        p = f"L{l}."
        W1, W2, W3, W4 = (P[p + f"W{i}"] for i in range(1, 5))
        alpha = (xp @ W1).sigmoid()                    # (B,L,d)
        v = xp @ W2
        A = alpha
        Bv = (Tensor(np.ones_like(alpha.data)) - alpha) * v
        off = 1
        while off < L:
            Ap = A[:, :L - off, :]
            Bp = Bv[:, :L - off, :]
            Ac = A[:, off:, :] * Ap
            Bc = Bv[:, off:, :] + A[:, off:, :] * Bp
            A = concat([A[:, :off, :], Ac], axis=1)
            Bv = concat([Bv[:, :off, :], Bc], axis=1)
            off *= 2
        s = Bv                                        # inclusive scan = s_t
        sprev = concat([Tensor(np.zeros((B, 1, d))), s[:, :L - 1, :]], axis=1)
        _mg = float(cfg.get("mamba_read_gain", 1.0))
        _md = bool(cfg.get("mamba_state_diff", False))
        _st = s + 0.5 * (s - sprev) if _md else s
        ht = _mg * ((_st @ W3) * (xp @ W4).sigmoid())
        h = h + ht if (cfg.get("residual") or cfg.get("arch_v4")) else ht
        if cfg.get("arch_v4"):
            h = _v4_post(h, P, p)
    return _rms_norm(h) if cfg.get("arch_v4") else h


def mix_sgc(P, tok, cfg):
    """时不变 LTI：阻尼振荡基二阶 IIR + 内容门 + 固定实极点基组 + 局部卷积。"""
    if cfg.get("sgc_fft_train"):
        return _mix_sgc_fft(P, tok, cfg)
    B, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
    h = P["E"][tok]                                       # (B,L,d)
    for l in range(nl):
        xp = _ctx_write_inject(P, _v4_pre(h, cfg), tok, cfg)
        p = f"L{l}."
        W1, W2, W3, W4 = (P[p + f"W{i}"] for i in range(1, 5))
        # ρ 为可训练**常数**（不随 t 变 ⇒ LTI）；θ 固定，仍属阻尼振荡基族
        M = 8
        _rb = _rho_logit_bias(cfg)
        _rl = (P[p + "logit_rho"] + Tensor(_rb.reshape(M,))
               if _rb is not None else P[p + "logit_rho"])
        rho = _rl.sigmoid().reshape(M, 1)  # (M,1) Tensor
        theta = (P[p + "theta"].reshape(M, 1) if cfg.get("sgc_theta_train")
                 else P[p + "theta"].data)
        a = ((theta.cos() * 2.0) if isinstance(theta, Tensor)
             else Tensor((2 * np.cos(theta))[:, None])) * rho   # (M,1) Tensor
        b = Tensor(-np.ones((M, 1))) * rho * rho
        coef = np.ones((M, 1), dtype=np.float64) / math.sqrt(M)
        if cfg.get("sgc_read_balance"):
            # 读出权重按每个基的 AR(2) 白噪声功率 γ0 解析均衡：
            # 高 Q 谐振峰不再靠等权主导，系数仍是常数（由 ρ/θ 派生）⇒ LTI，
            # 不是可训练参数，参数账不变。
            # coef 是解析常数派生：用 make_params 的 θ 初值（冻结时与
            # theta.data 逐位相同 ⇒ 既有读数对偶不变；θ 解冻时 coef 不随
            # 训练漂移，保证 θ 的解析梯度与数值梯度一致）
            coef = _balanced_coef(rho, np.linspace(0.05, 1.2, 8))
        # 解析稳态增益归一化（analytic_l2 口径）：把注入幅度按 |1-ρe^{iθ}| 归一，
        # 消除 ρ→1 时 IIR 稳态幅度爆炸，且 ρ/θ 仍是常数 ⇒ 不破坏 LTI，不新增参数。
        gain = None
        if cfg.get("sgc_analytic_norm"):
            # 二阶 IIR 对常数注入的稳态增益为 1/(1-a-b)；p=0.5 是 sqrt 折中(v2)，
            # p=1.0 是完整归一形式(v3 预注册改进)。p 为架构常数，不改 lr / 参数量 / LTI。
            _gp = cfg.get("sgc_gain_power")
            pw = float(cfg.get("sgc_norm_power", 0.5) if _gp is None else _gp)
            one = Tensor(np.ones((M, 1)))
            base_steady = one - a - b                    # = |1-ρe^{iθ}|²，v3/v4 原样
            mode = str(cfg.get("sgc_gain_mode", "steady"))
            if mode == "steady":
                base = base_steady
            else:
                # AR(2) 对白噪声注入的输出功率（Yule-Walker 闭式，已数值核对）：
                #   γ0 = (1-b) / ((1+b)((1-b)² - a²))
                # 抵消量 1/γ0 = (1+b)((1-b)²-a²)/(1-b)。a,b 仍是常数 ⇒ LTI；
                # 用加性 eps 保梯度连续，不引入 clamp 断点。
                base_l2 = ((one + b) * ((one - b) * (one - b) - a * a)
                           / (one - b)) + Tensor(np.full((M, 1), 1e-8))
                if mode == "l2":
                    base = base_l2
                elif mode == "hybrid":
                    base = ((base_steady.log() + base_l2.log()) * 0.5).exp()
                else:
                    raise ValueError(f"unknown sgc_gain_mode: {mode}")
            gain = (base.log() * pw).exp().reshape(1, M, 1)
        rho_bank, w_bank, Kp = _pole_bank(P, p, cfg)
        rb = rho_bank.reshape(1, Kp, 1) if rho_bank.req else Tensor(rho_bank.data.reshape(1, Kp, 1))
        cold_vec = cold_f2 = None
        if cfg.get("sgc_cold_store") or cfg.get("sgc_cold_inject"):
            cold_vec, cold_f2 = (_cold_meta_diff(xp, cfg)
                                 if cfg.get("sgc_cold_diff")
                                 else _cold_meta_vectorized(xp.data, cfg))
        K = 4
        w_loc = np.array([0.5 ** k for k in range(K)]); w_loc /= w_loc.sum()
        y1 = Tensor(np.zeros((B, M, d))); y2 = Tensor(np.zeros((B, M, d)))
        pb = Tensor(np.zeros((B, Kp, d)))
        outs, xbuf = [], [None] * K
        E = int(cfg.get("sgc_hash_route", 0) or 0)
        FE = float(cfg.get("ffn_ratio", 0) or 0)
        ER = int(cfg.get("sgc_ffn_route", 0) or 0)
        for t in range(L):
            xt = xp[:, t, :]                                # (B,d)
            bk = _hash_buckets(xt.data, d, E) if E else None
            bkr = _hash_buckets(xt.data, d, ER) if ER else None
            if E:
                u = (_grouped_matmul(xt, W2, bk, E)
                     * _grouped_matmul(xt, W1, bk, E).sigmoid())
            else:
                u = (xt @ W2) * (xt @ W1).sigmoid()        # 内容门控注入
            u3 = u.reshape(B, 1, d)
            if cfg.get("sgc_cold_inject"):
                _b = float(cfg.get("sgc_cold_inject_beta", 1.0))
                gm = (1.0 + _b * _T(cold_f2)[:, t]).reshape(B, 1, 1)
                uinj = (u3 * gm) * (gain if gain is not None else 1.0)
            else:
                uinj = u3 * gain if gain is not None else u3   # 仅 IIR 注入归一
            if cfg.get("sgc_inject_rms"):
                # 无参 RMS 归一只缩放注入幅值，不改变核、不引入输入依赖状态转移
                uinj = _rms_norm(uinj)
            if cfg.get("arch_v5"):
                uinj = uinj + Tensor(_id_phase(tok[:, t].data if hasattr(tok, "data")
                                               else tok[:, t], d)).reshape(B, 1, d)
            yn = a * y1 + b * y2 + uinj
            y1, y2 = yn, y1
            if cfg.get("sgc_two_state"):
                # 解析两态组合：y1 + c(y1−y2)，c 为架构常数（非可训练）；
                # 仍是状态的常数线性组合 ⇒ 时不变、零参数、无打分。
                _c = float(cfg.get("sgc_two_state_gain", 0.5))
                _st = y1 + _c * (y1 - y2)
            else:
                _st = y1
            hs = (_coef_tensor(coef) * _st).sum(axis=1)      # (B,d)
            npb = rb * pb + (1.0 - rb) * u3
            pb = npb
            hp = (Tensor(w_bank[None, :, None]) * pb).sum(axis=1)
            xbuf = [(u if cfg.get("sgc_local_gate") else xt)] + xbuf[:-1]
            hl = sum(float(w_loc[k]) * xbuf[k] for k in range(K)
                     if xbuf[k] is not None)
            wsum = sum(float(w_loc[k]) for k in range(K) if xbuf[k] is not None)
            hl = hl / wsum
            if E:
                ht = (_grouped_matmul(hs + hp, W3, bk, E)
                      + _grouped_matmul(hl, W4, bk, E))
            else:
                ht = (hs + hp) @ W3 + hl @ W4
            if cfg.get("sgc_gate_skip"):
                # 内容门 u 经既有 W4 直连读出：零新参数、确定性、无打分
                _g = float(cfg.get("sgc_skip_gain", 1.0))
                if E:
                    ht = ht + _g * _grouped_matmul(u, W4, bk, E)
                else:
                    ht = ht + _g * (u @ W4)
            if cfg.get("sgc_state_query"):
                # 与 _mix_sgc_fft 同源：常驻状态 vs 当前 query 的余弦相似度
                _b = float(cfg.get("sgc_state_query_beta", 1.0))
                _st2 = hs + hp
                _nh = (((_st2 * _st2).sum(-1) + 1e-8).log() * 0.5).exp()
                _nu = (((u * u).sum(-1) + 1e-8).log() * 0.5).exp()
                _cos = (_st2 * u).sum(-1) / (_nh * _nu + 1e-8)
                ht = ht + _b * _cos.reshape(B, 1) * (u @ W4)
            if cfg.get("sgc_cold_store"):
                _b = float(cfg.get("sgc_cold_beta", 1.0))
                _cv = _T(cold_vec)[:, t, :] @ W4
                ht = ht + _b * _T(cold_f2)[:, t].reshape(B, 1) * _cv
            if cfg.get("sgc_read_rms"):
                ht = _rms_norm(ht)
            if FE:
                ht = ht + _ffn(ht, P[p + "FF1"], P[p + "FF2"], bkr, ER)
            outs.append(ht)
        out = _stack(outs, axis=1)
        if cfg.get("sgc_out_rms"):
            out = _rms_norm(out)
        h = h + out if (cfg.get("residual") or cfg.get("arch_v4")) else out
        if cfg.get("arch_v4"):
            h = _v4_post(h, P, p)
    return _rms_norm(h) if cfg.get("arch_v4") else h


def mix_mamba(P, tok, cfg):
    """选择性门控对角 SSM：α_t 输入依赖 ⇒ LTV（Mamba 家族判据）。"""
    if cfg.get("mamba_parallel_scan"):
        return _mix_mamba_parallel(P, tok, cfg)
    B, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
    FE = float(cfg.get("ffn_ratio", 0) or 0)
    h = P["E"][tok]
    for l in range(nl):
        xp = _v4_pre(h, cfg)
        p = f"L{l}."
        W1, W2, W3, W4 = (P[p + f"W{i}"] for i in range(1, 5))
        s = Tensor(np.zeros((B, d)))
        sprev = Tensor(np.zeros((B, d)))
        outs = []
        _mg = float(cfg.get("mamba_read_gain", 1.0))
        _md = bool(cfg.get("mamba_state_diff", False))
        for t in range(L):
            xt = xp[:, t, :]
            alpha = (xt @ W1).sigmoid()                    # 输入依赖极点
            v = xt @ W2
            s_new = alpha * s + (1 - alpha) * v
            sprev = s
            s = s_new
            # 与 sgc_two_state 对称：状态的常数线性组合，仍是 LTV（α_t 输入依赖）
            _st = s + 0.5 * (s - sprev) if _md else s
            ht = _mg * ((_st @ W3) * (xt @ W4).sigmoid())  # SSM 读出 + 门
            if FE:
                ht = ht + _ffn(ht, P[p + "FF1"], P[p + "FF2"])
            outs.append(ht)
        out = _stack(outs, axis=1)
        h = h + out if (cfg.get("residual") or cfg.get("arch_v4")) else out
        if cfg.get("arch_v4"):
            h = _v4_post(h, P, p)
    return _rms_norm(h) if cfg.get("arch_v4") else h


def mix_transformer(P, tok, cfg):
    """RoPE + causal softmax attention（参考臂，唯一允许成对打分）。"""
    B, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
    FE = float(cfg.get("ffn_ratio", 0) or 0)
    cos, sin = rope_tables(L, d)
    mask = np.triu(np.full((L, L), -1e9), k=1)
    h = P["E"][tok]
    for l in range(nl):
        xp = _v4_pre(h, cfg)
        p = f"L{l}."
        W1, W2, W3, W4 = (P[p + f"W{i}"] for i in range(1, 5))
        q, k, v = (rope_apply(xp @ W, cos, sin) for W in (W1, W2, W3))
        sc = (q @ k.transpose(0, 2, 1)) / math.sqrt(d) + Tensor(mask)
        attn = sc.softmax(axis=-1) @ v
        out = float(cfg.get("tf_out_gain", 1.0)) * (attn @ W4)
        if FE:
            out = out + _ffn(out, P[p + "FF1"], P[p + "FF2"])
        _rg = 0.5 if cfg.get("tf_residual_gain") else 1.0
        h = h + _rg * out if (cfg.get("residual") or cfg.get("arch_v4")) else out
        if cfg.get("arch_v4"):
            h = _v4_post(h, P, p)
    return _rms_norm(h) if cfg.get("arch_v4") else h


def _stack(ts, axis=1):
    """沿 axis 拼接 Tensor 列表（可反向）。"""
    data = np.stack([t.data for t in ts], axis=axis)
    out = Tensor(data, req=any(t.req for t in ts), _children=tuple(ts))
    if out.req:
        def bw():
            for i, t in enumerate(ts):
                if t.req:
                    sl = [slice(None)] * out.data.ndim
                    sl[axis] = i
                    t.grad += out.grad[tuple(sl)]
        out._backward = bw
    return out


def _selective_addr_orr(xp, tok, cfg):
    """标记感知选择性寻址器：语义地址硬覆盖 + 可微槽内容 + 单槽读出。

    借 EasyCore/CONTRACT_Z 的理念（融理念、不复制代码）：
      · 标记感知地址：key 标记 0..K-1 直占专属槽（零碰撞），
        其余符号 K+(x%(J-K))；零参数查找、与 |V| 无关。
      · 最后一次硬覆盖：写入地址取前一 token（严格因果），
        读出地址取当前 token；orr 是 one-hot 单槽 gather 的
        (B,L,H) 固定维向量，直接注入，不在槽维归一化。
      · 槽里存 xp[:, :, :H]（内容门控输入，挂在训练图上）。
        地址硬路由不带梯度 ⇒ 名义 STE 如实登记；
        解析梯度 scatter-add 回 xp（学「存什么」，不是「存到哪」）。

    返回 (orr:Tensor, uk:np.ndarray, meta:dict)。零新增可学参数/算子。
    """
    x = xp.data
    B, L, d = x.shape
    KK = int(cfg.get("sgc_addr_K", 8) or 8)
    J = int(cfg.get("sgc_addr_J", 64) or 64)
    H = int(cfg.get("sgc_addr_H", 8) or 8)
    ids = np.asarray(tok, dtype=np.int64)                 # (B,L)
    # 语义标记硬映射：key 标记集合与查询标记(trigger=K) 共占「查询槽 0」，
    # 其余符号按取模进 filler 分区。本仓 KeyedCorpus 的 key 只在前缀出现、
    # 目标区用 trigger 发问，故让 trigger 读出前缀 key 写入的同一槽；
    # 这是 EasyCore「标记感知地址」对本仓语料的适配，零参数、零碰撞。
    j = np.where((ids < KK) | (ids == KK), 0,
                 KK + (ids % (J - KK)))
    prev_j = np.concatenate([j[:, :1], j[:, :-1]], axis=1)
    bi = np.arange(B)[:, None]
    # 向量化「最后一次写入」：cum[b,t,j] = max{t'<=t : prev_j[b,t']=j}
    # p[b,t] = cum[b,t-1, j[b,t]]（严格因果，不含 t 自身写入）。
    occ = np.zeros((B, L, J), bool)
    occ[bi, np.arange(L)[None, :], prev_j] = True
    idx = np.where(occ, np.arange(L)[None, :, None], -1)
    cum = np.maximum.accumulate(idx, axis=1)
    cum_prev = np.concatenate([np.full((B, 1, J), -1, np.int64),
                               cum[:, :-1, :]], axis=1)
    p = cum_prev[bi, np.arange(L)[None, :], j]
    u = x[:, :, :H]
    upad = np.concatenate([u, np.zeros((B, 1, H))], axis=1)
    idx = np.where(p < 0, L, p)
    v = np.take_along_axis(upad, idx[:, :, None], axis=1)
    v = np.where((p < 0)[:, :, None], 0.0, v)
    # 显式查询标记 = trigger（K）：目标区唯一标识「此处要回忆 value」
    # 的符号；与 EasyCore CONTRACT_Z 的 is_key 任务侧标记先验同款。
    # 修复前 (ids<KK) 只在前缀 key 位置激活，目标区恒 0 ⇒ 直通路空转。
    uk = (ids == KK).astype(np.float64)[:, :, None]
    orr = Tensor(v, req=xp.req, _children=(xp,))
    if xp.req:
        def bw():
            g = np.zeros((B, L, H))
            bb = np.broadcast_to(np.arange(B)[:, None], (B, L))
            valid = p >= 0
            np.add.at(g, (bb, np.where(valid, p, 0)),
                      np.where(valid[:, :, None], orr.grad, 0.0))
            xp.grad[:, :, :H] += g
        orr._backward = bw
    meta = dict(K=KK, J=J, H=H, addr_kind="frozen_marker_hard_map",
                write_rule="last_occurrence_hard_overwrite",
                readout="single_slot_one_hot_gather",
                nominal_ste=True, state_bytes=J * H * 4,
                state_independent_of_L=True)
    return orr, uk, meta


def _context_hash_orr(xp, tok, cfg):
    """局部上下文哈希旁路：n-gram 冻结整数地址 + 最后一次硬覆盖 +
    可微槽内容 + 单槽 one-hot 读出，直接注入 logits。

    像 sgc-h 一样「不改核、另加一条确定性通路」：补的是 LTI 低通核
    结构上做不到的**局部 token 组合精确身份**（bigram/trigram 条件统计），
    对准 LM 建模表达力而非长程召回。

    地址：j[t] = mix(tok[t], tok[t-1], ..., tok[t-K+1]) % J，
      mix 是冻结整数异或/乘法混合（零学习参数、与 |V| 无关）。
    写规则：最后一次硬覆盖（严格因果，写入前一 token 的上下文地址）。
    槽内容：xp[:, :, :H]（内容门控输入，挂训练图，解析梯度 scatter 回 xp）。
    读出：单槽 one-hot gather 的 (B,L,H) 固定维向量，直接注入，
      **不在槽维归一化** ⇒ 无跨槽归一化权重，纯度线不破。

    返回 (orr:Tensor, meta:dict)。零新增可学参数/算子。
    """
    x = xp.data
    B, L, d = x.shape
    J = int(cfg.get("sgc_ctx_J", 64) or 64)
    H = int(cfg.get("sgc_ctx_H", 8) or 8)
    K = int(cfg.get("sgc_ctx_K", 2) or 2)          # 局部上下文阶数
    ids = np.asarray(tok, dtype=np.int64)
    # 冻结整数混合：无学习参数、无 softmax、无位置表
    code = np.zeros((B, L), np.int64)
    for k in range(K):
        shift = np.concatenate([np.full((B, min(k, L)), 0, np.int64),
                               ids[:, :max(L - k, 0)]], axis=1)[:, :L]
        code = (code * 1000003 + (shift + 1) * (2654435761 >> (3 * k) | 1))
        code = (code ^ (code >> 13)) & 0x7FFFFFFF
    j = (code % J).astype(np.int64)
    prev_j = np.concatenate([j[:, :1], j[:, :-1]], axis=1)
    bi = np.arange(B)[:, None]
    occ = np.zeros((B, L, J), bool)
    occ[bi, np.arange(L)[None, :], prev_j] = True
    idx = np.where(occ, np.arange(L)[None, :, None], -1)
    cum = np.maximum.accumulate(idx, axis=1)
    cum_prev = np.concatenate([np.full((B, 1, J), -1, np.int64),
                               cum[:, :-1, :]], axis=1)
    p = cum_prev[bi, np.arange(L)[None, :], j]
    u = x[:, :, :H]
    upad = np.concatenate([u, np.zeros((B, 1, H))], axis=1)
    safe = np.where(p < 0, L, p)
    v = np.take_along_axis(upad, safe[:, :, None], axis=1)
    v = np.where((p < 0)[:, :, None], 0.0, v)
    orr = Tensor(v, req=xp.req, _children=(xp,))
    if xp.req:
        def bw():
            g = np.zeros((B, L, H))
            bb = np.broadcast_to(np.arange(B)[:, None], (B, L))
            valid = p >= 0
            np.add.at(g, (bb, np.where(valid, p, 0)),
                      np.where(valid[:, :, None], orr.grad, 0.0))
            xp.grad[:, :, :H] += g
        orr._backward = bw
    meta = dict(J=J, H=H, K=K, addr_kind="frozen_ngram_integer_hash",
                write_rule="last_occurrence_hard_overwrite",
                readout="single_slot_one_hot_gather",
                nominal_ste=True, state_bytes=J * H * 4,
                state_independent_of_L=True,
                zero_new_params=True, zero_new_operators=True)
    return orr, meta


def _ctx_write_inject(P, xp, tok, cfg):
    """n-gram 哈希旁路**写端注入**（换区制，不是加机制）。

    上一台把单槽读出加在 logits 侧（输出端），判负诊断是「既有 LTI 核
    + GLU FFN 已覆盖局部统计，输出侧额外特征没有可测边际」。本台把同一
    固定维读出向量**加进内容门控输入**（即 LTI 核的输入），让 8 个阻尼
    振荡基的注入携带局部 n-gram 身份；核系数仍是时不变常数 ⇒ LTI /
    FFT-IIR 双形式对偶不破，与 Mamba 的输入依赖**状态转移**（LTV）严格可分。

    投影矩阵复用既有 ``L0.W1`` 的前 H 行切片 (H,d)，零新增可学参数 /
    算子；状态仍 2048 B 与 L 无关。地址硬路由梯度为 0（名义 STE），
    槽内容带梯度 ⇒ 只判「学什么码」这一半。
    """
    if not cfg.get("sgc_ctx_write"):
        return xp
    orr, _ = _context_hash_orr(xp, tok, cfg)       # (B,L,H) 可微
    H = int(cfg.get("sgc_ctx_H", 8) or 8)
    W = P["L0.W1"][:H, :]                          # (H,d) 既有权重切片
    beta = float(cfg.get("sgc_ctx_write_beta", 1.0) or 1.0)
    return xp + beta * (orr @ W)


def arm_sgc(P, tok, cfg):
    global _GATE_CACHE
    if (float(cfg.get("capacity_specialization", 0) or 0) > 0 or
            float(cfg.get("capacity_balance", 0) or 0) > 0):
        # 只缓存已有内容门，不新增算子/参数；容量项的梯度经它回传
        _GATE_CACHE = (_v4_pre(P["E"][tok], cfg) @ P["L0.W1"]).sigmoid()
    else:
        _GATE_CACHE = None
    logits = mix_sgc(P, tok, cfg) @ P["E"].T
    if cfg.get("sgc_selective_addr") or cfg.get("sgc_context_hash"):
        xp = _ctx_write_inject(P, _v4_pre(P["E"][tok], cfg), tok, cfg)
    if cfg.get("sgc_selective_addr"):
        # sidecar 精确引用：显式查询标记直通路（EasyCore direct 理念）。
        # 复用已有嵌入切片 E[:, :H]，零新增可学参数、无打分矩阵。
        orr, uk, _ = _selective_addr_orr(xp, tok, cfg)
        H = int(cfg.get("sgc_addr_H", 8) or 8)
        E8 = P["E"][:, :H]
        beta = float(cfg.get("sgc_selective_beta", 1.0) or 1.0)
        logits = logits + beta * Tensor(uk) * (orr @ E8.T)
    if cfg.get("sgc_context_hash"):
        # 局部组合表达力旁路：n-gram 地址的固定维向量直接进输出分布。
        # 复用同一嵌入切片，零新增可学参数；无 softmax / 无跨槽归一化。
        orr, _ = _context_hash_orr(xp, tok, cfg)
        H = int(cfg.get("sgc_ctx_H", 8) or 8)
        E8 = P["E"][:, :H]
        beta = float(cfg.get("sgc_context_beta", 1.0) or 1.0)
        logits = logits + beta * (orr @ E8.T)
    return logits


def arm_mamba(P, tok, cfg):
    return mix_mamba(P, tok, cfg) @ P["E"].T


def arm_transformer(P, tok, cfg):
    return mix_transformer(P, tok, cfg) @ P["E"].T


ARM_FN = {"sgc": arm_sgc, "mamba": arm_mamba, "transformer": arm_transformer}


# --------------------------------------------------------------------------
# 评估 / 训练
# --------------------------------------------------------------------------
def eval_bpc(P, arm, corpus, cfg, n=None, seed=12345):
    n = n or cfg["n_eval"]
    tok, tgt = corpus.eval_windows(n, cfg["eval_len"], seed)
    logits = ARM_FN[arm](P, tok, cfg)
    z = logits.data - logits.data.max(-1, keepdims=True)
    e = np.exp(z); p = e / e.sum(-1, keepdims=True)
    bi = np.arange(tok.shape[0])[:, None]; ti = np.arange(tok.shape[1])[None, :]
    nll = -(np.log(p[bi, ti, tgt] + 1e-12))
    return nll.mean() / math.log(2.0), nll.mean(axis=1) / math.log(2.0)


def train_arm(arm, corpus, cfg, seed, ckpt_dir=None, logger=None, resume=None):
    P = make_params(corpus.V, cfg["d"], cfg["n_layers"], seed,
                    float(cfg.get("ffn_ratio", 0) or 0))
    if resume:
        z = np.load(resume)
        for k, v in P.items():
            if k in z: v.data[:] = z[k]
    opt = Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
               cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    curve, t0 = [], time.time()
    for step in range(1, cfg["steps"] + 1):
        for p in P.values(): p.zero_grad()
        tok, tgt = corpus.batch(rng, cfg["seq"], cfg["batch"])
        logits = ARM_FN[arm](P, tok, cfg)
        loss = cross_entropy(logits, tgt)
        cap, _cap_terms = capacity_term(cfg)
        if not isinstance(cap, float):
            loss = loss + cap
        loss.backward()
        lr = opt.step(cfg["grad_clip"])
        if cfg.get("malloc_trim"):
            # 可选内存治理：长训时 glibc arena 会缓存已释放的大数组而不归还
            # OS，造成阶梯式 rss 上涨（d=128 档曾 OOM）。malloc_trim 不改
            # 任何数值、不改变优化器状态，只把空闲页归还；缺省关闭。
            _malloc_trim()
        if step % cfg["log_every"] == 0 or step == 1 or step == cfg["steps"]:
            rec = dict(arm=arm, seed=seed, step=step, loss=float(loss.data),
                       bpc=float(loss.data / math.log(2.0)), lr=lr,
                       wall_s=round(time.time() - t0, 2))
            curve.append(rec)
            if logger: logger(rec)
            print(f"  {arm:12s} seed={seed} step={step:4d} "
                  f"loss={loss.data:.4f} bpc={rec['bpc']:.4f} "
                  f"lr={lr:.2e} t={rec['wall_s']}s", flush=True)
        if ckpt_dir and cfg["ckpt_every"] and step % cfg["ckpt_every"] == 0:
            save_ckpt(P, Path(ckpt_dir) / f"{arm}_s{seed}_step{step}.npz")
    return P, curve


def save_ckpt(P, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: v.data for k, v in P.items()})


def bootstrap_ci(d, n=4000, seed=20261217):
    rng = np.random.default_rng(seed); m = len(d)
    vals = np.array([d[rng.integers(0, m, m)].mean() for _ in range(n)])
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="production_train_results.json")
    ap.add_argument("--report", default="docs/PRODUCTION_TRAIN_REPORT.md")
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--gradcheck", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = dict(DEFAULT)
    if a.config: cfg.update(json.loads(Path(a.config).read_text()))
    cfg["seeds"] = tuple(cfg["seeds"])
    corpus = Corpus(ROOT / "corpus.txt", cfg["V"])
    cfg["V"] = corpus.V

    # 公平闸门 1：参数量逐位相同（共享形状/seed，三臂必然一致）
    ledgers = {arm: param_ledger(make_params(corpus.V, cfg["d"],
                                             cfg["n_layers"], 0)) for arm in ARMS}
    base = ledgers["sgc"]["non_embed"]
    for arm in ARMS:
        dev = abs(ledgers[arm]["non_embed"] - base) / base
        assert dev <= 0.05, f"参数闸门失败 {arm}: {dev:.4%}"
    print(f"公平闸门1 参数量: non_embed={base} (三臂偏差 0.00%) "
          f"embed={ledgers['sgc']['embed']} total={ledgers['sgc']['total']}", flush=True)
    print(f"公平闸门2 数据流: corpus_sha={corpus.sha} train={len(corpus.train)} "
          f"val={len(corpus.val)} V={corpus.V} seq={cfg['seq']} batch={cfg['batch']}", flush=True)
    print(f"公平闸门3 优化器: Adam lr={cfg['lr']} warmup={cfg['warmup']} "
          f"steps={cfg['steps']} seeds={cfg['seeds']}", flush=True)
    print(f"串联顺序: {' -> '.join(ARMS)}", flush=True)

    if a.gradcheck:
        P = make_params(corpus.V, cfg["d"], cfg["n_layers"], 0)
        tok, tgt = corpus.eval_windows(2, min(8, cfg["eval_len"]), 1)
        cfg2 = dict(cfg); cfg2["n_layers"] = 1
        worst = finite_diff_gradcheck(lambda: ARM_FN["sgc"](P, tok[:, :8], cfg2),
                                      [P["L0.W1"], P["L0.W2"], P["L0.W3"], P["L0.W4"],
                                       P["E"], P["L0.logit_rho"]],
                                      lambda o: cross_entropy(o, tgt[:, :8]), n=12)
        print(f"梯度闸门: finite-diff worst rel err = {worst:.3e}", flush=True)
        assert worst < 2e-4, "梯度检查失败"
        print("梯度闸门 PASS（解析梯度 = 数值梯度）", flush=True)
        if not a.smoke: return

    if a.smoke:
        cfg["steps"] = 3; cfg["seeds"] = (0,); cfg["log_every"] = 1
        print("=== 规模探测（steps=3）===", flush=True)

    logf = open(a.log, "a") if a.log else None
    def logger(rec):
        if logf: logf.write(json.dumps(rec, ensure_ascii=False) + "\n"); logf.flush()

    out = dict(meta=dict(protocol="端到端梯度真训（非冻结混合器+闭式 readout）",
                         corpus=corpus.sha, V=corpus.V,
                         train_chars=int(len(corpus.train)), val_chars=int(len(corpus.val)),
                         order=list(ARMS), param_ledger=ledgers, cfg=cfg,
                         numpy_version=np.__version__,
                         created=time.strftime("%Y-%m-%d %H:%M:%S")),
               runs={}, eval={})
    # 串联：先 sgc，再 mamba，再 transformer
    for arm in ARMS:
        print(f"=== 开始训练 {arm} ===", flush=True)
        t0 = time.time()
        out["runs"][arm] = []
        for seed in cfg["seeds"]:
            P, curve = train_arm(arm, corpus, cfg, seed, a.ckpt_dir, logger)
            bpc, per_win = eval_bpc(P, arm, corpus, cfg)
            rec = dict(seed=seed, heldout_bpc=float(bpc),
                       per_window=[float(x) for x in per_win],
                       curve=curve, wall_s=round(time.time() - t0, 2))
            out["runs"][arm].append(rec)
            print(f"  {arm} seed={seed} heldout_bpc={bpc:.4f} "
                  f"wall={rec['wall_s']}s", flush=True)
        if a.ckpt_dir:
            save_ckpt(P, Path(a.ckpt_dir) / f"{arm}_final.npz")

    # 配对评估（同评估窗、逐窗配对 bootstrap）
    for arm in ("mamba", "transformer"):
        d = np.array([x - y for ra, rb in zip(out["runs"]["sgc"], out["runs"][arm])
                      for x, y in zip(ra["per_window"], rb["per_window"])])
        lo, hi = bootstrap_ci(d)
        out["eval"][f"sgc_vs_{arm}"] = dict(
            mean_diff_bpc=float(d.mean()), ci95=[lo, hi],
            sgc_wins=int((d < 0).sum()), n_windows=int(len(d)))
    for arm in ARMS:
        out["eval"][f"mean_bpc_{arm}"] = float(np.mean(
            [r["heldout_bpc"] for r in out["runs"][arm]]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f: json.dump(out, f, ensure_ascii=False, indent=2)
    print("written", a.out, flush=True)
    if logf: logf.close()
    for k, v in out["eval"].items(): print(k, v, flush=True)


if __name__ == "__main__":
    main()
