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


def mix_sgc(P, tok, cfg):
    """时不变 LTI：阻尼振荡基二阶 IIR + 内容门 + 固定实极点基组 + 局部卷积。"""
    B, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
    h = P["E"][tok]                                       # (B,L,d)
    for l in range(nl):
        xp = _v4_pre(h, cfg)
        p = f"L{l}."
        W1, W2, W3, W4 = (P[p + f"W{i}"] for i in range(1, 5))
        # ρ 为可训练**常数**（不随 t 变 ⇒ LTI）；θ 固定，仍属阻尼振荡基族
        rho = P[p + "logit_rho"].sigmoid().reshape(8, 1)  # (M,1) Tensor
        theta = P[p + "theta"].data
        M = 8
        a = Tensor((2 * np.cos(theta))[:, None]) * rho     # (M,1) Tensor
        b = Tensor(-np.ones((M, 1))) * rho * rho
        coef = np.ones((M, 1), dtype=np.float64) / math.sqrt(M)
        if cfg.get("sgc_read_balance"):
            # 读出权重按每个基的 AR(2) 白噪声功率 γ0 解析均衡：
            # 高 Q 谐振峰不再靠等权主导，系数仍是常数（由 ρ/θ 派生）⇒ LTI，
            # 不是可训练参数，参数账不变。
            _a = (2 * np.cos(theta))[:, None] * rho.data
            _b = -rho.data ** 2
            _g0 = (1 - _b) / ((1 + _b) * ((1 - _b) ** 2 - _a ** 2) + 1e-8)
            _c = _g0 ** -0.5
            coef = _c / np.linalg.norm(_c)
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
        rho_bank = np.array(POLE_BANK)[:, None]
        w_bank = (np.arange(len(POLE_BANK), dtype=np.float64) + 1.0) ** -0.5
        w_bank /= w_bank.sum()
        K = 4
        w_loc = np.array([0.5 ** k for k in range(K)]); w_loc /= w_loc.sum()
        y1 = Tensor(np.zeros((B, M, d))); y2 = Tensor(np.zeros((B, M, d)))
        pb = Tensor(np.zeros((B, len(POLE_BANK), d)))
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
            hs = (Tensor(coef[None]) * _st).sum(axis=1)      # (B,d)
            npb = (Tensor(rho_bank[None]) * pb
                   + Tensor(1.0 - rho_bank[None]) * u3)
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


def arm_sgc(P, tok, cfg):
    return mix_sgc(P, tok, cfg) @ P["E"].T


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
        loss.backward()
        lr = opt.step(cfg["grad_clip"])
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
