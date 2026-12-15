# -*- coding: utf-8 -*-
"""
R38 · 把对照臂从「单层 exact causal attention」升级到
       **2 层 + FFN + 残差 + 可配 ALiBi penalty** 的更强 attention

动机（R35→R36 的教训）：只要对手欠调，任何「领先」都不可信。
R36/R37 修了死维、给了 48 组超参，但仍停在单层、无 FFN、无残差。
R38 把真实 Transformer 的三个关键结构件补齐，并给对手更多参数、
更多 MAC、更多超参机会；先定判据再跑，负结果照实交。

严格公平：
  · 同一三分割 train/tune/test，超参只在 tune 选、最终只在独立 test 报；
  · 对手 2 层：E(V,M) + 2×(Wq,Wk,Wv,W1,b1,W2,b2) + W_out,b_out
    参数量远多于 SIR（纯 SGC 侧）；
  · 反传全解析，FD 逐参数校验；
  · 收敛守卫：train bpc 必须显著低于 unigram 基线、且随步数单调下降，
    否则判 NOT_CONVERGED，不拿「对手没训好」当胜利。

⚠️ 不宣称这等于完整 Transformer（无 LayerNorm / 无多头 / 无 GQA / 仅 2 层）。
   它只是比 R36/R37 单层对照**更强、更公平**的一把尺子。
"""
from __future__ import annotations
import math
import numpy as np
import r22_learned_gain as X22
from r29_cbm import _row_norm

LN2 = math.log(2.0)
SQRT2PI = math.sqrt(2.0 / math.pi)


def _softmax_rows(z):
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
    return p


def _gelu(x):
    return 0.5 * x * (1.0 + np.tanh(SQRT2PI * (x + 0.044715 * x ** 3)))


def _dgelu(x):
    t = np.tanh(SQRT2PI * (x + 0.044715 * x ** 3))
    dt = (1.0 - t * t) * SQRT2PI * (1.0 + 3.0 * 0.044715 * x ** 2)
    return 0.5 * (1.0 + t) + 0.5 * x * dt


class StrongAttn:
    """2 层 causal self-attn + FFN + 残差；M=16, FFN hidden=2M=32。"""

    def __init__(self, V, M=16, H=32, seed=0, init_scale=0.2236):
        self.V, self.M, self.H = V, M, H
        rng = np.random.default_rng(seed + 8100)
        sc = 1.0 / math.sqrt(M)
        self.E = rng.normal(0, sc, (V, M))
        self.layers = []
        for _ in range(2):
            self.layers.append(dict(
                Wq=rng.normal(0, sc, (M, M)),
                Wk=rng.normal(0, sc, (M, M)),
                Wv=rng.normal(0, sc, (M, M)),
                W1=rng.normal(0, sc, (M, H)),
                b1=np.zeros(H),
                W2=rng.normal(0, 1.0 / math.sqrt(H), (H, M)),
                b2=np.zeros(M)))
        self.W_out = rng.normal(0, init_scale, (V, M))
        self.b_out = np.zeros(V)
        self.n_params = int(self.E.size + self.W_out.size + self.b_out.size
                            + sum(sum(x.size for x in l.values())
                                  for l in self.layers))

    def keys(self):
        ks = ["E", "W_out", "b_out"]
        for li in range(2):
            ks += [f"l{li}_{k}" for k in
                   ("Wq", "Wk", "Wv", "W1", "b1", "W2", "b2")]
        return ks

    def get(self, k):
        if k in ("E", "W_out", "b_out"): return getattr(self, k)
        li, name = k.split("_", 1)
        return self.layers[int(li[1:])][name]

    def set(self, k, v):
        if k in ("E", "W_out", "b_out"): setattr(self, k, v)
        else:
            li, name = k.split("_", 1)
            self.layers[int(li[1:])][name] = v

    def forward(self, ids, pen=0.5):
        M = self.M
        ids = np.asarray(ids, np.int64)
        X = np.asarray(self.E[ids], np.float64)       # (L,M)
        n = len(ids); pos = np.arange(n)
        dist = np.abs(pos[:, None] - pos[None, :])
        mask = np.triu(np.full((n, n), 1e9), 1)
        cache = []
        for l in self.layers:
            Q, K, Vv = X @ l["Wq"], X @ l["Wk"], X @ l["Wv"]
            S = (Q @ K.T) / math.sqrt(M) - pen * dist - mask
            S = S - S.max(axis=1, keepdims=True)
            A = np.exp(S); A /= A.sum(axis=1, keepdims=True)
            O = A @ Vv
            Xa = X + O                                 # 残差 1
            U = Xa @ l["W1"] + l["b1"]
            G = _gelu(U)
            F = G @ l["W2"] + l["b2"]
            Xn = Xa + F                               # 残差 2
            cache.append(dict(X=X, Q=Q, K=K, Vv=Vv, A=A, Xa=Xa,
                              U=U, G=G))
            X = Xn
        logits = X @ self.W_out.T + self.b_out
        p = _softmax_rows(logits[:-1]); y = ids[1:]
        bpc = float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12)) / LN2)
        return dict(logits=logits, p=p, y=y, bpc=bpc, cache=cache,
                    ids=ids, X=X, pen=pen)

    def backward(self, f):
        M = self.M
        dlog = np.zeros_like(f["logits"])
        p = f["p"].copy(); p[np.arange(len(f["y"])), f["y"]] -= 1.0
        dlog[:-1] = p / (max(len(f["y"]), 1) * LN2)
        g = {k: np.zeros_like(self.get(k)) for k in self.keys()}
        g["W_out"] = dlog.T @ f["X"]
        g["b_out"] = dlog.sum(axis=0)
        dX = dlog @ self.W_out
        for li in reversed(range(2)):
            c = f["cache"][li]; l = self.layers[li]
            # 残差 2：Xn = Xa + F
            dXa = dX.copy(); dF = dX
            # FFN
            g[f"l{li}_W2"] = c["G"].T @ dF
            g[f"l{li}_b2"] = dF.sum(axis=0)
            dG = dF @ l["W2"].T
            dU = dG * _dgelu(c["U"])
            g[f"l{li}_W1"] = c["Xa"].T @ dU
            g[f"l{li}_b1"] = dU.sum(axis=0)
            dXa += dU @ l["W1"].T
            # 残差 1：Xa = X + O ⇒ dX += dXa, dO = dXa
            dO = dXa
            dA = dO @ c["Vv"].T                       # (n,n) 对 A 的梯度
            dVv = c["A"].T @ dO                       # (n,M) 对 V 的梯度
            g[f"l{li}_Wv"] = c["X"].T @ dVv
            dS = c["A"] * (dA - (c["A"] * dA).sum(axis=1, keepdims=True))
            dQ = dS @ c["K"] / math.sqrt(M)
            dK = dS.T @ c["Q"] / math.sqrt(M)
            g[f"l{li}_Wq"] = c["X"].T @ dQ
            g[f"l{li}_Wk"] = c["X"].T @ dK
            dXattn = dQ @ l["Wq"].T + dK @ l["Wk"].T + dVv @ l["Wv"].T
            dX = dXa + dXattn
        g["E"] = np.zeros_like(self.E)
        np.add.at(g["E"], f["ids"], dX)
        return g

    def train_bpc(self, ids):
        return self.forward(ids)["bpc"]


def mac_ledger_strong(L=128, M=16, H=32, V=58):
    """解析 MAC：2×(QKV + causal scores + AV + FFN) + readout。"""
    causal = L * (L + 1) // 2
    per_layer = (3 * L * M * M + 2 * causal * M
                 + L * M * H + L * H * M)
    return dict(strong_per_step=int(2 * per_layer + L * M * V),
                L=L, M=M, H=H, V=V,
                note="解析 MAC，非硬件 cycle；2 层 + FFN(2M) + 残差")


def fd_check(seed=0, eps=1e-6, L=24):
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, 58, size=L).tolist()
    m = StrongAttn(58, seed=seed)
    f = m.forward(ids); g = m.backward(f)
    out = {}
    checks = ("W_out", "l0_Wq", "l0_W1", "l0_b1", "l1_Wv", "l1_W2", "E")
    for k in checks:
        arr = m.get(k)
        flat = np.zeros(arr.size + 1)
        idx = min(arr.size - 1, int(rng.integers(0, arr.size)))
        it = np.ndindex(arr.shape); shape = next(it)
        # 取一个具体元素
        coord = tuple(int(rng.integers(0, s)) for s in arr.shape)
        old = arr[coord]
        arr[coord] = old + eps; lp = m.forward(ids)["bpc"]
        arr[coord] = old - eps; lm = m.forward(ids)["bpc"]
        arr[coord] = old
        ana = g[k][coord]
        out[k] = float(abs(ana - (lp - lm) / (2 * eps)))
    return dict(fd_errors=out, max_fd=max(out.values()),
                n_params=m.n_params,
                all_pass=bool(max(out.values()) < 1e-5))
