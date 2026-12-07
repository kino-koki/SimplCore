# -*- coding: utf-8 -*-
"""
R38 · SGC-2：对「2 层 attention + FFN + 残差」的**结构对等**纯 SGC 回应

为什么需要它：R38 把对照升级到 2 层 + FFN + 残差后，单层最小 SIR
（即使把字典换成冻结 decay_max=1）在等步数下落后。若只停在那里，
结论就变成「强 attention 赢」。本文件给纯 SGC 侧**同等的深度与非线性**，
看在完全纯度下能否追平——这才是用户要的「另一条保持完全纯度的路」。

结构（每层，全部不含任何序列内成对打分）：
    Y  = spec_apply(X, basis)          # 冻结静态 Toeplitz / 二阶 IIR
    Xa = X + Y @ A                     # 残差 1 + 可学投影 (M,M)
    U  = Xa @ W1 + b1 ;  G = gelu(U)
    F  = G @ W2 + b2
    X' = Xa + F                        # 残差 2 + FFN

守恒（逐条可证）：
  · basis = make_basis(M=16, decay_max=1) —— **仓库函数只换一个实参**，
    零可学字典参数、零新公式、零留档放宽；hi 保持仓库原值 0.98；
  · 每层 K[τ]=ρ^τ sin((τ+1)θ) 仍是二阶 IIR 冲激响应 ⇒ FFT↔IIR 对偶、
    严格因果、静态 Toeplitz / LTI；
  · 无 Q/K/V、无 softmax(QKᵀ)、无 KV cache、无位置表 ⇒ 纯度 PURE；
  · 常驻状态 2 层 × 2M 复数 = **1024 B**，与 L/R 无关（O(1) 流式）；
  · 1 类序列混合算子（谱卷积）重复 2 次 + 1 readout；无外挂、无旁路；
  · 参数量 < 2 层 attention 对照（见 param ledger）。

⚠️ 主动偏离：R34/R35 的「1 算子 1 readout / 5 参数最小充分集」在这里
   让位给**对等深度**。这不是冗余外挂，是同构堆叠；MAC 与状态都涨，
   等算力账本必须重算。诚实记账，不藏。

反传全解析，spec_adjoint 复用 R22；FD 逐参数校验。
"""
from __future__ import annotations
import math
import numpy as np
import rdr_core as R
import r22_learned_gain as X22
from r29_cbm import _row_norm

LN2 = math.log(2.0)
SQRT2PI = math.sqrt(2.0 / math.pi)


def _gelu(x):
    return 0.5 * x * (1.0 + np.tanh(SQRT2PI * (x + 0.044715 * x ** 3)))


def _dgelu(x):
    t = np.tanh(SQRT2PI * (x + 0.044715 * x ** 3))
    dt = (1.0 - t * t) * SQRT2PI * (1.0 + 3.0 * 0.044715 * x ** 2)
    return 0.5 * (1.0 + t) + 0.5 * x * dt


def frozen_basis(M=16, decay_max=1.0):
    """★ 直接调用仓库 make_basis，只把 decay_max 从 16 换成 1。"""
    return R.make_basis(M, decay_max=decay_max)


class SGC2:
    def __init__(self, V, M=16, H=32, seed=0, init_scale=0.2236,
                 decay_max=1.0):
        self.V, self.M, self.H = V, M, H
        rng = np.random.default_rng(seed)
        sc = 1.0 / math.sqrt(M)
        self.E = rng.normal(0, sc, (V, M))
        self.basis = frozen_basis(M, decay_max)     # 冻结，零字典参数
        self.layers = []
        for _ in range(2):
            self.layers.append(dict(
                A=rng.normal(0, sc, (M, M)),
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
            ks += [f"l{li}_{k}" for k in ("A", "W1", "b1", "W2", "b2")]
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

    def forward(self, ids):
        ids = np.asarray(ids, np.int64)
        X = np.asarray(self.E[ids], np.float64)
        cache = []
        for l in self.layers:
            Y = X22.spec_apply(X, self.basis)      # 静态 Toeplitz，实数
            Xa = X + Y @ l["A"]
            U = Xa @ l["W1"] + l["b1"]
            G = _gelu(U)
            F = G @ l["W2"] + l["b2"]
            Xn = Xa + F
            cache.append(dict(X=X, Y=Y, Xa=Xa, U=U, G=G))
            X = Xn
        logits = X @ self.W_out.T + self.b_out
        p = _row_norm(logits[:-1]); y = ids[1:]
        bpc = float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12)) / LN2)
        return dict(logits=logits, p=p, y=y, bpc=bpc, cache=cache,
                    ids=ids, X=X)

    def backward(self, f):
        dlog = np.zeros_like(f["logits"])
        p = f["p"].copy(); p[np.arange(len(f["y"])), f["y"]] -= 1.0
        dlog[:-1] = p / (max(len(f["y"]), 1) * LN2)
        g = {k: np.zeros_like(self.get(k)) for k in self.keys()}
        g["W_out"] = dlog.T @ f["X"]
        g["b_out"] = dlog.sum(axis=0)
        dX = dlog @ self.W_out
        for li in reversed(range(2)):
            c = f["cache"][li]; l = self.layers[li]
            dXa = dX.copy(); dF = dX
            g[f"l{li}_W2"] = c["G"].T @ dF
            g[f"l{li}_b2"] = dF.sum(axis=0)
            dG = dF @ l["W2"].T
            dU = dG * _dgelu(c["U"])
            g[f"l{li}_W1"] = c["Xa"].T @ dU
            g[f"l{li}_b1"] = dU.sum(axis=0)
            dXa += dU @ l["W1"].T
            # Y @ A 路径
            g[f"l{li}_A"] = c["Y"].T @ dXa
            dY = dXa @ l["A"].T
            # spec_apply 的伴随（静态 Toeplitz / FFT↔IIR 对偶）
            dXspec = X22.spec_adjoint(dY, self.basis)
            dX = dXa + dXspec
        g["E"] = np.zeros_like(self.E)
        np.add.at(g["E"], f["ids"], dX)
        return g

    # ---- 守恒接口 ----
    def coeff_fingerprint(self):
        b = self.basis
        return np.concatenate([np.asarray(b["a"]).real,
                               np.asarray(b["b"]).real,
                               np.asarray(b["c"]).real])

    def state_bytes(self):
        return int(2 * 2 * self.M * 16)        # 2 层 × (y1,y2) × M × complex128

    def dual_dev(self, ids):
        X = np.asarray(self.E[list(map(int, ids))], np.complex128)
        Yf = X22.spec_apply(X, self.basis).real
        Yi = R.iir_stream(X, self.basis).real
        return float(np.max(np.abs(Yf - Yi)))

    def causal_dev(self, ids):
        ids = list(map(int, ids))
        ids2 = ids[:-1] + [ids[-1] ^ 1]
        a = R.iir_stream(
            np.asarray(self.E[ids], np.complex128), self.basis).real[:-1]
        b = R.iir_stream(
            np.asarray(self.E[ids2], np.complex128), self.basis).real[:-1]
        return float(np.max(np.abs(a - b)))

    def repo_reconstruction(self):
        b = self.basis
        ref = R.make_basis(self.M, decay_max=1.0)
        return float(max(np.max(np.abs(b[k] - ref[k]))
                         for k in ("a", "b", "c")))


def mac_ledger_sgc2(L=128, M=16, H=32, V=58):
    """每层：spec_apply 的 FFT(5 L M log2 M) + Y@A + FFN；再 + readout。"""
    spec = int(5 * L * M * math.log2(M))
    per_layer = spec + L * M * M + L * M * H + L * H * M
    return dict(sgc2_per_step=int(2 * per_layer + L * M * V),
                L=L, M=M, H=H, V=V,
                note="解析 MAC；2 层静态谱卷积 + FFN(2M) + 残差，与 L 无关的状态")


def fd_check(seed=0, eps=1e-6, L=24):
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, 58, size=L).tolist()
    m = SGC2(58, seed=seed)
    f = m.forward(ids); g = m.backward(f)
    out = {}
    for k in ("W_out", "l0_A", "l0_W1", "l0_b1", "l1_W2", "l1_A", "E"):
        arr = m.get(k)
        coord = tuple(int(rng.integers(0, s)) for s in arr.shape)
        old = arr[coord]
        arr[coord] = old + eps; lp = m.forward(ids)["bpc"]
        arr[coord] = old - eps; lm = m.forward(ids)["bpc"]
        arr[coord] = old
        out[k] = float(abs(g[k][coord] - (lp - lm) / (2 * eps)))
    ids2 = ids[:-1] + [ids[-1] ^ 1]
    return dict(fd_errors=out, max_fd=max(out.values()),
                n_params=m.n_params, state_bytes=m.state_bytes(),
                dual_dev=m.dual_dev(ids), causal_dev=m.causal_dev(ids),
                repo_reconstruction_dev=m.repo_reconstruction(),
                all_pass=bool(max(out.values()) < 1e-5
                              and m.dual_dev(ids) < 1e-10
                              and m.causal_dev(ids) == 0.0
                              and m.repo_reconstruction() < 1e-12
                              and m.state_bytes() == 1024))
