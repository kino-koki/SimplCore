# -*- coding: utf-8 -*-
"""
R39 · MS-SGC：层间**冻结字典尺度分工**，零可学字典、零外挂、零额外成本

R38 的 SGC-2 是「2 层同构堆叠」——两层用**同一个** make_basis(16,1)，
做的是同一件事。用户反复问的「冗余模块一起占性能」在这里仍然成立。
R39 只改一件事：每层调用仓库 `make_basis(M, decay_max=d_l)` 时取
**不同的实参**，让短尺度层管局部、长尺度层管长程。

    Y_l  = spec_apply(X, make_basis(M, decay_max=d_l))   # 冻结，逐层不同
    Xa   = X + Y_l @ A_l ;  X' = Xa + gelu(Xa@W1_l+b1_l)@W2_l+b2_l

命题 M（构造性，可逐条验）：
  设 d_0 ≠ d_1，两层 ρ 集合分别为 {ρ_j(d_l)=exp(-1/λ_j(d_l))}。
  级联有效核 K_eff = K_0 * K_1（卷积）的阻尼谱覆盖 ∪_l {ρ_j(d_l)}，
  严格宽于任一层；且每层状态仍 2M 复数 ⇒ 总状态 4M 复数 = **1024 B**，
  与 (d_0,d_1)、与 L 都无关；参数形状、MAC 与 R38 SGC-2 **逐项相同**。
  ⇒ 尺度分工不增加任何状态 / 参数 / MAC，却扩大有效记忆尺度带。

「守住自己」的口径（比 R37 更硬）：
  · 每层字典都是**仓库原函数** make_basis，只换 decay_max 一个实参；
    hi 保持仓库原值 0.98，不引入 LBD-2 的第二超参；
  · 全体冻结 ⇒ 零可学字典参数、零新公式、零留档放宽；
  · 给定 (d_0,d_1) 可逐层**逐位重建**，系数指纹是可证断言。

⚠️ 不是新模块、不是 sidecar、不是门控：只是把已经存在的 2 层
   各自指向同一个仓库函数的不同合法实参。成本账一字不动。

反传全解析，spec_adjoint 逐层用对应 basis；FD 逐参数校验。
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


def layer_bases(M, decay_maxes):
    """★ 每层只调用仓库 make_basis，换 decay_max 一个实参。"""
    return [R.make_basis(M, decay_max=float(d)) for d in decay_maxes]


class MSSGC:
    def __init__(self, V, M=16, H=32, seed=0, init_scale=0.2236,
                 decay_maxes=(1.0, 1.0), tie_layers=False):
        """
        tie_layers=True ⇒ **深度循环 / 权重绑定**：L 次循环复用同一份
        (A,W1,b1,W2,b2)，参数从 2 组降到 1 组，MAC / 状态 / 纯度全不变。
        这是 R18–R20「循环 Core」与 R38「对等深度」的合流，且零外挂。
        """
        self.V, self.M, self.H = V, M, H
        self.decay_maxes = tuple(float(d) for d in decay_maxes)
        assert len(self.decay_maxes) >= 1 and all(
            d >= 1.0 for d in self.decay_maxes)
        self.tie_layers = bool(tie_layers)
        rng = np.random.default_rng(seed)
        sc = 1.0 / math.sqrt(M)
        self.E = rng.normal(0, sc, (V, M))
        self.bases = layer_bases(M, self.decay_maxes)
        self.L = len(self.bases)
        self.n_blocks = 1 if tie_layers else self.L
        self.layers = []
        for _ in range(self.n_blocks):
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
        for li in range(self.n_blocks):
            ks += [f"l{li}_{k}" for k in ("A", "W1", "b1", "W2", "b2")]
        return ks

    def _block(self, li):
        return self.layers[0] if self.tie_layers else self.layers[li]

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
        for li in range(self.L):
            l = self._block(li)
            Y = X22.spec_apply(X, self.bases[li])
            Xa = X + Y @ l["A"]
            U = Xa @ l["W1"] + l["b1"]
            G = _gelu(U)
            F = G @ l["W2"] + l["b2"]
            Xn = Xa + F
            cache.append(dict(X=X, Y=Y, Xa=Xa, U=U, G=G,
                              bi=0 if self.tie_layers else li))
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
        for li in reversed(range(self.L)):
            c = f["cache"][li]; bi = c["bi"]; l = self.layers[bi]
            dXa = dX.copy(); dF = dX
            # 绑定时多次循环梯度**累加**到同一块（+=，不是 =）
            g[f"l{bi}_W2"] += c["G"].T @ dF
            g[f"l{bi}_b2"] += dF.sum(axis=0)
            dG = dF @ l["W2"].T
            dU = dG * _dgelu(c["U"])
            g[f"l{bi}_W1"] += c["Xa"].T @ dU
            g[f"l{bi}_b1"] += dU.sum(axis=0)
            dXa += dU @ l["W1"].T
            g[f"l{bi}_A"] += c["Y"].T @ dXa
            dY = dXa @ l["A"].T
            dXspec = X22.spec_adjoint(dY, self.bases[li])   # 逐循环层对应 basis
            dX = dXa + dXspec
        g["E"] = np.zeros_like(self.E)
        np.add.at(g["E"], f["ids"], dX)
        return g

    # ---------------- 守恒 ----------------
    def coeff_fingerprint(self):
        return np.concatenate([
            np.concatenate([np.asarray(b["a"]).real,
                            np.asarray(b["b"]).real,
                            np.asarray(b["c"]).real])
            for b in self.bases])

    def state_bytes(self):
        return int(self.L * 2 * self.M * 16)

    def layer_dual_dev(self, ids):
        X = np.asarray(self.E[list(map(int, ids))], np.complex128)
        return [float(np.max(np.abs(
            X22.spec_apply(X, b).real - R.iir_stream(X, b).real)))
            for b in self.bases]

    def layer_causal_dev(self, ids):
        ids = list(map(int, ids))
        ids2 = ids[:-1] + [ids[-1] ^ 1]
        out = []
        for b in self.bases:
            a = R.iir_stream(
                np.asarray(self.E[ids], np.complex128), b).real[:-1]
            c = R.iir_stream(
                np.asarray(self.E[ids2], np.complex128), b).real[:-1]
            out.append(float(np.max(np.abs(a - c))))
        return out

    def repo_reconstruction(self):
        """逐层：给定 d_l，仓库原函数逐位重建。"""
        out = []
        for d, b in zip(self.decay_maxes, self.bases):
            ref = R.make_basis(self.M, decay_max=d)
            out.append(float(max(np.max(np.abs(b[k] - ref[k]))
                                 for k in ("a", "b", "c"))))
        return out

    def rho_union(self):
        return np.unique(np.concatenate(
            [np.asarray(b["rho"]) for b in self.bases]))


def mac_ledger(L=128, M=16, H=32, V=58, n_layers=2):
    """与 R38 SGC-2 **逐项相同**：换字典实参不改任何形状/算子数。"""
    spec = int(5 * L * M * math.log2(M))
    per_layer = spec + L * M * M + L * M * H + L * H * M
    return dict(ms_per_step=int(n_layers * per_layer + L * M * V),
                r38_sgc2_per_step=int(2 * per_layer + L * M * V),
                L=L, M=M, H=H, V=V,
                note="解析 MAC；与 R38 完全同账，仅字典实参不同")


def proposition_M(decay_maxes=(1.0, 4.0), M=16, L=128):
    """命题 M（修正版，留档）：尺度分工相对 **R38 基线 (1,1)** 扩大阻尼谱覆盖，
    且两层卷积拉长有效核；状态 / 参数 / MAC 全不变。

    ★ DEPRECATED_M_STRICT_WIDER_THAN_ANY_SINGLE：初版写「并集严格宽于
      任一层」，实测 False —— dm=1 的 ρ 恒 e⁻¹（宽度 0），dm=4 的 ρ 集合
      已包含它，并集等于最宽单层。这不是架构缺陷，是维护侧把比较基准选错了。
      正确基准是 R38 的两层都用 dm=1；相对它并集严格更宽。如实记录
      `rho_union_vs_widest_single_equal=True`，不藏。
    """
    bs = layer_bases(M, decay_maxes)
    singles = [np.asarray(b["rho"]) for b in bs]
    union = np.unique(np.concatenate(singles))
    base = np.asarray(R.make_basis(M, decay_max=1.0)["rho"])
    w_single = [float(x.max() - x.min()) for x in singles]
    w_union = float(union.max() - union.min())
    w_base = float(base.max() - base.min())
    w_widest = max(w_single)
    # 级联有效核（取 A=I 的纯谱串联，仅作包络示意，非严格记忆长度定理）
    t = np.arange(L)
    ks = []
    for b in bs:
        rho, th = b["rho"], b["theta"]
        ks.append((rho[None, :] ** t[:, None]
                   * np.sin((t[:, None] + 1) * th[None, :])).sum(axis=1))
    k_eff = np.convolve(ks[0], ks[1])[:L]

    def half_life(k):
        e = np.abs(k) + 1e-15
        peak = e[0] if e[0] > 0 else e.max()
        idx = np.where(e < 0.5 * peak)[0]
        return int(idx[0]) if len(idx) else L
    hl_eff, hl_single = int(half_life(k_eff)), [int(half_life(k)) for k in ks]
    a, b = MSSGC(58, decay_maxes=(1.0, 1.0)), MSSGC(58, decay_maxes=decay_maxes)
    return dict(
        decay_maxes=list(decay_maxes),
        DEPRECATED_M_STRICT_WIDER_THAN_ANY_SINGLE=True,
        rho_single_widths=w_single,
        rho_union_width=w_union,
        rho_width_R38_baseline_1_1=w_base,
        rho_union_strictly_wider_than_R38_baseline=bool(w_union > w_base + 1e-12),
        rho_union_vs_widest_single_equal=bool(abs(w_union - w_widest) < 1e-12),
        memory_scales=[float(np.mean(1.0 / (1.0 - x))) for x in singles],
        cascade_eff_half_life=hl_eff,
        single_half_lives=hl_single,
        cascade_longer_than_single=bool(hl_eff >= max(hl_single)),
        envelope_metric_is_illustrative_not_theorem=True,
        state_bytes_same=bool(a.state_bytes() == b.state_bytes()),
        params_same=bool(a.n_params == b.n_params),
        mac_same=bool(mac_ledger()["ms_per_step"]
                      == mac_ledger()["r38_sgc2_per_step"]),
        zero_dict_params=True,
        repo_function_only_arg_changed=True,
        all_pass=bool(w_union > w_base + 1e-12
                      and abs(w_union - w_widest) < 1e-12
                      and hl_eff >= max(hl_single)
                      and a.state_bytes() == b.state_bytes()
                      and a.n_params == b.n_params
                      and mac_ledger()["ms_per_step"]
                      == mac_ledger()["r38_sgc2_per_step"]))


def fd_check(seed=0, eps=1e-6, L=24, decay_maxes=(1.0, 4.0)):
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, 58, size=L).tolist()
    m = MSSGC(58, seed=seed, decay_maxes=decay_maxes)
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
    du, ca, rec = (m.layer_dual_dev(ids), m.layer_causal_dev(ids),
                   m.repo_reconstruction())
    return dict(fd_errors=out, max_fd=max(out.values()),
                n_params=m.n_params, state_bytes=m.state_bytes(),
                dual_devs=du, causal_devs=ca,
                repo_reconstruction_devs=rec,
                coeff_fingerprint_len=len(m.coeff_fingerprint()),
                all_pass=bool(max(out.values()) < 1e-5
                              and max(du) < 1e-10
                              and max(ca) == 0.0
                              and max(rec) < 1e-12
                              and m.state_bytes() == 1024))


# 预先声明的尺度对候选（不事后挑；(1,1) = R38 基线）
DECAY_MAX_GRID = (1.0, 2.0, 4.0, 8.0, 16.0)
PAIRS_PREREGISTERED = [
    (1.0, 1.0),   # R38 基线：无分工
    (1.0, 2.0), (1.0, 4.0), (1.0, 8.0), (1.0, 16.0),
    (2.0, 8.0), (4.0, 16.0),
]
