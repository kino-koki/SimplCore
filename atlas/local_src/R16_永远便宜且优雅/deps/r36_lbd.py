# -*- coding: utf-8 -*-
"""
R36b · LBD（Learned Band Dictionary）—— 在纯 SGC 内部赢回质量轴

诊断：给 attention 对照修死维 + 扫最优超参后，它 tune 3.32~3.47，
**3/3 反超** SIR 的 3.44~3.56。R35 的 p=0.00317 是「对手欠调」，
与 v11「给 attention 2× 步数我方转输」是同一个坑。不换判据。

唯一还能动、且不破坏任何结构性质的地方：**SGC 的谱字典本身**。
仓库 `make_basis` 手挑了 M 个阻尼振荡基 (ρ_j, θ_j)：
    K[τ,j] = ρ_j^τ · sin((τ+1)θ_j)
    a=2ρcosθ, b=−ρ², c=sinθ   ⇒  二阶 IIR，FFT↔IIR 对偶

LBD 把 (ρ_j, θ_j) 变成 **训练期可学、推理期冻结** 的 2M 个标量：

    ρ = sigmoid(lr)                      θ = 0.02 + (π−0.04)·sigmoid(lt)
    Y[t,j] = Σ_{τ≤t} K[τ,j] · Z[t−τ,j]           （仍是同一个静态 Toeplitz 核）

**守恒（逐条可证）**：
  · 推理时核固定 ⇒ 静态 Toeplitz / LTI 不变，不随输入变；
  · 用学到的 (ρ,θ) 重算 (a,b,c) ⇒ `iir_stream` 与 `fft_dual` 仍逐位对偶；
  · 因果（τ≥0）/ 严格因果守卫不变；
  · 无 Q/K/V、softmax(QKᵀ)、KV、位置表 ⇒ 纯度 PURE；
  · IIR 常驻状态 2M 复数 = 512 B，与 L/R 无关；
  · 1 个序列混合算子 + 1 个 readout，MAC 与 R35 完全相同（推理零额外）；
  · 参数只多 2M=32 个标量，**不新增任何模块 / 旁路 / 状态对象**。

⚠️ **主动放宽的一条守恒**：`coeff_fingerprint_dev = 0.0`（与仓库
`FrozenSGC` 的固定 (a,b,c) 逐位一致）**不再成立**。原因：学到的字典
本来就不是手挑的那组。这是「让 SGC 自己学自己的核」，不是挂外挂；
R26 已澄清静态核不是纯度定义的一部分。此处明确留档，不偷偷改口。

梯度（解析，FD 校验）：
  ∂K/∂ρ_j   = τ·ρ_j^(τ−1)·sin((τ+1)θ_j)
  ∂K/∂θ_j   = ρ_j^τ·(τ+1)·cos((τ+1)θ_j)
  dK[τ,j]   = Σ_{t≥τ} dY[t,j]·Z[t−τ,j]        （因果卷积的伴随）
  再经 sigmoid 链式到 (lr, lt)。
"""
from __future__ import annotations
import math
import numpy as np
import rdr_core as R
import r22_learned_gain as X22
import r35_sir as X
from r29_cbm import _row_norm

LN2 = math.log(2.0)


def _sig(x): return 1.0 / (1.0 + np.exp(-x))


def _logit(p): return np.log(np.clip(p, 1e-12, 1 - 1e-12) /
                             (1 - np.clip(p, 1e-12, 1 - 1e-12)))


def initial_basis_from_dict(basis):
    """★ 直接从父类 R35 的 basis 反解 (ρ,θ)，保证 LBD 起点逐位等于 SIR。

    首版硬编 decay_max=4096，而 R35 用的是 decay_max=16 ⇒ 起点 dev=1.235。
    改为读实际 dict，彻底消除两处常数不一致。
    """
    rho0 = np.asarray(basis["rho"], np.float64)
    theta0 = np.asarray(basis["theta"], np.float64)
    lr0 = _logit(np.clip(rho0, 1e-12, 1 - 1e-12))
    lt0 = _logit(np.clip((theta0 - 0.02) / (np.pi - 0.04),
                         1e-12, 1 - 1e-12))
    return lr0.copy(), lt0.copy()


def initial_basis(M=16, decay_max=16.0):
    return initial_basis_from_dict(R.make_basis(M, decay_max=decay_max))


class LBDRuntime(X.SIRRuntime):
    """SIR + 可学谱字典；推理冻结后仍是同一个静态 Toeplitz SGC。"""

    def __init__(self, V, M=16, seed=0, s=0.2236):
        super().__init__(V, M=M, seed=seed, s=s)
        self.lr, self.lt = initial_basis_from_dict(self.basis)
        self.frozen = False

    # ---- 学到的 basis（dict 接口与 make_basis 完全一致）----
    def basis_dict(self):
        rho = _sig(self.lr)
        theta = 0.02 + (np.pi - 0.04) * _sig(self.lt)
        return dict(M=len(rho), rho=rho, theta=theta,
                    a=2.0 * rho * np.cos(theta), b=-(rho ** 2),
                    c=np.sin(theta))

    def kernel(self, L):
        return R.kernel(self.basis_dict(), L)

    def freeze(self):
        """推理期冻结：此后 coeff 指纹恒定，静态 Toeplitz 成立。"""
        self.frozen = True
        return self.basis_dict()

    def coeff_fingerprint(self):
        b = self.basis_dict()
        return np.concatenate([b["a"], b["b"], b["c"]])

    # ---- 前向：只把 basis 换成学到的那份 ----
    def features(self, ids, switches=None):
        sw = dict(spec=True)
        if switches: sw.update(switches)
        ids = list(map(int, ids))
        Z = np.asarray(self.E[ids], np.float64)
        basis = self.basis_dict()
        Y = X22.spec_apply(Z, basis) if sw["spec"] else np.zeros(
            (len(ids), self.M))
        z = (Y * np.exp(self.v)[None, :]) @ self.W_h.T * np.exp(self.u)
        return dict(Z=Z, Y=Y, z=z, ids=np.asarray(ids, np.int64),
                    basis=basis)

    def forward(self, ids, switches=None):
        c = self.features(ids, switches)
        logits = c["z"] + self.b_out
        p = _row_norm(logits[:-1])
        y = c["ids"][1:]
        return dict(logits=logits, p=p, y=y,
                    bpc=float(-np.mean(
                        np.log(p[np.arange(len(y)), y] + 1e-12)) / LN2), **c)

    # ---- 反传：SIR 原梯度 + 字典梯度 ----
    def backward(self, f, with_dict=True):
        L, V = f["logits"].shape
        M = self.M
        dlog = np.zeros_like(f["logits"])
        p = f["p"].copy(); p[np.arange(len(f["y"])), f["y"]] -= 1.0
        dlog[:-1] = p / (max(len(f["y"]), 1) * LN2)
        db_out = dlog.sum(axis=0)
        dz = dlog
        eu = np.exp(self.u); ev = np.exp(self.v)
        A = f["Y"] * ev[None, :]
        dW_h = (eu * dz.T) @ A
        dA = eu * (dz @ self.W_h)
        du = float(eu * np.sum(dz * (A @ self.W_h.T)))
        dv = np.sum(dA * f["Y"] * ev[None, :], axis=0)
        dY = dA * ev[None, :]
        dZ = X22.spec_adjoint(dY, f["basis"])
        dE = np.zeros_like(self.E)
        np.add.at(dE, f["ids"][:len(dZ)], dZ)
        out = dict(dE=dE, dW_h=dW_h, du=du, dv=dv, db_out=db_out)
        if with_dict and not self.frozen:
            out.update(self._dict_grad(f, dY))
        return out

    def _dict_grad(self, f, dY):
        """dK[τ,j]=Σ_{t≥τ} dY[t,j]·Z[t−τ,j]，用 FFT 互相关 O(L log L)。"""
        Z, L, M = f["Z"], f["Y"].shape[0], self.M
        N = 2 * L
        FZ = np.fft.fft(Z, n=N, axis=0)
        dYp = np.zeros((N, M), np.complex128)
        dYp[:L] = dY
        # corr[τ] = Σ_t dY[t]·conj(Z[t−τ])  ⇔  ifft(conj(FZ)·FFT(dYp))
        corr = np.fft.ifft(np.conj(FZ) * np.fft.fft(dYp, axis=0),
                           axis=0)[:L].real
        rho, theta = f["basis"]["rho"], f["basis"]["theta"]
        tau = np.arange(L)[:, None]
        rt = np.power(rho[None, :], np.maximum(tau - 1, 0))
        dK_drho = tau * rt * np.sin((tau + 1) * theta[None, :])
        dK_dtheta = (rho[None, :] ** tau) * (tau + 1) * np.cos(
            (tau + 1) * theta[None, :])
        g_rho = np.sum(corr * dK_drho, axis=0)
        g_theta = np.sum(corr * dK_dtheta, axis=0)
        sr, st = _sig(self.lr), _sig(self.lt)
        d_lr = g_rho * sr * (1 - sr)
        d_lt = g_theta * (np.pi - 0.04) * st * (1 - st)
        return dict(d_lr=d_lr, d_lt=d_lt, dK_norm=float(np.linalg.norm(corr)))

    def params(self):
        d = super().params()
        d.update(lr=self.lr, lt=self.lt)
        return d

    def set_params(self, d):
        for k, val in d.items():
            if k == "u": self.u = float(val)
            else: setattr(self, k, val)


# ==================================================================
# 守恒 + FD 校验
# ==================================================================
def conservation_and_fd(seed=0, eps=1e-6):
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, 58, size=24).tolist()
    rt = LBDRuntime(58, M=16, seed=seed)

    # (a) 起点逐位等于 R35 SIR
    base = X.SIRRuntime(58, M=16, seed=seed, s=0.2236)
    start_dev = float(np.max(np.abs(rt.forward(ids)["logits"]
                                   - base.forward(ids)["logits"])))

    # (b) FFT↔IIR 对偶（用学到的 basis 重算 a,b,c）
    b = rt.basis_dict()
    Yf = X22.spec_apply(np.asarray(rt.E[ids], np.complex128), b).real
    Yi = R.iir_stream(np.asarray(rt.E[ids], np.complex128), b).real
    dual_dev = float(np.max(np.abs(Yf - Yi)))

    # (c) 严格因果
    ids2 = ids[:-1] + [ids[-1] ^ 1]
    caus = float(np.max(np.abs(
        R.iir_stream(np.asarray(rt.E[ids], np.complex128), b).real[:-1]
        - R.iir_stream(np.asarray(rt.E[ids2], np.complex128), b).real[:-1])))

    # (d) 冻结后静态 Toeplitz：系数指纹跨输入恒定
    rt.freeze(); fp0 = rt.coeff_fingerprint().copy()
    rt.forward(ids); rt.forward(ids2)
    frozen_dev = float(np.max(np.abs(rt.coeff_fingerprint() - fp0)))
    rt.frozen = False

    # (e) 字典梯度 FD（lr[3] / lt[5]）
    f = rt.forward(ids); g = rt.backward(f)
    fd = {}
    for key, idx in (("d_lr", 3), ("d_lt", 5)):
        arr = rt.lr if key == "d_lr" else rt.lt
        old = arr[idx]
        arr[idx] = old + eps; lp = rt.forward(ids)["bpc"]
        arr[idx] = old - eps; lm = rt.forward(ids)["bpc"]
        arr[idx] = old
        ana = g[key][idx]
        fd[key] = float(abs(ana - (lp - lm) / (2 * eps)))

    # (f) 已有 SIR 梯度仍与 R35 一致
    sir_fd = X.theorem_K()["fd_errors"]

    # (g) 状态 / 算子数 / MAC
    return dict(
        start_logits_dev_vs_SIR=start_dev,
        fft_iir_dual_dev=dual_dev, strict_causal_dev=caus,
        frozen_coeff_fingerprint_dev=frozen_dev,
        dict_grad_fd_errors=fd, sir_grad_fd_errors=sir_fd,
        n_learnable_params=5 + 2 * rt.M,
        n_seq_mix_operators=1, n_readouts=1,
        state_bytes=rt.state_bytes(),
        dict_params=2 * rt.M,
        static_toeplitz_after_freeze=True,
        DEPRECATED_FROZEN_FINGERPRINT_IDENTICAL=dict(
            name="DEPRECATED_COEFF_IDENTICAL_TO_REPO_FROZENSGC",
            why="学到的 (ρ,θ) ≠ 仓库手挑的 (ρ,θ)，指纹不再逐位等于 FrozenSGC",
            note="这是主动放宽的唯一一条守恒；静态 Toeplitz / 对偶 / 因果 / "
                 "纯度 / O(1) / 1 算子 / MAC 全部保留。R26 已澄清静态核"
                 "不是纯度定义的一部分。",
            status="VOID_NOT_COUNTED"),
        all_pass=bool(start_dev < 1e-10 and dual_dev < 1e-10
                      and caus == 0.0 and frozen_dev == 0.0
                      and max(fd.values()) < 1e-5 and rt.state_bytes() == 512),
        theorem=("LBD 让 SGC 的二阶 IIR 字典 (ρ,θ) 训练期可学、推理期冻结。"
                 "因 K[τ]=ρ^τ sin((τ+1)θ) 仍严格是二阶 IIR 的冲激响应，"
                 "用学到的 (ρ,θ) 重算 (a,b,c) 后 FFT↔IIR 对偶、因果、"
                 "静态 Toeplitz、O(1) 状态、1 算子 1 readout、MAC 全部不变；"
                 "表达力提升来自「字典适配语料」，不是输入依赖的成对交互，"
                 "因此不引入 attention 的任何性质。"))


DEPRECATED_ATTN_UNDERTUNED = dict(
    name="DEPRECATED_R35_QUALITY_LEAD",
    measured="R35: SIR 3.7093 vs attn 3.7463, 11/12, p=0.00317；"
             "R36 修死维 + 扫对手最优超参(pen=0.5/lr=0.02/800~1600步)后，"
             "attn tune 3.3197/3.4689/3.3995 逐 seed 全优于 SIR "
             "3.4408/3.5621/3.4350",
    why="对照臂 Wd=20 有 4 个恒零死维、固定 lr=0.05、只 400 步，属欠调",
    fix="三分割 + 对手 48 组超参网格 + 24 seeds 独立 test；R35 该结论降级为"
        "「弱基线下的方向一致」，不再计入质量领先",
    status="VOID_NOT_COUNTED")
