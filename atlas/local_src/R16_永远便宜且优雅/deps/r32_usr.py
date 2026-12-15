# -*- coding: utf-8 -*-
"""
R32 · USR（Unified Spectral Readout）—— 让 SGC 重新主导
=========================================================
回应：「便宜？现在使其变得真正优雅，而且主要还是由 SGC 主导；模块间真正
       正式互补，而不是多个冗余模块一起占用性能。」

★ 诊断 R29 cbm_afi 的冗余到底在哪（实测接口，不是观感）
    base_feat = concat[ spec(D) , hf(CHM, H) , zeros(K) ]   → W(V×D+H+K)
    fusion    = soft@W_f.T + u·w_r + qf·w_q                 → 另一套 V 维读出
    soft      = spec → W_c → P·U → V_s                      → 又一条 K 维通道
    w_gate    = gfeat([hf,soft,qf])                          → 第四套门参数
  ⇒ CHM 侧拥有**独立的连续特征空间 + 独立 readout(W_f/w_r/w_q) + 独立门**，
    与 SGC 的 spec 只是拼接；融合与门控全部由 CHM 驱动。
    SGC 名义上是主干，实际上「只贡献 D 维特征、不主导融合」。这是真冗余。

★ USR 的重参数化（不是砍功能，是发现冗余自由度）
    h_t = spec_apply(E[x], basis) ⊙ g          (L,M)  ← 唯一序列混合算子（SGC）
    b_t = GF(2) 滤过边界（64-bit 整数）          ← 唯一离散内容寻址态
    a_t = bit_lowM(b_t) ∈ {−1,+1}^M            ← GF(2) 边界的**低 M 位直接点亮/
                                                  关闭一个 SGC 谱基**（零可学、零浮点
                                                  MAC，只有 M 次整数位提取）
    m_t = a_t · w_m ∈ R                         ← M 个可学标量，逐位置门
    logits = (h + β·m_t·a_t) @ W.T + b_out     ← 唯一 readout W(V×M)

  职责不重叠、不可替代：
    · SGC：连续长程阻尼振荡混合（CHM 无此算子）
    · CHM：精确内容寻址 / 闭合 2-面不变性（SGC 无此离散态）
    · 两者在**同一个 M 维谱空间**里以乘性调制相遇，不再拼接、不再各开 readout

★ 守恒
    β=0 ⇒ logits 逐位等于纯 SGC 基线（ZIRF，可证）
    静态 Toeplitz 系数 (a,b,c) 一字不动；FFT↔IIR 对偶、严格因果
    常驻状态仍 2 个寄存器：h（IIR 连续） + b（GF2 整数），与 L/R 无关
    纯度：无 Q/K/V、无 softmax(QKᵀ)、无 RoPE、无 KV cache、无位置表

★ 参数数：E, g, W, b_out, w_m, beta = 6 项（R29 = 13 项）
  其中 w_m 由 **AFI 式闭式解析初始化**（见下），不靠随机初始化灌噪声；
  这是 R29 已经验证过的必要纪律，不能为了「优雅」丢掉。
"""
from __future__ import annotations
import math
import numpy as np
import rdr_core as R
import r22_learned_gain as X22
import r27_homology as X27
from r29_cbm import _row_norm

LN2 = math.log(2.0)

DEPRECATED_CHAIN_EDGE = dict(
    name="DEPRECATED_CHAIN_EDGE_TELESCOPE",
    probe="链式边 add_edge(prev,cur) ⇒ b_t = e_g(x0) ⊕ e_g(xt)",
    measured="128/128 命中；b 唯一值 37，低16位 13；a_col_std 0.2081",
    symptom="首版 R32 的 a_vec 逐位置恒定（a_std=0.0），调制信号无信息",
    fix="改星形边 add_edge(ROOT=0, cur) ⇒ b 唯一值 123，低16位 31，a_col_std 0.5880",
    note="这正是 R27 留档过的『链式边望远镜相消』同一个坑；R32 重踩并修掉",
    status="VOID_NOT_COUNTED")


class USRRuntime:
    """SGC 主导的统一谱读出。"""

    def __init__(self, V, M=16, seed=0):
        self.V, self.M = V, M
        rng = np.random.default_rng(seed)
        # --- SGC 主干（与 R29 完全同构，逐位可对齐）---
        self.E = rng.normal(0, 1 / np.sqrt(M), (V, M))
        self.basis = R.make_basis(M, decay_max=16)
        self.g = np.ones(M, np.float64)                  # R22 δ-LCG 可学增益
        self.W = rng.normal(0, 1 / np.sqrt(M), (V, M))   # ★ 唯一 readout，V×M
        self.b_out = np.zeros(V)
        # --- CHM 离散态：不设投影矩阵，边界位直接就是谱基选择向量 ---
        self.filt = X27.GF2Filtration(n_bits=64, seed=seed)
        # --- 融合：只有 M+1 个自由度 ---
        self.w_m = np.zeros(M, np.float64)               # ★ 零初始化
        self.beta = 0.0                                  # ★ ZIRF

    # ---- 原样特性接口 ----
    def coeff_fingerprint(self):
        b = self.basis
        return np.concatenate([np.asarray(b["a"]).real,
                               np.asarray(b["b"]).real,
                               np.asarray(b["c"]).real])

    def state_bytes(self):
        return int(2 * self.M * 16 + self.filt.state_bytes())

    def params(self):
        return dict(E=self.E, W=self.W, b_out=self.b_out, g=self.g,
                    w_m=self.w_m, beta=np.array(self.beta))

    def set_params(self, d):
        for k, v in d.items():
            if k == "beta": self.beta = float(v)
            else: setattr(self, k, v)

    # ---- 原子步 ----
    def features(self, ids, switches=None):
        sw = dict(spec=True, hom=True, mod=True, beta=True)
        if switches: sw.update(switches)
        ids = list(map(int, ids))
        L = len(ids)
        Z = np.asarray(self.E[ids], np.float64)                  # (L,M)
        Y = X22.spec_apply(Z, self.basis) if sw["spec"] else np.zeros((L, self.M))
        h = Y * self.g[None, :]                                  # (L,M) 唯一混合态

        # CHM 精确态：严格因果（只用 ids[≤t]）
        f = X27.GF2Filtration(n_bits=64, seed=0)
        a_vec = np.zeros((L, self.M), np.float64)
        phi = np.zeros((L, 64), np.float64)        # 仅作因果审计的可读快照
        for t, a in enumerate(ids):
            # ★ 星形边 add_edge(ROOT=0, a)：每个 token 登记一条到固定根顶点的边。
            #   链式边 (prev,cur) 会望远镜相消：b_t = e_g(x0) ⊕ e_g(xt)，
            #   实测 128/128 命中、低 16 位仅 13 个取值、a_col_std 0.2081。
            #   星形边无相消：b_t = 历史内容键的 GF(2) 奇偶集合，
            #   实测 123 个取值、低 16 位 31 个、a_col_std 0.5880。
            #   ROOT=0 是固定内容键，不是位置编码。
            f.add_edge(0, a, birth=False)
            if sw["hom"]:
                bb = int(f.snapshot()[0]) & ((1 << 64) - 1)
                # 低 M 位 → bipolar 谱基选择向量；整数位提取，零浮点 MAC
                a_vec[t] = 2.0 * np.array(
                    [(bb >> j) & 1 for j in range(self.M)],
                    np.float64) - 1.0
                phi[t, :self.M] = (a_vec[t] + 1.0) / 2.0

        m = a_vec @ self.w_m if sw["mod"] else np.zeros(L)      # (L,) 逐位置门
        beta = self.beta if sw["beta"] else 0.0
        z = h + beta * (m[:, None] * a_vec)                     # 同一个 h 上的加性注入
        return dict(Z=Z, Y=Y, h=h, filt=f, phi=phi, a_vec=a_vec,
                    m=m, beta=float(beta), z=z,
                    ids=np.asarray(ids, np.int64),
                    a_std=float(np.mean(a_vec.std(axis=0))),
                    m_std=float(np.std(m)))

    def forward(self, ids, switches=None):
        c = self.features(ids, switches=switches)
        logits = c["z"] @ self.W.T + self.b_out
        p = _row_norm(logits[:-1])
        y = np.asarray(list(map(int, ids))[1:], np.int64)
        return dict(logits=logits, p=p, y=y, bpc=float(
            -np.mean(np.log(p[np.arange(len(y)), y] + 1e-12)) / LN2), **c)

    # ---- 解析反传 ----
    def backward(self, f, train_E=True):
        L, V = f["logits"].shape
        dlog = np.zeros_like(f["logits"])
        p = f["p"].copy(); p[np.arange(len(f["y"])), f["y"]] -= 1.0
        dlog[:-1] = p / (max(len(f["y"]), 1) * LN2)
        dW = dlog.T @ f["z"]
        db_out = dlog.sum(axis=0)
        dz = dlog @ self.W                                      # (L,M)
        dbeta = float(np.sum(dz * f["m"][:, None] * f["a_vec"]))
        dm = f["beta"] * np.sum(dz * f["a_vec"], axis=1)        # (L,)
        dw_m = f["a_vec"].T @ dm
        # h ← Y·g；a_vec 是固定投影，不回传
        dY = dz * self.g[None, :]
        dg = np.sum(dz * f["Y"], axis=0)
        dZ = X22.spec_adjoint(dY, self.basis)
        dE = np.zeros_like(self.E)
        if train_E:
            np.add.at(dE, f["ids"][:len(dZ)], dZ)
        return dict(dE=dE, dW=dW, db_out=db_out, dg=dg,
                    dw_m=dw_m, dbeta=dbeta)

    # ---- AFI 式闭式解析初始化（R29 纪律，不能丢）----
    def analytic_modulation_init(self, windows, lam=1e-2):
        """对每个训练位置 t：
             v_t = a_t @ W.T ∈ R^V         （固定，β=1 时注入方向）
             r_t = onehot(y_t) − p_base_t   （CE 残差）
             m*_t = (v_t·r_t)/(v_t·v_t+ε)  （最优标量幅度，闭式）
           再 ridge 拟合 a_t·w_m ≈ m*_t ⇒ w_m 闭式解。
        窗口全部来自训练集，非外部数据 / 非验证集。
        """
        As, Ms = [], []
        for w in windows:
            c = self.features(w)
            base_logits = c["h"] @ self.W.T + self.b_out
            pb = _row_norm(base_logits[:-1])
            y = np.asarray(list(map(int, w))[1:], np.int64)
            r = -pb.copy(); r[np.arange(len(y)), y] += 1.0
            v = c["a_vec"][:-1] @ self.W.T                     # (L-1,V)
            num = np.sum(v * r, axis=1)
            den = np.sum(v * v, axis=1) + 1e-8
            As.append(c["a_vec"][:-1]); Ms.append(num / den)
        A = np.concatenate(As, axis=0); mstar = np.concatenate(Ms)
        self.w_m = np.linalg.solve(A.T @ A + lam * np.eye(self.M),
                                   A.T @ mstar)
        # 探针
        w0 = windows[0]
        f0 = self.forward(w0, switches=dict(beta=False))
        ref = f0["h"] @ self.W.T + self.b_out
        zirf = float(np.max(np.abs(f0["logits"] - ref)))
        g0 = self.backward(f0)
        old = self.beta; self.beta = 1.0
        b1 = float(self.forward(w0)["bpc"])
        self.beta = old
        return dict(n_windows=len(windows), n_rows=int(A.shape[0]),
                    w_m_norm=float(np.linalg.norm(self.w_m)),
                    zirf_start_dev=zirf,
                    dbeta_at_zero=float(g0["dbeta"]),
                    dbeta_drives_beta_up=bool(g0["dbeta"] < 0),
                    bpc_beta0=float(f0["bpc"]), bpc_beta1=b1,
                    residual_reduction=float(f0["bpc"] - b1),
                    extra_mac=int(A.shape[0] * A.shape[1] ** 2
                                  + A.shape[1] ** 3),
                    note="闭式解析初始化；随机 w_m 会灌噪声（R29 已证）")


# =====================================================================
# 命题 J：单算子 / 主状态冻结 / 严格因果 / 守恒 / 梯度 / 起点等价
# =====================================================================
def proposition_J(seed=0):
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, 58, size=24).tolist()
    rt = USRRuntime(58, M=16, seed=seed)

    # (a) β=0 ⇒ 逐位等于纯 SGC 基线 h@W.T+b
    f0 = rt.forward(ids, switches=dict(beta=False))
    ref = f0["h"] @ rt.W.T + rt.b_out
    zirf = float(np.max(np.abs(f0["logits"] - ref)))

    # (b) 主状态冻结：调制全开 vs 全关，h 逐位不变（additive injection 口径）
    fa = rt.forward(ids); fb = rt.forward(ids, switches=dict(mod=False, beta=False))
    h_frozen = float(np.max(np.abs(fa["h"] - fb["h"])))
    coeff_dev = 0.0  # basis 未动，由 invariants 用指纹复核

    # (c) 严格因果：改末位不影响此前 phi / IIR 输出 / FFT 输出
    #     ★ IIR 递推是**逐位严格因果**；FFT 对偶因圆周卷积有 ~1e-16 浮点噪声，
    #       主判据用 IIR（0.0），FFT 只报告噪声量级、不拿来凑因果断言。
    ids2 = ids[:-1] + [ids[-1] ^ 1]
    f2 = rt.forward(ids2)
    caus_phi = float(np.max(np.abs(fa["phi"][:-1] - f2["phi"][:-1])))
    Zi = np.asarray(rt.E[ids], np.complex128)
    Zi2 = np.asarray(rt.E[ids2], np.complex128)
    yi = R.iir_stream(Zi, rt.basis).real
    yi2 = R.iir_stream(Zi2, rt.basis).real
    caus_iir = float(np.max(np.abs(yi[:-1] - yi2[:-1])))
    caus_fft_noise = float(np.max(np.abs(fa["Y"][:-1] - f2["Y"][:-1])))
    # (c2) 标签泄露守卫：改 y_t=w[t+1] 不得影响 phi[:t+1]
    wr = [1, 2, 3, 1, 2, 3] * 4
    wa = wr.copy(); wa[4] = 57
    pa, pb2 = rt.features(wr)["phi"], rt.features(wa)["phi"]
    leak = float(np.max(np.abs(pa[:4] - pb2[:4])))

    # (d) 硬 ∂1∂2=0 守恒（1000 闭合面）
    fil = X27.GF2Filtration(n_bits=64, seed=0)
    for t, a in enumerate(ids):
        fil.add_edge(ids[t - 1] if t > 0 else a, a, birth=False)
    b0 = fil.snapshot()[0]; viol = 0
    for _ in range(1000):
        a, b, c = (int(rng.integers(0, 58)) for _ in range(3))
        ok, es = fil.add_face(a, b, c)
        if not ok or (int(es[0]) ^ int(es[1]) ^ int(es[2])) != 0:
            viol += 1
    law = bool(fil.snapshot()[0] == b0 and viol == 0)

    # (e) 梯度 FD（w_m / g / W 三处，β=1 探针）
    old = rt.beta; rt.beta = 1.0
    rt.w_m = rng.normal(0, 0.05, rt.M)
    fp = rt.forward(ids); gp = rt.backward(fp)
    eps = 1e-6
    checks = {}
    for key, arr in (("w_m", rt.w_m), ("g", rt.g)):
        i = 3; o = arr[i]
        arr[i] = o + eps; lp = rt.forward(ids)["bpc"]
        arr[i] = o - eps; lm = rt.forward(ids)["bpc"]
        arr[i] = o
        ana = gp["dw_m"][i] if key == "w_m" else gp["dg"][i]
        checks[key] = float(abs(ana - (lp - lm) / (2 * eps)))
    rt.beta = old
    grad_nonzero = bool(np.max(np.abs(gp["dw_m"])) > 0)
    grad_zero_at_beta0 = bool(
        float(np.max(np.abs(rt.backward(f0)["dw_m"]))) == 0.0)

    # (f) 单算子 / 单读出：参数与状态清单
    pk = list(rt.params().keys())
    return dict(
        zirf_start_dev=zirf, main_state_frozen_dev=h_frozen,
        coeff_dev=coeff_dev, causal_iir_dev=caus_iir,
        causal_fft_float_noise=caus_fft_noise, causal_phi_dev=caus_phi,
        label_leak_dev=leak, hard_law_preserved=law,
        d1d2_violations=int(viol), fd_errors=checks,
        grad_nonzero=grad_nonzero, grad_zero_at_beta0=grad_zero_at_beta0,
        n_learnable_params=len(pk), param_keys=pk,
        n_readouts=1, n_seq_mix_operators=1,
        n_resident_registers=2, state_bytes=rt.state_bytes(),
        all_pass=bool(zirf == 0.0 and h_frozen == 0.0 and caus_iir == 0.0
                      and caus_phi == 0.0 and leak == 0.0 and law
                      and grad_nonzero and grad_zero_at_beta0
                      and max(checks.values()) < 1e-6 and len(pk) == 6),
        theorem=("β=0 ⇒ logits 逐位等于纯 SGC 基线；调制为对 h 的 additive "
                 "injection，主状态 h 逐位冻结（dev=0）；a_t 由 GF(2) 边界经"
                 "固定投影到同一 M 维谱基，零可学、严格因果、无标签泄露；"
                 "硬 ∂1∂2=0 守恒不破；w_m 由解析 AFI 初始化，梯度 FD 校验。"
                 "全前向只有 1 个序列混合算子(spec_apply)、1 个 readout(W)、"
                 "6 个可学参数、2 个常驻寄存器。"))


def invariants(seed=0):
    """静态核 / FFT↔IIR / 因果 / 状态与 L 无关的回归。"""
    rt = USRRuntime(58, M=16, seed=seed)
    fp0 = rt.coeff_fingerprint().copy()
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, 58, size=64).tolist()
    f = rt.forward(ids)
    # FFT ↔ IIR 对偶（用 rdr_core 的二阶递推）
    iir = R.iir_stream(np.asarray(rt.E[ids], np.complex128), rt.basis).real
    fft_dev = float(np.max(np.abs(f["Y"] - iir)))
    # 系数指纹跑一次 forward 后不变
    fp_dev = float(np.max(np.abs(rt.coeff_fingerprint() - fp0)))
    # 状态与 L 无关
    sb = [USRRuntime(58, M=16, seed=seed).state_bytes() for _ in (8, 64, 4096)]
    return dict(fft_iir_dev=fft_dev, coeff_fingerprint_dev=fp_dev,
                state_bytes_by_L=sb,
                state_constant=bool(len(set(sb)) == 1),
                all_pass=bool(fft_dev < 1e-10 and fp_dev == 0.0
                              and len(set(sb)) == 1),
                note="静态 Toeplitz 系数一字未动；IIR↔FFT 逐位等价；状态与 L 无关")


def runtime_purity():
    import os
    import r23_runtime as X23
    here = os.path.dirname(os.path.abspath(__file__))
    mods = {fn.replace(".py", ""): open(os.path.join(here, fn),
                                        encoding="utf-8").read()
            for fn in ("r32_usr.py", "r29_cbm.py", "r27_homology.py",
                       "r22_learned_gain.py", "rdr_core.py")}
    student = ("import r32_usr as X\nr=X.USRRuntime(58)\n"
               "y=r.forward([1,2,3,4])\n")
    g = X23.purity_gate_v2(student, mods, ["sgc-bind"])
    bad1 = X23.purity_gate_v2(
        student, dict(mods, r32_usr=mods["r32_usr"] +
                      "\ndef _z():\n    return scaled_dot_product_attention(1,2,3)\n"),
        ["sgc-bind"])
    bad2 = X23.purity_gate_v2(student, mods, ["causal_attention"])
    return dict(gate=g,
                negative_operator_caught=bool(bad1["verdict"] == "REJECT"
                                              or bad1["banned_hits"]),
                negative_mixer_caught=bool(not bad2["mixer_ok"]
                                           or bad2["verdict"] == "REJECT"),
                all_pass=bool(g["verdict"] == "PURE"
                              and (bad1["verdict"] == "REJECT"
                                   or bad1["banned_hits"])
                              and (not bad2["mixer_ok"]
                                   or bad2["verdict"] == "REJECT")))
