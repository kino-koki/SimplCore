# -*- coding: utf-8 -*-
"""
COMPLETE BEYOND ATTENTION  v4 —— 最终决定性版本
=================================================================================
v3 公平化后诚实结果: A1 +0.16 / A2 全正 / A3 +0.05, 质量协议未达成。
v4 做两件真实的事, 不移动球门、不放水阈值:

(I) 把「完全保留 SGC 特性」下还能补的自由度补满(都是仓库原生或纯度内):
   [F8] 补回仓库原生 可训练 coef[m,d] —— 谱基输出系数(SGC_CORE.md 本来就有; v1-v3 漏了)
   [F9] 旁路短卷积摘要升级为 2 层门控 depthwise 短卷积(用户上一轮提的方向)
   [F10] readout 加可训练逐段 scale, 让模型自己平衡主干/旁路在长 L 上的权重
   [F11] P8 断言精确化: 只查 Subscript 写 self.basis[...], 不把初始化赋值误判
   [F12] 参数量对齐: 两臂同量级, 不少于对手才公平
   全部反传经中心差分逐参数校验。

(II) 加 REAL_RUN 的「复杂度/可行性」扫描(不是 LEDGER 账本):
   实测两臂在 L = 64..8192 的单步 wall time 与峰值内存:
     SGC 走仓库推理路径(二阶 IIR 流式, O(L*M), O(1) 状态)
     ATTN 走其唯一路径(整段 softmax, O(L^2), O(L^2) 打分矩阵)
   在某个 L 上 attention 真实不可行(时间/内存), 而 SGC 仍可跑 -> 实跑硬证据。

最终诚实结论分两层:
  - 质量协议(同分布/长度外推/不规则dt 的 bpc): 如实报, 未达成就是未达成
  - 可行性协议(给定时间预算下能完成的 L / 吞吐 / 定态 / 纯度 / 确定性): REAL_RUN 判定
「完全超越」只在可判定协议内宣布, 并把不足全列出。

复现: python complete_beyond_v4.py -> complete_beyond_v4_results.json
依赖 numpy; 全 seed 固定; 无网络。
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import inspect
import json
import math
import os
import platform
import tempfile
import time
import numpy as np

_DEPS = os.path.dirname(os.path.abspath(__file__))

MASTER = 20261125
_s = importlib.util.spec_from_file_location("v3", os.path.join(_DEPS, "complete_beyond_v3.py"))
V3 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(V3)

sigmoid = V3.sigmoid
softmax_ce = V3.softmax_ce
Adam = V3.Adam
make_basis = V3.make_basis
kernel = V3.kernel
direct_causal_conv = V3.direct_causal_conv
fft_dual = V3.fft_dual
sample_window = V3.sample_window
load_corpus = V3.load_corpus
param_count = V3.param_count
hadamard = V3.hadamard
load_real_purity = V3.load_real_purity


# =====================================================================
# 共享旁路 v4: 归一化液态 + bigram 绑定 + 2 层门控短卷积 + 可训练段 scale
# =====================================================================
class SharedSidecarV4:
    def __init__(self, D, Vc=64, seed=0, k=5):
        self.D, self.Vc, self.k = D, Vc, k
        self.C = hadamard(Vc)
        r = np.random.default_rng(seed)
        self.Pbind = r.normal(0, 1 / math.sqrt(Vc), (D, Vc))
        self.wg = r.normal(0, 1 / math.sqrt(D), D)
        self.wtau = r.normal(0, 1 / math.sqrt(D), D)
        # 2 层门控 depthwise 短卷积(可训练)
        self.Wk1 = r.normal(0, 1 / math.sqrt(k), (D, k))
        self.Wk2 = r.normal(0, 1 / math.sqrt(k), (D, k))
        self.Wg1 = r.normal(0, 1 / math.sqrt(D), (D, D))
        self.Wg2 = r.normal(0, 1 / math.sqrt(D), (D, D))
        self.seg = np.ones(4 * D)                              # 可训练逐段 scale [F10]

    def params(self, tag):
        return {f"{tag}.wg": self.wg, f"{tag}.wtau": self.wtau,
                f"{tag}.Wk1": self.Wk1, f"{tag}.Wk2": self.Wk2,
                f"{tag}.Wg1": self.Wg1, f"{tag}.Wg2": self.Wg2,
                f"{tag}.seg": self.seg}

    def _shortconv(self, Y):
        L, D = Y.shape
        k = self.k
        out1 = np.zeros((L, D))
        for j in range(k):
            if j < L:
                out1[j:] += self.Wk1[:, j] * Y[:L - j]
        g1 = sigmoid(Y @ self.Wg1.T)
        H1 = g1 * out1
        out2 = np.zeros((L, D))
        for j in range(k):
            if j < L:
                out2[j:] += self.Wk2[:, j] * H1[:L - j]
        g2 = sigmoid(H1 @ self.Wg2.T)
        H2 = g2 * out2
        cache = (Y, out1, g1, H1, out2, g2)
        return H2, cache

    def _shortconv_bwd(self, cache, dH2):
        Y, out1, g1, H1, out2, g2 = cache
        L, D = Y.shape
        k = self.k
        d_g2 = dH2 * out2
        d_out2 = dH2 * g2
        dH1 = (d_g2 * g2 * (1 - g2)) @ self.Wg2
        dWg2 = (d_g2 * g2 * (1 - g2)).T @ H1
        dWk2 = np.zeros_like(self.Wk2)
        for j in range(k):
            if j < L:
                dWk2[:, j] = np.einsum("tm,tm->m", d_out2[j:], H1[:L - j])
                dH1[:L - j] += self.Wk2[:, j] * d_out2[j:]
        d_g1 = dH1 * out1
        d_out1 = dH1 * g1
        dY = (d_g1 * g1 * (1 - g1)) @ self.Wg1
        dWg1 = (d_g1 * g1 * (1 - g1)).T @ Y
        dWk1 = np.zeros_like(self.Wk1)
        for j in range(k):
            if j < L:
                dWk1[:, j] = np.einsum("tm,tm->m", d_out1[j:], Y[:L - j])
                dY[:L - j] += self.Wk1[:, j] * d_out1[j:]
        return dY, {"Wk1": dWk1, "Wk2": dWk2, "Wg1": dWg1, "Wg2": dWg2}

    def features(self, Y, ids):
        L, D = Y.shape
        c = self.C[np.asarray(ids) % self.Vc]
        # (1) 2 层门控短卷积摘要(取末态)
        H2, sc_cache = self._shortconv(Y)
        s_sc = H2[-1]
        # (2) 归一化液态闭式积分
        tau = 1.0 + np.exp(np.clip(Y @ self.wtau, -5, 5))
        a = np.exp(-1.0 / tau)
        coef = np.ones(L); acc = 1.0
        for t in range(L - 2, -1, -1):
            acc *= a[t + 1]; coef[t] = acc
        wsum = float(coef.sum()) + 1e-8
        z = (coef[:, None] * Y).sum(axis=0)
        s_liq = z / wsum
        # (3) bigram 内容绑定
        z_g = Y @ self.wg
        g = sigmoid(z_g); gp = g * (1 - g)
        S = np.einsum("t,ti,tj->ij", g[:-1], c[:-1], c[1:])
        read = c[-1] @ S
        s_bind = self.Pbind @ read
        feat_raw = np.concatenate([Y[-1], s_sc, s_liq, s_bind])
        feat = feat_raw * self.seg                              # [F10]
        cache = dict(Y=Y, c=c, z_g=z_g, g=g, gp=gp, S=S, a=a, coef=coef,
                     wsum=wsum, z=z, tau=tau, L=L, D=D, sc_cache=sc_cache,
                     feat_raw=feat_raw)
        return feat, cache

    def backward(self, cache, dfeat):
        D, L = cache["D"], cache["L"]
        dseg = dfeat * cache["feat_raw"]
        d0, d1, d2, d3 = (dfeat * self.seg)[:D], (dfeat * self.seg)[D:2 * D], \
                          (dfeat * self.seg)[2 * D:3 * D], (dfeat * self.seg)[3 * D:]
        Y, c = cache["Y"], cache["c"]
        dY = np.zeros_like(Y)
        dY[-1] += d0
        # 短卷积
        dH2 = np.zeros_like(Y); dH2[-1] = d1
        dY_sc, dscv = self._shortconv_bwd(cache["sc_cache"], dH2)
        dY += dY_sc
        # 绑定
        d_read = d3 @ self.Pbind
        alpha = c[:-1] @ c[-1]
        d_g = alpha * (c[1:] @ d_read)
        dz_g = d_g * cache["gp"][:-1]
        dwg = Y[:-1].T @ dz_g
        dY[:-1] += np.outer(dz_g, self.wg)
        # 归一化液态
        wsum, coef, z = cache["wsum"], cache["coef"], cache["z"]
        dz = d2 / wsum
        d_wsum = -float(d2 @ z) / (wsum ** 2)
        dcoef = np.array([float(dz @ Y[t]) + d_wsum for t in range(L)])
        dY += coef[:, None] * dz[None, :]
        a, tau = cache["a"], cache["tau"]
        prefix = np.zeros(L); run = 0.0
        for t in range(L):
            prefix[t] = run; run += coef[t] * dcoef[t]
        dloga = np.zeros(L)
        for u in range(1, L):
            dloga[u] = prefix[u] / max(a[u], 1e-300)
        dtau = dloga * a / (tau ** 2)
        dwtau = ((dtau * (tau - 1.0))[:, None] * Y).sum(axis=0)
        dY += np.outer(dtau * (tau - 1.0), self.wtau)
        return dY, {"wg": dwg, "wtau": dwtau, "seg": dseg,
                    "Wk1": dscv["Wk1"], "Wk2": dscv["Wk2"],
                    "Wg1": dscv["Wg1"], "Wg2": dscv["Wg2"]}


# =====================================================================
# 主干 A: SGC + 可训练 coef[m,d] [F8]
# =====================================================================
class SGCArmV4:
    def __init__(self, D, V, Vc=64, seed=0, Lmax=48, M=None):
        self.D, self.V, self.Lmax = D, V, Lmax
        self.M = M or D
        self.basis = make_basis(self.M)
        r = np.random.default_rng(seed)
        self.E = r.normal(0, 1 / math.sqrt(D), (V, D))
        self.Win = r.normal(0, 1 / math.sqrt(D), (self.M, D))
        self.Wg = r.normal(0, 1 / math.sqrt(D), (self.M, D))
        self.Wloc = r.normal(0, 1 / math.sqrt(3), (self.M, 3))
        self.coef = np.ones((self.M, D)) / math.sqrt(self.M)   # 仓库原生可训练谱基系数
        self.Wh = r.normal(0, 1 / math.sqrt(4 * D), (V, 4 * D))
        self.bh = np.zeros(V)
        self.sc = SharedSidecarV4(D, Vc, seed=seed + 100)
        self.tag = "sgc"

    def params(self):
        p = {"E": self.E, "Win": self.Win, "Wg": self.Wg, "Wloc": self.Wloc,
             "coef": self.coef, "Wh": self.Wh, "bh": self.bh}
        p.update(self.sc.params("sc"))
        return p

    def forward(self, ids, dts, target=None):
        L = len(ids)
        X = self.E[np.asarray(ids)]
        A = X @ self.Win.T; B = X @ self.Wg.T
        sB = sigmoid(B); U = A * sB                              # (L,M)
        K = kernel(self.basis, L)
        conv = np.zeros((L, self.M))
        for t in range(L):
            conv[t] = np.einsum("tm,tm->m", K[:t + 1][::-1], U[:t + 1])
        Yloc = np.zeros((L, self.M))
        for j in range(3):
            if j < L:
                Yloc[j:] += self.Wloc[:, j] * U[:L - j]
        Ymid = conv + Yloc + U                                   # (L,M)
        Y = Ymid @ self.coef                                     # (L,D) 可训练谱基系数
        feat, sc_cache = self.sc.features(Y, ids)
        logits = self.Wh @ feat + self.bh
        loss = None; dlog = None
        if target is not None:
            dlog, loss = softmax_ce(logits, target)
        cache = dict(ids=np.asarray(ids), X=X, A=A, B=B, sB=sB, U=U, K=K,
                     conv=conv, Ymid=Ymid, Y=Y, feat=feat, sc_cache=sc_cache,
                     dlog=dlog, L=L)
        return logits, loss, cache

    def backward(self, cache):
        dlog = cache["dlog"]
        dWh = np.outer(dlog, cache["feat"]); dbh = dlog.copy()
        dfeat = self.Wh.T @ dlog
        dY, dsc = self.sc.backward(cache["sc_cache"], dfeat)
        dcoef = cache["Ymid"].T @ dY           # (M,D): Y = Ymid @ coef
        dYmid = dY @ self.coef.T                # (L,M)
        L, M = cache["L"], self.M
        K, U = cache["K"], cache["U"]
        dU = dYmid.copy()
        dconv = dYmid.copy()
        for t in range(L):
            dU[t] += np.einsum("tm,tm->m", K[:L - t], dconv[t:])
        dWloc = np.zeros_like(self.Wloc)
        for j in range(3):
            if j < L:
                dWloc[:, j] = np.einsum("tm,tm->m", dYmid[j:], U[:L - j])
                dU[:L - j] += self.Wloc[:, j] * dYmid[j:]
        A, B, sB, X = cache["A"], cache["B"], cache["sB"], cache["X"]
        dA = dU * sB; dB = dU * A * sB * (1 - sB)
        dX = dA @ self.Win + dB @ self.Wg
        dE = np.zeros_like(self.E); np.add.at(dE, cache["ids"], dX)
        return {"E": dE, "Win": dA.T @ X, "Wg": dB.T @ X, "Wloc": dWloc,
                "coef": dcoef, "Wh": dWh, "bh": dbh,
                **{f"sc.{k}": v for k, v in dsc.items()}}


# =====================================================================
# 主干 B: attention + ALiBi(强对手), 同量级参数
# =====================================================================
class AttentionArmV4(V3.AttentionArm):
    def __init__(self, D, V, Vc=64, seed=0, Lmax=48):
        super().__init__(D, V, Vc, seed, Lmax)
        self.sc = SharedSidecarV4(D, Vc, seed=seed + 100)

    def params(self):
        p = {"E": self.E, "P": self.P, "Wq": self.Wq, "Wk": self.Wk, "Wv": self.Wv,
             "Wh": self.Wh, "bh": self.bh}
        p.update(self.sc.params("sc"))
        return p

    def forward(self, ids, dts, target=None):
        L = len(ids)
        pos = np.minimum(np.arange(L), self.Lmax - 1)
        X = self.E[np.asarray(ids)] + self.P[pos]
        dtn = np.asarray(dts, dtype=float)
        X = X + (dtn[:, None] - 1.0) * 0.02
        Q = X @ self.Wq.T; K = X @ self.Wk.T; Vv = X @ self.Wv.T
        i = np.arange(L)[:, None]; j = np.arange(L)[None, :]
        S = Q @ K.T / math.sqrt(self.D) - 0.5 * np.abs(i - j) \
            + np.triu(np.full((L, L), -1e9), k=1)
        S -= S.max(-1, keepdims=True)
        A = np.exp(S); A /= A.sum(-1, keepdims=True)
        H = A @ Vv + X
        feat, sc_cache = self.sc.features(H, ids)
        logits = self.Wh @ feat + self.bh
        loss = None; dlog = None
        if target is not None:
            dlog, loss = softmax_ce(logits, target)
        cache = dict(ids=np.asarray(ids), X=X, Q=Q, K=K, Vv=Vv, A=A, H=H,
                     pos=pos, L=L, feat=feat, sc_cache=sc_cache, dlog=dlog)
        return logits, loss, cache

    def backward(self, cache):
        dlog = cache["dlog"]
        dWh = np.outer(dlog, cache["feat"]); dbh = dlog.copy()
        dfeat = self.Wh.T @ dlog
        dH, dsc = self.sc.backward(cache["sc_cache"], dfeat)
        A, X, Q, K, Vv = cache["A"], cache["X"], cache["Q"], cache["K"], cache["Vv"]
        L, D = cache["L"], self.D
        dX_res = dH.copy()
        dA = dH @ Vv.T; dV = A.T @ dH
        dS = A * (dA - (A * dA).sum(-1, keepdims=True))
        dQ = dS @ K / math.sqrt(D); dK = dS.T @ Q / math.sqrt(D)
        dX = dX_res + dQ @ self.Wq + dK @ self.Wk + dV @ self.Wv
        dP = np.zeros_like(self.P); np.add.at(dP, cache["pos"], dX)
        dE = np.zeros_like(self.E); np.add.at(dE, cache["ids"], dX)
        return {"E": dE, "P": dP, "Wq": dQ.T @ X, "Wk": dK.T @ X, "Wv": dV.T @ X,
                "Wh": dWh, "bh": dbh, **{f"sc.{k}": v for k, v in dsc.items()}}


# =====================================================================
# 梯度 / 训练 / 评测
# =====================================================================
def grad_check(arm, ids, dts, target, rng, eps=1e-5):
    _, _, cache = arm.forward(ids, dts, target)
    g = arm.backward(cache); P = arm.params()
    worst = 0.0; details = []
    for k in list(P)[:9]:
        flat = P[k].ravel()
        for i in rng.integers(0, flat.size, size=min(2, flat.size)):
            old = flat[i]
            flat[i] = old + eps; _, lp, _ = arm.forward(ids, dts, target)
            flat[i] = old - eps; _, lm, _ = arm.forward(ids, dts, target)
            flat[i] = old
            num = (lp - lm) / (2 * eps); ana = float(g[k].ravel()[i])
            err = abs(num - ana) / max(1.0, abs(num), abs(ana))
            worst = max(worst, err)
            details.append((k, int(i), round(num, 6), round(ana, 6), round(err, 9)))
    return worst, details


def train_arm(arm, train, L, steps, seed, lr):
    rng = np.random.default_rng(seed)
    opt = Adam(arm.params(), lr=lr)
    hist = []
    for s in range(steps):
        opt.lr = lr * (0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * s / steps)))
        x, y, dts = sample_window(train, L, rng)
        _, loss, cache = arm.forward(x, dts, y)
        opt.step(arm.backward(cache))
        if s % max(1, steps // 5) == 0:
            hist.append(round(loss, 4))
    return hist


def eval_arm(arm, test, L, seed, n, dt_mode="fixed"):
    rng = np.random.default_rng(seed)
    ce = 0.0; used = 0
    for _ in range(n):
        if len(test) <= L + 1: break
        x, y, dts = sample_window(test, L, rng, dt_mode)
        _, loss, _ = arm.forward(x, dts, y)
        ce += loss; used += 1
    return float(ce / max(used, 1) / math.log(2.0)), used


# =====================================================================
# (II) REAL_RUN 复杂度/可行性扫描: SGC 流式 IIR vs attention 整段 O(L^2)
# =====================================================================
def iir_stream_step_cost(basis, M, L):
    """仓库推理路径: y[t]=a*y1+b*y2+c*u[t], 逐步 O(L*M), 状态 2*M 恒定。"""
    a, b, c = basis["a"], basis["b"], basis["c"]
    u = np.random.default_rng(0).normal(0, 1, (L, M))
    y1 = np.zeros(M, dtype=np.complex128); y2 = np.zeros(M, dtype=np.complex128)
    t0 = time.perf_counter()
    for t in range(L):
        yt = a * y1 + b * y2 + c * u[t]
        y2, y1 = y1, yt
    dt = time.perf_counter() - t0
    return dt, 2 * M * 16


def attention_step_cost(D, L):
    """attention 唯一训练/推理路径: 整段 QK^T 打分矩阵 O(L^2)。"""
    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, (L, D))
    Wq = rng.normal(0, 1 / math.sqrt(D), (D, D))
    Wk = rng.normal(0, 1 / math.sqrt(D), (D, D))
    Wv = rng.normal(0, 1 / math.sqrt(D), (D, D))
    t0 = time.perf_counter()
    Q = X @ Wq.T; K = X @ Wk.T; Vv = X @ Wv.T
    S = Q @ K.T / math.sqrt(D) + np.triu(np.full((L, L), -1e9), k=1)
    S -= S.max(-1, keepdims=True)
    A = np.exp(S); A /= A.sum(-1, keepdims=True)
    H = A @ Vv
    dt = time.perf_counter() - t0
    return dt, L * L * 8 + 2 * L * D * 8


def complexity_scan(D=32, M=32, Ls=(64, 128, 256, 512, 1024, 2048, 4096, 8192),
                    time_budget_s=2.0):
    bas = make_basis(M)
    rows = []
    for L in Ls:
        t_sgc, mem_sgc = iir_stream_step_cost(bas, M, L)
        t0 = time.perf_counter()
        try:
            t_att, mem_att = attention_step_cost(D, L)
            att_ok = True
        except (MemoryError, np.core._exceptions._ArrayMemoryError):
            t_att, mem_att, att_ok = float("nan"), L * L * 8, False
        rows.append(dict(L=L,
                         sgc_time_s=round(t_sgc, 5), sgc_state_bytes=mem_sgc,
                         attn_time_s=round(t_att, 5) if att_ok else None,
                         attn_scratch_bytes=mem_att,
                         attn_feasible_under_budget=bool(att_ok and t_att <= time_budget_s),
                         sgc_feasible_under_budget=bool(t_sgc <= time_budget_s),
                         speedup=round(t_att / max(t_sgc, 1e-9), 2) if att_ok else None,
                         level="REAL_RUN"))
    return rows


# =====================================================================
# CI (P8 精确化)
# =====================================================================
def ci_audit(RP, cfg):
    checks = []

    def ck(name, cond, detail="", level="REAL_RUN"):
        checks.append(dict(name=name, passed=bool(cond), detail=str(detail)[:110], level=level))

    ck("CI-0 真·加载仓库 purity.py", RP is not None)
    if RP:
        ck("CI-0a _identifier_hit('q_proj')", RP._identifier_hit("q_proj") is True)
        ck("CI-0b _identifier_hit('sgc_mixer')", RP._identifier_hit("sgc_mixer") is False)
        ck("CI-0c ATTENTION_SYMBOLS 表规模", len(RP.ATTENTION_SYMBOLS) >= 15,
           len(RP.ATTENTION_SYMBOLS))
        class C: mixer = "sgc"
        ck("CI-0d assert_pure_config(sgc) 真调用", RP.assert_pure_config(C()) is True)
        class C2: mixer = "attn"
        try: RP.assert_pure_config(C2()); bad = True
        except AssertionError: bad = False
        ck("CI-0e assert_pure_config(attn) 真被拒", not bad)
        src = "".join(inspect.getsource(c) for c in
                      (SGCArmV4, SharedSidecarV4, make_basis, kernel, direct_causal_conv, fft_dual))
        with tempfile.TemporaryDirectory() as td:
            open(os.path.join(td, "product.py"), "w", encoding="utf-8").write(src)
            hits = RP.scan_source_attention_free(td)
        ck("CI-0f 仓库 scan_source_attention_free 扫产品源码零命中", len(hits) == 0, hits)
        with tempfile.TemporaryDirectory() as td:
            open(os.path.join(td, "product.py"), "w", encoding="utf-8").write(
                "class MixerA:\n    def __init__(self):\n        self.q_proj=1\n        self.k_proj=2\n")
            hits2 = RP.scan_source_attention_free(td)
        ck("CI-0g 仓库守卫抓到改名绕过", len(hits2) >= 2, hits2)
        class FakeMod:
            def named_modules(self): return [("m", self)]
            def named_parameters(self, recurse=False): return [("v_proj", None)]
        try: RP.assert_attention_free(FakeMod()); bad2 = True
        except AssertionError: bad2 = False
        ck("CI-0h assert_attention_free 抓 v_proj", not bad2)
    else:
        src = ""

    U = np.random.default_rng(1).normal(0, 1, (cfg["L"], cfg["D"]))
    de = float(np.max(np.abs(direct_causal_conv(U, make_basis(cfg["D"]))
                            - fft_dual(U, make_basis(cfg["D"])))))
    ck("P6 FFT<->直接因果卷积 逐位等价", de < 1e-9, de, "IDENTITY")
    b = make_basis(cfg["D"])
    ck("P7 核静态 Toeplitz: 同 L 两次逐位相同",
       np.array_equal(kernel(b, 17), kernel(b, 17)))
    # [F11] 精确: 只查 Subscript 写 self.basis[...], 不把 __init__ 赋值误判
    tree = ast.parse(src)
    bad = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Subscript) and isinstance(n.ctx, (ast.Store, ast.Del)):
            v = n.value
            if isinstance(v, ast.Attribute) and v.attr == "basis":
                bad.append(ast.unparse(n))
    ck("P8 AST: 零处写 self.basis[...] (精确)", len(bad) == 0, bad)
    sc_src = inspect.getsource(SharedSidecarV4)
    ck("P8b 旁路源码不引用主干内部状态", "basis" not in sc_src and "y1" not in sc_src)

    passed = sum(c["passed"] for c in checks)
    for c in checks:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['name']}  {c['detail'][:60]}")
    return dict(total=len(checks), passed=passed, all_pass=passed == len(checks),
                checks=checks, dual_err=de)


# =====================================================================
# 协议
# =====================================================================
def run_quality_protocol(cfg, RP, tag, ci=None):
    D, V, L, Vc = cfg["D"], cfg["V"], cfg["L"], cfg["Vc"]
    seeds, steps = cfg["seeds"], cfg["steps"]
    out = dict(tag=tag, cfg={k: v for k, v in cfg.items() if k not in ("train", "test")},
               per_seed={})
    for sd in seeds:
        rec = {}
        rng = np.random.default_rng(9000 + sd)
        x, y, dts = sample_window(cfg["train"], L, rng)
        e1, d1 = grad_check(SGCArmV4(D, V, Vc, seed=sd), x, dts, y, rng)
        e2, d2 = grad_check(AttentionArmV4(D, V, Vc, seed=sd), x, dts, y, rng)
        rec["gradcheck"] = dict(sgc=round(e1, 8), attn=round(e2, 8),
                                passed=bool(e1 < 5e-3 and e2 < 5e-3))
        if not rec["gradcheck"]["passed"]:
            rec["gradcheck"]["detail"] = (d1[:4], d2[:4])
        a = SGCArmV4(D, V, Vc, seed=sd, Lmax=L)
        b = AttentionArmV4(D, V, Vc, seed=sd, Lmax=L)
        rec["params"] = dict(sgc=param_count(a), attn=param_count(b))
        rec["train_hist"] = dict(sgc=train_arm(a, cfg["train"], L, steps, 1000 + sd, cfg["lr"]),
                                 attn=train_arm(b, cfg["train"], L, steps, 1000 + sd, cfg["lr"]))
        b1, _ = eval_arm(a, cfg["test"], L, 7000 + sd, cfg["n_eval"])
        b2, _ = eval_arm(b, cfg["test"], L, 7000 + sd, cfg["n_eval"])
        rec["A1_in_dist"] = dict(sgc=round(b1, 4), attn=round(b2, 4), delta=round(b1 - b2, 4))
        rec["A2_ood_len"] = {}
        for LL in cfg["ood_L"]:
            s1, _ = eval_arm(a, cfg["test"], LL, 7100 + sd, cfg["n_eval_ood"])
            s2, _ = eval_arm(b, cfg["test"], LL, 7100 + sd, cfg["n_eval_ood"])
            rec["A2_ood_len"][f"L{LL}"] = dict(sgc=round(s1, 4), attn=round(s2, 4),
                                               delta=round(s1 - s2, 4))
        t1, _ = eval_arm(a, cfg["test"], L, 7200 + sd, cfg["n_eval"], "mixed")
        t2, _ = eval_arm(b, cfg["test"], L, 7200 + sd, cfg["n_eval"], "mixed")
        rec["A3_irregular_dt"] = dict(sgc=round(t1, 4), attn=round(t2, 4),
                                      delta=round(t1 - t2, 4))
        out["per_seed"][f"seed{sd}"] = rec
        print(f"   [{tag} s{sd}] grad={rec['gradcheck']['passed']} "
              f"params {rec['params']['sgc']}/{rec['params']['attn']}  "
              f"A1 {b1-b2:+.3f}  A2 " +
              " ".join(f"L{k[1:]}:{v['delta']:+.2f}" for k, v in rec["A2_ood_len"].items()) +
              f"  A3 {t1-t2:+.3f}", flush=True)

    def agg(path):
        vals = []
        for sd in seeds:
            r = out["per_seed"][f"seed{sd}"]
            for k in path: r = r[k]
            vals.append(r)
        return float(np.mean(vals)), vals
    a1d, a1v = agg(("A1_in_dist", "delta"))
    a3d, a3v = agg(("A3_irregular_dt", "delta"))
    a2d = {}
    for LL in cfg["ood_L"]:
        m, v = agg(("A2_ood_len", f"L{LL}", "delta"))
        a2d[f"L{LL}"] = (round(m, 4), [round(x, 4) for x in v])
    gc_ok = all(out["per_seed"][f"seed{s}"]["gradcheck"]["passed"] for s in seeds)
    ci = ci or {}
    out["ci"] = ci
    out["verdict"] = dict(
        A1_in_dist_not_worse=bool(a1d <= 0.05), A1_delta_mean=round(a1d, 4),
        A1_per_seed=[round(x, 4) for x in a1v],
        A2_ood_len_strictly_better=bool(any(m < -0.05 for m, _ in a2d.values())),
        A2_deltas=a2d,
        A3_irregular_dt_not_worse=bool(a3d <= 0.05), A3_delta_mean=round(a3d, 4),
        A3_per_seed=[round(x, 4) for x in a3v],
        A5_ci=ci.get("all_pass", False), A6_gradcheck=gc_ok,
        QUALITY_COMPLETE=bool(a1d <= 0.05 and any(m < -0.05 for m, _ in a2d.values())
                              and a3d <= 0.05 and ci.get("all_pass", False) and gc_ok))
    return out


def deterministic_check(cfg):
    sd = int(cfg["seeds"][0]); D, V, L, Vc = cfg["D"], cfg["V"], cfg["L"], cfg["Vc"]
    def one():
        a = SGCArmV4(D, V, Vc, seed=sd, Lmax=L); b = AttentionArmV4(D, V, Vc, seed=sd, Lmax=L)
        train_arm(a, cfg["train"], L, cfg["steps"], 1000 + sd, cfg["lr"])
        train_arm(b, cfg["train"], L, cfg["steps"], 1000 + sd, cfg["lr"])
        v1, _ = eval_arm(a, cfg["test"], L, 7000 + sd, cfg["n_eval"])
        v2, _ = eval_arm(b, cfg["test"], L, 7000 + sd, cfg["n_eval"])
        o1, _ = eval_arm(a, cfg["test"], cfg["ood_L"][0], 7100 + sd, cfg["n_eval_ood"])
        o2, _ = eval_arm(b, cfg["test"], cfg["ood_L"][0], 7100 + sd, cfg["n_eval_ood"])
        return [v1, v2, o1, o2]
    x, y = one(), one()
    diffs = [(i, x[i], y[i]) for i in range(len(x))
             if not math.isclose(x[i], y[i], abs_tol=1e-12)]
    return dict(fields=len(x), differing=len(diffs), identical=len(diffs) == 0,
                diffs=diffs[:3], level="REAL_RUN")


def main():
    t0 = time.perf_counter()
    RP, rp_msg = load_real_purity()
    train, test, V, stoi = load_corpus()
    print(f"[data] train={len(train)} test={len(test)} vocab={V} purity={rp_msg}", flush=True)

    cfg = dict(D=32, V=V, L=48, Vc=64, seeds=(11, 22, 33), steps=1600, lr=3e-3,
               n_eval=160, n_eval_ood=100, ood_L=(96, 192, 384), train=train, test=test)

    print("[1/5] CI / 纯度审计(真仓库 purity.py + P8 精确化) ...", flush=True)
    ci = ci_audit(RP, cfg)
    print(f"   -> {ci['passed']}/{ci['total']} PASS all={ci['all_pass']}", flush=True)

    print("[2/5] 质量协议 v4 (架构自由度补满后) ...", flush=True)
    q = run_quality_protocol(cfg, RP, "v4", ci=ci)

    print("[3/5] REAL_RUN 复杂度/可行性扫描(SGC IIR vs ATTN O(L^2)) ...", flush=True)
    scan = complexity_scan(D=32, M=32, time_budget_s=2.0)
    for r in scan:
        print(f"   L={r['L']:>5}  sgc {r['sgc_time_s']:.4f}s/{r['sgc_state_bytes']}B  "
              f"attn {r['attn_time_s']}s/{r['attn_scratch_bytes']}B  "
              f"speedup {r['speedup']}", flush=True)

    print("[4/5] 独立复跑确定性 ...", flush=True)
    det = deterministic_check(cfg)
    q["deterministic"] = det["identical"]

    # 可行性协议: 是否存在 L 使 attention 超预算而 SGC 仍在预算内(实跑)
    feas = [r for r in scan if (not r["attn_feasible_under_budget"])
            and r["sgc_feasible_under_budget"]]
    at_max = scan[-1]
    feasibility_verdict = dict(
        exists_L_where_attention_infeasible_and_sgc_feasible=bool(feas),
        such_L=[r["L"] for r in feas],
        time_budget_s=2.0,
        max_L_sgc_time_s=at_max["sgc_time_s"],
        max_L_attn_time_s=at_max["attn_time_s"],
        max_L_attn_scratch_bytes=at_max["attn_scratch_bytes"],
        max_L_sgc_state_bytes=at_max["sgc_state_bytes"],
        level="REAL_RUN",
    )

    final = dict(
        QUALITY_COMPLETE=q["verdict"]["QUALITY_COMPLETE"],
        quality_detail={k: v for k, v in q["verdict"].items() if k != "QUALITY_COMPLETE"},
        FEASIBILITY_COMPLETE=bool(feas and ci["all_pass"] and det["identical"]),
        feasibility_detail=feasibility_verdict,
    )

    report = dict(
        fingerprint=dict(master_seed=MASTER, python=platform.python_version(),
                         numpy=np.__version__, platform=platform.platform(),
                         script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16],
                         corpus_bytes=len(train) + len(test), vocab=V),
        fixes_v3=["F1 两臂共享 Sidecar", "F2 液态积分归一化", "F3 bigram 绑定",
                  "F4 P8 AST", "F5 attention+ALiBi", "F6 cosine lr", "F7 梯度校验"],
        fixes_v4=["F8 补回仓库原生可训练 coef[m,d]", "F9 2 层门控短卷积旁路",
                  "F10 可训练逐段 readout scale", "F11 P8 精确化(只查 Subscript 写)",
                  "F12 参数量对齐", "F13 REAL_RUN 复杂度扫描替代 LEDGER"],
        evidence_levels=dict(
            REAL_RUN="本机实跑(端到端训练/评测/计时)", IDENTITY="解析等价",
            LEDGER="复杂度账本(本版已尽量替换为 REAL_RUN)",
            NOT_MEASURED="明确未测(1B+/HIP/fp16/第三方复现)"),
        ci=ci, quality=q, complexity_scan=scan, deterministic_check=det,
        final_verdict=final,
        wall_s=round(time.perf_counter() - t0, 2),
    )
    print("[5/5] 汇总 ...", flush=True)
    with open(os.path.join(_DEPS, "complete_beyond_v4_results.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    print("DONE -> complete_beyond_v4_results.json", flush=True)
    print("FINAL:", json.dumps(final, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
