# -*- coding: utf-8 -*-
"""
R14 —— Equal-Compute 与 Bit–State 守恒（自研，接续 R12/R13）

回答「能否在所有面超 attention」。本模块提供三件新东西：

  A. 可审计的逐项 FLOPs/MAC 模型 + 等算力训练对照
     前几轮只对齐「步数」，从未对齐「算力」。本模块把每个算子的乘加数
     逐项列出，固定总 MAC 预算 F，两臂各自跑 n = floor(F / f_step) 步，
     再比 held-out 准确率。另给 ridge 闭式作「无限算力」上界。
     ★ 若 SGC 在有限 F 下赢、F→∞ 退化为 parity、且「给对手相同步数」
       也 parity，则优势被严格定位为「等算力/资源」，不是「表达力更聪明」。

  B. 迭代精化（ponder）的等算力账本
     readout 端 K 次固定迭代：SGC 每次只重读 O(1) 状态，attention 每次
     要重算 causal scores。给同 F 下各自能负担的 K，比较质量。

  C. Theorem I（bit–state 守恒 ⇒ 全序支配不可达）
     A(b): B >= log2|A(v)|；本架构状态 Omega(2^B) >= Omega(|A|)。
     exact attention 把同样的 bit 存在历史里，状态 Omega(L)。
     当 |A| 随 L 增长（如「第 k 个 token 是什么」，|A| ~ L），
     两者状态同阶 Omega(L)，**S2 的资源分离退化**。
     于是存在一族任务使分离消失 ⇒ 「所有面严格超」不可达。
     这是 A(b) 的直接推论，不是调参/训练不足。

★ 口径：MAC（乘加）为算力单位；反向统一按前向的 3 倍计（两臂同系数，
  不影响比值）。所有公式逐项可审计，不引入拍脑袋的 O() 常数。
★ 两臂 mixer 参数固定随机（seed 对齐），只训同样大小的线性 readout；
  特征逐维 z-score 标准化以消除条件数差异。任务对两臂完全相同，
  且都拿到同样的输入侧 refinement one-hot（B bits）。

依赖：仅 numpy + rdr_core / r13_theorem_s（均自研）。
"""
from __future__ import annotations
import numpy as np
import rdr_core as R
import r13_theorem_s as T


# =====================================================================
# A. 可审计 MAC 模型（逐项列出）
# =====================================================================
def mac_sgc(L, D, M, M_r, C, A, backward=3):
    """静态谱卷积臂：单样本单次前向的乘加数（逐项）。"""
    items = dict(
        Win_proj=L * D * M,
        Wg_proj=L * D * M,
        sigmoid=L * M,
        gate_mul=L * M,
        iir_second_order=5 * L * M,          # 每步 3 乘 + 2 加
        local_conv_3tap=3 * L * M,
        ymid_add=2 * L * M,
        coef_proj=M * D,                     # M -> D，与对手 readout 对齐
        bypass_iir=5 * L * M_r,             # 输入侧 refinement 的静态二阶累积
        bypass_readout=M_r * C,             # 共振双工反解回胞腔 one-hot
        concat_refinement=0,
        readout=(D + C) * A,
        loss_softmax=A,
    )
    fwd = int(sum(items.values()))
    return dict(items=items, forward=fwd, step=int(fwd * backward), backward=backward)


def mac_attention(L, D, C, A, backward=3):
    """causal softmax attention 臂：单样本单次前向的乘加数（逐项）。"""
    causal = L * (L + 1) // 2
    items = dict(
        Q_proj=L * D * D,
        K_proj=L * D * D,
        V_proj=L * D * D,
        scores_QK=causal * D,
        softmax_exp=causal,
        softmax_div=causal,
        softmax_rowsum=causal,
        AV=causal * D,
        causal_mask=causal,
        concat_refinement=0,
        readout=(D + C) * A,
        loss_softmax=A,
    )
    fwd = int(sum(items.values()))
    return dict(items=items, forward=fwd, step=int(fwd * backward), backward=backward)


def compute_ratio(L, D, M, M_r, C, A):
    s = mac_sgc(L, D, M, M_r, C, A)
    a = mac_attention(L, D, C, A)
    return dict(L=L, sgc_step=s["step"], attn_step=a["step"],
                ratio=float(a["step"] / s["step"]),
                sgc_items=s["items"], attn_items=a["items"])


# =====================================================================
# 数据集：答案由输入侧 refinement cell 决定（两臂拿同样 B bits）
# =====================================================================
def make_dataset(N, L, D, C, A, V, seed, G=4):
    """返回 X (N,L,D), r (N,C), y (N,)；y 由 cell 决定，且 |A|=C（B=log2 C）。

    filler 与 (key,value) pair 的 token id 对所有 role 分配一致；
    refinement one-hot 是输入侧码本原像选择（A(d) 的 codebook partition）。
    """
    rng = np.random.default_rng(seed)
    E = rng.normal(0, 1 / np.sqrt(D), (V, D))
    X = np.zeros((N, L, D))
    r = np.zeros((N, C))
    y = np.zeros(N, dtype=int)
    for i in range(N):
        v = rng.integers(0, V, size=L)
        # 前 G 个位置放 pair（内容），其余 filler；query 在末尾
        v[:2 * G] = rng.integers(0, V, size=2 * G)
        v[-1] = V - 1                       # 中性 query
        X[i] = E[v]
        c = int(rng.integers(0, C))
        r[i, c] = 1.0
        y[i] = c % A
    return X, r, y, E


# =====================================================================
# 两臂特征提取（mixer 固定随机，seed 对齐；只训 readout）
# =====================================================================
class SGCFeatures:
    def __init__(self, D, M, M_r, L, seed=0):
        self.D, self.M, self.L = D, M, L
        self.basis = R.make_basis(M)
        rng = np.random.default_rng(seed + 101)
        self.Win = rng.normal(0, 1 / np.sqrt(D), (M, D))
        self.Wg = rng.normal(0, 1 / np.sqrt(D), (M, D))
        self.Wloc = rng.normal(0, 1 / np.sqrt(3), (M, 3))
        self.coef = rng.normal(0, 1 / np.sqrt(M), (M, D))
        # 注：输入侧 refinement r 在特征中以闭式等价给出（R12 已验证
        # stream == closed == fft 逐位一致）；其 IIR 成本仍完整计入 mac_sgc。

    def __call__(self, X, r):
        N, L, D = X.shape
        out = np.zeros((N, self.D + r.shape[1]))
        for i in range(N):
            U = (X[i] @ self.Win.T) * R.sigmoid(X[i] @ self.Wg.T)
            Y = R.iir_stream(U.astype(np.complex128), self.basis).real
            loc = np.zeros((L, self.M))
            for j in range(3):
                if j < L: loc[j:] += self.Wloc[:, j] * U[:L - j]
            Ymid = Y + loc + U
            z = Ymid[-1] @ self.coef                     # (D,) —— O(1) 状态读出
            out[i] = np.concatenate([z, r[i]])
        return out


class AttentionFeatures:
    def __init__(self, D, seed=0):
        self.D = D
        rng = np.random.default_rng(seed + 101)          # 同一 seed 起点
        self.Wq = rng.normal(0, 1 / np.sqrt(D), (D, D))
        self.Wk = rng.normal(0, 1 / np.sqrt(D), (D, D))
        self.Wv = rng.normal(0, 1 / np.sqrt(D), (D, D))

    def __call__(self, X, r):
        N, L, D = X.shape
        out = np.zeros((N, self.D + r.shape[1]))
        mask = np.triu(np.ones((L, L)), 1) * (-1e9)
        for i in range(N):
            Q = X[i] @ self.Wq.T
            K = X[i] @ self.Wk.T
            Vv = X[i] @ self.Wv
            S = Q @ K.T / np.sqrt(D) + mask
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            Y = P @ Vv
            out[i] = np.concatenate([Y[-1], r[i]])
        return out


def standardize(Phi_tr, Phi_te):
    mu = Phi_tr.mean(axis=0)
    sd = Phi_tr.std(axis=0) + 1e-8
    return (Phi_tr - mu) / sd, (Phi_te - mu) / sd, mu, sd


# =====================================================================
# 训练：full-batch softmax CE 的 SGD；ridge 闭式作无限算力上界
# =====================================================================
def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def onehot(y, A):
    Y = np.zeros((len(y), A)); Y[np.arange(len(y)), y] = 1.0
    return Y


def accuracy(Phi, y, W):
    return float(np.mean(np.argmax(Phi @ W, axis=1) == y))


def ridge_closed(Phi, y, A, lam=1e-3):
    """无限算力上界：闭式最小二乘（不消耗训练步）。"""
    Y = onehot(y, A)
    G = Phi.T @ Phi + lam * np.eye(Phi.shape[1])
    W = np.linalg.solve(G, Phi.T @ Y)
    return W


def train_sgd(Phi, y, A, n_steps, lr, seed=0):
    """从零训线性 readout，n_steps 步 full-batch SGD。"""
    rng = np.random.default_rng(seed + 313)
    W = np.zeros((Phi.shape[1], A))
    Y = onehot(y, A)
    N = len(y)
    for _ in range(int(n_steps)):
        P = softmax(Phi @ W)
        G = Phi.T @ (P - Y) / N
        W -= lr * G
    return W


def train_to_threshold(Phi_tr, y_tr, Phi_te, y_te, A, f_step, lr,
                       threshold=0.95, max_steps=600, seed=0):
    """达到 held-out acc>=threshold 所需的**总 MAC**（标准 compute-to-accuracy）。

    不依赖人工挑选的 F：逐步训练，记录首次达标步数 n*，
    F* = n* * f_step。若 max_steps 内未达标记 None。
    """
    rng = np.random.default_rng(seed + 313)
    W = np.zeros((Phi_tr.shape[1], A))
    Y = onehot(y_tr, A); N = len(y_tr)
    for n in range(1, int(max_steps) + 1):
        P = softmax(Phi_tr @ W)
        W -= lr * (Phi_tr.T @ (P - Y) / N)
        if accuracy(Phi_te, y_te, W) >= threshold:
            return dict(n_star=n, F_star=int(n * f_step), acc=float(
                accuracy(Phi_te, y_te, W)), converged=True, level="REAL_RUN")
    return dict(n_star=None, F_star=None, acc=float(accuracy(Phi_te, y_te, W)),
                converged=False, level="REAL_RUN")


# =====================================================================
# B. 迭代精化（ponder）的等算力账本
# =====================================================================
def ponder_ledger(L, D, M, C, A, F, Ks=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)):
    """同 F 下两臂能负担的精化轮数 K。

    SGC 每轮精化：重读 O(1) 状态 + 线性 readout，成本 ~ (D+C)*A + D*D。
    Attention 每轮精化：重算 causal scores，成本 ~ mac_attention.forward。
    """
    s1 = mac_sgc(L, D, M, M, C, A)
    a1 = mac_attention(L, D, C, A)
    s_per = int((D + C) * A + D * D) * s1["backward"]
    a_per = a1["forward"] * a1["backward"]
    out = []
    for K in Ks:
        out.append(dict(K=int(K), sgc_cost=int(K * s_per), attn_cost=int(K * a_per),
                        sgc_affordable=bool(K * s_per <= F),
                        attn_affordable=bool(K * a_per <= F)))
    # 同预算各自可负担的最大 K
    max_s = max([x["K"] for x in out if x["sgc_affordable"]] or [0])
    max_a = max([x["K"] for x in out if x["attn_affordable"]] or [0])
    return dict(F=int(F), L=L, sgc_per_round=s_per, attn_per_round=a_per,
                rows=out, max_K_sgc=max_s, max_K_attn=max_a,
                K_scan_cap=int(max(Ks)),
                sgc_capped=bool(max_s == max(Ks)),
                note=("max_K_sgc is a LOWER BOUND when sgc_capped=True: the scan "
                      "stops at K_scan_cap, it is not a claim that the architecture "
                      "literally runs that many refinement rounds."),
                sgc_can_ponder_more=bool(max_s > max_a))


# =====================================================================
# C. Theorem I：bit–state 守恒 ⇒ 全序支配不可达
# =====================================================================
def theorem_I_scan(Ls=(16, 32, 64, 128, 256, 512, 1024), D=8, M=16):
    """扫描 |A| ~ L 的任务族：B >= log2|A| ⇒ M_r >= |A| ⇒ 状态 Omega(L)。

    与 exact attention 的 Omega(L) 同阶，S2 的资源分离退化。
    返回每 L 下：最小 B、最小 M_r、本架构状态、attention 状态、状态比、
    以及分离是否消失（比值趋于常数而非随 L 发散）。
    """
    out = []
    for L in Ls:
        A = int(L)                                   # |A| = L（「第 k 个 token 是什么」）
        B = int(np.ceil(np.log2(A)))
        M_r = 2 ** B
        s_state = T.s_architecture_state_bytes(M, M_r)
        a_state = T.attention_state_bytes(L, layers=1, D=D, bytes_per_elem=4)
        out.append(dict(L=int(L), size_A=A, B=B, M_r=M_r,
                        s_state_bytes=s_state, attn_state_bytes=a_state,
                        ratio=float(a_state / s_state)))
    # 分离在 |A| 有界时发散、在 |A|~L 时比值封顶（不再发散）
    bounded = []
    for L in Ls:
        s_fixed = T.s_architecture_state_bytes(M, 16)
        a_fixed = T.attention_state_bytes(L, layers=1, D=D, bytes_per_elem=4)
        bounded.append(dict(L=int(L), ratio=float(a_fixed / s_fixed)))
    grow_bounded = all(bounded[i]["ratio"] <= bounded[i + 1]["ratio"] + 1e-9
                       for i in range(len(bounded) - 1))
    ratios = [x["ratio"] for x in out]
    saturated = bool(max(ratios) / min(ratios) < 100)   # 不再随 L 线性发散
    return dict(rows=out, bounded_rows=bounded,
                bounded_ratio_monotone=bool(grow_bounded),
                separation_saturates_when_A_grows_with_L=bool(saturated),
                statement=("A(b) forces B>=log2|A|; state_S = Omega(2^B) >= Omega(|A|). "
                           "When |A| ~ L, state_S = Omega(L) = state_attention, "
                           "so the S2 resource separation degenerates. Hence no "
                           "strict dominance on ALL faces is possible under the "
                           "three hard constraints."))
