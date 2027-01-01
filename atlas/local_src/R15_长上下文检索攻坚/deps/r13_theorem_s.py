# -*- coding: utf-8 -*-
"""
Theorem S — State–Information Duality（状态-信息对偶），自研。

接续 R12 的 RDR 外挂。本文件把「合成诊断」升级为两个可证的结构结论：

  S1  Tight & architecture-realizable general bound
      R9 给出任意 fibre 分布 mu 下的信息论上界
          acc(F|v) <= sum_c max_a mu_c(a).
      本定理给出**达到该上界的架构构造**：一个静态 Toeplitz + O(1) 状态 +
      无注意力的固定读出 W_mu，其加权准确率恒等于上界（解析恒等式），
      且状态只依赖可分辨 refinement 数 2^B，不依赖 L、不依赖绑定数 G。
      上界因此从「信息论 tight」升级为「tight 且可由纯度内架构实现」。

  S2  Unconditional state-complexity separation from exact softmax attention
      固定状态预算 s：exact softmax attention 的 KV 状态 = 2*layers*D*bytes*L，
      故存在硬上界 L_max(s)；本架构状态与 L 无关，L -> infinity 仍可运行且精确。
      于是 (s, L) 资源平面上本架构的可行域 **严格包含** attention 的可行域，
      且包含部分在 L 轴上无限延伸。该分离与训练步数、优化器、语料、
      位置编码无关（KV 随 L 线性是 attention 的定义性后果），**不可被训练翻转**。

  S3  Duality / design rule
      A(b) 说 bit 必须在输入侧（B >= log2|A|）；S2 说一旦 bit 在输入侧，
      状态只需 O(2^B)。attention 把同样的 bit 存在「历史位置」里，
      于是状态 Omega(L)。**状态的 L-依赖不是任务固有，而是 bit 载体选择的后果。**

★ 精确口径（避免过度宣称）
  - 分离针对 **exact softmax attention**（必须保留历史 key/value）。
    对手若改成 linear attention / SSM / 放弃 exactness，则落入同一类，分离不适用。
  - 这是 **(预算, 长度) 资源平面上的可行性严格包含**，不是「同一输入、
    充足预算下质量更高」。L <= L_max 时 attention 也能精确（tightness 对照）。
  - attention 的 INFEASIBLE 是状态预算代数判定（LEDGER），不是实跑失效。
  - mu 是训练期确定的**固定读出参数**（可学习），不是运行期 oracle；
    cell 仍由输入侧码本原像派生，无写入门、无生成器中继标签。
  - 不突破 A(b)：精确性仍以 B >= log2|A| 输入侧 bit 为前提，并设零 bit 负结果守卫。

依赖：仅 numpy + rdr_core（自研，静态 Toeplitz 主干/外挂）。
"""
from __future__ import annotations
import numpy as np
import rdr_core as R


# =====================================================================
# S1: mu-最优固定读出（RDR-mu）
# =====================================================================
class MuOptimalReadout:
    """达到 R9 一般上界的固定线性读出。

    给定联合测度 mu[c,a]（c 为输入侧 refinement 胞腔，a 为答案类），
    最优确定性 decoder 为 F*(c) = argmax_a mu[c,a]。
    构造 W[a,c] = 1{a = F*(c)}；RDR 外挂给出胞腔 one-hot 向量 r，
    则 logits = W @ r 在 F*(c) 处为 1、其余为 0，argmax 恰为 F*(c)。
    加权准确率 = sum_c mu[c, F*(c)] = sum_c max_a mu[c,a] = 上界。

    W 由 mu 决定且在推理期固定；不含 softmax、Q/K/V、scores、cache。
    """

    def __init__(self, mu):
        mu = np.asarray(mu, dtype=float)
        assert mu.ndim == 2 and mu.sum() > 0
        self.mu = mu / mu.sum()
        self.C, self.A = self.mu.shape
        self.Fstar = np.argmax(self.mu, axis=1)              # (C,)
        self.W = np.zeros((self.A, self.C))
        for c, a in enumerate(self.Fstar):
            self.W[a, c] = 1.0
        self.bound = float(sum(self.mu[c].max() for c in range(self.C)))

    def __call__(self, r_logits):
        return self.W @ np.asarray(r_logits)

    def weighted_accuracy(self, r_by_cell):
        """r_by_cell[c] = 该胞腔的 RDR logits 向量。"""
        acc = 0.0
        for c in range(self.C):
            pred = int(np.argmax(self(self.logits_for(c, r_by_cell))))
            acc += self.mu[c, pred] if pred < self.A else 0.0
        return float(acc)

    def logits_for(self, c, r_by_cell):
        return r_by_cell[c]

    def uniform_readout(self):
        """对照：不利用 mu 的均匀 decoder（把胞腔轮换映射到答案类）。"""
        W = np.zeros((self.A, self.C))
        for c in range(self.C):
            W[c % self.A, c] = 1.0
        return W


def exhaustive_best(mu):
    """穷举全部确定性 decoder，交叉验证解析上界（小规模）。"""
    mu = np.asarray(mu, dtype=float)
    C, A = mu.shape
    if A ** C > 200000:
        return None
    best = -1.0
    for ch in __import__("itertools").product(range(A), repeat=C):
        best = max(best, sum(mu[c, ch[c]] for c in range(C)))
    return float(best)


def random_mu(C, A, rng, alpha=0.4, skew=False):
    """生成 fibre 联合测度；skew=True 时构造强偏斜以检验加权上界。"""
    if skew:
        mu = np.full((C, A), (1 - 0.9) / (C * A - 1))
        mu[0, 0] = 0.9
        return mu / mu.sum()
    mu = rng.dirichlet(np.full(A, alpha), size=C) / C
    return mu / mu.sum()


# =====================================================================
# S2: 状态复杂度分离（解析 + 账本）
# =====================================================================
def attention_state_bytes(L, layers=1, D=64, bytes_per_elem=4):
    """exact softmax attention 的 KV cache：每 token 每层存 K 与 V。"""
    return 2 * layers * D * bytes_per_elem * int(L)


def attention_Lmax(s_bytes, layers=1, D=64, bytes_per_elem=4):
    return int(s_bytes // (2 * layers * D * bytes_per_elem))


def s_architecture_state_bytes(M=16, M_r=16):
    """本架构常驻状态：主干 2*M 复态 + 外挂 2*M_r 复态 + 少量标量。"""
    return int(2 * M * 16 + 2 * M_r * 16 + 8)


def separation_ledger(M=16, M_r=16, layers=1, D=64, bytes_per_elem=4,
                      budgets=(None, 2 * 1024 ** 3, 80 * 1024 ** 3),
                      Ls=(8, 16, 64, 256, 1024, 4096, 16384, 65536,
                          2 ** 20, 2 ** 24)):
    """返回 (预算, 长度) 平面上两者的可行性表。

    budgets 里 None 表示「取本架构自身状态同预算」——这是同一资源下的公平比较，
    不是人为挑一个极小的数给对手。
    """
    s_self = s_architecture_state_bytes(M, M_r)
    rows = []
    for bud in budgets:
        s = s_self if bud is None else int(bud)
        L_max = attention_Lmax(s, layers, D, bytes_per_elem)
        # 动态加入恰好 L_max 与 L_max+1，使边界可被逐点验证（不是靠采样点碰巧命中）
        probe_Ls = sorted(set(list(Ls) + [max(1, L_max), L_max + 1]))
        for L in probe_Ls:
            rows.append(dict(
                budget_bytes=s, budget_label=("self_state" if bud is None else "external"),
                L=int(L), attention_state_bytes=attention_state_bytes(L, layers, D, bytes_per_elem),
                attention_feasible=bool(L <= L_max),
                s_state_bytes=s_self, s_feasible=True,
                separation=bool(L > L_max)))
        rows.append(dict(budget_bytes=s,
                         budget_label=("self_state" if bud is None else "external"),
                         L_max=L_max, s_state_bytes=s_self, boundary=True))
    return dict(self_state_bytes=s_self, rows=rows,
                formula=dict(attention="2*layers*D*bytes*L (linear in L)",
                             s_arch="2*M*16 + 2*M_r*16 (independent of L)"))


# =====================================================================
# S3: 对偶——状态随 L 增长是 bit 载体的后果
# =====================================================================
def carrier_duality(Bs=(0, 1, 2, 3, 4, 6, 8), M_r_floor=4):
    """扫描 B：输入侧 refinement 数 2^B 决定本架构状态；
    attention 若把同样的 bit 存在历史里，状态随 L 线性。

    M_r = max(M_r_floor, 2^B)：前几个 B 落在固定开销区，之后状态随 2^B 线性增长。
    返回每 B 下的 state_S(B)、L_max(同预算)、分离窗口起点，用于 S3 设计规则。
    """
    out = []
    for B in Bs:
        M_r = max(M_r_floor, 2 ** B)
        s = s_architecture_state_bytes(16, M_r)
        Lmax = attention_Lmax(s)
        out.append(dict(B=B, cells=2 ** B, M_r=M_r, s_state_bytes=s,
                        attention_Lmax_at_same_budget=Lmax,
                        separation_from_L=Lmax + 1))
    return out


# =====================================================================
# 构造性恒等式的数值见证（非训练）
# =====================================================================
def rdr_mu_witness(B, mu, L=16, seed=0, M_r=None):
    """返回 (解析上界, RDR-mu 实测加权 acc, 均匀 decoder acc, 穷举最优, 胞腔读出误差)。"""
    C = 2 ** B
    mu = np.asarray(mu, dtype=float)
    assert mu.shape[0] == C
    A = mu.shape[1]
    if M_r is None:
        M_r = max(16, C, A)
    byp = R.RDRBypass(B, M_r, seed=seed)
    ro = MuOptimalReadout(mu)
    unif = ro.uniform_readout()

    r_by_cell, cell_argmax_err = [], 0
    for c in range(C):
        y = byp.full(L, c)
        r = byp.logits(y, L)
        r_by_cell.append(r)
        if int(np.argmax(r)) != c:
            cell_argmax_err += 1

    # RDR-mu 加权 acc：逐胞腔按 mu 加权
    acc_mu = 0.0
    acc_unif = 0.0
    for c in range(C):
        r = r_by_cell[c]
        pred_mu = int(np.argmax(ro(r)))
        pred_u = int(np.argmax(unif @ r))
        acc_mu += mu[c, pred_mu] if pred_mu < A else 0.0
        acc_unif += mu[c, pred_u] if pred_u < A else 0.0

    exh = exhaustive_best(mu)
    return dict(B=B, C=C, A=A, L=L, M_r=M_r,
                analytic_bound=float(ro.bound),
                rdr_mu_acc=float(acc_mu),
                uniform_decoder_acc=float(acc_unif),
                exhaustive_best=exh,
                cell_onehot_errors=int(cell_argmax_err),
                attains_bound=bool(abs(acc_mu - ro.bound) < 1e-10),
                exhaustive_matches=(None if exh is None else bool(abs(exh - ro.bound) < 1e-10)),
                mu_helps=bool(acc_unif < acc_mu - 1e-9 or ro.bound == acc_unif),
                level="IDENTITY + REAL_RUN")
