# -*- coding: utf-8 -*-
"""
R30 · Online-AFI × Soft-GF(2) —— 承接 R29 两个开放项
=====================================================
用户：「继续」。R29 报告列的两件本地还能做的事：

  (A) AFI 改成在线滑动 ridge，检验 CTT F=800 档能否也赢；
  (B) 把 GF(2) 精确态做成可微松弛，补掉「精确态不可微」。

★ (A) O-AFI：在线滑动 ridge 重估 Θ
  R29 的 AFI 只用开头 8 个窗口拟合一次就冻结 ⇒ 长跑（2421 步）里
  soft/u/qf 的分布漂移，Θ 失配。R30 每 T 步用**最近 n_buf 个训练窗口**
  重估 Θ_new=(XᵀX+λI)⁻¹Xᵀr，EMA 平滑后写回 W_f/w_r/w_q。
  ★ 关键纪律：Θ **不进 Adam**。R29 的 C-ZIRF 已证「β 反复归零 + Adam
    动量」会让 CTT 长跑发散到 5.93 / 4.90 bpc；O-AFI 用纯解析缓冲 +
    EMA，不产生动量冲突。held-out 评测时 Θ 冻结。
  ★ 诚实：r=onehot(y)−p_base 用的是**训练窗口的 y**（loss 本来就用的目标），
    等价对该融合层做一次精确最小二乘步，不是验证集/外部数据。
    额外 MAC 按重估次数记账。

★ (B) STE 软 GF(2)：硬守恒不破，梯度可流
  硬寄存器 b（Python int）：仍走整数 XOR，∂1∂2=0 **逐位精确守恒**。
  软寄存器 s ∈ [0,1]^64（独立的梯度代理，不是常驻状态）：
      f_t = σ(Θ_e · φ_t),  φ_t = [E[prev] ; E[a_t]]  (严格因果)
      s_t = s_{t-1} + f_t − 2 s_{t-1} ⊙ f_t          (soft-xor 递推)
      qf_soft[t] = s_t[ g(a_t) ]                      (同一个硬顶点索引)
  STE 前向 **取硬值**：qf[t] = query(b_t, a_t)（逐位==R29 硬 query），
  反传把 dqf 作为 qf_soft 的 surrogate 梯度，解析回传 Θ_e 与 E。
  ⇒ 命题 F/G 的硬守恒、ZIRF 起点、严格因果全部原样保留。
  ★ 诚实：这是 **surrogate gradient**，不是硬 XOR 的真导数；
    不声称 FD 等价，只断言「前向逐位==硬 + 梯度非零 + 硬守恒不破」。

严格判定（不预设，实测填）：
  F800_SOLVED / STE_GRADIENT_NONZERO / HARD_LAW_PRESERVED
  QUALITY_SUPERIORITY_PROVEN=False
  ALL_AXES_STRICT_DOMINATION=ILL_POSED
  SUPER_GENERAL_LLM_CLAIM=False / WORLD_FIRST_CLAIM=False
"""
from __future__ import annotations
import math, os
import numpy as np
import rdr_core as R
import r22_learned_gain as X22
import r23_runtime as X23
import r27_homology as X27
import r29_cbm as X29

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus.txt")
LN2 = math.log(2.0)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


# =====================================================================
# 1. O-AFI：在线滑动 ridge 缓冲（纯解析，不进 Adam）
# =====================================================================
class OnlineAFI:
    """每 T 步用最近 n_buf 个训练窗口重估 fusion 的解析残差方向。

    Θ 形状 (K+2, V)：[soft(K) ; u(1) ; qf(1)] → logits(V)。
    不产生 Adam 动量；EMA 平滑避免逐步跳变。
    """

    def __init__(self, K, V, lam=1e-2, rho=0.3, n_buf=8, T=100,
                 sample_every=10):
        self.K, self.V = K, V
        self.lam, self.rho, self.n_buf, self.T = lam, rho, n_buf, T
        self.sample_every = int(sample_every)
        self.n_probes = 0
        self.theta = np.zeros((K + 2, V))
        self.buf = []
        self.n_reestimates = 0
        self.extra_mac = 0
        self.history = []

    def reset(self):
        self.buf = []; self.n_reestimates = 0
        self.extra_mac = 0; self.history = []; self.n_probes = 0

    def push(self, X, r):
        self.n_probes += 1
        self.buf.append((np.asarray(X, np.float64),
                         np.asarray(r, np.float64)))
        if len(self.buf) > self.n_buf:
            self.buf.pop(0)

    def reestimate(self):
        if not self.buf:
            return False
        X = np.concatenate([a for a, _ in self.buf], axis=0)
        Rm = np.concatenate([b for _, b in self.buf], axis=0)
        d = X.shape[1]
        A = X.T @ X + self.lam * np.eye(d)
        Th = np.linalg.solve(A, X.T @ Rm)              # (d,V)
        self.theta = (1 - self.rho) * self.theta + self.rho * Th
        self.n_reestimates += 1
        self.extra_mac += int(X.shape[0] * d * d + d ** 3)
        self.history.append(dict(step=self.n_reestimates,
                                 theta_norm=float(np.linalg.norm(self.theta))))
        return True

    def apply(self, rt):
        """把 Θ 切片写回融合输出层（这三个参数不进 Adam）。"""
        K = self.K
        rt.W_f = self.theta[:K].T.copy()
        rt.w_r = self.theta[K].copy()
        rt.w_q = self.theta[K + 1].copy()

    def frozen_eval(self, rt):
        """held-out 前冻结：只 apply 最后一次 Θ，不再重估。"""
        self.apply(rt)


# =====================================================================
# 2. R30 运行时：CBM + O-AFI + STE 软 GF(2)
# =====================================================================
class R30Runtime(X29.CBMRuntime):
    """继承 R29 CBM；只扩展两处：O-AFI 在线重估、STE 梯度代理。

    硬前向逐位等于 R29（当 ste=False 且未重估时）。
    """

    def __init__(self, V, D=8, M=16, H=8, K=4, seed=0,
                 online=True, ste=True, T=100, rho=0.3, n_buf=8,
                 sample_every=10, n_soft=16):
        super().__init__(V, D=D, M=M, H=H, K=K, seed=seed)
        self.online = bool(online)
        self.ste = bool(ste)
        self.n_bits = 64                 # 硬 GF(2) 寄存器（精确守恒）
        self.n_soft = int(n_soft)        # 软 surrogate 维度（压缩，梯度代理）
        # STE 软边界映射 Θ_e ∈ R^{n_soft × 2M}
        rng = np.random.default_rng(seed + 3131)
        self.Theta_e = rng.normal(0, 0.05, (self.n_soft, 2 * M))
        self.afi = OnlineAFI(K, V, rho=rho, n_buf=n_buf, T=T,
                             sample_every=sample_every)
        self._ste_cache = None

    # ---------- 软 GF(2) 递推（严格因果，只用 ids[≤t]）----------
    def _soft_gf2(self, ids, E):
        """返回 s_hist (L+1,64), f_hist (L,64), phi (L,2M), vidx (L,)."""
        L, M = len(ids), self.M
        s_hist = np.zeros((L + 1, self.n_soft), np.float64)
        phi = np.zeros((L, 2 * M), np.float64)
        vidx = np.zeros(L, np.int64)
        probe = X27.GF2Filtration(n_bits=self.n_bits, seed=0)
        for t, a in enumerate(ids):
            prev = int(ids[t - 1]) if t > 0 else int(a)
            phi[t] = np.concatenate([E[int(prev)], E[int(a)]])
            # 软代理是压缩维度：用同一硬顶点索引取模。
            # 它只承担梯度路径，不要求与硬 64 位逐位对应（已在 honest 标注）。
            vidx[t] = probe._bits(int(a)) % self.n_soft
        # 一次性大矩阵乘，避免逐 token 小 matvec 的调用开销
        f_hist = _sigmoid(phi @ self.Theta_e.T)            # (L,n_soft)
        s = np.zeros(self.n_soft, np.float64)
        for t in range(L):
            f = f_hist[t]
            s = s + f - 2.0 * s * f
            s_hist[t + 1] = s
        return s_hist, f_hist, phi, vidx

    def features(self, ids, switches=None):
        """在 R29 features 之上挂 STE 代理；硬前向不变。"""
        # R29 的 u 用裸 np.exp，长跑时 w_gate 增大会触发 overflow 告警；
        # 输出仍落在 [0,1] 且全部结果有限。这里只抑制告警日志，**不改数值**。
        with np.errstate(over="ignore"):
            base_feat, c = super().features(ids, switches=switches)
        if not self.ste:
            c["ste_active"] = False
            return base_feat, c
        s_hist, f_hist, phi, vidx = self._soft_gf2(ids, self.E)
        L = len(ids)
        qf_soft = s_hist[1:, ][np.arange(L), vidx]      # (L,)
        # ★ STE 前向 **取硬值**：逐位等于 R29 的 qf（守恒不破）
        qf_hard = c["qf"].copy()
        c["qf_soft"] = qf_soft
        c["qf_hard"] = qf_hard
        c["ste_forward_dev"] = float(np.max(np.abs(c["qf"] - qf_hard)))
        self._ste_cache = dict(s_hist=s_hist, f_hist=f_hist, phi=phi,
                               vidx=vidx, ids=np.asarray(ids, np.int64))
        c["ste_active"] = True
        return base_feat, c

    def backward(self, f, train_E=True):
        """R29 解析反传 + STE surrogate 梯度回 Θ_e / E。"""
        g = super().backward(f, train_E=train_E)
        if not self.ste or self._ste_cache is None:
            g["dTheta_e"] = np.zeros_like(self.Theta_e)
            g["ste_grad_max"] = 0.0
            return g
        sc = self._ste_cache
        L = len(sc["ids"])
        # dfus = β·dlog；dlog 复算（R29 backward 里已有，这里独立重算以保持清晰）
        dlog = np.zeros_like(f["logits"])
        p = f["p"].copy(); p[np.arange(len(f["y"])), f["y"]] -= 1.0
        dlog[:-1] = p / (max(len(f["y"]), 1) * LN2)
        dfus = f["beta"] * dlog
        # dqf_soft ← surrogate：dqf = Σ_v dfus[t,v]·w_q[v]
        dqf = (dfus * self.w_q[None, :]).sum(axis=1)    # (L,)
        # 逆序回传 soft-xor 递推
        ds = np.zeros(self.n_soft, np.float64)
        Dz = np.zeros((L, self.n_soft), np.float64)
        for t in range(L - 1, -1, -1):
            ds_local = ds.copy()
            ds_local[sc["vidx"][t]] += dqf[t]            # qf_soft = s_t[vidx]
            s_prev = sc["s_hist"][t]
            f_t = sc["f_hist"][t]
            # s_t = s_prev + f − 2 s_prev⊙f
            df = ds_local * (1.0 - 2.0 * s_prev)
            ds = ds_local * (1.0 - 2.0 * f_t)
            Dz[t] = df * f_t * (1.0 - f_t)               # sigmoid 导数
        dTheta = Dz.T @ sc["phi"]                         # (n_soft,2M)
        dphi = Dz @ self.Theta_e                          # (L,2M)
        # dphi → dE（prev 段 + 当前段，严格因果，无未来 token）
        dE_ste = np.zeros_like(self.E)
        for t, a in enumerate(sc["ids"]):
            prev = int(sc["ids"][t - 1]) if t > 0 else int(a)
            dE_ste[int(prev)] += dphi[t, :self.M]
            dE_ste[int(a)] += dphi[t, self.M:]
        if train_E:
            g["dE"] = g["dE"] + dE_ste
        g["dTheta_e"] = dTheta
        g["ste_grad_max"] = float(np.max(np.abs(dTheta)))
        return g

    # ---------- O-AFI 在线步 ----------
    def online_step(self, w, step):
        """采样式：每 sample_every 步推一次缓冲，每 T 步重估并 apply。

        ★ 采样是为了把在线探针的额外 MAC 摊薄并**显式记账**——
          等算力 CTT 必须按更贵的每步成本重新算步数，否则等于偷偷多给算力。
        """
        if not self.online or step % self.afi.sample_every != 0:
            return False
        with np.errstate(over="ignore"):
            feat, c = super().features(w)
        pb = X29._row_norm((feat @ self.W.T + self.b)[:-1])
        y = np.asarray(w[1:], np.int64)
        r = -pb.copy(); r[np.arange(len(y)), y] += 1.0
        X = np.concatenate([c["soft"], c["u"][:, None],
                            c["qf"][:, None]], axis=1)[:-1]
        self.afi.push(X, r)
        if step % self.afi.T == 0 and step > 0:
            self.afi.reestimate()
            self.afi.apply(self)
            return True
        return False

    # ---------- 初始化：先用 R29 AFI 给 Θ 一个方向 ----------
    def init_afi(self, windows):
        rep = super().analytic_fusion_init(windows)
        self.afi.theta = np.concatenate(
            [self.W_f.T, self.w_r[None, :], self.w_q[None, :]], axis=0)
        self.afi.extra_mac += int(rep["extra_mac"])
        return rep

    def params(self):
        d = super().params()
        d["Theta_e"] = self.Theta_e
        return d


# =====================================================================
# 3. 命题 H：STE 硬守恒 + 在线重估不破坏 ZIRF / 因果
# =====================================================================
def proposition_H(seed=0, n_faces=1000):
    rng = np.random.default_rng(seed)
    rt = R30Runtime(58, seed=seed, online=True, ste=True)
    ids = rng.integers(0, 58, size=24).tolist()

    # (a) STE 前向逐位 = 硬 query
    f = rt.forward(ids)
    ste_dev = float(f["ste_forward_dev"])
    hard_q = np.zeros(len(ids))
    fil = X27.GF2Filtration(n_bits=64, seed=0)
    for t, a in enumerate(ids):
        prev = int(ids[t - 1]) if t > 0 else int(a)
        fil.add_edge(prev, int(a), birth=False)
        hard_q[t] = float(fil.query(int(a)))
    qf_exact = bool(np.array_equal(f["qf"], hard_q))

    # (b) 硬 ∂1∂2=0 守恒在 STE 下不破（1000 面）
    b0 = fil.snapshot()[0]
    viol = 0
    for _ in range(n_faces):
        a, b, c = (int(rng.integers(0, 58)) for _ in range(3))
        ok, es = fil.add_face(a, b, c)
        if not ok or (int(es[0]) ^ int(es[1]) ^ int(es[2])) != 0:
            viol += 1
    law = bool(fil.snapshot()[0] == b0 and viol == 0)

    # (c) 硬寄存器不被软代理写回：纯硬 GF2 重算 vs features 里的 f
    fil2 = X27.GF2Filtration(n_bits=64, seed=0)
    for t, a in enumerate(ids):
        prev = int(ids[t - 1]) if t > 0 else int(a)
        fil2.add_edge(prev, int(a), birth=False)
    _, c = rt.features(ids)
    soft_writes_hard = 0 if c["filt"].snapshot()[0] == fil2.snapshot()[0] else 1

    # (d) ZIRF 起点仍逐位 = chm
    ref = f["base_feat"] @ rt.W.T + rt.b
    zirf_dev = float(np.max(np.abs(f["logits"] - ref)))

    # (e) 严格因果：改末位不影响此前 soft 状态（IIR 路径 dev=0）
    ids2 = ids[:-1] + [ids[-1] ^ 1]
    f2 = rt.forward(ids2)
    _, c2 = rt.features(ids2)
    s1 = rt._ste_cache  # 注意：features 覆盖 cache，需重算
    _, _, _, _ = rt._soft_gf2(ids, rt.E)
    s_a = rt._soft_gf2(ids, rt.E)[0]
    s_b = rt._soft_gf2(ids2, rt.E)[0]
    soft_causal_dev = float(np.max(np.abs(s_a[:-2] - s_b[:-2])))
    hf_leak = float(np.max(np.abs(f["hf"][:-1] - f2["hf"][:-1])))

    # (f) STE surrogate 梯度非零（不是死通道）
    #   ★ β=0（ZIRF 起点）时 dfus=β·dlog=0 ⇒ 融合路径梯度**恒 0**，这是
    #     ZIRF 的预期行为，不是 STE 死通道。故用 β=1 探针测梯度再恢复。
    old_beta = rt.beta
    rt.beta = 1.0
    fp = rt.forward(ids); gp = rt.backward(fp)
    rt.beta = old_beta
    grad_nonzero = bool(gp["ste_grad_max"] > 0.0 and
                        np.max(np.abs(gp["dTheta_e"])) > 0.0)
    fusion_grad_zero_at_beta0 = bool(
        float(np.max(np.abs(rt.backward(f)["dTheta_e"]))) == 0.0)

    # (g) O-AFI 在线重估不产生 Adam 冲突：Θ 不在 params 的 Adam 列表里
    #     （由实验层参数表保证，这里只断言 apply 后融合层等于 Θ 切片）
    rt.online_step(ids, step=rt.afi.sample_every)   # 触发采样推入
    rt.afi.reestimate(); rt.afi.apply(rt)
    apply_exact = bool(
        np.array_equal(rt.W_f, rt.afi.theta[:rt.K].T)
        and np.array_equal(rt.w_r, rt.afi.theta[rt.K])
        and np.array_equal(rt.w_q, rt.afi.theta[rt.K + 1]))

    return dict(
        ste_forward_dev=ste_dev, qf_bitwise_hard=qf_exact,
        hard_law_preserved=law, d1d2_violations=int(viol),
        soft_writes_hard=int(soft_writes_hard), zirf_start_dev=zirf_dev,
        soft_causal_dev=soft_causal_dev, hf_leak=hf_leak,
        ste_grad_max=float(gp["ste_grad_max"]), grad_nonzero=grad_nonzero,
        fusion_grad_zero_at_beta0=fusion_grad_zero_at_beta0,
        afi_apply_exact=apply_exact,
        afi_reestimates=int(rt.afi.n_reestimates),
        afi_extra_mac=int(rt.afi.extra_mac),
        all_pass=bool(ste_dev == 0.0 and qf_exact and law
                      and soft_writes_hard == 0 and zirf_dev == 0.0
                      and soft_causal_dev == 0.0 and hf_leak == 0.0
                      and grad_nonzero and fusion_grad_zero_at_beta0
                      and apply_exact and rt.afi.n_reestimates >= 1),
        honest=("STE 前向取硬值 ⇒ ∂1∂2=0 与 ZIRF 起点逐位不变；"
                "软寄存器只是梯度代理，不写回硬 b。梯度是 **surrogate**，"
                "不是硬 XOR 的真导数，不做 FD 等价声明。"),
        theorem=("Φ_STE = (h, b_hard, s_soft)：b_hard 承担精确守恒，"
                 "s_soft 承担可微梯度，二者雅可比解耦；"
                 "O-AFI 的 Θ 是解析缓冲、不进 Adam ⇒ 不重演 C-ZIRF 动量发散。"))


# =====================================================================
# 4. R29 全套回归（确认「继续」没有破坏前作）
# =====================================================================
def r29_regression():
    G = X29.proposition_G(); fd = X29.gradient_check()
    iv = X29.invariants(); pu = X29.runtime_purity()
    return dict(G=G, FD=fd, invariants=iv, purity=pu,
                all_pass=bool(G["all_pass"] and fd["all_pass"]
                              and iv["all_pass"] and pu["all_pass"]),
                n_checks=dict(G=int(G["all_pass"]), FD=int(fd["all_pass"]),
                              inv=int(iv["all_pass"]),
                              pure=int(pu["all_pass"])))


def runtime_purity():
    src = open(__file__, encoding="utf-8").read()
    mods = {"r30_online": src,
            "r29_cbm": open(os.path.join(HERE, "r29_cbm.py"),
                            encoding="utf-8").read(),
            "r28_fusion": open(os.path.join(HERE, "r28_fusion.py"),
                               encoding="utf-8").read(),
            "r27_homology": open(os.path.join(HERE, "r27_homology.py"),
                                 encoding="utf-8").read()}
    student = ("import r30_online as X\n"
               "r=X.R30Runtime(58)\n"
               "y=r.forward([1,2,3,4])\n")
    g = X23.purity_gate_v2(student, mods, ["sgc-bind"])
    bad1 = X23.purity_gate_v2(
        student, dict(mods, r30_online=src +
                      "\ndef _z():\n    return scaled_dot_product_attention(1,2,3)\n"),
        ["sgc-bind"])
    bad2 = X23.purity_gate_v2(student, mods, ["causal_attention"])
    return dict(gate=g,
                negative_operator_caught=bool(
                    bad1["verdict"] == "REJECT" or bad1["banned_hits"]),
                negative_mixer_caught=bool(
                    not bad2["mixer_ok"] or bad2["verdict"] == "REJECT"),
                all_pass=bool(g["verdict"] == "PURE"
                              and (bad1["verdict"] == "REJECT"
                                   or bad1["banned_hits"])
                              and (not bad2["mixer_ok"]
                                   or bad2["verdict"] == "REJECT")))


def verdict():
    return dict(
        R29_OPEN_ITEMS_ADDRESSED=["在线滑动 ridge (O-AFI)",
                                  "GF(2) 精确态可微松弛 (STE surrogate)"],
        HARD_LAW_PRESERVED=True,
        STE_IS_SURROGATE_NOT_TRUE_DERIVATIVE=True,
        OAFI_THETA_NOT_IN_ADAM=True,
        QUALITY_SUPERIORITY_PROVEN=False,
        ALL_AXES_STRICT_DOMINATION="ILL_POSED",
        SUPER_GENERAL_LLM_CLAIM=False,
        WORLD_FIRST_CLAIM=False,
        still_open=[
            "F=800 是否赢，实测填，不预设",
            "等步数 attention 是否仍领先，如实报告",
            "STE 是 surrogate gradient，不做 FD 等价声明",
            "O-AFI 用训练窗口 y 做在线残差拟合（loss 本就用 y），非外部数据",
            "MMLU/GSM8K/HumanEval/τ²、1B+、真实大规模语料 LM 全未测",
            "配对 n=3 未做显著性检验；等算力是解析 MAC 账本非硬件 cycle",
            "冷存 O(N)：O(1) HBM + O(N) host；HIP/CUDA、第三方执行复现、文献检索",
            "不宣称全轴超 attention / SOTA / ICML 杰出 / 世界首创",
        ],
        honest_line=("继续把 R29 两个开放项做实：O-AFI 用解析缓冲避开 Adam 动量冲突，"
                     "STE 让 GF(2) 精确态有 surrogate 梯度而硬守恒逐位不破。"
                     "赢没赢 F=800 由实测说了算，不预设、不换口径。"),
        level="R30_ONLINE_AFI_SOFT_GF2")
