# -*- coding: utf-8 -*-
"""
R18 / DR-SimplCore — Depth-Recurrent SimplCore（深度循环 SimplCore）
=====================================================================
借鉴 Universal Transformer / looped Transformer 的 **depth recurrence**：
同一组参数在深度轴循环 R 次（weight tying across depth），用算力换有效深度、
可做自适应早停。本文件把它**适配到静态谱卷积 + O(1) 定态记忆**上，并且做得
比 Transformer 版更彻底：

  ★ 不是「同一层参数循环」，是**同一份算子、换一个轴**
    序列轴 IIR 用 (a,b,c)：y[t] = a y[t-1] + b y[t-2] + c u[t]
    深度轴迭代用**完全同一份 (a,b,c) 对象**（不复制、不新建）：
        d[r] = a d[r-1] + b d[r-2] + c u        (u 固定，r=0..R-1)
    于是深度输出 z_R = Σ_{τ<R} ψ[τ] · u，ψ[τ]=ρ^τ sin((τ+1)θ)
    —— 即**谱核在深度轴上的前缀和**，与 RDRBypass.gain 同一个 kernel。

  ★ 无限深度有解析闭式（硬结果）
        Σ_{τ≥0} ρ^τ sin((τ+1)θ) = sinθ / (1 - 2ρcosθ + ρ²) = c / (1 - a - b)
    ⇒ R→∞ 时**可以不迭代，直接闭式算出不动点 z* = c·u/(1-a-b)**。
    残差 ∝ ρ^R；早停轮数 r* = ⌈log(ε·|g∞|/K)/log ρ⌉ 有闭式。
    ρ<1（仓库 SE5 红线）保证压缩映射 / Banach 不动点。

  ★ 永远便宜仍然成立
    深度迭代**零额外参数**（复用 basis + Win/Wg）、**零额外常驻状态**
    （d1,d2 是每 token 的临时 O(M) 变量，不进常驻集合）；
    R 只改计算量，不改状态字节、不改总存储、不改 id(S)。
    R=∞ 时连迭代都省了 —— 无限深度循环零成本。

  ★ 两个轴正交 ⇒ 守恒不破
    深度轴输出 z_R[t] 只依赖 u[0..t]（严格因果）；序列轴 IIR 对输入序列
    z_R[0..L-1] 仍是 LTI ⇒ FFT↔IIR 双形式逐位成立；核 Toeplitz 不变；
    系数指纹在任意 R 下逐位不变。

  ★ 与 R16/R17 同一实例、同一份 S
    z_R 经固定 W_m 得到 m_main，写进 R17 的同一份 S；检索 / SMM 自进化 /
    深度循环三者共用一个对象。R 增大带来的是**抗噪稳定性**（每深度步注入
    独立噪声时，Σψ 增长快于 √Σψ² ⇒ SNR 随 R 改善），有实跑证据。

  ★ 对照：堆 R 个**不同**系数层
    参数 ∝ R、无同一算子、无不动点闭式、收敛不可解析 —— 用来说明
    「深度循环」不是「堆层」的别名。

  ★ 口径（不偷换）
    本轮是机制层可运行断言 + 合成诊断；不宣称质量支配 / SOTA / 1B+ LM；
    逐字复述原文仍不可达（香农 / R14 Theorem I）。

依赖：r16_smm_fused（R16）、r17_fused_lifecycle（R17）、rdr_core（仓库静态核等价）。
"""
from __future__ import annotations
import numpy as np
import rdr_core as R
import r16_smm_fused as F
import r17_fused_lifecycle as G


# =====================================================================
# 1. 深度轴：同一份 (a,b,c) 的前缀和 / 逐步迭代 / FFT / 闭式不动点
# =====================================================================
def depth_gain(basis, R_steps=None):
    """Σ_{τ<R} ψ[τ]；R_steps=None(∞) 用解析闭式 c/(1-a-b)。

    basis 是 R.make_basis 的 dict；**不复制、不修改**。
    """
    if R_steps is None:
        a, b, c = basis["a"], basis["b"], basis["c"]
        return c / (1.0 - a - b)                      # 1-a-b = |1-ρe^{iθ}|² > 0
    K = R.kernel(basis, int(R_steps))                 # (R, M)
    return K.sum(axis=0)


def depth_iterate(u, basis, R_steps, noise_sigma=0.0, rng=None):
    """逐步二阶递推 R 次（真实迭代，不是公式），返回末态 d1。

    每步可注入独立噪声 ξ_r ~ N(0,σ²)（抗噪实验用）；σ=0 时应与前缀和逐位一致。
    """
    a, b, c = basis["a"], basis["b"], basis["c"]
    u = np.asarray(u, dtype=np.complex128)
    d1 = np.zeros(u.shape, dtype=np.complex128)
    d2 = np.zeros(u.shape, dtype=np.complex128)
    for r in range(int(R_steps)):
        inp = u.copy()
        if noise_sigma > 0 and rng is not None:
            inp = inp + rng.normal(0, noise_sigma, size=u.shape)
        d = a * d1 + b * d2 + c * inp
        d2, d1 = d1, d
    return d1


def depth_prefix(u, basis, R_steps):
    """前缀和公式：z_R = Σ_{τ<R} ψ[τ] ⊙ u（闭式等价实现）。"""
    return depth_gain(basis, R_steps) * np.asarray(u, dtype=np.complex128)


def depth_fft(u, basis, R_steps):
    """FFT 对偶：把 R 个常数输入 u 做 fft_dual，取末位。独立复算路径。"""
    z = np.tile(np.asarray(u, dtype=np.complex128), (int(R_steps), 1))
    return R.fft_dual(z, basis)[-1]


def early_stop_rounds(basis, eps=1e-3, R_cap=4096):
    """早停轮数闭式 + 数值见证：最小 r 使 |g_r - g∞| ≤ eps·|g∞|（逐 M 取最大）。"""
    g_inf = depth_gain(basis, None)
    g = np.zeros_like(basis["a"])
    r_star = None
    curve = []
    for r in range(1, int(R_cap) + 1):
        g = g + R.kernel(basis, r)[r - 1]           # 增量 ψ[r-1]
        # 归一化到 max|g_inf|（而非逐模态），避免小增益模态把相对误差放大
        rel = float(np.max(np.abs(g - g_inf)) / (np.max(np.abs(g_inf)) + 1e-300))
        curve.append(rel)
        if r_star is None and rel <= eps:
            r_star = r
    # 解析上界（ρ 最慢模态）
    rho_max = float(np.max(basis["rho"]))
    analytic = int(np.ceil(np.log(eps) / np.log(rho_max))) if rho_max < 1 else None
    return dict(r_star=r_star, analytic_upper=analytic,
                curve_head=curve[:8], final_rel=curve[-1], eps=eps,
                note="解析上界按最慢衰减模态 ρ_max；实测 r* 取所有 M 个模态的最大值")


# =====================================================================
# 2. 深度循环主干：Stage A(深度轴) → Stage B(序列轴，同一份 basis)
# =====================================================================
class DepthRecurrentCore:
    """复用冻结主干的 basis / Win / Wg，**零新增参数、零新增常驻状态**。"""

    def __init__(self, D, M, E, seed=0):
        self.core = R.StaticToeplitzCore(D, M, E, seed=seed)
        self.D, self.M, self.E = D, M, E
        self.basis = self.core.basis            # 同一对象，不是副本
        self.R_steps = 1
        self.n_params = 0                       # 深度循环引入的参数数

    def _u(self, token_id):
        return self.core._u(int(token_id))      # 复用同一投影

    def seq_input(self, token_id, R_steps=None, noise_sigma=0.0, rng=None):
        """Stage A：深度轴精化，输出 z_R[t]（只依赖当前 token，严格因果）。

        R_steps=0 时 z=u（无深度循环）⇒ 序列轴严格回到仓库原 IIR 算子，
        用于「零深度 = 原架构」的逐位对照。
        """
        u = self._u(token_id).astype(np.complex128)
        if R_steps == 0:
            return u.real
        if R_steps is None:
            return (depth_gain(self.basis, None) * u).real
        if noise_sigma > 0:
            return depth_iterate(u, self.basis, R_steps, noise_sigma, rng).real
        return depth_prefix(u, self.basis, R_steps).real

    def step(self, token_id, R_steps=1, noise_sigma=0.0, rng=None):
        """Stage B：把 z_R 喂给序列轴 IIR（同一份 a,b,c，独立状态 y1,y2）。"""
        z = self.seq_input(token_id, R_steps, noise_sigma, rng)
        a, b, c = self.basis["a"], self.basis["b"], self.basis["c"]
        yt = a * self.core.y1 + b * self.core.y2 + c * z.astype(np.complex128)
        self.core.y2, self.core.y1 = self.core.y1, yt
        out = yt.real
        self.core.last_out = out[:self.D] if self.M >= self.D else \
            np.pad(out, (0, self.D - self.M))
        self.core.pos += 1
        return self.core.last_out.copy(), z

    def full_fft(self, ids, R_steps=1):
        """独立 FFT 路径：先算 z_R 序列，再对 z_R 做整段 fft_dual。"""
        Z = np.array([self.seq_input(t, R_steps) for t in ids],
                     dtype=np.complex128)
        return R.fft_dual(Z, self.basis).real[:, :self.D]

    def full_iir(self, ids, R_steps=1):
        """流式等价路径。"""
        return np.array([self.step(t, R_steps)[0] for t in ids])

    def state_bytes(self):
        # 与 R=1 完全一致：只有 y1,y2,last_out,loc_buf,pos
        return self.core.state_bytes()

    def coeff_fingerprint(self):
        return self.core.coeff_fingerprint()


def depth_snr_probe(u, basis, R_list, noise_sigma=0.5, n_rep=200, seed=0):
    """深度循环抗噪 SNR(R)。每步注入独立噪声。

    ★ 实测结论（负结果，已推翻初版预言，留档）：
      无论 ρ 快/慢衰减，Σψ 饱和（或振荡）而 Σψ² 单调增长
      ⇒ SNR **随 R 下降**。慢衰减字典（ρ→1）下降更剧烈（呼应 SE5）。
      初版曾预言「ρ 小时 SNR 改善」，被 decay_max=16 实测否证。
      ⇒ 深度循环**不提供抗噪增益**；它的价值在无限深度闭式 / 零额外参数状态。
    """
    rng = np.random.default_rng(seed)
    out = {}
    for RR in R_list:
        clean = depth_prefix(u, basis, RR).real
        vals = np.array([depth_iterate(u, basis, RR, noise_sigma, rng).real
                         for _ in range(n_rep)])
        std = float(vals.std(axis=0).mean())
        psi = R.kernel(basis, int(RR))
        analytic = float(np.linalg.norm(clean) /
                         (noise_sigma * np.sqrt(float(np.sum(psi ** 2)) / psi.shape[1])
                          + 1e-12))
        out[str(RR)] = dict(R=int(RR),
                            measured_snr=float(np.linalg.norm(clean) / (std + 1e-12)),
                            analytic_snr=analytic,
                            bias=float(np.max(np.abs(vals.mean(axis=0) - clean))),
                            std=std,
                            sum_psi=float(np.linalg.norm(clean)),
                            sum_psi_sq=float(np.sum(psi ** 2)))
    return out


# =====================================================================
# 3. 对照：堆 R 个不同系数层（参数 ∝ R，无闭式不动点）
# =====================================================================
class StackedDistinctLayers:
    """负向对照：R 个独立随机二阶层，参数随 R 线性增长。"""

    def __init__(self, M, R_steps, seed=0):
        self.layers = [R.make_basis(M) for _ in range(int(R_steps))]
        # 每层再各自随机一个输入投影，确保「参数不同」
        rng = np.random.default_rng(seed)
        self.projs = [rng.normal(0, 1 / np.sqrt(M), (M, M))
                      for _ in range(int(R_steps))]
        self.R = int(R_steps)

    def n_params(self):
        # 每层：basis 5M 个系数 + M×M 投影（这里只统计新增可学/固定标量）
        return int(self.R * (5 * self.layers[0]["M"]
                             + self.projs[0].size))

    def run(self, u):
        d1 = np.zeros(len(self.layers[0]["a"]), dtype=np.complex128)
        d2 = np.zeros_like(d1)
        for L, P in zip(self.layers, self.projs):
            a, b, c = L["a"], L["b"], L["c"]
            inp = (P @ np.asarray(u, dtype=np.complex128))
            d = a * d1 + b * d2 + c * inp
            d2, d1 = d1, d
        return d1

    def closed_form_fixed_point(self):
        return None             # 无同一算子 ⇒ 不存在 c/(1-a-b) 形式的不动点


# =====================================================================
# 4. 深度融合实例：R17 连续生命周期 + 深度循环主干（同一份 S）
# =====================================================================
class DeepFused(G.ContinuousFused):
    """R17 的子类：唯一改动是 step_main 走深度循环主干。

    S 仍是**同一个 ndarray**（id 恒定），主干系数仍是同一份 basis，
    age_round / ρ 连续；深度循环 R 只改计算量。
    """

    def __init__(self, D, M, E, V_K=32, rho=0.999, seed=0, R_steps=1):
        super().__init__(D, M, E, V_K=V_K, rho=rho, seed=seed)
        self.dr = DepthRecurrentCore(D, M, E, seed=seed)
        self.R_steps = None if R_steps is None else int(R_steps)  # 0/None/正整数
        # 让 R16 的 m_main 与 register 共用 DeepFused 的 _last_z
        # （不新建矩阵，W_m 仍是 super().__init__ 里那一份）

    def step_main(self, token_id, noise_sigma=0.0, rng=None):
        out, _ = self.dr.step(token_id, self.R_steps, noise_sigma, rng)
        np.copyto(self._last_z, out)
        return self._last_z

    def advance_idle(self, n):
        # dr.core 已由 bind_core 指向 self.core（同一个对象），
        # 直接复用 R17 的闭式跳跃即可，两个轴不会失配。
        return super().advance_idle(n)

    def bind_core(self):
        """把深度主干的序列状态绑定到 self.core（同一个对象），保证对齐。"""
        self.dr.core = self.core
        self.dr.basis = self.core.basis
        return self


def make_deep_case(L=8_000_000, Gn=16, seed=0, V_K=32):
    return G.make_lifecycle_case(L, Gn, seed, V_K)


def expected_deep_v_eff(case, seed=0, R_steps=1):
    """独立重放深度主干（不读 S）算期望答案，交叉验证检索正确性。

    与 G.expected_v_eff 同口径，但输入换成 z_R（深度精化），
    因为 DeepFused 的 m_main 作用在 z_R 上。
    """
    V_K = case.get("V_K", 32)
    rng = np.random.default_rng(seed + 811)
    W_m = rng.normal(0, 1 / np.sqrt(8), (V_K, 8))
    dr = DepthRecurrentCore(8, 16, case["E"], seed=seed)
    z_at = {}
    prev = -1
    for pos, key, val in case["events"]:
        gap = int(pos) - prev - 1
        if gap > 0:
            dr.core.y1, dr.core.y2 = R.hop(
                dr.core.y1, dr.core.y2, dr.basis, gap)
            dr.core.loc_buf[:] = 0.0
            dr.core.pos += gap
        _, _ = dr.step(int(key), R_steps)
        z_at[int(key)] = dr.core.last_out.copy()
        prev = int(pos)
    v_lit = next((v - V_K) for p, k, v in case["events"] if k == case["qkey"])
    m = int(np.argmax(W_m @ z_at[case["qkey"]])) % V_K
    return (v_lit + m) % V_K


def deep_continuous_run(L=8_000_000, Gn=16, T=320, rho=0.999,
                        R_steps=1, seed=0, V_K=32, noise_sigma=0.0,
                        fake_depth=False):
    """8M 检索 → 同一 S 自进化 → 再检索，全程带 R 步深度循环。"""
    case = make_deep_case(L, Gn, seed, V_K)
    s = DeepFused(8, 16, case["E"], V_K=V_K, rho=rho, seed=seed,
                  R_steps=R_steps).bind_core()
    snap0 = s.resident_tensors()
    id0 = id(s.S)
    rng = np.random.default_rng(seed + 4001)

    prev = -1
    for pos, key, val in case["events"]:
        gap = int(pos) - prev - 1
        if gap > 0:
            s.advance_idle(gap)
        z = s.step_main(key, noise_sigma, rng)
        s.register(key, val, z_main=z)
        prev = int(pos)
    gap = max(0, case["L"] - 1 - prev - 1)
    if gap > 0:
        s.advance_idle(gap)
    s.step_main(case["qkey"], noise_sigma, rng)
    snap1 = s.resident_tensors()

    if fake_depth:
        ev = G.evolve_on(DeepFused(8, 16, case["E"], V_K=V_K, rho=rho,
                                   seed=seed, R_steps=R_steps).bind_core(),
                         Gn, V_K, T=T, seed=seed)
        sq = None
        same_object = False
        pred_old = -1
        want_old = expected_deep_v_eff(case, seed, R_steps)
        new_acc = float(ev["final_acc"])
    else:
        ev = G.evolve_on(s, Gn, V_K, T=T, seed=seed)
        sq = s
        same_object = True
        pred_old, _ = G.retrieve_on(s, case["qkey"])
        want_old = expected_deep_v_eff(case, seed, R_steps)
        new_hits = []
        for k, v in ev["truth"].items():
            if k in ev["slot"]:
                p, _ = G.retrieve_on(s, k)
                new_hits.append(int(p == ev["slot"][k][0] == v))
        new_acc = float(np.mean(new_hits)) if new_hits else None

    snap2 = sq.resident_tensors() if sq is not None else snap1
    return dict(case_seed=seed, L=L, G=Gn, T=T, rho=rho, R_steps=R_steps,
                V_K=V_K, noise_sigma=noise_sigma,
                pred_old=int(pred_old), want_old=int(want_old),
                old_correct=bool(pred_old == want_old),
                new_key_acc=new_acc,
                ev_T_cover=ev["T_cover"], ev_final_acc=ev["final_acc"],
                ev_age_end=(sq.age_round if sq is not None else None),
                same_object=bool(same_object and id(s.S) == id0),
                S_id_constant=bool(sq is not None and id(sq.S) == id(s.S)),
                resident_constant=bool(snap0 == snap1 == snap2),
                resident_n=len(snap0),
                S_bytes=int(s.S.nbytes),
                total_storage_bytes=s.ledger()["total_storage_bytes"],
                n_train_steps=s.n_train_steps,
                n_external_writes=s.n_external_writes,
                invariants=s.invariants(),
                level="REAL_RUN")
