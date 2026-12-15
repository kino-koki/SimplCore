# -*- coding: utf-8 -*-
"""
R17 — 单实例连续融合生命周期（Continuity）
==========================================
对 R16 的一处**措辞修正**与一次真实的「更紧密」推进。

R16 报告写了「检索与 SMM 自进化共用同一份 S」，但代码里
`self_evolution()` 新建了另一个 FusedSMMSGC 实例；断言
`fusion_is_one_object` 只验证了 type / S.shape / register.__func__ 相同，
**不是对象同一性 (id)**。那是「同一类、同一套算子」，不是「同一份状态」。
本轮把它做成真的：

  ★ 同一个实例、同一份 S，生命周期连续：
      8M 检索流（登记 G 个绑定）
        → 不新建对象，直接在同一 S 上跑 SMM 自进化 T 轮
        → 再回到同一个实例做检索
    验证：原绑定仍精确、自进化新增绑定可检索、SE2 覆盖时间仍收敛、
          id(S) 全程不变、常驻 ndarray 集合不变、ρ 与 age_round 连续
          （不重置、不另设 ρ）。

  ★ 「更加紧密」的极限：给出**不可单张量化**命题。
    用户要求外挂与主干整合得更紧；本轮证明「2 个对象」不是没做到极致，
    而是下限：若把主干谱状态以 rank-1 外积 Δ=αuuᵀ 并进 S，
    SE1 零串扰恒等式一般失效 ⇒ 精确检索被破坏。
    所以紧密化走的是**接口/生命周期/同一算子**，不是强行合并张量。

  ★ 口径诚实化：R16 写「零运行时写入」，但 S 本身在原地演化。
    改为：**唯一状态原地演化；零外部写入、零新常驻分配、零 O(N) 结构**。
    外加断言 id(S) 不变、S.nbytes 不变、vars(s) 常驻 ndarray 集合不变。

依赖：r16_smm_fused（R16 交付物，一字不改）、rdr_core。
"""
from __future__ import annotations
import numpy as np
import r16_smm_fused as F
import rdr_core as R


class ContinuousFused(F.FusedSMMSGC):
    """R16 的子类：唯一改动是 step_main 原地写入，保证常驻张量不新增。"""

    def step_main(self, token_id):
        # R16 用 self._last_z = self.core.step(...).copy() → 每次新建 ndarray。
        # 这里改成 np.copyto 原地写入，使「常驻 ndarray 集合」全程不变。
        np.copyto(self._last_z, self.core.step(int(token_id)))
        return self._last_z

    def resident_tensors(self):
        """实例上常驻 ndarray 的 (id, shape, nbytes) 快照。"""
        return sorted((id(v), v.shape, v.nbytes)
                      for v in vars(self).values() if isinstance(v, np.ndarray))


# =====================================================================
# 1. 单实例连续生命周期：ingest → evolve → retrieve
# =====================================================================
def ingest(s, case):
    """在**已有实例**上跑 8M 检索流（不新建对象）。

    与 R16.run_stream 逐位等价，只是复用传入的 s。
    """
    prev = -1
    for pos, key, val in case["events"]:
        gap = int(pos) - prev - 1
        if gap > 0:
            s.advance_idle(gap)
        z = s.step_main(key)
        s.register(key, val, z_main=z)
        prev = int(pos)
    gap = max(0, case["L"] - 1 - prev - 1)
    if gap > 0:
        s.advance_idle(gap)
    s.step_main(case["qkey"])
    return s


def evolve_on(s, key_lo, key_hi, T=320, p_corrupt=0.0, gated=True,
              seed=0, eps=1e-3, confirm=2):
    """在**同一实例、同一 S** 上跑 SMM 自进化（R16 SE1–SE5 口径）。

    不新建 FusedSMMSGC、不重置 age_round、不另设 ρ —— 全部沿用 s 自身。
    key 落在 [key_lo, key_hi)，与检索已用 key 段 [0,key_lo) 互不覆盖。
    """
    rng = np.random.default_rng(seed)
    V_K = s.V_K
    n = int(key_hi - key_lo)
    truth = {k: int(rng.integers(0, V_K)) for k in range(key_lo, key_hi)}
    slot = {}
    pending = {}
    curve = []
    T_cover = None
    K_star = int(np.floor(np.log(eps) / np.log(s.rho)))
    for t in range(T):
        s.S *= s.rho                              # 同一 ρ、同一 S、原地
        k = key_lo + int(rng.integers(0, n))      # 赠券收集：i.i.d. 有放回
        v = truth[k]
        corrupt = bool(p_corrupt > 0 and rng.random() < p_corrupt)
        v_write = int(rng.integers(0, V_K)) if corrupt else v
        accept = True
        if gated:
            pending[(k, v_write)] = pending.get((k, v_write), 0) + 1
            accept = pending[(k, v_write)] >= confirm
        if accept:
            if k in slot:
                v_old, t_old = slot[k]
                s.S -= (s.rho ** (t - t_old)) * np.outer(
                    s.C[k], s.C[V_K + v_old])
            s.S += np.outer(s.C[k], s.C[V_K + v_write])
            slot[k] = (v_write, t)
            s.age_round += 1                     # 延续检索阶段的 age，不重置
        m = 0
        for kk in range(key_lo, key_hi):
            if kk not in slot:
                continue
            v_slot, t_slot = slot[kk]
            if s.rho ** (t - t_slot) < eps:
                continue
            lg = (s.C[kk] @ s.S) @ s.C_read[V_K:, :].T
            if int(np.argmax(lg)) == v_slot == truth[kk]:
                m += 1
        curve.append(m / n)
        if T_cover is None and m == n:
            T_cover = t + 1
    return dict(curve=curve, T_cover=T_cover, final_acc=curve[-1],
                truth=truth, slot=slot, K_star=K_star, n=n, T=T,
                rho=s.rho, p_corrupt=p_corrupt, gated=gated, seed=seed)


def retrieve_on(s, key_token):
    """同一实例读出（不新建、不重放历史）。"""
    pred, logits = s.answer(key_token)
    return int(pred), logits


def make_lifecycle_case(L=8_000_000, G=16, seed=0, V_K=32):
    """检索 key 固定占 [0,G)，与自进化段 [G,V_K) 互不覆盖。"""
    rng = np.random.default_rng(seed)
    V_eff = max(64, 2 * V_K + 2)
    E = rng.normal(0, 1 / np.sqrt(8), (V_eff, 8))
    keys = np.arange(G, dtype=int)                     # 互异，占 [0,G)
    vals = rng.integers(0, V_K, size=G)
    positions = np.maximum.accumulate(
        np.linspace(0, max(0, L - 8), G, dtype=int))
    events = [(int(p), int(k), int(V_K + v))
              for p, k, v in zip(positions, keys, vals)]
    qi = int(rng.integers(0, G))
    return dict(L=L, G=G, E=E, events=events,
                qkey=int(keys[qi]), qval=int(vals[qi]),
                V_eff=V_eff, seed=seed, V_K=V_K)


def expected_v_eff(case, seed=0):
    """独立重放主干（不读 S）算期望；与 R16._expected_v_eff 同口径。"""
    V_K = case.get("V_K", 32)
    rng = np.random.default_rng(seed + 811)
    W_m = rng.normal(0, 1 / np.sqrt(8), (V_K, 8))
    core = R.StaticToeplitzCore(8, 16, case["E"], seed=seed)
    z_at = {}
    prev = -1
    for pos, key, val in case["events"]:
        gap = int(pos) - prev - 1
        if gap > 0:
            core.y1, core.y2 = R.hop(core.y1, core.y2, core.basis, gap)
            core.loc_buf[:] = 0.0
            core.pos += gap
        z_at[int(key)] = core.step(int(key)).copy()
        prev = int(pos)
    v_lit = next((v - V_K) for p, k, v in case["events"] if k == case["qkey"])
    m = int(np.argmax(W_m @ z_at[case["qkey"]])) % V_K
    return (v_lit + m) % V_K


def continuous_run(L=8_000_000, G=16, T=320, rho=0.999,
                   p_corrupt=0.0, gated=True, seed=0, V_K=32,
                   fake_fusion=False):
    """完整单实例生命周期。fake_fusion=True 为负向变异（新建实例做自进化）。"""
    case = make_lifecycle_case(L, G, seed, V_K)
    s = ContinuousFused(8, 16, case["E"], V_K=V_K, rho=rho, seed=seed)
    snap0 = s.resident_tensors()
    id0 = id(s.S)
    ingest(s, case)
    snap1 = s.resident_tensors()
    age1 = s.age_round

    if fake_fusion:
        # 负向：新建另一个实例跑自进化，再用新实例回答原检索 → 记忆必丢
        s2 = ContinuousFused(8, 16, case["E"], V_K=V_K, rho=rho, seed=seed)
        ev = evolve_on(s2, G, V_K, T=T, p_corrupt=p_corrupt,
                       gated=gated, seed=seed)
        s_query = s2
        same_object = False
    else:
        ev = evolve_on(s, G, V_K, T=T, p_corrupt=p_corrupt,
                       gated=gated, seed=seed)
        s_query = s
        same_object = True

    snap2 = s_query.resident_tensors()
    # (a) 原检索绑定在自进化后仍精确
    pred_old, lg_old = retrieve_on(s_query, case["qkey"])
    want_old = expected_v_eff(case, seed)
    # (b) 自进化新增的绑定也能在同一 S 上检索
    new_hits = []
    for k, v in ev["truth"].items():
        if k not in ev["slot"]:
            continue
        p, _ = retrieve_on(s_query, k)
        new_hits.append(int(p == ev["slot"][k][0] == v))
    return dict(
        case_seed=seed, L=L, G=G, T=T, rho=rho, V_K=V_K,
        pred_old=pred_old, want_old=want_old,
        old_correct=bool(pred_old == want_old),
        new_key_acc=float(np.mean(new_hits)) if new_hits else None,
        n_new_keys=len(new_hits),
        ev_T_cover=ev["T_cover"], ev_final_acc=ev["final_acc"],
        ev_K_star=ev["K_star"], ev_age_start=age1,
        ev_age_end=s_query.age_round,
        same_object=bool(same_object and id(s.S) == id0),
        S_id_constant=bool(id(s_query.S) == id(s.S)),
        resident_constant=bool(snap0 == snap1 == snap2),
        resident_n=len(snap0),
        S_bytes=int(s.S.nbytes),
        total_storage_bytes=s.ledger()["total_storage_bytes"],
        n_train_steps=s.n_train_steps,
        n_external_writes=s.n_external_writes,
        n_oN_structures=s.n_oN_structures,
        invariants=s.invariants(),
        level="REAL_RUN")


# =====================================================================
# 2. 不可单张量化命题（「更加紧密」的极限）
# =====================================================================
def rank1_merge_proposition(V_K=32, n_trials=200, alpha=0.7, seed=0):
    """命题 P：把主干状态以 rank-1 外积并入 S 会破坏 SE1 零串扰。

    设 S = Σ_j w_j C[k_j]ᵀ C[V_K+v_j]（C 行正交，SE1 成立）。
    令 S' = S + α u uᵀ，u 为一般位置单位向量（模拟「主干谱状态并入」）。
    对**未登记**的查询 k：
        C[k] S' = C[k]S + α (C[k]·u) uᵀ = α (C[k]·u) uᵀ ≠ 0 (一般)
    故 off-target 项一般非零 ⇒ `C[k]S'` 不再是零向量 ⇒ SE1 恒等式失效
    ⇒ 精确检索的零串扰被破坏。

    「一般」的边界：若 u ∥ C[k_j]（恰好是某个码本行），Δ 只污染该项，
    off-target 对其它 k 仍为 0 —— 但此时并入的只是**另一条登记**，
    不是主干状态；主干谱向量是连续值，与离散码本行正交的概率为 0。

    数值见证：统计 off_target 超阈比例、on_target 偏差，并给 1 个
    「u 恰为码本行」的例外作边界对照。
    """
    rng = np.random.default_rng(seed)
    C = F.hadamard(2 * V_K)
    ks = np.array([3, 7, 11, 19])
    vs = np.array([5, 9, 21, 30])
    S = sum(np.outer(C[int(k)], C[V_K + int(v)]) for k, v in zip(ks, vs))
    off_hits, off_vals = 0, []
    for _ in range(n_trials):
        u = rng.normal(size=2 * V_K); u /= np.linalg.norm(u)
        Sp = S + alpha * np.outer(u, u)
        kq = 1                                   # 未登记 key
        o = C[kq] @ Sp
        off = float(np.max(np.abs(o)))
        off_vals.append(off)
        if off > 1e-8:
            off_hits += 1
    # 例外：u 恰为某个码本行
    u_exc = C[3].copy()
    Sp_exc = S + alpha * np.outer(u_exc, u_exc)
    off_exc_other = float(np.max(np.abs(C[1] @ Sp_exc)))
    off_exc_same = float(np.max(np.abs(C[3] @ Sp_exc)))
    # 干净 S 的 off-target（应恒 0）
    off_clean = float(np.max(np.abs(C[1] @ S)))
    return dict(
        n_trials=n_trials, alpha=alpha,
        off_target_breach_ratio=float(off_hits / n_trials),
        off_target_mean=float(np.mean(off_vals)),
        off_target_max=float(np.max(off_vals)),
        clean_off_target=off_clean,
        exception_u_is_codebook_row=dict(
            off_on_other_key=off_exc_other, off_on_same_key=off_exc_same,
            note="u=C[3] 时只污染 k=3 那一项，对其它 key 仍为零 —— 边界，不推翻一般结论"),
        statement="C[k]S' = α (C[k]·u) uᵀ ⇒ 一般非零 ⇒ SE1 失效",
        level="IDENTITY + REAL_RUN")


def two_objects_is_minimal():
    """给出「2 个对象是下限」的可审计理由（不新增未经验证的定理编号）。"""
    return dict(
        claim="主干 LTI 状态与绑定矩阵 S 不能合并为单一张量而同时保住两条性质",
        reasons=[
            "FFT↔IIR 严格对偶要求主干冲激响应 Toeplitz ⇒ 主干状态只能做线性时不变递推；"
            "S 的登记是**外积**（对输入对非线性），并入会让核依赖输入 ⇒ 违反 A(c)/R12。",
            "rank1_merge_proposition 已证：把连续谱状态以 rank-1 外积并进 S，"
            "SE1 零串扰一般失效 ⇒ 精确检索被破坏。",
            "因此紧密化的可行方向是接口与生命周期（同一 register、同一读出、"
            "同一 S 连续 age/ρ），而不是张量个数 —— R17 正是把这条走到底。",
        ],
        level="IDENTITY + PRIOR(R12 A(c))")
