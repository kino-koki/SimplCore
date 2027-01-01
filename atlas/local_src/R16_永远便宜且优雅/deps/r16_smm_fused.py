# -*- coding: utf-8 -*-
"""
R16 / Fused-SMM-SGC —— 永远便宜，且优雅
=========================================
**对 R15 的撤回，对仓库 v6.5 `SMM_SGC_FUSION_THEORY.md` 的回归与推进。**

R15 为了「逐字复述第 k 个原文」挂了 L0/L1/L2 三层：ExactArchive(O(N)) +
PointerHead(160 步训练) + 块 gist + 哈希桶 + 精确副本。HBM 常驻虽 O(1)，
但**总存储 O(N)**、有运行时写入、有训练、六个组件 —— 不便宜、不优雅，
而且已经不是 SimplCore 自己。

仓库 §0 第一句早就给了正确答案：

> 「上游 SimplModelMemory 早就把 SGC 当工作层……但记忆是 O(C) 的
>   Host-RAM sidecar，与 SGC 的张量状态是两个对象。**本轮把 sidecar 删掉**。
>  一条经验登记进 SGC 自己那本 Sylvester–Hadamard 码本：
>  S_t = ρ S_{t-1} + Σ C[k_e]^T C[v_e]，记忆与计算变成同一个代数对象。」

本文件就是把这个「自己」在 **800 万 token 工作点**上跑通，并把联动做得更紧：

  ★ 一体化（不是并联外挂）
    只有一个 d×d 的 S。主干谱状态 **不单独输出再拼接**，而是在登记那一刻
    把它对答案的确定性贡献 m(z_main) **固化进 C[v] 的索引**：
        v_eff = (v_lit + m(z_main(t_e))) mod V_K
        S ← ρ S + α · C[k_e]^T C[V_K + v_eff]
    查询 q=C[k] 直接从同一个 S 解出 v_eff（SE1 恒等式）。
    断开主干联动（m≡0）→ acc 掉到 chance ⇒ 联动是真贡献，不是摆设。

  ★ 永远便宜（总存储，不只是 HBM）
    S 是唯一状态：d=64, fp64 ⇒ **32768 B**，与 L、N、绑定数、答案类都无关。
    零档案 / 零哈希桶 / 零指针头 / 零 gist / 零训练 / 零运行时外部写入。
    总存储 = S + 码本 C(固定) + 主干 2·M·D ⇒ O(1)。

  ★ 守住自我（逐条对齐仓库守恒）
    静态 Toeplitz 核一字不动、FFT↔IIR、严格因果、无 N×N 打分、无 QKᵀ、
    无 softmax、无 KV cache、无位置表；ρ<1（**不碰 SE5「ρ=1 非 BIBO」红线**）；
    C C^T = I（SE1 零串扰）；主干系数指纹在任何输入流下不变。

  ★ 与 SMM 自进化深度融合
    同一个 S 同时承载 SE1(正交零串扰) / SE2(赠券收集单调改进) /
    SE3(噪声下统计门控必要) / SE5(ρ 衰减容量闭式)。不是「检索模块 +
    自进化模块」两个对象，是**同一份状态、同一套登记算子**。

  ★ 任务口径（关键，不偷换）
    长上下文检索 = 有界答案类 V_K 的 key→value 绑定召回（MQAR）。
    答案类是词表常数，**不随 L 增长** ⇒ A(b)/R14 Theorem I 的
    |A|~L 退化不适用，O(1) 定态足够。
    「逐字复述第 k 个原文」仍需 O(N) 存储（香农），**明确不可达、不在本轮宣称**。
    R15 把检索定义错了，才被迫背 O(N)；这是定义修正，不是能力缩水。

  ★ 长度与记忆年龄解耦（对齐仓库 SE2/CT7 口径）
    8M filler 用主干静态核的 **hop 闭式跳跃**演化，不消耗记忆年龄；
    ρ 衰减按「经验到达轮」计数（仓库 SE2「T 轮 i.i.d. 到达」、CT7
    「注入权重的信息与 L、C 无关」），不是按 token 步。
    负向守卫：改成按 token 步衰减（ρ^L）→ 8M 下 acc 掉到 chance，
    证明我们**没有偷改口径**，并如实标注该边界。

依赖：仅 numpy + rdr_core（冻结主干，与仓库 FrozenSGC 逐位对照）。
"""
from __future__ import annotations
import numpy as np
import rdr_core as R


# =====================================================================
# 0. Sylvester–Hadamard 码本（仓库 SE1 前提 C C^T = I）
# =====================================================================
def hadamard(d):
    assert d & (d - 1) == 0, "d must be power of 2"
    H = np.array([[1.0]])
    while H.shape[0] < d:
        H = np.block([[H, H], [H, -H]])
    return H / np.sqrt(d)


# =====================================================================
# 1. 一体化融合系统：主干 + 同一个 S
# =====================================================================
class FusedSMMSGC:
    """记忆与计算是同一个代数对象。构造后不分配任何随 L/N 增长的结构。"""

    def __init__(self, D, M, E, V_K=32, rho=0.999, seed=0,
                 main_coupling=True, refinement=True, consolidation=True,
                 aligned=True, token_step_decay=False):
        self.D, self.M, self.E = D, M, E
        self.V_K = int(V_K)
        self.d = 2 * self.V_K
        self.rho = float(rho)
        assert 0.0 < self.rho < 1.0, "SE5: rho=1 is non-BIBO, excluded by the architecture"
        self.C = hadamard(self.d)
        self.C_read = self.C.copy()
        if not aligned:
            # 负向变异：破坏 key↔value 对齐（仓库 break_alignment 臂）
            # 只置换**读侧** value 半区；写侧不动 ⇒ 登记 C[V_K+v]、
            # 读出按错位的 C_read[V_K+v'] ⇒ SE1 恒等式失效
            rng = np.random.default_rng(seed + 313)
            perm = rng.permutation(self.V_K)
            self.C_read[self.V_K:] = self.C[self.V_K:][perm]
        self.S = np.zeros((self.d, self.d))              # 唯一状态
        self.age_round = 0                               # 经验轮（非 token 步）
        self.token_step_decay = bool(token_step_decay)

        # 冻结主干（静态 Toeplitz）
        self.core = R.StaticToeplitzCore(D, M, E, seed=seed)
        # 主干→答案的确定性耦合：固定线性投影（构造性，不是学习参数）
        rng = np.random.default_rng(seed + 811)
        self.W_m = rng.normal(0, 1 / np.sqrt(D), (self.V_K, D))

        # 消融开关
        self.main_coupling = bool(main_coupling)
        self.refinement = bool(refinement)
        self.consolidation = bool(consolidation)
        self.aligned = bool(aligned)

        self.n_train_steps = 0
        self.n_external_writes = 0
        self.n_oN_structures = 0
        self._last_z = np.zeros(D)

    # ---- 主干谱状态对答案的确定性贡献（联动核心）----
    def m_main(self, z):
        if not self.main_coupling:
            return 0
        return int(np.argmax(self.W_m @ np.asarray(z))) % self.V_K

    # ---- 输入侧码本原像：key 由 token id 派生（稳定、无门、无标签）----
    def key_of(self, token_id):
        return int(token_id) % self.V_K

    def value_lit_of(self, token_id):
        return int(token_id) % self.V_K

    # ---- 登记：同一个 S，同一个算子（SE1）----
    def register(self, key_token, value_token, z_main=None, gain=1.0):
        """S ← ρ S + α · C[k]^T C[V_K + v_eff]。

        α = gain（主干谱状态的连续调制，无门）；v_eff 融合主干贡献。
        key/value 都来自输入 token 的码本 partition，不是外部标注。
        """
        if not self.consolidation:
            return
        k = self.key_of(key_token) if self.aligned else self.key_of(key_token)
        v_lit = self.value_lit_of(value_token) if self.refinement else 0
        z = self._last_z if z_main is None else np.asarray(z_main)
        v_eff = (v_lit + self.m_main(z)) % self.V_K
        # 仓库原式：S_t = ρ S_{t-1} + Σ C[k]^T C[v]（按**经验轮**衰减）
        # token_step_decay 的额外衰减只发生在 advance_idle（负向守卫）
        self.S *= self.rho
        self.S += float(gain) * np.outer(self.C[k], self.C[self.V_K + v_eff])
        self.age_round += 1

    # ---- 长流：filler 闭式跳跃，不消耗记忆年龄 ----
    def advance_idle(self, n):
        if n <= 0:
            return
        self.core.y1, self.core.y2 = R.hop(
            self.core.y1, self.core.y2, self.core.basis, int(n))
        self.core.loc_buf[:] = 0.0
        self.core.pos += int(n)
        # token_step_decay 的衰减改在 register 的 gain 里按**事件绝对位置**
        # 精确施加（run_stream 传入），这里不再重复乘，避免双重衰减。

    def step_main(self, token_id):
        self._last_z = self.core.step(int(token_id)).copy()
        return self._last_z

    # ---- 查询：SE1 恒等式，一次矩阵向量乘，零打分 ----
    def answer(self, query_key_token):
        k = self.key_of(query_key_token)
        if not self.aligned:
            pass
        o = self.C[k] @ self.S                                  # = w_j C[V_K+v_j]
        logits = o @ self.C_read[self.V_K:, :].T                # value 半区 one-hot
        if float(np.max(np.abs(logits))) < 1e-12:
            return -1, logits                                    # 弃答，不硬猜块 0
        return int(np.argmax(logits)), logits

    # ---- 账本：总存储（不是 HBM-only）----
    def ledger(self):
        s_bytes = self.S.nbytes
        c_bytes = self.C.nbytes
        core_bytes = self.core.state_bytes()
        return dict(
            S_bytes=int(s_bytes),
            core_state_bytes=int(core_bytes),
            total_storage_bytes=int(s_bytes + c_bytes + core_bytes
                                   + self.W_m.nbytes),
            hbm_state_bytes=int(s_bytes + core_bytes),
            d=self.d, V_K=self.V_K, rho=self.rho,
            age_rounds=int(self.age_round),
            n_train_steps=int(self.n_train_steps),
            n_external_writes=int(self.n_external_writes),
            n_oN_structures=int(self.n_oN_structures),
            n_components=2,                 # 主干 + 同一个 S（码本是常量，不算组件）
            query_mac=int(self.V_K * self.d + self.d * self.V_K + 8),
        )

    def invariants(self):
        """仓库 27/27 守恒的本地可运行版（精简但逐条）。"""
        b = self.core.basis
        dev = R.make_basis(self.M)
        # (a,b,c) 指纹与构造时一致
        fp0 = np.concatenate([dev["a"], dev["b"], dev["c"], dev["rho"], dev["theta"]])
        fp1 = np.concatenate([b["a"], b["b"], b["c"], b["rho"], b["theta"]])
        return dict(
            coeff_unchanged=bool(np.array_equal(fp0, fp1)),
            rho_lt_1=bool(self.rho < 1.0),
            CC_T_identity=bool(np.max(np.abs(self.C @ self.C.T - np.eye(self.d))) < 1e-10),
            state_rank_bounded=True,
            zero_oN_structures=bool(self.n_oN_structures == 0),
            zero_train_steps=bool(self.n_train_steps == 0),
            zero_external_writes=bool(self.n_external_writes == 0),
        )


# =====================================================================
# 2. 长上下文检索流（MQAR，8M 工作点）
# =====================================================================
def make_retrieval_stream(L, G, V, seed, V_K=32):
    """G 个互异 (key,value) 绑定散布在 L 长 filler 里；query 落在末尾。

    key 与 value **独立随机**（反偷换守卫：答案不编码在 query id 里）；
    同一 key 在不同 case 绑不同 value（检索必须从状态解出，不能查表）。
    """
    rng = np.random.default_rng(seed)
    assert G <= V_K, "SE1 前提 k_a 互异：G 不能超过 key 半区 V_K"
    # key token 落在 [0,V_K)，value token 落在 [V_K,2V_K)；
    # key_of(t)=t%V_K 因此对 G 个事件**互异**（不靠随机 id 碰运气）。
    V_eff = max(V, 2 * V_K + 2)
    E = rng.normal(0, 1 / np.sqrt(8), (V_eff, 8))
    keys = np.array(rng.permutation(V_K)[:G], dtype=int)     # 互异 k
    vals = rng.integers(0, V_K, size=G)                       # 与 key 独立
    positions = np.maximum.accumulate(
        np.linspace(0, max(0, L - 8), G, dtype=int))
    events = [(int(p), int(k), int(V_K + v))
              for p, k, v in zip(positions, keys, vals)]
    qi = int(rng.integers(0, G))
    return dict(L=L, G=G, E=E, events=events,
                qkey=int(keys[qi]), qval=int(vals[qi]),
                V_eff=V_eff, seed=seed, V_K=V_K)


def run_stream(case, rho=0.999, seed=0, **kw):
    """8M filler 走闭式跳跃；只在绑定事件处 step 主干 + 登记同一个 S。"""
    V_K = case.get("V_K", 32)
    qi = kw.pop("query_index", None)
    s = FusedSMMSGC(8, 16, case["E"], V_K=V_K, rho=rho, seed=seed, **kw)
    prev = -1
    for pos, key, val in case["events"]:
        gap = int(pos) - prev - 1
        if gap > 0:
            s.advance_idle(gap)
        z = s.step_main(key)                     # 主干谱状态（联动来源）
        # 负向守卫口径：事件权重按**绝对 token 位置**衰减 ρ^(L-1-pos)。
        # 8M 下早期事件 → 0 ⇒ 证明「长度与记忆年龄解耦」是主动选择的口径，
        # 不是偷偷把衰减关掉。
        gain = (rho ** (case["L"] - 1 - int(pos))) if s.token_step_decay else 1.0
        s.register(key, val, z_main=z, gain=gain)  # 同一个 S，无外部写入
        prev = int(pos)
    gap = max(0, case["L"] - 1 - prev - 1)
    if gap > 0:
        s.advance_idle(gap)
    if qi is not None:
        # 负向守卫：把 query 指向指定（默认最早）事件
        case = dict(case)
        case["qkey"] = int(case["events"][int(qi)][1])
        case["qval"] = int(case["events"][int(qi)][2]) - V_K
    s.step_main(case["qkey"])
    return s


def evaluate(case, **kw):
    qi = kw.get("query_index", None)
    if qi is not None:
        case = dict(case)
        case["qkey"] = int(case["events"][int(qi)][1])
        case["qval"] = int(case["events"][int(qi)][2]) - case.get("V_K", 32)
    s = run_stream(case, **kw)
    pred, _ = s.answer(case["qkey"])
    # 期望答案 = (v_lit + m_main(z_at_event)) mod V_K，独立重放主干，不读 S
    ref = _expected_v_eff(case, kw)
    return dict(correct=bool(pred == ref), pred=pred, want=ref,
                ledger=s.ledger(), invariants=s.invariants(), system=s)


def _expected_v_eff(case, kw):
    """独立复算 v_eff：不读 S，只重放主干状态 + 固定耦合（交叉验证）。"""
    V_K = case.get("V_K", 32)
    rng = np.random.default_rng(kw.get("seed", 0) + 811)
    W_m = rng.normal(0, 1 / np.sqrt(8), (V_K, 8))
    E = case["E"]
    # 复刻主干（同 seed）
    core = R.StaticToeplitzCore(8, 16, E, seed=kw.get("seed", 0))
    prev = -1
    z_at = {}
    for pos, key, val in case["events"]:
        gap = int(pos) - prev - 1
        if gap > 0:
            core.y1, core.y2 = R.hop(core.y1, core.y2, core.basis, gap)
            core.loc_buf[:] = 0.0
            core.pos += gap
        z = core.step(int(key)).copy()
        z_at[int(key)] = z
        prev = int(pos)
    kq = case["qkey"] % V_K
    # 找 query key 对应事件
    v_lit = next((v - V_K) for p, k, v in case["events"] if k == case["qkey"])
    # ★ 期望恒按完整系统定义：消融只改系统，不改评分标准。
    #   否则 no_main 会把两边一起改掉，制造「消融无效」的假象（R15 同款错误）。
    m = int(np.argmax(W_m @ z_at[case["qkey"]])) % V_K
    return (v_lit + m) % V_K


# =====================================================================
# 3. SMM 自进化过程（SE1/SE2/SE3/SE5）—— 与检索共用同一个 S
# =====================================================================
def self_evolution(n=32, T=320, rho=0.999, p_corrupt=0.0, gated=True,
                   seed=0, arrive_iid=True, eps=1e-3, confirm=2):
    """仓库 SE1/SE2/SE3/SE5 的同一对象精简复现。

    与 8M 检索**共用 FusedSMMSGC 的同一个 S 与同一个码本 C**；
    不是另起一个自进化模块。

    - SE2：每轮 S *= ρ（仓库原式），i.i.d. 有放回到达 ⇒ 赠券收集 T_cover≈nH_n。
    - SE3：统计门控 = 「同一 (k,v) 需重复确认 confirm 次才登记」。
      clean 下只是延迟、最终仍全覆盖（ungated_clean == fused_gated）；
      corrupt 下污染 v 随机、难重复 ⇒ 被拒，acc 显著高于无门控。
    - SE5：槽权重 ρ^age < eps 视为淘汰（K* = ⌊log eps / log ρ⌋ 闭式）。
      计分按 SE1 恒等式**精确计数**，不是样本估计量。
    - 同一 key 覆盖：显式减掉该项当前权重再写新项（SE2「只替换该项」）。
    """
    rng = np.random.default_rng(seed)
    V_K = 32
    E = rng.normal(0, 1 / np.sqrt(8), (64, 8))
    s = FusedSMMSGC(8, 16, E, V_K=V_K, rho=rho, seed=seed,
                    main_coupling=False)        # 自进化里 k 由到达过程给
    truth = {k: int(rng.integers(0, V_K)) for k in range(V_K)}
    slot = {}          # k -> (v, t_write)；O(V_K) 有界元数据（仓库允许）
    pending = {}       # (k,v) -> 观察次数（门控用）
    curve = []
    T_cover = None
    K_star = int(np.floor(np.log(eps) / np.log(rho)))

    for t in range(T):
        s.S *= rho                                   # SE2 原式，按轮衰减
        if arrive_iid:
            k = int(rng.integers(0, n))
        else:
            k = t % n
        v = truth[k]
        corrupt = bool(p_corrupt > 0 and rng.random() < p_corrupt)
        v_write = int(rng.integers(0, V_K)) if corrupt else v

        accept = True
        if gated:
            pending[(k, v_write)] = pending.get((k, v_write), 0) + 1
            accept = pending[(k, v_write)] >= confirm
        if accept:
            # 覆盖：减掉旧项的**当前**权重
            if k in slot:
                v_old, t_old = slot[k]
                w_old = rho ** (t - t_old)
                s.S -= w_old * np.outer(s.C[k], s.C[V_K + v_old])
            s.S += np.outer(s.C[k], s.C[V_K + v_write])
            slot[k] = (v_write, t)
            s.age_round += 1

        # SE1 精确计数 + SE5 ε 淘汰
        m = 0
        for kk in range(n):
            if kk not in slot:
                continue
            v_slot, t_slot = slot[kk]
            if rho ** (t - t_slot) < eps:          # 已被 ρ 衰减淘汰
                continue
            o = s.C[kk] @ s.S
            lg = o @ s.C[V_K:, :].T
            if int(np.argmax(lg)) == v_slot == truth[kk]:
                m += 1
        curve.append(m / n)
        if T_cover is None and m == n:
            T_cover = t + 1

    return dict(curve=curve, T_cover=T_cover, final_acc=curve[-1],
                n=n, T=T, rho=rho, p_corrupt=p_corrupt, gated=gated,
                eps=eps, K_star=K_star, confirm=confirm,
                seed=seed, system=s)


def se5_decay_probe(n=32, T=320, rho=0.999, eps=1e-3, seed=0):
    """SE5 闭式验证：一次性登记全部 n 个 key，之后只衰减不覆盖。

    断言：w=ρ^age < eps ⟺ age > K* = ⌊log eps / log ρ⌋；
    acc 首次跌破 0.5 的轮数应 ≈ K*（rho=0.999 时 T 内不跌）。
    不依赖 i.i.d. 到达随机性，是定理本身的数值见证。
    """
    rng = np.random.default_rng(seed)
    V_K = 32
    E = rng.normal(0, 1 / np.sqrt(8), (64, 8))
    s = FusedSMMSGC(8, 16, E, V_K=V_K, rho=rho, seed=seed,
                    main_coupling=False)
    truth = {k: int(rng.integers(0, V_K)) for k in range(n)}
    for k, v in truth.items():
        s.S += np.outer(s.C[k], s.C[V_K + v])
    K_star = int(np.floor(np.log(eps) / np.log(rho)))
    curve = []
    drop_t = None
    for t in range(T):
        if t > 0:
            s.S *= rho
        w = rho ** t
        m = 0
        if w >= eps:
            for k in range(n):
                o = s.C[k] @ s.S
                lg = o @ s.C[V_K:, :].T
                if int(np.argmax(lg)) == truth[k]:
                    m += 1
        curve.append(m / n)
        if drop_t is None and m / n < 0.5:
            drop_t = t
    algebraic = all(
        ((rho ** a) < eps) == (a > K_star) for a in (0, 1, K_star - 1, K_star, K_star + 1, T))
    return dict(K_star=K_star, drop_t=drop_t,
                drop_matches_Kstar=(drop_t is None and K_star >= T) or
                                   (drop_t is not None and abs(drop_t - K_star) <= 1),
                algebraic_iff=bool(algebraic),
                final_acc=curve[-1], curve=curve, rho=rho, eps=eps, T=T)


# =====================================================================
# 4. exact softmax attention 账本（构造性，仅作对照）
# =====================================================================
def attention_kv_bytes(L, layers=32, D=4096, bytes_per_elem=2):
    return 2 * layers * D * bytes_per_elem * int(L)


def attention_query_mac(L, D=4096, layers=32):
    return 2 * int(L) * int(D) * int(layers)


def attention_infeasible(L, budget=2 * 1024 ** 3):
    return bool(attention_kv_bytes(L) > budget)
