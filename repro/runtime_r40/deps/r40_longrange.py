# -*- coding: utf-8 -*-
"""
R40 · 把 R39 的「负结果」放到**条件边界**上重验

R39 在 240KB 莎士比亚字符级语料上得到：单一冻结尺度 make_basis(16,1)
是最优，层间尺度分工 / 权重绑定都掉点，分桶诊断显示长尺度在远桶也不优。
R39 自己留的开放项就是：
    「尺度分工是否在长程依赖语料上转为正收益」
    「更大语料下 decay_max=1 是否仍最优」

R40 构造一个**完全确定性、无标签泄露、可解析计算 chance 的长程任务**：
    一个 trial = [payload(B)] + [filler(G)] + [payload(B)]
    K = B + G  = 精确延迟步数
    评估只在「第二次 payload」的 B 个预测位置上取 bpc。
    payload 取自字符表前半 [0,V/2)，filler 取自后半 [V/2,V)
    ⇒ echo 目标只可能在前半，且 filler 绝不含它，无内容歧义；
      但「具体是 payload 的哪一个」必须靠 K 步前的精确信息。

这同时是用户最初诉求「长上下文检索」的一个 LM 主干版代理：
不是显式 query，而是 next-token 预测里的精确长程召回。

⚠️ 三处主动诚实：
  1. 这是**合成确定性周期任务**，不是自然语料、不是 RULER/Needle；
     attention 的内容寻址在这里未必占优（query 与 key 无内容关联），
     静态谱核的周期性基反而可能占优。结论不外推。
  2. payload/filler 分半使 echo 位置 chance = log2(V/2)，不是 log2(V)。
  3. 窗口长度随 K 变（T=2B+G+1），MAC 与状态按各自 L 单独记账；
     O(1) 状态断言恰恰在多个 L 上验。

模型接口沿用 R38/R39：forward(ids)->{p,y,bpc}、backward(f)、keys/get/set。
训练步数/lr/优化器与 R38 同口径；只在 tune 选超参，独立 test 报。
"""
from __future__ import annotations
import math
import numpy as np
import r22_learned_gain as X22

LN2 = math.log(2.0)


# ---------------------------------------------------------------- 任务
class DelayedCopyTask:
    def __init__(self, V=58, B=8, gap=8, seed=20261129):
        self.V, self.B, self.gap = V, B, gap
        self.K = B + gap
        # ids = [payload(B)] + [filler(G)] + [payload(B)]，长度 2B+G；
        # y = ids[1:] 长度 L = 2B+G-1；最后一个 echo 目标恰落在 y[-1]。
        self.T = 2 * B + gap               # ids 长度
        self.L = self.T - 1                # logits[:-1] / y 的长度
        self.half = V // 2
        assert self.half >= 4 and V - self.half >= 4
        assert gap >= 1
        # echo 位置：第二 payload 的第 i 个 token 位于 ids[B+gap+i]，
        # 预测它的 logit 索引 t = B+gap+i-1，i=0..B-1
        self.echo_t = np.arange(B + gap - 1, B + gap - 1 + B)
        self.mask = np.zeros(self.L, dtype=bool)
        self.mask[self.echo_t] = True
        self.chance = math.log2(float(self.half))

    def sample(self, rng):
        B, G, V, h = self.B, self.gap, self.V, self.half
        pay = rng.integers(0, h, size=B)
        fil = rng.integers(h, V, size=G)
        ids = np.concatenate([pay, fil, pay]).astype(np.int64)
        assert len(ids) == self.T
        # 无泄露守卫：echo 目标必须等于 K 步前的 payload，且 filler 不含它
        for i, t in enumerate(self.echo_t):
            assert int(ids[t + 1]) == int(pay[i])
            assert int(ids[t + 1]) < h
            assert int(ids[B + G + i]) == int(pay[i])
        return ids

    def windows(self, sd, n, tag=7700):
        rng = np.random.default_rng(sd + tag)
        return [self.sample(rng) for _ in range(n)]

    def echo_bpc(self, f):
        p, y = f["p"], f["y"]
        idx = self.echo_t
        return float(-np.mean(np.log(p[idx, y[idx]] + 1e-12)) / LN2)

    def eval(self, model, sd, nwin=24, tag=4242):
        ws = self.windows(sd, nwin, tag)
        e, a = [], []
        for w in ws:
            f = model.forward(w)
            e.append(self.echo_bpc(f)); a.append(f["bpc"])
        return dict(echo_bpc=float(np.mean(e)), full_bpc=float(np.mean(a)),
                    n=nwin)


# ---------------------------------------------------------------- 训练
def _echo_only_forward(f, task):
    """把非 echo 位置伪装成「已正确预测」，使 backward 对它们零梯度。

    ★ 关键修正（留档）：首版用全序列 bpc 训练，但只在 echo 位置评估。
      两臂都在优化 filler 统计，echo 位置靠猜 ⇒ 出现「SGC 赢 attention」
      其实是「attention 更差」，且多数配置连 chance 都不如。
      这是 R22 的「目标函数错配」同款坑。echo_only=True 让两臂**都**
      针对任务本身优化，才是公平对照。不改任何模型类，逐位无侵入。
    """
    p = f["p"].copy()
    ne = np.where(~task.mask)[0]
    p[ne, :] = 0.0
    p[ne, f["y"][ne]] = 1.0
    out = dict(f); out["p"] = p
    return out


def train_on_task(cls, task, sd, lr, steps, echo_only=True, **kw):
    m = cls(task.V, seed=sd, **kw)
    ks = m.keys()
    opt = X22.Adam([m.get(k).shape for k in ks], lr=lr)
    ws = task.windows(sd, steps, tag=9900)
    curve = []
    for i, w in enumerate(ws):
        f = m.forward(w)
        gf = _echo_only_forward(f, task) if echo_only else f
        g = m.backward(gf)
        new = opt.step([m.get(k) for k in ks], [g[k] for k in ks])
        for k, v in zip(ks, new): m.set(k, v)
        if i in (0, steps // 2 - 1, steps - 1):
            curve.append(task.echo_bpc(f))
    return m, curve


def paired_echo(task, cls_s, cls_a, sd, lr, steps, kw_s, kw_a,
                echo_only=True):
    """同一批窗口顺序（同 sd/tag）训练两臂；只在独立 test 报。

    ★ chance 守卫：echo 位置 chance = log2(V/2)。任何一臂若
      echo_bpc ≥ chance，标 NOT_LEARNED；此时「Δ<0」不得解释为召回能力，
      只作为「对手更差」的相对事实，且整体判 INCONCLUSIVE。
    """
    ms, cs = train_on_task(cls_s, task, sd, lr, steps,
                           echo_only=echo_only, **kw_s)
    ma, ca = train_on_task(cls_a, task, sd, lr, steps,
                           echo_only=echo_only, **kw_a)
    es = task.eval(ms, sd, nwin=24, tag=4242)["echo_bpc"]
    ea = task.eval(ma, sd, nwin=24, tag=4242)["echo_bpc"]
    learned_s, learned_a = bool(es < task.chance - 0.05), \
        bool(ea < task.chance - 0.05)
    return dict(sgc=es, attn=ea, delta=es - ea,
                chance=task.chance,
                SGC_LEARNED=learned_s, ATTN_LEARNED=learned_a,
                NOT_LEARNED=bool(not (learned_s and learned_a)),
                curve_sgc=cs, curve_attn=ca,
                honest="echo_bpc ≥ chance 时 Δ<0 只是对手更差，"
                       "不构成召回能力证据")


# ---------------------------------------------------------------- 账本
def mac_ledger(L, M=16, H=32, V=58):
    """按各自 L 重算解析 MAC（SGC-2 线性 / attention 含 L²）。"""
    causal = L * (L + 1) // 2
    spec = int(5 * L * M * math.log2(M))
    per_sgc = spec + L * M * M + L * M * H + L * H * M
    sgc = 2 * per_sgc + L * M * V
    per_attn = (3 * L * M * M + 2 * causal * M
                + L * M * H + L * H * M)
    attn = 2 * per_attn + L * M * V
    return dict(L=L, sgc_per_step=int(sgc), attn_per_step=int(attn),
                ratio=float(attn / sgc), causal_pairs=int(causal),
                note="解析 MAC，非硬件 cycle；状态 1024 B 与 L 无关")


# ---------------------------------------------------------------- 解析
def theorem_J(K, eps=0.5, M=16):
    """定理 J（必要不充分下界，解析可证）。

    仓库 `make_basis(M, decay_max=d)` 生成 λ_j ∈ [1, d]（对数均匀），
    ρ_j = exp(-1/λ_j)，故 ρ_max = exp(-1/d)。
    第 j 通道静态核在延迟 K 处的冲激响应幅度 ∝ ρ_j^K
    （K[τ]=ρ^τ sin((τ+1)θ)，包络 ρ^τ）。
    要求「K 步前的信息相对幅度 ≥ ε」⇒ exp(-K/d) ≥ ε
    ⇒ **d ≥ K / |ln ε|**。ε=1/2 ⇒ d ≥ K/ln2 ≈ 1.4427·K。

    ⚠️ 这是**必要**条件：幅度够不代表能从 O(1) 状态里线性解出
       任意 K 步历史（见 information_bound）。实测所需 d 远大于它。
    """
    import rdr_core as R
    d_req = K / abs(math.log(eps))
    rows = []
    for d in (1.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 4096.0):
        rho = np.asarray(R.make_basis(M, decay_max=d)["rho"])
        amp = float(np.mean(rho ** K))
        noise = float(np.mean((1.0 - rho ** K) / (1.0 - rho + 1e-15)))
        rows.append(dict(d=d, rho_max=float(rho.max()),
                         amp_at_K=amp, filler_accum=noise,
                         snr=float(amp / (noise + 1e-12)),
                         satisfies_necessary_bound=bool(
                             rho.max() ** K >= eps)))
    return dict(K=K, eps=eps, d_necessary=d_req,
                d_necessary_half=K / math.log(2.0),
                rows=rows,
                closed_form="d >= K / |ln eps|  (eps=1/2 => 1.4427 K)",
                necessary_not_sufficient=True)


def information_bound(K, V=58, M=16, state_reals=None):
    """信息论下界（解析）：O(1) 状态不能精确召回任意 K 步历史。

    状态 = L 层 × 2M 复数 = 32·L 个实数；本架构 L=2 ⇒ 64 个实数。
    要无损区分「K 步前 payload 的 B 个 token」，需区分
    (V/2)^B 种可能 ⇒ 至少 B·log2(V/2) bits。
    fp64 下 64 个实数最多 64·64 = 4096 bits，看似够；
    但**静态 Toeplitz 是线性时不变**映射，Y[t] 是历史的一个
    固定线性泛函，秩 ≤ 状态实数维 = 64；
    当 B·log2(V/2) > 64 时不可能单射。
    取 B=8, V/2=29 ⇒ 8·log2(29) ≈ 38.9 bits < 64 ⇒ 秩不排除；
    故这里**不能**用维数直接判否，必须靠实测 EXACT_RECALL。
    ⇒ 诚实结论：本下界给出的是「可能存在线性不可分」，
      不是「已证不可能」。精确否定由构造性扫描的
      EXACT_RECALL=False（全部配置）经验给出，并标为
      EMPIRICAL_NOT_PROVEN，不冒充定理。
    """
    B = 8
    bits_needed = B * math.log2(V / 2)
    state_reals = 2 * 2 * M if state_reals is None else state_reals
    return dict(K=K, B=B, V_half=V // 2,
                bits_needed=float(bits_needed),
                state_reals=state_reals,
                rank_upper_bound=state_reals,
                dimension_alone_does_not_refute=bool(
                    bits_needed <= state_reals),
                EXACT_RECALL_THEOREM=False,
                honest="维数下界不足以证否；精确否定来自构造性扫描"
                       "全部配置 acc<<0.90，标 EMPIRICAL_NOT_PROVEN，"
                       "不冒充定理；R14/香农边界仍是最硬的依据")


def frozen_basis_scan_values():
    """仓库 make_basis 在若干 decay_max 下的记忆尺度，供解释用。"""
    import rdr_core as R
    out = {}
    for d in (1.0, 2.0, 4.0, 8.0, 16.0, 64.0, 256.0, 4096.0):
        rho = np.asarray(R.make_basis(16, decay_max=d)["rho"])
        out[d] = dict(rho_min=float(rho.min()), rho_max=float(rho.max()),
                      mean_memory=float(np.mean(1.0 / (1.0 - rho))),
                      half_life_at_max=float(
                          math.log(0.5) / math.log(rho.max())
                          if rho.max() < 1 else float("inf")))
    return out


def constructive_scan(K, d, n_train=400, n_test=200, lam=1e-3,
                      seed=20261129, V=58, B=8, M=16):
    """闭式 ridge 读出（无 Adam / 无优化崩坏 / 完全确定性）。

    冻结 E、冻结 basis；只解一个 (M×M) 线性系统。
    Y[t] 是**因果**谱状态（只看 ≤t 输入），从它预测 ids[t+1]。
    acc 与 chance=1/(V/2) 比较；EXACT_RECALL 要求 acc ≥ 0.90。
    """
    import rdr_core as R
    task = DelayedCopyTask(V=V, B=B, gap=K - B, seed=seed)
    basis = R.make_basis(M, decay_max=d)
    rng = np.random.default_rng(seed + 31)
    E = rng.normal(0, 1.0 / math.sqrt(M), (V, M))

    def collect(n, tag):
        rng2 = np.random.default_rng(seed + tag)
        A, Tgt = [], []
        for _ in range(n):
            ids = task.sample(rng2)
            Y = np.asarray(X22.spec_apply(E[ids], basis), np.float64)
            for t in task.echo_t:
                A.append(Y[t])
                oh = np.zeros(task.half); oh[int(ids[t + 1])] = 1.0
                Tgt.append(oh)
        return np.asarray(A), np.asarray(Tgt)

    A, Tgt = collect(n_train, 101)
    At, Tt = collect(n_test, 202)
    W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]),
                        A.T @ Tgt)
    pred = At @ W
    correct = pred.argmax(1) == Tt.argmax(1)
    acc = float(np.mean(correct))
    chance = 1.0 / task.half
    # 单侧二项：H0 = chance（正态近似，n 大）
    n = len(correct)
    z = float((acc - chance) / math.sqrt(
        chance * (1 - chance) / n + 1e-15))
    rho = np.asarray(basis["rho"])
    snr = float(np.mean(rho ** K) /
                (np.mean((1 - rho ** K) / (1 - rho + 1e-15)) + 1e-12))
    return dict(K=int(K), d=float(d), acc=acc, chance=float(chance),
                z_vs_chance=z,
                ABOVE_CHANCE=bool(acc > chance + 0.02),
                EXACT_RECALL=bool(acc >= 0.90),
                rho_max=float(rho.max()), snr=snr,
                n_test_echo=n, half=task.half,
                causal_state_only=True,
                closed_form_readout=True)
