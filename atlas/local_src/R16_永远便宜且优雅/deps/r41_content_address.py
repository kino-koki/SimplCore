# -*- coding: utf-8 -*-
"""
R41 · 正式互补：把「何时检索 / 检索什么 / 何时弃答」做成三个不重叠的契约

R40 结论：LM 主干（O(1) 静态谱状态）原生做不到精确长程召回，
唯一可达路径是系统层按需通道。R35 的 `OnDemandCHM` 只是
「query_key is not None → 返回一个 GF(2) bit」，并明确写了
「不是自动学习的检索门」「AUC=1.0 不等于学会了何时检索」。

R41 补齐三层，且**不进 LM 前向、零新算子、零新增常驻状态**：

  SGC 主干   : 不变。O(1) 热状态，负责 LM 预测；通道开关前后 bpc 逐位相同
  触发门     : 只读输入侧严格因果特征 + 冷存查询元数据 → 1 个可学 logit
              （5 参数），负责「何时检索」。零 LM MAC / 零常驻状态 / 不看 y_t
  冷存通道   : host 侧 O(N) 精确 key→value，O(1) HBM 热指针
              负责「检索什么」。带噪 query 最近邻 + **歧义必弃答**
  弃答契约   : 无请求 / 无候选 / 多义 → −1，绝不猜

★ 定理 L（构造性零误答）：写入块一律以 WR 引导，请求块永不被注册为 kv；
  生成时约束带噪 q 不等于**任何**已注册 key ⇒ 最优相似度必为 1，
  且所有 sim=1 候选中必含真 key。只在「sim=best 候选的 value 集合
  恰好一个」时返回，该值必等于真 value；否则弃答。
  ⇒ 凡在真请求上返回非 −1，答案必正确，FALSE_ANSWER_RATE 结构性恒 0。
  （不是经验结果，是生成约束 + 查找规则推出的。）

任务（CAR，非确定性延迟复制）：
  阶段一写入 N 个 [WR,k0,k1,v]（KEY×KEY→VAL），穿插 filler；
  阶段二发请求：真请求 [REQ0,REQ1,q0,q1,v]，q 是某 key 的**带噪**版本
  （只替换 1 个 token），目标输出对应 v；假标记是同样的 (REQ0,REQ1)
  但 q 与所有 key 低相似 ⇒ 真实假阳性来源。

★ 三道预先声明守卫（防 R31/R40 同款假胜）：
  G1 触发标签来自**输入流结构**（生成时即定），不是「答案是否在历史里」，
     也不是 y_t；真/假请求的 y_t 分布不可区分
  G2 改 ids[t+1] 不得改变任何触发特征 / 冷存内容 / 检索决策（dev 0.0）
  G3 主指标在**全体请求**上算，含弃答/错答按错；阈值只在 tune 定、test 报

不宣称通用质量超越 / SOTA / 首创。R14/R26 全轴否证不翻案。
"""
from __future__ import annotations
import math
from collections import defaultdict
import numpy as np

LN2 = math.log(2.0)

# 字符表 V=60：WR 专用写标记，REQ0/REQ1 请求模式，KEY/VAL 内容区
WR = 58
REQ0, REQ1 = 0, 1
KEY_LO, KEY_HI = 1, 29     # [1,29)  28 个（REQ1=1 亦在此区）
VAL_LO, VAL_HI = 29, 58    # [29,58) 29 个
V_TOTAL = 60
ABSTAIN = -1
CHANCE_VAL = 1.0 / (VAL_HI - VAL_LO)


# ---------------------------------------------------------------- 任务
class CARTask:
    """内容寻址检索流：**先写 kv、再发请求**，保证严格因果可检索。"""

    def __init__(self, L=256, n_pairs=6, n_true=3, n_false=3,
                 noise_pairs=0, separable_support=False, seed=20261129):
        self.L = L
        self.n_pairs, self.n_true, self.n_false = n_pairs, n_true, n_false
        self.noise_pairs = noise_pairs
        self.separable_support = bool(separable_support)
        self.seed = seed
        self.V = V_TOTAL
        self.chance_val = CHANCE_VAL
        self.n_total_pairs = n_pairs + noise_pairs
        assert n_true <= n_pairs, "真请求必须指向已写入的 kv 对"
        assert L >= 5 * (self.n_total_pairs + n_true + n_false) + 16

    @staticmethod
    def _key(rng):
        return (int(rng.integers(KEY_LO, KEY_HI)),
                int(rng.integers(KEY_LO, KEY_HI)))

    @staticmethod
    def _val(rng):
        return int(rng.integers(VAL_LO, VAL_HI))

    def sample(self, rng):
        """返回 (ids[L+1], events[L+1])；events 是**生成时**的结构标签。

        ★ ids[t+1] 对真请求恰好就是 target，由「不裁剪任何 block」保证。
        ★ 带噪 q 生成时约束：不等于任何已注册 key（定理 L 的前提）。
        """
        keys = [self._key(rng) for _ in range(self.n_total_pairs)]
        vals = [self._val(rng) for _ in range(self.n_total_pairs)]
        key_set = set(keys)
        true_slots = list(rng.permutation(self.n_pairs)[:self.n_true])

        write_blocks = [("pair", [WR, k[0], k[1], v])
                        for k, v in zip(keys, vals)]

        req_blocks = []
        for slot in true_slots:
            k = keys[slot]
            for _ in range(64):                     # 定理 L 前提：q ≠ 任何 key
                if rng.random() < 0.5:
                    q0 = int(rng.integers(KEY_LO, KEY_HI))
                    while q0 == k[0]:
                        q0 = int(rng.integers(KEY_LO, KEY_HI))
                    q = (q0, k[1])
                else:
                    q1 = int(rng.integers(KEY_LO, KEY_HI))
                    while q1 == k[1]:
                        q1 = int(rng.integers(KEY_LO, KEY_HI))
                    q = (k[0], q1)
                if q not in key_set:
                    break
            req_blocks.append(("true", [REQ0, REQ1, q[0], q[1], vals[slot]]))
        for _ in range(self.n_false):
            if self.separable_support:
                # 可分辨支持：q 与所有 key 的对应位都不相等 ⇒ sim=0
                used0 = {k[0] for k in keys}; used1 = {k[1] for k in keys}
                p0 = [x for x in range(KEY_LO, KEY_HI) if x not in used0]
                p1 = [x for x in range(KEY_LO, KEY_HI) if x not in used1]
                q = (int(p0[int(rng.integers(0, len(p0)))]),
                     int(p1[int(rng.integers(0, len(p1)))]))
            else:
                q = self._key(rng)                  # 自然分布：可能偶然 sim=1
            req_blocks.append(("false", [REQ0, REQ1, q[0], q[1],
                                         self._val(rng)]))
        rng.shuffle(req_blocks)

        all_blocks = write_blocks + req_blocks
        base = sum(len(seq) for _, seq in all_blocks)
        budget = max(0, self.L + 1 - base)
        cuts = sorted(int(x) for x in rng.integers(
            0, budget + 1, size=len(all_blocks) + 1)) if budget > 0 \
            else [0] * (len(all_blocks) + 1)
        cuts[0], cuts[-1] = 0, budget
        gaps = [cuts[i + 1] - cuts[i] for i in range(len(all_blocks))]

        ids, events = [], []
        for (kind, seq), gap in zip(all_blocks, gaps):
            for j, a in enumerate(seq):
                ev = dict(kind=kind, truth_trigger=False, target=None,
                          pos_in_block=j, block_len=len(seq))
                if kind in ("true", "false") and j == 3:
                    ev["truth_trigger"] = (kind == "true")
                    ev["target"] = int(seq[4])
                ids.append(int(a)); events.append(ev)
            for _ in range(gap):
                ids.append(int(rng.integers(VAL_LO, VAL_HI)))
                events.append(dict(kind="filler", truth_trigger=False,
                                   target=None, pos_in_block=-1,
                                   block_len=-1))
        while len(ids) < self.L + 1:
            ids.append(int(rng.integers(VAL_LO, VAL_HI)))
            events.append(dict(kind="filler", truth_trigger=False,
                               target=None, pos_in_block=-1, block_len=-1))
        assert len(ids) == self.L + 1 == len(events)
        return np.asarray(ids, np.int64), events

    def windows(self, sd, n, tag=8800):
        rng = np.random.default_rng(sd + tag)
        return [self.sample(rng) for _ in range(n)]

    def decision_points(self, events):
        """所有 q1 位置（仅真请求 / 假标记）。

        ★ DEPRECATED_DECISION_POINTS_BUG：初版只筛 pos_in_block==3，
          把写入块 [WR,k0,k1,v] 的 value 位置（j=3）也当成了决策点，
          虚增假阴性分母。修为显式限定 kind ∈ {true,false}。
        """
        return [t for t, e in enumerate(events)
                if e["kind"] in ("true", "false")
                and e["pos_in_block"] == 3 and t >= 3 and t + 1 < self.L + 1]


# ---------------------------------------------------------------- 冷存
class ColdStore:
    """host 侧 O(N) 精确 key→value；O(1) HBM 热指针。

    ★ 只认 WR 引导的四元组 ⇒ 请求块 [REQ0,REQ1,q0,q1,v] 永不被误注册。
    严格因果：register_until(ids, t) 只扫描 ids[:t+1]。
    """

    def __init__(self):
        self.table = defaultdict(set)
        self.n_pairs = 0

    def register_until(self, ids, upto):
        self.table.clear(); self.n_pairs = 0
        upto = min(int(upto), len(ids) - 1)
        for t in range(3, upto + 1):
            if int(ids[t - 3]) != WR:
                continue
            a, b, c = int(ids[t - 2]), int(ids[t - 1]), int(ids[t])
            if KEY_LO <= a < KEY_HI and KEY_LO <= b < KEY_HI \
                    and VAL_LO <= c < VAL_HI:
                self.table[(a, b)].add(c)
                self.n_pairs += 1
        return self.n_pairs

    def lookup(self, q, force=False):
        """带噪 query 最近邻；**歧义/无候选必弃答，绝不猜**。

        force=True 仅用于 `no_abstain` 消融：去掉弃答契约后强行取第一个
        候选值（或随机猜），用来展示契约的价值，不作为正式配置。
        """
        q0, q1 = int(q[0]), int(q[1])
        best, hits = -1, []
        for k, vs in self.table.items():
            sim = int(k[0] == q0) + int(k[1] == q1)
            if sim > best:
                best, hits = sim, [(k, tuple(sorted(vs)))]
            elif sim == best:
                hits.append((k, tuple(sorted(vs))))
        if best <= 0 or not hits:
            if force:
                return int(np.random.default_rng(0).integers(VAL_LO, VAL_HI)), \
                    dict(best_sim=best, n_candidates=0, reason="FORCED_GUESS")
            return ABSTAIN, dict(best_sim=best, n_candidates=0,
                                 reason="NO_CANDIDATE")
        vals = set()
        for _, vs in hits:
            vals |= set(vs)
        if len(vals) != 1:
            if force:
                return int(next(iter(vals))), dict(
                    best_sim=best, n_candidates=len(hits),
                    n_values=len(vals), reason="FORCED_AMBIGUOUS")
            return ABSTAIN, dict(best_sim=best, n_candidates=len(hits),
                                 n_values=len(vals), reason="AMBIGUOUS")
        return int(next(iter(vals))), dict(
            best_sim=best, n_candidates=len(hits),
            n_values=1, reason="OK")

    def mac_ledger(self):
        return dict(lm_path_mac=0, lm_path_params=0,
                    lm_path_state_bytes=0,
                    hbm_hot_state_bytes=16,
                    host_cold_bytes=None,
                    query_cost="O(N) host scan, O(1) HBM",
                    note="冷存 O(N) host，不占 HBM；LM 前向零开销")


# ---------------------------------------------------------------- 触发特征
def trigger_features(ids, t, store):
    """★ 只读 ids[≤t] 与冷存查询元数据，**绝不读 ids[t+1] / y_t**。"""
    if t < 3:
        return np.zeros(4, np.float64)
    a, b, q0, q1 = (int(ids[t - 3]), int(ids[t - 2]),
                    int(ids[t - 1]), int(ids[t]))
    f1 = 1.0 if (a == REQ0 and b == REQ1) else 0.0
    best = 0
    for k in store.table:
        sim = int(k[0] == q0) + int(k[1] == q1)
        if sim > best:
            best = sim
    f2 = best / 2.0
    f3 = 1.0 if (KEY_LO <= q0 < KEY_HI and KEY_LO <= q1 < KEY_HI) else 0.0
    f4 = min(1.0, store.n_pairs / 32.0)
    return np.array([f1, f2, f3, f4], np.float64)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def fit_trigger(X, y, epochs=600, lr=0.25, l2=1e-3, seed=0):
    """系统层小 logistic（5 参数），全确定性；不进 LM 前向。"""
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.1, X.shape[1] + 1)
    Xb = np.concatenate([X, np.ones((len(X), 1))], axis=1)
    y = np.asarray(y, np.float64)
    for _ in range(epochs):
        p = sigmoid(Xb @ w)
        g = Xb.T @ (p - y) / max(len(y), 1) + l2 * np.r_[w[:-1], 0.0]
        w -= lr * g
    return w


def predict_trigger(w, x):
    return float(sigmoid(np.r_[x, 1.0] @ w))


def build_trigger_data(task, sd, n, tag):
    """训练/评估用特征矩阵。标签 = 生成时的输入结构标签，不读 y_t。"""
    X, y, meta = [], [], []
    for ids, ev in task.windows(sd, n, tag):
        store = ColdStore()
        pts = task.decision_points(ev)
        rng2 = np.random.default_rng(sd + tag + 99)
        cand = [t for t in range(3, len(ids) - 1)
                if ev[t]["pos_in_block"] < 0 and ev[t]["kind"] == "filler"]
        extra = list(rng2.choice(cand, size=min(len(pts), len(cand)),
                                 replace=False)) if cand else []
        for t in list(pts) + extra:
            store.register_until(ids, t)
            X.append(trigger_features(ids, t, store))
            y.append(1.0 if ev[t]["truth_trigger"] else 0.0)
            meta.append(dict(req=bool(ev[t]["pos_in_block"] == 3),
                             truth=bool(ev[t]["truth_trigger"])))
    return np.asarray(X), np.asarray(y), meta


# ---------------------------------------------------------------- 契约
class CARRuntime:
    """三契约合一：主干零干扰 / 按需触发 / 弃答。"""

    def __init__(self, task, w, threshold=0.5, force=False,
                 store_disabled=False):
        self.task, self.w, self.threshold = task, w, float(threshold)
        self.force = bool(force)
        self.store_disabled = bool(store_disabled)
        self.store = ColdStore()

    def decide(self, ids, t):
        """(pred_value, fired, abstained, feats, meta)，严格因果。"""
        self.store.register_until(ids, t)
        if self.store_disabled:               # 仅用于「去冷存」消融
            self.store.table.clear(); self.store.n_pairs = 0
        x = trigger_features(ids, t, self.store)
        score = predict_trigger(self.w, x)
        fired = bool(score >= self.threshold)
        if not fired:
            return ABSTAIN, False, True, x, dict(score=score, reason="NO_FIRE")
        q = (int(ids[t - 1]), int(ids[t]))
        v, meta = self.store.lookup(q, force=self.force)
        meta["score"] = score
        if v == ABSTAIN:
            return ABSTAIN, True, True, x, meta
        return v, True, False, x, meta


# ---------------------------------------------------------------- 守卫
def causal_and_leak_guards(task, w, n_probe=40):
    """G1/G2 可证断言 + y_t 分布不可区分检验。"""
    rng = np.random.default_rng(20261130)
    rt = CARRuntime(task, w)
    feat_dev, store_dev, out_dev = [], [], []
    y_true, y_false = [], []
    for _ in range(n_probe):
        ids, events = task.sample(rng)
        pts = task.decision_points(events)
        if not pts:
            continue
        for t in pts:
            (y_true if events[t]["truth_trigger"] else y_false).append(
                float(ids[t + 1]))
        t = int(pts[0])
        rt.store.register_until(ids, t)
        x1 = trigger_features(ids, t, rt.store)
        snap1 = sorted((k, tuple(sorted(v))) for k, v in
                       rt.store.table.items())
        v1, f1, a1, _, _ = rt.decide(ids, t)
        ids2 = ids.copy()
        ids2[t + 1] = int(rng.integers(VAL_LO, VAL_HI))
        rt.store.register_until(ids2, t)
        x2 = trigger_features(ids2, t, rt.store)
        snap2 = sorted((k, tuple(sorted(v))) for k, v in
                       rt.store.table.items())
        v2, f2, a2, _, _ = rt.decide(ids2, t)
        feat_dev.append(float(np.max(np.abs(x1 - x2))))
        store_dev.append(0.0 if snap1 == snap2 else 1.0)
        out_dev.append(0.0 if (v1, f1, a1) == (v2, f2, a2) else 1.0)
    mt, mf = float(np.mean(y_true)), float(np.mean(y_false))
    st, sf = float(np.std(y_true)), float(np.std(y_false))
    return dict(
        n_probes=len(feat_dev), n_true_positions=len(y_true),
        n_false_positions=len(y_false),
        max_feature_dev=float(max(feat_dev)) if feat_dev else None,
        store_changed_count=int(sum(store_dev)),
        decision_changed_count=int(sum(out_dev)),
        y_mean_true=mt, y_mean_false=mf, y_std_true=st, y_std_false=sf,
        G1_label_from_input_structure=True,
        G1_y_distribution_indistinguishable=bool(
            abs(mt - mf) < 3.0 and abs(st - sf) < 3.0),
        G2_change_y_t_no_effect=bool(feat_dev and max(feat_dev) == 0.0
                                      and sum(store_dev) == 0
                                      and sum(out_dev) == 0),
        all_pass=bool(feat_dev and max(feat_dev) == 0.0
                      and sum(store_dev) == 0 and sum(out_dev) == 0
                      and abs(mt - mf) < 3.0 and abs(st - sf) < 3.0))


# ---------------------------------------------------------------- 主干对照
def mainline_only_accuracy(task, sd, n_train=120, n_test=60,
                           lam=1e-3, M=16):
    """R40 constructive_scan 同款：冻结 E + 仓库 make_basis(16,1)
    + 闭式 ridge，从 **O(1) 谱状态** Y[t] 预测请求位置的 value。
    纯主干对照，无冷存/无触发门。完全确定性、无 Adam。
    """
    import r22_learned_gain as X22
    import rdr_core as R
    basis = R.make_basis(M, decay_max=1.0)
    rng = np.random.default_rng(sd + 31)
    E = rng.normal(0, 1.0 / math.sqrt(M), (task.V, M))

    def collect(n, tag):
        rng2 = np.random.default_rng(sd + tag)
        A, T = [], []
        for _ in range(n):
            ids, events = task.sample(rng2)
            Y = np.asarray(X22.spec_apply(E[ids], basis), np.float64)
            for t in task.decision_points(events):
                if not events[t]["truth_trigger"]:
                    continue
                A.append(Y[t])
                oh = np.zeros(VAL_HI - VAL_LO)
                oh[int(ids[t + 1]) - VAL_LO] = 1.0
                T.append(oh)
        return np.asarray(A), np.asarray(T)

    A, T = collect(n_train, 101)
    At, Tt = collect(n_test, 202)
    W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ T)
    pred = At @ W
    acc = float(np.mean(pred.argmax(1) == Tt.argmax(1)))
    return dict(acc=acc, chance=task.chance_val,
                above_chance=bool(acc > task.chance_val + 0.02),
                n_test=int(len(Tt)), closed_form=True,
                causal_state_only=True,
                honest="纯 O(1) 谱主干，无冷存/无触发门；"
                       "R40 已证此路径做不到精确长程召回")


def information_bound(n_pairs, M=16, layers=2):
    """解析量级：O(1) 主干状态为何装不下 N 个 kv 对。

    ⚠️ 口径修正：状态 = layers × 2M **复数** = 4·layers·M 个实数
       （R40 报告里写 64 是少乘了虚部，此处如实标 128）。
    ⚠️ 容量直觉，**不是不可行定理**；严格依据仍是 R14/香农。
    """
    nkey, nval = KEY_HI - KEY_LO, VAL_HI - VAL_LO
    bits_per_pair = math.log2(nkey * nkey * nval)
    state_reals = 4 * layers * M
    return dict(n_pairs=n_pairs, bits_needed=float(n_pairs * bits_per_pair),
                bits_per_pair=float(bits_per_pair),
                state_reals=state_reals,
                r40_reported_state_reals=64,
                R40_STATE_REALS_MISCALCULATED=True,
                conservative_bits_budget=float(state_reals),
                capacity_exceeded=bool(n_pairs * bits_per_pair > state_reals),
                critical_n_pairs=int(math.ceil(state_reals / bits_per_pair)),
                necessary_not_sufficient=True,
                honest="容量量级对照，不是不可行定理；R40 的 64 实数为口径"
                       "笔误（少乘虚部），此处修正为 128；严格依据仍是 "
                       "R14/香农，本轮不冒充定理")
