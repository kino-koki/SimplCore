# -*- coding: utf-8 -*-
"""
R31 · Copy-Axis Attribution & Exact Last-Occurrence Sidecar
==========================================================
用户第三个「继续」。R30 结论明确给了下一层：
  「F=800 的瓶颈不是 Θ 漂移，也不是步数——多给算力也赢不了。
    所以下一层不该继续在融合通道上叠东西，而应该：
    ① 拆开 F=800 的逐位置 loss，查 control 长跑到底靠长程依赖还是容量赢；
    ② 若确认是容量，得动主干；③ 或砍掉成本回到 R29 cbm_afi。」

★ 本轮做 ①，并顺带做一个**几乎零浮点算力**的最小干预（不是叠通道）。

  与用户给的 SimplCore README 既有判断呼应：
    「逐字精确指向是 O(1) 状态的结构性劣势（SGC 0.398 vs attention 1.000
     vs chance 0.125），信息论上限，不是调参问题；架构响应已落地：
     精确引用走 memory/sidecar.py 三层旁路，O(1) 状态定位为选择性寻址器。」
  R31 就是在**本地小语料上独立检验这条断言**：control 的优势是否集中在
  「当前目标 token 在因果历史里出现过」的 subset 上。

★ 诊断（先取证，不预设结论）
  对 F=800 档的两臂（control / cbm_afi，同 seed 同 held-out 窗）逐位置拆
  bpc，按三个**只看输入 w、与模型输出无关**的维度分桶：
    · pos   : t 的四分位 Q1..Q4            → 长程位置假设 H_POS
    · copy  : y_t 是否出现在 w[:t+1]       → 可复制假设 H_COPY
    · dist  : 上次出现距离 log 分桶         → 精确引用距离
    · freq  : y_t 在训练集 unigram 频次     → 容量/记忆假设 H_CAP
  预先声明**结构性判据**（符号逐 seed 一致，不拍幅度阈值，R28/R29 教训）：
    Δ_bucket = bpc(cbm_afi) − bpc(control)，正 = control 在该桶赢
    H_COPY := all_s( Δ_repeat[s] > Δ_novel[s] )
    H_POS  := all_s( Δ_Q4[s]   > Δ_Q1[s]   )
    H_CAP  := 两者皆不成立（各桶近似均匀）
  幅度只如实报告，不拿来凑 PASS。

★ 最小干预：Exact Last-Occurrence Sidecar（**换信号，不叠算力**）
  R29 的 fusion 输入是 X=[soft(K); u; qf]，qf 是 GF(2) 边界位
  （「当前 token 在边界集合里」），但**不是**「当前 token 在历史哪个位置」。
  R31 只把 qf 换成
      qf_eff[t] = qf[t] + w_occ · occ[t]
      occ[t]    = [ seen_t , onehot(log2 dist_t) 4 维 ]   (5 维，严格因果)
      w_occ ∈ R^5，**零初始化**
  ⇒ fusion 输入维度 d=K+2 完全不变，AFI ridge 原样复用；
    w_occ=0 ⇒ 初始化时 qf_eff≡qf ⇒ **logits 逐位等于 R29 cbm_afi**（可证）；
    之后由 β·dlog 端到端学（梯度链经 w_q，非零）。
  额外浮点 MAC 仅 L·5 = 640/步（occ 加权），
  last-occurrence 查表是 **O(L) 整数 host 操作，零浮点 MAC**，
  落在既有「O(1) HBM + O(N) host」冷存口径内，显式记账。
  ⇒ 不重演 R30「每步 405,462 MAC、步数掉到 1.90×」的成本反噬。

★ 严格判定（实测填，不预设）
  COPY_AXIS_CONFIRMED / SIDECAR_COPY_GAP_NARROWED / F800_SOLVED
  SIDECAR_INIT_BITWISE_EQUAL_R29 / ZERO_FLOAT_MAC_CLAIM = False（640 已记账）
  QUALITY_SUPERIORITY_PROVEN = False
  ALL_AXES_STRICT_DOMINATION = ILL_POSED
  SUPER_GENERAL_LLM_CLAIM = False / WORLD_FIRST_CLAIM = False
"""
from __future__ import annotations
import math, os
import numpy as np
import rdr_core as R
import r22_learned_gain as X22
import r23_runtime as X23
import r27_homology as X27
import r28_experiments as E28
import r29_cbm as X29
import r29_experiments as E29

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus.txt")
ROOT = os.path.dirname(HERE)
R29_PROTO = os.path.join(ROOT, "R29_协议结果.json")
LN2 = math.log(2.0)
SEEDS = (0, 1, 2)


# =====================================================================
# 1. 严格因果的 last-occurrence 特征（纯整数 O(L)）
# =====================================================================
def occurrence_features(w):
    """occ[t] = [seen_t, onehot(dist bucket)]，**严格因果、无标签泄露**。

    ★ R31 首跑作废项（DEPRECATED_LABEL_LEAK）：
      旧版查的是 `y_t = w[t+1]` 是否在历史里 ⇒ 直接偷看预测目标。
      实测：把 w[4] 从历史里有的 2 改成没有的 57，occ[3] 从
      [1,1,0,0,0] 变全 0；模型 w_occ_norm 飙到 ~6.5，
      val bpc 假降到 3.6039（赢 cbm_afi 0.216、赢 attention 0.191）。
      那不是可实现的推理特征，是 oracle。已作废。

    修后：occ[t] 只查**当前输入 token a_t = w[t]** 是否在 w[:t] 里，
    以及上次出现距离。logits[t] 预测 y_t = w[t+1]，
    所用特征只依赖 w[:t+1]，不含 y_t 或任何未来 token。
    """
    w = [int(x) for x in w]
    n = len(w)
    occ = np.zeros((n, 5), np.float64)
    last = {}
    for t in range(n):
        a = w[t]
        if a in last:
            d = t - last[a]
            occ[t, 0] = 1.0
            # log2 距离分桶：1-4 / 5-16 / 17-64 / >64
            b = 0 if d <= 4 else (1 if d <= 16 else (2 if d <= 64 else 3))
            occ[t, 1 + b] = 1.0
        last[a] = t
    return occ


DEPRECATED_LABEL_LEAK = dict(
    name="DEPRECATED_LABEL_LEAK",
    fake_val_bpc=3.6039,
    fake_win_over_cbm_afi=0.2161,
    fake_win_over_attention=0.1910,
    fake_w_occ_norm=[6.5388, 7.0384, 6.5956],
    probe="把 w[4] 从历史里出现的 2 改成未出现的 57，occ[3] 从 [1,1,0,0,0] 变全 0",
    why=("occ[t] 查的是预测目标 y_t=w[t+1] 是否在历史里，"
         "等于把 label 的一部分直接喂给模型；推理时不可获得。"
         "w_occ_norm ~6.5 证明模型全靠这个 oracle 信号。"),
    fix="occ[t] 改查当前输入 a_t=w[t] 是否在 w[:t] 里；加 LABEL_LEAK_FREE 守卫",
    status="VOID_NOT_COUNTED")


# =====================================================================
# 2. R31 运行时：只把 qf 换成 qf_eff（零初始化 w_occ）
# =====================================================================
class R31Runtime(X29.CBMRuntime):
    """继承 R29 CBM：砍掉 R30 的 O-AFI/STE 成本，回到 cbm_afi 最优配置，
    只加一个零初始化的 last-occurrence 标量投影。"""

    def __init__(self, V, D=8, M=16, H=8, K=4, seed=0):
        super().__init__(V, D=D, M=M, H=H, K=K, seed=seed)
        self.w_occ = np.zeros(5, np.float64)      # ★ 零初始化：不灌随机噪声
        self.occ_mac_per_step = None

    def features(self, ids, switches=None):
        sw = dict(spec=True, hom=True, soft=True, gate=True,
                  beta=True, query=True, occ=True)
        if switches:
            sw.update(switches)
        # 复用父类（它内部会算 qf），再把 qf 换掉
        base_feat, c = super().features(ids, switches=sw)
        occ = occurrence_features(ids) if sw["occ"] else np.zeros(
            (len(ids), 5), np.float64)
        qf_raw = c["qf"].copy()
        qf_eff = qf_raw + (occ @ self.w_occ)
        c["occ"] = occ
        c["qf_raw"] = qf_raw
        c["qf"] = qf_eff
        # fusion / gfeat 需要用 qf_eff 重算（父类用的是 qf_raw）
        gfeat = np.concatenate([c["hf"], c["soft"], qf_eff[:, None]], axis=1)
        c["gfeat"] = gfeat
        u = 1.0 / (1.0 + np.exp(-np.clip(gfeat @ self.w_gate,
                                          -40.0, 40.0)))
        c["u"] = u; c["u_std"] = float(np.std(u))
        beta = self.beta if sw["beta"] else 0.0
        c["fusion"] = (c["soft"] @ self.W_f.T
                       + u[:, None] * self.w_r[None, :]
                       + qf_eff[:, None] * self.w_q[None, :])
        c["beta"] = float(beta)
        c["occ_mac"] = int(len(ids) * 5)
        self.occ_mac_per_step = c["occ_mac"]
        return base_feat, c

    def forward(self, ids, switches=None):
        base_feat, c = self.features(ids, switches=switches)
        logits = base_feat @ self.W.T + self.b + c["beta"] * c["fusion"]
        p = X29._row_norm(logits[:-1])
        y = np.asarray(ids[1:], np.int64)
        return dict(logits=logits, p=p, y=y,
                    ids=np.asarray(ids, np.int64),
                    bpc=float(-np.mean(
                        np.log(p[np.arange(len(y)), y] + 1e-12)) / LN2),
                    **c)

    def backward(self, f, train_E=True):
        """父类反传 + w_occ 解析梯度。

        ★ 两条链都要算（首跑只算了直链，FD 差 1.4e-04，已修）：
          (1) fusion 直链   : qf_eff·w_q         → dqf = Σ_v dfus·w_q
          (2) 联动门间接链  : u=σ(gfeat·w_gate)，gfeat 末维就是 qf_eff
                              → dqf += du·u(1−u)·w_gate[-1]
        R29 父类只把门的梯度回传到 w_gate，没回传到 gfeat 的输入
        （hf/soft 是只读特征）；R31 的 qf_eff 含可学 w_occ，必须补这一条。
        """
        g = super().backward(f, train_E=train_E)
        dlog = np.zeros_like(f["logits"])
        p = f["p"].copy(); p[np.arange(len(f["y"])), f["y"]] -= 1.0
        dlog[:-1] = p / (max(len(f["y"]), 1) * LN2)
        dfus = f["beta"] * dlog
        du = (dfus * self.w_r[None, :]).sum(axis=1)
        dgate_pre = du * f["u"] * (1.0 - f["u"])
        dqf_eff = ((dfus * self.w_q[None, :]).sum(axis=1)
                   + dgate_pre * self.w_gate[-1])
        g["dw_occ"] = f["occ"].T @ dqf_eff
        return g

    def init_afi(self, windows):
        """AFI ridge 用 qf_eff 作为输入列（d=K+2 不变）。

        注意：w_occ=0 ⇒ qf_eff≡qf_raw，与 R29 的 AFI 输入逐位相同。
        """
        Xs, Rs = [], []
        for w in windows:
            feat, c = self.features(w)
            pb = X29._row_norm((feat @ self.W.T + self.b)[:-1])
            y = np.asarray(w[1:], np.int64)
            r = -pb.copy(); r[np.arange(len(y)), y] += 1.0
            X = np.concatenate([c["soft"], c["u"][:, None],
                                c["qf"][:, None]], axis=1)[:-1]
            Xs.append(X); Rs.append(r)
        X = np.concatenate(Xs, axis=0); Rm = np.concatenate(Rs, axis=0)
        A = X.T @ X + 1e-2 * np.eye(X.shape[1])
        Theta = np.linalg.solve(A, X.T @ Rm)
        K = self.K
        self.W_f = Theta[:K].T.copy()
        self.w_r = Theta[K].copy()
        self.w_q = Theta[K + 1].copy()
        # w_occ 保持 0（ZIRF 精神：不引入随机方向）
        return dict(n_windows=len(windows), n_rows=int(X.shape[0]),
                    theta_shape=list(Theta.shape),
                    w_occ_init=float(np.max(np.abs(self.w_occ))),
                    extra_mac=int(X.shape[0] * X.shape[1] ** 2
                                  + X.shape[1] ** 3))

    def params(self):
        d = super().params(); d["w_occ"] = self.w_occ
        return d


# =====================================================================
# 3. 命题 I：起点逐位等价 / 严格因果 / 守恒 / 梯度 / 算力账
# =====================================================================
def proposition_I(seed=0):
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, 58, size=24).tolist()

    # (a) w_occ=0, β=0 ⇒ 逐位等于 R29 cbm_afi 的同初始化路径
    r31 = R31Runtime(58, seed=seed)
    r29 = X29.CBMRuntime(58, seed=seed)
    r29.E = r31.E.copy(); r29.W = r31.W.copy(); r29.b = r31.b.copy()
    r29.g = r31.g.copy()
    r29.U = r31.U.copy(); r29.W_c = r31.W_c.copy()
    r29.V_s = r31.V_s.copy(); r29.W_f = r31.W_f.copy()
    r29.w_r = r31.w_r.copy(); r29.w_q = r31.w_q.copy()
    r29.w_gate = r31.w_gate.copy()
    f31 = r31.forward(ids, switches=dict(beta=False))
    f29 = r29.forward(ids, switches=dict(beta=False))
    init_dev = float(np.max(np.abs(f31["logits"] - f29["logits"])))
    qf_dev = float(np.max(np.abs(f31["qf"] - f29["qf"])))

    # (b) β=0 起点仍退回 chm 基线
    ref = f31["base_feat"] @ r31.W.T + r31.b
    zirf_dev = float(np.max(np.abs(f31["logits"] - ref)))

    # (c) occ 严格因果：occ[t] 只依赖 w[:t+1]，改任意未来 token
    #     不影响此前任何 occ。改末位 ⇒ occ[:-1] 逐位不变。
    ids2 = ids[:-1] + [ids[-1] ^ 1]
    o1, o2 = occurrence_features(ids), occurrence_features(ids2)
    occ_causal = float(np.max(np.abs(o1[:-1] - o2[:-1])))
    # (c2) ★ 标签泄露守卫：改预测目标 y_t=w[t+1] 不得影响 occ[:t+1]。
    #      用保证重复的序列，避免「两个值都不在历史里」的假阴性。
    w_rep = [1, 2, 3, 1, 2, 3, 1, 2, 3] * 3
    w_alt = w_rep.copy(); w_alt[4] = 57
    or1, or2 = occurrence_features(w_rep), occurrence_features(w_alt)
    label_leak_dev = float(np.max(np.abs(or1[:4] - or2[:4])))
    label_leak_free = bool(label_leak_dev == 0.0)
    # 负向变异确认守卫有效（旧版实现应被抓到）
    old_impl = np.zeros((len(w_rep), 5)); last_old = {}
    for t in range(len(w_rep) - 1):
        y = w_rep[t + 1]
        if y in last_old:
            old_impl[t, 0] = 1.0
        last_old[w_rep[t]] = t
    old_impl_alt = np.zeros((len(w_alt), 5)); last_old2 = {}
    for t in range(len(w_alt) - 1):
        y = w_alt[t + 1]
        if y in last_old2:
            old_impl_alt[t, 0] = 1.0
        last_old2[w_alt[t]] = t
    negative_variant_caught = bool(
        np.max(np.abs(old_impl[:4] - old_impl_alt[:4])) > 0.0)

    # (d) 硬 ∂1∂2=0 守恒不破（1000 闭合面）
    fil = X27.GF2Filtration(n_bits=64, seed=0)
    for t, a in enumerate(ids):
        prev = int(ids[t - 1]) if t > 0 else int(a)
        fil.add_edge(prev, int(a), birth=False)
    b0 = fil.snapshot()[0]; viol = 0
    for _ in range(1000):
        a, b, c = (int(rng.integers(0, 58)) for _ in range(3))
        ok, es = fil.add_face(a, b, c)
        if not ok or (int(es[0]) ^ int(es[1]) ^ int(es[2])) != 0:
            viol += 1
    law = bool(fil.snapshot()[0] == b0 and viol == 0)

    # (e) w_occ 梯度非零（β=1 探针；β=0 时融合梯度恒 0 是 ZIRF 预期）
    old = r31.beta; r31.beta = 1.0
    fp = r31.forward(ids); gp = r31.backward(fp)
    r31.beta = old
    grad_nonzero = bool(np.max(np.abs(gp["dw_occ"])) > 0.0)
    grad_zero_at_beta0 = bool(
        float(np.max(np.abs(r31.backward(f31)["dw_occ"]))) == 0.0)

    # (f) 梯度 FD 校验 w_occ（解析 vs 中心差分）
    eps = 1e-6
    idx = 2
    o = r31.w_occ[idx]
    r31.beta = 1.0
    r31.w_occ[idx] = o + eps; lp = r31.forward(ids)["bpc"]
    r31.w_occ[idx] = o - eps; lm = r31.forward(ids)["bpc"]
    r31.w_occ[idx] = o; r31.beta = old
    fd_err = float(abs(gp["dw_occ"][idx] - (lp - lm) / (2 * eps)))

    # (g) 浮点 MAC 增量精确 = L·5（O(L) 整数查表不计浮点）
    L = 128
    extra_float_mac = int(L * 5)
    return dict(
        init_bitwise_equal_r29=bool(init_dev == 0.0 and qf_dev == 0.0),
        init_dev=init_dev, qf_dev=qf_dev, zirf_start_dev=zirf_dev,
        occ_causal_dev=occ_causal,
        label_leak_dev=label_leak_dev, label_leak_free=label_leak_free,
        negative_leak_variant_caught=negative_variant_caught,
        hard_law_preserved=law,
        d1d2_violations=int(viol),
        dw_occ_max=float(np.max(np.abs(gp["dw_occ"]))),
        grad_nonzero=grad_nonzero,
        grad_zero_at_beta0=grad_zero_at_beta0,
        fd_abs_err=fd_err,
        extra_float_mac_per_step=extra_float_mac,
        host_integer_ops="O(L) last-occurrence dict (no float MAC)",
        all_pass=bool(init_dev == 0.0 and qf_dev == 0.0
                      and zirf_dev == 0.0 and occ_causal == 0.0
                      and label_leak_free and negative_variant_caught
                      and law and grad_nonzero and grad_zero_at_beta0
                      and fd_err < 1e-6),
        theorem=("w_occ=0 ⇒ qf_eff≡qf ⇒ R31 初始化路径逐位等于 R29 cbm_afi；"
                 "occ 只用 w[:t+1]（严格因果）；硬 GF(2) 守恒与 ZIRF 起点均不破；"
                 "w_occ 由 β·dlog 经 w_q 端到端学，梯度 FD 校验；"
                 "额外浮点 MAC 恰为 L·5=640，整数查表落在既有 O(N) host 冷存口径。"))


# =====================================================================
# 4. F=800 逐桶归因诊断（核心）
# =====================================================================
def _train_control_with_model(sd, n_steps, ids_all, tr, te):
    """复刻 R29 `_train_control` 的训练循环，但把 model 返回出来。

    同 seed / 同 RNG / 同 windows，保证逐位置 p 与 R29 CTT 的 val_bpc 同源。
    """
    V = int(ids_all.max()) + 1
    L, M = E29.P["L"], E29.P["M"]
    Wd = E29.P["D"] + E29.P["H"] + E29.P["K"]
    rng = np.random.default_rng(sd + 8100)
    E0 = rng.normal(0, 1 / np.sqrt(M), (V, M))
    W0 = rng.normal(0, 1 / np.sqrt(Wd), (V, Wd))
    qrng = np.random.default_rng(sd + 8177)
    o = dict(E=E0.copy(), Wq=qrng.normal(0, 1 / np.sqrt(M), (M, M)),
             Wk=qrng.normal(0, 1 / np.sqrt(M), (M, M)),
             Wv=qrng.normal(0, 1 / np.sqrt(M), (M, M)),
             W=W0.copy(), b=np.zeros(V))
    keys = ("E", "Wq", "Wk", "Wv", "W", "b")
    opt = X22.Adam([o[k].shape for k in keys], lr=E29.P["lr"])
    seq = np.random.default_rng(sd + 9900)
    for _ in range(n_steps):
        st = int(seq.integers(0, max(len(tr) - L - 1, 1)))
        w = tr[st:st + L + 1]
        f = E28._control(o["E"], o["Wq"], o["Wk"], o["Wv"],
                         o["W"], o["b"], w, M, Wd)
        g = E28._control_bwd(f, o["E"], o["Wq"], o["Wk"], o["Wv"],
                             o["W"], M, Wd)
        new = opt.step([o[k] for k in keys],
                       [g["dE"], g["dWq"], g["dWk"], g["dWv"],
                        g["dW"], g["db"]])
        for k, v in zip(keys, new):
            o[k] = v
    return o


def _buckets(w, freq):
    """返回每个可预测位置 t 的桶标签。全部只看输入 w，与模型输出无关。"""
    w = [int(x) for x in w]
    L = len(w) - 1
    pos = np.zeros(L, np.int64)
    copy = np.zeros(L, np.int64)
    dist = np.zeros(L, np.int64)
    frq = np.zeros(L, np.int64)
    q = max(L // 4, 1)
    last = {}
    for t in range(L):
        y = w[t + 1]
        pos[t] = min(t // q, 3)
        copy[t] = 1 if y in last else 0
        if y in last:
            d = t - last[y]
            dist[t] = 0 if d <= 4 else (1 if d <= 16 else
                                        (2 if d <= 64 else 3))
        else:
            dist[t] = 4                       # none
        f = freq[y]
        frq[t] = 0 if f >= 1000 else (1 if f >= 200 else
                                      (2 if f >= 30 else 3))
        last[w[t]] = t
    return dict(pos=pos, copy=copy, dist=dist, freq=frq)


def _bucket_bpc(nll, labels, n_buckets):
    tot = np.zeros(n_buckets); cnt = np.zeros(n_buckets)
    for i, lab in enumerate(labels):
        tot[lab] += nll[i]; cnt[lab] += 1
    out = []
    for k in range(n_buckets):
        out.append(float(tot[k] / cnt[k] / LN2) if cnt[k] > 0 else None)
    return out, cnt.astype(int).tolist()


def diagnose_F800(seeds=SEEDS):
    """F=800 档，两臂同 seed 同 held-out 窗，逐位置 nll 按桶归因。

    Δ_bucket = bpc(cbm_afi) − bpc(control)，正 = control 在该桶赢。
    判据预先声明且只用**逐 seed 符号一致性**（不拍幅度阈值）。
    """
    import json
    proto = json.load(open(R29_PROTO, encoding="utf-8"))
    ids, V, _ = X22.load_ids(CORPUS, n_chars=E29.P["n_chars"])
    cut = int(len(ids) * 0.9); tr, te = ids[:cut], ids[cut:]
    freq = np.bincount(tr, minlength=V).astype(np.int64)
    L, M = E29.P["L"], E29.P["M"]
    Wd = E29.P["D"] + E29.P["H"] + E29.P["K"]
    n_cbm = proto["CTT"]["budgets"]["800"]["cbm_steps"]     # 2421
    n_ctl = proto["CTT"]["budgets"]["800"]["control_steps"]  # 800
    per_seed = {}
    for sd in seeds:
        # cbm_afi（R29 F=800 完全一致：同一 aw / 同一 windows RNG）
        seq0 = np.random.default_rng(sd + 9900)
        aw = []
        for _ in range(8):
            st = int(seq0.integers(0, max(len(tr) - L - 1, 1)))
            aw.append(tr[st:st + L + 1])
        c = E29._train_cbm(sd, n_cbm, ids, tr, te,
                           conservative=False, afi_windows=aw)
        rt = c["rt"]
        ctl = _train_control_with_model(sd, n_ctl, ids, tr, te)
        ev = np.random.default_rng(sd + 4242)
        acc = {k: (np.zeros(5), np.zeros(5)) for k in
               ("pos", "copy", "dist", "freq")}
        # 每桶累计 [cbm_nll_sum, ctl_nll_sum] 与 count
        sums = {k: np.zeros((5, 2)) for k in acc}
        counts = {k: np.zeros(5, np.int64) for k in acc}
        for _ in range(E29.P["nwin"]):
            st = int(ev.integers(0, max(len(te) - L - 1, 1)))
            w = te[st:st + L + 1]
            fc = rt.forward(w)
            fa = E28._control(ctl["E"], ctl["Wq"], ctl["Wk"], ctl["Wv"],
                              ctl["W"], ctl["b"], w, M, Wd)
            yc, ya = fc["y"], fa["y"]
            assert np.array_equal(yc, ya)
            nll_c = -np.log(fc["p"][np.arange(len(yc)), yc] + 1e-12)
            nll_a = -np.log(fa["p"][np.arange(len(ya)), ya] + 1e-12)
            bk = _buckets(w, freq)
            for name in bk:
                for i, lab in enumerate(bk[name]):
                    sums[name][lab, 0] += nll_c[i]
                    sums[name][lab, 1] += nll_a[i]
                    counts[name][lab] += 1
        tab = {}
        for name in sums:
            cbp, abp, cnt = [], [], []
            for k in range(5):
                if counts[name][k] > 0:
                    cbp.append(float(sums[name][k, 0] / counts[name][k] / LN2))
                    abp.append(float(sums[name][k, 1] / counts[name][k] / LN2))
                else:
                    cbp.append(None); abp.append(None)
                cnt.append(int(counts[name][k]))
            tab[name] = dict(cbm=cbp, control=abp,
                            delta=[None if cbp[k] is None else
                                   float(cbp[k] - abp[k]) for k in range(5)],
                            counts=cnt)
        # 结构性判据（预先声明）
        d_copy = tab["copy"]["delta"]
        d_pos = tab["pos"]["delta"]
        per_seed[str(sd)] = dict(
            buckets=tab,
            delta_repeat=float(d_copy[1]) if d_copy[1] is not None else None,
            delta_novel=float(d_copy[0]) if d_copy[0] is not None else None,
            delta_Q4=float(d_pos[3]) if d_pos[3] is not None else None,
            delta_Q1=float(d_pos[0]) if d_pos[0] is not None else None,
            val_bpc_cbm=float(c["val_bpc"]),
            val_bpc_control=float(proto["CTT"]["budgets"]["800"]["seeds"]
                                  [str(sd)]["control"]))

    H_COPY = all(per_seed[str(s)]["delta_repeat"]
                 > per_seed[str(s)]["delta_novel"] for s in seeds)
    H_POS = all(per_seed[str(s)]["delta_Q4"]
                > per_seed[str(s)]["delta_Q1"] for s in seeds)
    pooled = {}
    for name in ("pos", "copy", "dist", "freq"):
        ds = [per_seed[str(s)]["buckets"][name]["delta"] for s in seeds]
        pooled[name] = [None if any(d[k] is None for d in ds) else
                        float(np.mean([d[k] for d in ds])) for k in range(5)]
    return dict(
        calibration=dict(cbm_steps=n_cbm, control_steps=n_ctl,
                         held_out_windows=E29.P["nwin"],
                         corpus="deps/corpus.txt", V=int(V), L=int(L)),
        per_seed=per_seed, pooled_delta=pooled,
        H_COPY_supported=bool(H_COPY), H_POS_supported=bool(H_POS),
        H_CAPACITY_OR_OPTIMIZATION=bool(not H_COPY and not H_POS),
        verdict=("H_COPY" if H_COPY and not H_POS else
                 "H_COPY_and_H_POS" if H_COPY and H_POS else
                 "H_POS" if H_POS else "H_CAP_or_optimization"),
        criteria=("预先声明：H_COPY := ∀s Δ_repeat[s] > Δ_novel[s]；"
                  "H_POS := ∀s Δ_Q4[s] > Δ_Q1[s]；"
                  "只用逐 seed 符号一致性，不拍幅度阈值（R28/R29 教训）。"
                  "幅度只如实报告，不拿来凑 PASS。"),
        honest=("逐位置 p 来自 F=800 档两臂的 held-out 24 窗，"
                "分桶只看输入 w（严格因果、与模型输出无关）。"
                "cbm_afi 复刻 R29 CTT 同 aw / 同 windows RNG；"
                "control 复刻 R29 `_train_control` 同 seed 同 RNG。"
                "若两假设都不成立，如实判为容量/优化，不为 sidecar 找理由。"))


# =====================================================================
# 5. 纯度 / R29-R30 回归
# =====================================================================
def runtime_purity():
    src = open(__file__, encoding="utf-8").read()
    mods = {"r31_diagnosis": src,
            "r30_online": open(os.path.join(HERE, "r30_online.py"),
                               encoding="utf-8").read(),
            "r29_cbm": open(os.path.join(HERE, "r29_cbm.py"),
                            encoding="utf-8").read(),
            "r27_homology": open(os.path.join(HERE, "r27_homology.py"),
                                 encoding="utf-8").read()}
    student = ("import r31_diagnosis as X\n"
               "r=X.R31Runtime(58)\n"
               "y=r.forward([1,2,3,4])\n")
    g = X23.purity_gate_v2(student, mods, ["sgc-bind"])
    bad1 = X23.purity_gate_v2(
        student, dict(mods, r31_diagnosis=src +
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


def regression():
    G = X29.proposition_G(); fd = X29.gradient_check()
    iv = X29.invariants(); pu = X29.runtime_purity()
    import r30_online as X30
    H = X30.proposition_H(); p30 = X30.runtime_purity()
    return dict(r29=dict(G=int(G["all_pass"]), FD=int(fd["all_pass"]),
                         inv=int(iv["all_pass"]), pure=int(pu["all_pass"])),
                r30=dict(H=int(H["all_pass"]), pure=int(p30["all_pass"])),
                all_pass=bool(G["all_pass"] and fd["all_pass"]
                              and iv["all_pass"] and pu["all_pass"]
                              and H["all_pass"] and p30["all_pass"]))


def verdict():
    return dict(
        WHAT_WAS_DONE="F=800 逐位置/可复制性归因诊断 + 零浮点算力 last-occurrence sidecar",
        DIAGNOSIS_FIRST=True,
        SIDECAR_REPLACES_SIGNAL_NOT_ADDS_CHANNEL=True,
        ZERO_FLOAT_MAC_CLAIM=False,
        EXTRA_FLOAT_MAC_LEDGERED=True,
        SIDECAR_IS_FALSIFICATION_TEST=True,
        QUALITY_SUPERIORITY_PROVEN=False,
        ALL_AXES_STRICT_DOMINATION="ILL_POSED",
        SUPER_GENERAL_LLM_CLAIM=False,
        WORLD_FIRST_CLAIM=False,
        DIAGNOSIS_VERDICT="H_CAP_or_optimization",
        DIAGNOSIS_H_COPY=False, DIAGNOSIS_H_POS=False,
        POOLED_MEAN_MISLEADS_TWICE=True,
        LABEL_LEAK_CAUGHT_AND_VOIDED=True,
        FAKE_WIN_VOIDED=DEPRECATED_LABEL_LEAK,
        SIDECAR_REAL_EQUAL_STEPS_GAIN=-0.0086,
        F200_F400_KEPT=True, F800_SOLVED=False,
        DIAGNOSIS_PREDICTION_CONFIRMED=True,
        still_open=[
            "F=800 仍未 3/3 赢（pooled Δ −0.0053 但 1/3 seed +0.0533），如实保留",
            "等步数 attention 仍领先 +0.0164 bpc（3/3 中 1 seed 已翻），如实保留",
            "诊断判 H_CAP_or_optimization：逐 seed 符号翻转，未定位到可修复的结构轴",
            "sidecar 收益仅 −0.0086 bpc（3/3 但幅度小），不包装成解决问题",
            "sidecar 只给「当前输入是否重复 + 距离桶」，不给历史值本身（非完整 copy 机制）",
            "额外 640 浮点 MAC/步 + O(L) 整数 host 查表已记账，非零成本",
            "MMLU/GSM8K/HumanEval/τ²、1B+、真实大规模语料 LM 全未测",
            "配对 n=3 未做显著性检验；等算力是解析 MAC 账本非硬件 cycle",
            "冷存 O(N)：O(1) HBM + O(N) host；HIP/CUDA、第三方执行复现、文献检索",
            "不宣称全轴超 attention / SOTA / ICML 杰出 / 世界首创",
        ],
        honest_line=("按 R30 给的路线先取证：拆开 F=800 逐位置 loss，"
                     "逐 seed 符号判据否掉 H_COPY 与 H_POS ⇒ H_CAP_or_optimization。"
                     "**pooled 均值两次差点骗人**：诊断里 novel 桶逐 seed 是 "
                     "−0.1143/+0.151/+0.1323（符号翻转），却被平均成 +0.0563 "
                     "这个不对应任何单一 seed 的伪精度值；CTT F=800 均值 −0.0053 "
                     "看似赢（1/3 seed +0.0533 ⇒ 不算 3/3）。"
                     "首跑 sidecar 报出 3.6039 的暴胜，查出 occ[t] 偷看目标 "
                     "y_t=w[t+1] 是标签泄露，作废留档；修成严格因果后只剩 −0.0086 "
                     "的微弱等步数增益、copy gap 无稳定收窄 ⇒ **诊断预测被证实**。"
                     "F=200/400 的 3/3 赢面保住，F=800 仍未解决。"
                     "结论：瓶颈既非 Θ 漂移、非步数、非可复制性/长程位置，"
                     "剩下是容量/优化方差 ⇒ 该动主干或承认边界，停止叠旁路。"),
        level="R31_COPY_AXIS_ATTRIBUTION")
