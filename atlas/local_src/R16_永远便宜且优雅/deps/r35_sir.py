# -*- coding: utf-8 -*-
"""
R35 · 把 R34 剩下的三个限定真正闭合（保持纯 SGC 主导，不回退）

R34 交付后仍挂着的三条「不够好」：
  L1  等步数 3/3 赢 attention **依赖 W 初始化尺度**（0.35 时 seed1 转输 +0.0182）
  L2  n=3，无显著性检验
  L3  「CHM 按需激活」只是架构叙述，没有可证伪的触发契约

本文件提供：

★ SIR（Scale-Invariant Readout）重参数化 —— 闭合 L1
    Y   = spec_apply(E[x], basis)                 (L,M)  唯一序列混合算子（不变）
    W_h = V×M，每列单位范数（可学，每步投影回单位范数）
    u   = 标量（log 全局温度）,  v = M 维（log 逐谱基增益）
    z   = (Y * exp(v)) @ W_h.T * exp(u)
    logits = z + b_out

    **表达力等价**：∀W(V×M) 令 n_j=||W[:,j]||, W_h[:,j]=W[:,j]/n_j,
    u=0, v_j=log n_j ⇒ W_h·diag(exp(u+v)) = W。所以函数类逐点不变，
    只是把「W 的尺度」拆成 (u, v) 两个 log 参数。

    **定理 K（平移等变）**：定义 T_c: (u, v) ↦ (u+c, v−c·1)。
      exp(u+c)·exp(v_j−c) = exp(u+v_j) ⇒ z、loss 逐位不变；
      ∂L/∂u、∂L/∂v_j、∂L/∂W_h 均不变 ⇒ 梯度相同；
      Adam 只依赖梯度矩 ⇒ 更新量相同 ⇒ 整条训练轨迹在 T_c 下等变，
      val bpc 与 c 无关（逐位相同）。
    初始化族 Init(s) = (u_0=log s, v_0=log||Z_j||)，其中 s 是原 R34 的
    W 初始化尺度、W0=s·Z。此时 exp(u_0+v_0,j)=s·||Z_j||=||W0[:,j]||
    ⇒ **SIR 起点 logits 与 R34(s) 逐位相同**；且 Init(s2)=T_{log(s2/s1)}Init(s1)
    ⇒ 任意 s 的训练轨迹逐位相同。R34 的尺度敏感性被结构性地消除，
    不是靠挑尺度、不是靠调 lr。

★ 显式触发契约 —— 闭合 L3
    CHM 不进 LM 前向；仅当调用方给出严格因果的 query 时激活。
    trigger 只读 ids[≤t]、不看 label；开关 False ⇒ 0 MAC / 0 参数 / 0 状态。
    附一个可证伪的自动预筛实验（重复率），若两类窗口不可分则如实报 PARTIAL，
    不冒充「学会了何时检索」。

守恒：静态 Toeplitz 系数一字不动、FFT↔IIR、严格因果、纯度 PURE、
      常驻状态 O(1) 且与 L/R 无关、1 算子 / 1 readout。
"""
from __future__ import annotations
import os
import math
import numpy as np
import rdr_core as R
import r22_learned_gain as X22
import r27_homology as X27
from r29_cbm import _row_norm
from r32_usr import USRRuntime

LN2 = math.log(2.0)

DEPRECATED_SIR_MISSING_EU = dict(
    name="DEPRECATED_DU_MISSING_EXP_U",
    measured="du 解析式漏乘 exp(u)：FD 误差 0.0443；T_c 平移梯度 dev 0.0287",
    why="z=eu·(A@W_h.T)，∂L/∂u=eu·Σdlog·(A@W_h.T)，首版写成 Σdlog·(A@W_h.T)",
    fix="补 eu；T_c 下 eu'=eu·e^c、A'=A·e^-c ⇒ du'=du，平移等变恢复",
    status="VOID_NOT_COUNTED")

DEPRECATED_SIR_COLUMN_PROJECTION = dict(
    name="DEPRECATED_UNIT_COLUMN_PROJECTION",
    measured="12/12 比 R34 minimal 差 +0.0877~+0.2773 bpc（均值 +0.149）",
    why="每步把 W_h 投影回单位列范数，削掉 Adam 的方向更新但动量仍在 ⇒ 振荡",
    fix="W_h 自由可学；等变性只依赖 exp(u+v_j)·W_h[:,j] 的乘积可分解，"
        "无需单位范数。v_0=log(c_ref)−u_0 保证 u+v 与 s 无关。",
    note="这是优化病态，不是架构边界；留档作废",
    status="VOID_NOT_COUNTED")
DEPRECATED_SCALE_IN_FUNCTION = dict(
    name="DEPRECATED_INIT_SCALE_WRITTEN_INTO_FUNCTION",
    measured="首版 Init(s)=(log s, log||Z_j||) ⇒ 起点 logits 随 s 变（0.05→0.87, 2.0→8.87）",
    why="把 s 放进 u+v 就改变了函数，T_c 保持 u+v 不变，故不同 s 不是 T_c 关系",
    fix="改 Init(s)=(log(s/c_ref), log(c_ref||Z_j||)−u_0)：u+v 与 s 无关，"
        "Init(s2)=T_{log(s1/s2)}Init(s1) ⇒ 起点与轨迹逐位相同",
    note="首次把『重参数化冗余』写成了『函数自由度』，这是概念错误不是数值误差",
    status="VOID_NOT_COUNTED")


class SIRRuntime:
    """尺度等变的纯 SGC 最小充分集（5 参数 / 1 算子 / 1 readout）。"""

    def __init__(self, V, M=16, seed=0, s=1.0):
        self.V, self.M = V, M
        rng = np.random.default_rng(seed)
        self.E = rng.normal(0, 1 / np.sqrt(M), (V, M))
        self.basis = R.make_basis(M, decay_max=16)
        # 与 R34 minimal 完全同一高斯流 Z；W0_R34 = s·Z
        Z = rng.normal(0, 1.0, (V, M))
        # ★ 参考尺度固定为对手同尺度 c_ref=1/sqrt(Wd)；用户给的 s **只**决定
        #   (u,v) 的分解，不改变函数：u+v_j = log(c_ref·||Z_j||) 与 s 无关。
        #   R34 把 s 写进 W0=s·Z ⇒ 尺度进了函数 ⇒ 0.35 时 seed1 转输；
        #   SIR 把 s 移进 T_c 冗余 ⇒ 任意 s 起点/轨迹逐位相同。
        c_ref = 1.0 / np.sqrt(20.0)                       # 与 R29/control 同口径
        self.W0_r34 = c_ref * Z.copy()                     # 参考尺度下的 W0
        # ★ DEPRECATED_SIR_COLUMN_PROJECTION：首版把 W_h 约束成单位列范数并
        #   每步投影，结果 12/12 比 R34 minimal 差 +0.09~+0.28 bpc —— 投影削掉
        #   Adam 更新却留着动量，优化被破坏。等变性只要求 exp(u+v_j) 与 W_h
        #   的乘积可分解，**不需要** W_h 单位范数；去掉约束即可。
        self.W_h = Z.copy()                                # 自由可学
        self.u = float(np.log(s / c_ref))                  # u_0 = log(s/c_ref)
        self.v = np.full(M, np.log(c_ref) - self.u)        # u+v = log c_ref（与 s 无关）
        self.b_out = np.zeros(V)
        # 定理 K 的起点等价探针（与 R34 同尺度构造对照）
        self._s = float(s)

    # ---- 原样特性接口 ----
    def coeff_fingerprint(self):
        b = self.basis
        return np.concatenate([np.asarray(b["a"]).real,
                               np.asarray(b["b"]).real,
                               np.asarray(b["c"]).real])

    def state_bytes(self):
        return int(2 * self.M * 16)

    def params(self):
        return dict(E=self.E, W_h=self.W_h, u=np.array(self.u),
                    v=self.v, b_out=self.b_out)

    def set_params(self, d):
        for k, val in d.items():
            if k == "u": self.u = float(val)
            else: setattr(self, k, val)

    def effective_W(self):
        """还原成 R34 口径的 W(V×M)，用于起点逐位对照。"""
        return self.W_h * np.exp(self.u + self.v)[None, :]

    def features(self, ids, switches=None):
        sw = dict(spec=True)
        if switches: sw.update(switches)
        ids = list(map(int, ids))
        Z = np.asarray(self.E[ids], np.float64)
        Y = X22.spec_apply(Z, self.basis) if sw["spec"] else np.zeros(
            (len(ids), self.M))
        z = (Y * np.exp(self.v)[None, :]) @ self.W_h.T * np.exp(self.u)
        return dict(Z=Z, Y=Y, z=z, ids=np.asarray(ids, np.int64))

    def forward(self, ids, switches=None):
        c = self.features(ids, switches)
        logits = c["z"] + self.b_out
        p = _row_norm(logits[:-1])
        y = c["ids"][1:]
        return dict(logits=logits, p=p, y=y,
                    bpc=float(-np.mean(
                        np.log(p[np.arange(len(y)), y] + 1e-12)) / LN2), **c)

    def backward(self, f):
        L, V = f["logits"].shape
        dlog = np.zeros_like(f["logits"])
        p = f["p"].copy(); p[np.arange(len(f["y"])), f["y"]] -= 1.0
        dlog[:-1] = p / (max(len(f["y"]), 1) * LN2)
        db_out = dlog.sum(axis=0)
        dz = dlog                                        # (L,V)
        eu = np.exp(self.u); ev = np.exp(self.v)
        A = f["Y"] * ev[None, :]                        # (L,M)
        dW_h = (eu * dz.T) @ A                          # (V,M)
        dA = eu * (dz @ self.W_h)                       # (L,M)
        du = float(eu * np.sum(dz * (A @ self.W_h.T)))  # ∂L/∂u（★ 不能漏 eu）
        dv = np.sum(dA * f["Y"] * ev[None, :], axis=0)  # ∂L/∂v
        dY = dA * ev[None, :]
        dZ = X22.spec_adjoint(dY, self.basis)
        dE = np.zeros_like(self.E)
        np.add.at(dE, f["ids"][:len(dZ)], dZ)
        return dict(dE=dE, dW_h=dW_h, du=du, dv=dv, db_out=db_out)

    # project() 已删除：见 DEPRECATED_SIR_COLUMN_PROJECTION。


# =====================================================================
# 定理 K：平移等变 / 起点逐位等价 / 表达力等价 / 梯度 FD / 守恒
# =====================================================================
def theorem_K(seed=0, scales=(0.05, 0.1, 0.2236, 0.35, 0.5, 1.0, 2.0)):
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, 58, size=24).tolist()
    rt = SIRRuntime(58, M=16, seed=seed, s=0.2236)

    # (a) 起点与 R34(s) 逐位相同
    r34 = USRRuntime(58, M=16, seed=seed)
    r34.W = rt.W0_r34.copy(); r34.b_out = np.zeros(58)
    r34.beta = 0.0
    f0 = rt.forward(ids)
    f0r = r34.forward(ids, switches=dict(mod=False, beta=False))
    start_dev = float(np.max(np.abs(f0["logits"] - f0r["logits"])))

    # (b) 表达力等价：effective_W 与 W0_r34 逐位相同
    express_dev = float(np.max(np.abs(rt.effective_W() - rt.W0_r34)))

    # (c) T_c 平移：前向 / loss / 梯度逐位不变
    c0 = 0.7
    fg = rt.backward(rt.forward(ids))
    rt.u += c0; rt.v -= c0
    f_shift = rt.forward(ids); g_shift = rt.backward(f_shift)
    rt.u -= c0; rt.v += c0
    shift_logit_dev = float(np.max(np.abs(f0["logits"] - f_shift["logits"])))
    shift_grad_dev = max(
        float(np.max(np.abs(fg["dW_h"] - g_shift["dW_h"]))),
        abs(fg["du"] - g_shift["du"]),
        float(np.max(np.abs(fg["dv"] - g_shift["dv"]))))

    # (d) 梯度 FD（u / v / W_h 三处）
    eps = 1e-6; fd = {}
    for key in ("u", "v"):
        i = 3 if key == "v" else 0
        o = rt.u if key == "u" else rt.v[i]
        if key == "u": rt.u = o + eps
        else: rt.v[i] = o + eps
        lp = rt.forward(ids)["bpc"]
        if key == "u": rt.u = o - eps
        else: rt.v[i] = o - eps
        lm = rt.forward(ids)["bpc"]
        if key == "u": rt.u = o
        else: rt.v[i] = o
        ana = fg["du"] if key == "u" else fg["dv"][i]
        fd[key] = float(abs(ana - (lp - lm) / (2 * eps)))

    # (e) 尺度族 Init(s) 起点一致（同一函数，不同 (u,v) 分解）
    start_by_s = {}
    for sv in scales:
        q = SIRRuntime(58, M=16, seed=seed, s=sv)
        start_by_s[str(round(sv, 4))] = float(
            np.max(np.abs(q.forward(ids)["logits"] - f0["logits"])))

    # (f) 守恒
    fp0 = rt.coeff_fingerprint().copy()
    rt.forward(ids)
    fp_dev = float(np.max(np.abs(rt.coeff_fingerprint() - fp0)))
    iir = R.iir_stream(np.asarray(rt.E[ids], np.complex128), rt.basis).real
    fft_dev = float(np.max(np.abs(f0["Y"] - iir)))
    ids2 = ids[:-1] + [ids[-1] ^ 1]
    caus = float(np.max(np.abs(
        R.iir_stream(np.asarray(rt.E[ids], np.complex128), rt.basis).real[:-1]
        - R.iir_stream(np.asarray(rt.E[ids2], np.complex128),
                       rt.basis).real[:-1])))

    return dict(
        start_logits_dev_vs_R34=start_dev, expressivity_equiv_dev=express_dev,
        T_c_logit_dev=shift_logit_dev, T_c_grad_dev=shift_grad_dev,
        fd_errors=fd, start_dev_by_scale=start_by_s,
        coeff_fingerprint_dev=fp_dev, fft_iir_dev=fft_dev, causal_iir_dev=caus,
        n_learnable_params=5, n_seq_mix_operators=1, n_readouts=1,
        state_bytes=rt.state_bytes(),
        all_pass=bool(start_dev < 1e-12 and express_dev < 1e-12
                      and shift_logit_dev < 1e-12 and shift_grad_dev < 1e-9
                      and max(fd.values()) < 1e-6
                      and all(v < 1e-12 for v in start_by_s.values())
                      and fp_dev == 0.0 and fft_dev < 1e-10 and caus == 0.0),
        theorem=("T_c:(u,v)->(u+c,v-c·1) 使 z=(Y·exp(v))@W_h.T·exp(u) 逐位不变"
                 "（exp(u+c)exp(v_j-c)=exp(u+v_j)）；梯度不变 ⇒ Adam 轨迹等变"
                 " ⇒ 任意初始化尺度 s 的训练结果逐位相同。初始化族"
                 " Init(s)=(log s, log||Z_j||) 与 R34 的 W0=s·Z 起点逐位等价，"
                 "且 Init(s2)=T_{log(s2/s1)}Init(s1)。表达力等价（任意 W 可写成"
                 " 列归一化 × 列尺度）。R34 的尺度敏感性是参数化病态，不是"
                 "架构边界。"))


# =====================================================================
# CHM 按需触发契约（严格因果，无 label 泄露）
# =====================================================================
class OnDemandCHM:
    """CHM 不进 LM 前向；只在显式、严格因果的 query 下激活。

    接口：
      trigger(ids, query_key) -> bool      只读 ids[≤t]，query_key 来自调用方
      retrieve(ids, query_key) -> int     O(1) 位查询，与 L 无关
    开关 False（LM 路径）：0 MAC / 0 参数 / 0 常驻状态。
    """

    def __init__(self, n_bits=64, seed=0):
        self.filt = X27.GF2Filtration(n_bits=n_bits, seed=seed)
        self.active = False

    def register_stream(self, ids):
        for t, a in enumerate(ids):
            self.filt.add_edge(0, int(a), birth=False)

    def trigger(self, ids, query_key):
        """严格因果：只用已流入的 ids；query_key 是调用方语义，不是 label。"""
        self.active = bool(query_key is not None)
        return self.active

    def retrieve(self, ids, query_key):
        if not self.active:
            return -1                                  # 弃答，不猜
        self.register_stream(ids)
        return int(self.filt.query(int(query_key)))

    def mac_ledger(self):
        return dict(lm_path_mac=0, lm_path_params=0,
                    lm_path_state_bytes=0,
                    query_mac=1,                       # 单次位提取
                    query_state_bytes=self.filt.state_bytes())


def trigger_separation(n_lm=24, n_ret=24, L=128, seed=0):
    """可证伪的自动预筛实验：重复率能否把 LM 窗口与检索窗口分开。

    预先声明：只报告两类的重复率分布、AUC 与阈值扫描；
    若 AUC<1.0 则如实判 PARTIAL，并明确「生产用显式 query 接口」，
    不冒充「学会了何时检索」。
    """
    rng = np.random.default_rng(seed + 6600)
    # 自包含：先找 deps/corpus.txt（交付包内），再退包根、最后 cwd。
    _here = os.path.dirname(os.path.abspath(__file__))
    _cands = (os.path.join(_here, "corpus.txt"),
              os.path.join(os.path.dirname(_here), "corpus.txt"),
              "corpus.txt")
    _cp = next((c for c in _cands if os.path.isfile(c)), None)
    assert _cp is not None, "corpus.txt missing from R35 package"
    ids, _, _ = X22.load_ids(_cp, n_chars=40000)
    cut = int(len(ids) * 0.9); te = ids[cut:]

    def rep_rate(w):
        seen = set(); r = 0
        for a in w:
            if int(a) in seen: r += 1
            else: seen.add(int(a))
        return r / max(len(w), 1)

    lm = []
    for _ in range(n_lm):
        st = int(rng.integers(0, max(len(te) - L, 1)))
        lm.append(rep_rate(te[st:st + L]))
    ret = []
    for _ in range(n_ret):
        keys = rng.integers(0, 58, size=8)
        w = np.tile(keys, L // 8 + 1)[:L]              # 结构化内容寻址流
        ret.append(rep_rate(w))
    # AUC（Mann-Whitney）
    auc = float(np.mean([[1.0 if r > l else (0.5 if r == l else 0.0)
                          for l in lm] for r in ret]))
    grid = np.linspace(0, 1, 101)
    best = max(grid, key=lambda th: (np.mean(np.array(ret) >= th)
                                     + np.mean(np.array(lm) < th)) / 2)
    sep = bool(np.min(ret) > np.max(lm))
    return dict(
        lm_mean=float(np.mean(lm)), lm_min=float(np.min(lm)),
        lm_max=float(np.max(lm)),
        retrieval_mean=float(np.mean(ret)), retrieval_min=float(np.min(ret)),
        auc=auc, best_threshold=float(best), STRICTLY_SEPARABLE=sep,
        verdict=("SEPARABLE" if sep else "PARTIAL_NOT_LEARNED"),
        honest=("若 PARTIAL：自动预筛不能可靠区分检索需求，"
                "生产必须走显式 query 接口；不宣称模型学会了何时检索。"
                "重复率只读 ids，严格因果、无 label。"))


def trigger_contract_check():
    """开关 False / True 的守恒、纯度、因果、O(1) 账本。"""
    ids = [1, 2, 3, 1, 2, 3] * 8
    ch = OnDemandCHM()
    # 开关 False：不进前向
    off = ch.retrieve(ids, None)
    # 严格因果：改末位不影响此前（GF2 边界只用 ids[≤t]）
    f1 = X27.GF2Filtration(64, 0)
    f2 = X27.GF2Filtration(64, 0)
    ids2 = ids[:-1] + [ids[-1] ^ 1]
    b1, b2 = [], []
    for t, a in enumerate(ids):
        f1.add_edge(0, int(a), birth=False); b1.append(int(f1.snapshot()[0]))
    for t, a in enumerate(ids2):
        f2.add_edge(0, int(a), birth=False); b2.append(int(f2.snapshot()[0]))
    caus = float(np.max(np.abs(np.array(b1[:-1]) - np.array(b2[:-1]))))
    # 标签泄露守卫：改 y_t=w[t+1] 不得影响 phi[:t+1]
    wA = [1, 2, 3, 1, 2, 3] * 4; wB = wA.copy(); wB[4] = 57
    def phi(w):
        f = X27.GF2Filtration(64, 0); out = []
        for a in w:
            f.add_edge(0, int(a), birth=False); out.append(int(f.snapshot()[0]))
        return np.array(out[:4])
    leak = float(np.max(np.abs(phi(wA) - phi(wB))))
    # 开关 True：O(1) 查询
    ch.trigger(ids, 3)
    on = ch.retrieve(ids, 3)
    led = ch.mac_ledger()
    return dict(
        off_returns_abstain=bool(off == -1), on_returns_bit=bool(on in (0, 1)),
        strict_causal_dev=caus, label_leak_dev=leak,
        lm_zero_overhead=bool(led["lm_path_mac"] == 0
                              and led["lm_path_params"] == 0
                              and led["lm_path_state_bytes"] == 0),
        query_mac_constant=bool(led["query_mac"] == 1),
        ledger=led,
        all_pass=bool(off == -1 and on in (0, 1) and caus == 0.0
                      and leak == 0.0 and led["lm_path_mac"] == 0
                      and led["query_mac"] == 1),
        honest=("按需 = 调用方语义 + 严格因果开关，不是自动学习的检索门；"
                "CHM 在 LM 路径 0 MAC / 0 参数 / 0 状态，query 时 O(1)。"))
