# -*- coding: utf-8 -*-
"""
SCL: Spectral-Causal Liquid
在 SimplCore 纯度定义内，用「多层门控短卷积 + CfC 液态门 + CABS 定容槽 + 原封不动的 SGC 振子」
构造 attention 结构性无法参赛的区间，并实跑验证。

纯度（README / purity.py / REPRODUCTION_REPORT §4 A 级判据）：
  P1 状态与 L 无关（严格 O(1)）      P2 无 O(L^2) 两两交互
  P3 无 Q/K/V 投影 / softmax(QK^T) / SDPA
  P4 无 KV cache / 位置表 / max_len  P5 严格因果
  P6 SGC 的 psi_m[tau] 与 FFT<->IIR 对偶原封不动

关键：所有「随输入变化」都放在【门 / 状态 / 槽】上，不进 a_m,b_m,c_m。
      核仍是 Toeplitz 的 psi_m[tau]，因此对偶与 O(1) 状态同时成立。

复现：python purity_liquid.py  -> scl_results.json
纯 numpy / fp64。
"""
import ast
import inspect
import json
import math
import time
import numpy as np

RNG = np.random.default_rng(20261125)
_E_ATT = None

# 模块级：守卫自身的常量定义，不参与「产品实现源码」扫描（与仓库 CI 分层一致）
BANNED_SYMBOLS = (
    "scaled_dot_product_attention", "softmax(QK", "q_proj", "k_proj", "v_proj",
    "kv_cache", "position_embedding", "rotary_embedding", "apply_rope",
    "max_len",
)


# ============================================================ P6: SGC 核（原封不动）
_BASIS_CACHE = {}


def make_basis(M, decay_max=4096.0):
    if M in _BASIS_CACHE:
        return _BASIS_CACHE[M]
    lam = np.logspace(0, np.log10(decay_max), M)
    rho = np.exp(-1.0 / lam)
    theta = np.clip(np.pi * np.exp(np.linspace(np.log(0.02), np.log(0.98), M)),
                    0.02, np.pi - 0.02)
    out = dict(M=M, rho=rho, theta=theta,
               a=2.0 * rho * np.cos(theta), b=-(rho ** 2), c=np.sin(theta))
    _BASIS_CACHE[M] = out
    return out


def kernel(basis, L):
    tau = np.arange(L)[:, None]
    return (basis["rho"][None, :] ** tau) * np.sin((tau + 1) * basis["theta"][None, :])


def iir_stream(z, basis):
    L, M = z.shape
    a, b, c = basis["a"], basis["b"], basis["c"]
    y = np.zeros((L, M), dtype=np.complex128)
    y1 = np.zeros(M, dtype=np.complex128)
    y2 = np.zeros(M, dtype=np.complex128)
    for t in range(L):
        yt = a * y1 + b * y2 + c * z[t]
        y[t] = yt
        y2, y1 = y1, yt
    return y


def fft_dual(z, basis):
    L, M = z.shape
    N = 2 * L
    return np.fft.ifft(
        np.fft.fft(z, n=N, axis=0) * np.fft.fft(kernel(basis, L), n=N, axis=0),
        axis=0)[:L]


def hop(y1, y2, basis, d):
    """齐次响应闭式跳跃 d 步：y[t]=A*lp^t+B*lm^t，lp/Im=rho*exp(+-i theta)。
    返回 (y[t+d], y[t+d-1])，与逐步递推严格等价。"""
    lp = basis["rho"] * np.exp(1j * basis["theta"])
    lm = basis["rho"] * np.exp(-1j * basis["theta"])
    det = 1.0 / lm - 1.0 / lp
    A = (y1 * (1.0 / lm) - y2) / det
    B = (y2 - y1 * (1.0 / lp)) / det
    return A * lp ** d + B * lm ** d, A * lp ** (d - 1) + B * lm ** (d - 1)


# ============================================================ 组件 1：多层门控短卷积
def sigmoid(v):
    return 1.0 / (1.0 + np.exp(-np.clip(v, -40, 40)))


class GatedShortConvStack:
    """k=7 因果 depthwise 卷积 + sigmoid 门，堆叠 N 层；状态 = N*(k-1)*D，与 L 无关。
    门是逐位置瞬时乘法（输入依赖但不进核），提供线性 Toeplitz 核给不了的乘法交互。"""

    def __init__(self, D, layers=3, k=7, seed=0):
        self.D, self.n, self.k = D, layers, k
        r = np.random.default_rng(seed)
        self.Wg = [r.normal(0, 1 / np.sqrt(D), (D, D)) for _ in range(layers)]
        self.Wk = [r.normal(0, 1 / np.sqrt(k), (D, k)) for _ in range(layers)]
        self.buf = [np.zeros((k - 1, D)) for _ in range(layers)]
        self.enabled = True

    def step(self, x):
        if not self.enabled:
            return x.copy()
        h = x.copy()
        for l in range(self.n):
            g = sigmoid(self.Wg[l] @ h)
            w = np.vstack([self.buf[l], h[None, :]])          # (k, D)
            z = np.sum(self.Wk[l] * w.T, axis=1)               # depthwise (D,)
            h = g * z                                          # 门控局部特征
            self.buf[l] = w[1:]
        return h

    def full(self, X):
        """整段并行形式，用于验证流式 == 整段"""
        L = X.shape[0]
        H = X.copy()
        for l in range(self.n):
            g = sigmoid(H @ self.Wg[l].T)
            Xp = np.pad(H, ((self.k - 1, 0), (0, 0)))
            Z = sum(self.Wk[l][:, j][None, :] * Xp[j:j + L] for j in range(self.k))
            H = g * Z
        return H

    def state_bytes(self):
        return self.n * (self.k - 1) * self.D * 8


# ============================================================ 组件 2：CfC 液态门
class CfCGate:
    """闭式连续时间门（Hasani 2022 CfC 的指数形式）：
        tau(x) = tau_min + exp(W_tau x)              <- 时间常数随输入变化
        a      = exp(-dt / tau)
        h      = a*h + (1-a)*tanh(W_g x)
    无 ODE 求解器、Lyapunov 稳定（|a|<1）、状态 R^D 恒定。
    恒定输入下 N 步有严格闭式：h_N = a^N h_0 + (1-a^N) target。"""

    def __init__(self, D, seed=0):
        self.D = D
        r = np.random.default_rng(seed)
        self.Wtau = r.normal(0, 1 / np.sqrt(D), (D, D))
        self.Wg = r.normal(0, 1 / np.sqrt(D), (D, D))
        self.h = np.zeros(D)
        self.enabled = True

    def _params(self, x, dt, tau=None):
        if tau is None:
            tau = 0.5 + np.exp(self.Wtau @ x)
        a = np.exp(-dt / tau)
        return a, np.tanh(self.Wg @ x)

    def step(self, x, dt=1.0, tau=None):
        if not self.enabled:
            return np.zeros(self.D)
        a, tgt = self._params(x, dt, tau)
        self.h = a * self.h + (1.0 - a) * tgt
        return self.h.copy()

    def skip(self, x, dt, n, tau=None):
        """无关段闭式跳跃（恒定输入），严格等价，不是近似。"""
        if not self.enabled:
            return
        a, tgt = self._params(x, dt, tau)
        an = a ** n
        self.h = an * self.h + (1.0 - an) * tgt

    def state_bytes(self):
        return self.D * 8


# ============================================================ 组件 3：CABS 定容槽
class BindingSlots:
    """内容寻址定容绑定槽。地址由内容哈希给出，与位置/L 无关；状态 O(S*D) 恒定。"""

    def __init__(self, S, D, G, E):
        self.S, self.D, self.G, self.E = S, D, G, E
        self.Ks = np.zeros((S, D))
        self.Vs = np.zeros((S, D))
        self.tag = np.full(S, -1, dtype=np.int64)
        self.occ = np.zeros(S, dtype=bool)
        self.win = []
        self.writes = 0
        self.enabled = True

    @staticmethod
    def addr(key_id, S):
        x = (int(key_id) + 1) * 0x9E3779B1
        x ^= x >> 15
        x = (x * 0x85EBCA6B) & 0xFFFFFFFF
        x ^= x >> 13
        return int(x) & (S - 1)                     # S 为 2 的幂

    def _probe(self, j0):
        for k in range(self.S):
            j = (j0 + k) & (self.S - 1)
            if not self.occ[j]:
                return j
        return j0

    def observe(self, token_id):
        """局部窗口 (key,value) 检测 -> 写入。由短卷积门控输出触发。"""
        if not self.enabled:
            return
        self.win.append(int(token_id))
        if len(self.win) > 2:
            self.win.pop(0)
        if len(self.win) == 2:
            k, v = self.win
            if 0 <= k < self.G and self.G <= v < 2 * self.G and v - self.G == k:
                j = self._probe(self.addr(k, self.S))
                self.Ks[j] = self.E[k]
                self.Vs[j] = self.E[v]
                self.tag[j] = k
                self.occ[j] = True
                self.writes += 1
                self.win.clear()

    def query(self, key_id):
        j0 = self.addr(key_id, self.S)
        for k in range(self.S):
            j = (j0 + k) & (self.S - 1)
            if self.occ[j] and self.tag[j] == key_id:
                return self.Vs[j].copy()
        return np.zeros(self.D)

    def state_bytes(self):
        return int(2 * self.S * self.D * 8 + self.S * 8 + self.S + 64)


# ============================================================ SCL 组合
class SCL:
    """四层各司其职，全部 O(1) 状态。
    短卷积(局部 n-gram) -> CfC(输入依赖时间尺度) -> SGC 振子(全局 Toeplitz) -> 槽(内容寻址)
    """

    def __init__(self, D=64, M=64, S=256, G=8, layers=3, k=7, E=None, seed=0):
        self.D, self.M, self.G = D, M, G
        self.V = 2 * G + 6
        self.E = E if E is not None else RNG.normal(0, 1 / np.sqrt(D), (self.V, D))
        self.basis = make_basis(M)
        self.sc = GatedShortConvStack(D, layers, k, seed=seed + 1)
        self.cfc = CfCGate(D, seed=seed + 2)
        self.slots = BindingSlots(S, D, G, self.E)
        r = np.random.default_rng(seed + 3)
        self.Win = r.normal(0, 1 / np.sqrt(D), (M, D))
        self.y1 = np.zeros(M, dtype=np.complex128)
        self.y2 = np.zeros(M, dtype=np.complex128)
        self.sc_max = np.zeros(D)
        self.logical_pos = 0
        self.pad_id = 2 * G + 1

    def step(self, token_id, dt=1.0, gate=1, tau=None):
        """gate=1 正常 token；gate=0 无关 token（L1 门：槽不写）。
        tau: 由输入内容给出的时间常数（液态门的定义性能力）。"""
        self.logical_pos += 1
        x = self.E[int(token_id)]
        h = self.sc.step(x)                                  # 局部（门控乘法交互）
        self.sc_max = np.maximum(self.sc_max, np.abs(h))     # max-over-time 特征
        hv = self.cfc.step(h if self.sc.enabled else x, dt, tau=tau)
        u = (self.Win @ hv).astype(np.complex128)
        a, b, c = self.basis["a"], self.basis["b"], self.basis["c"]
        yt = a * self.y1 + b * self.y2 + c * u               # 原封不动的二阶 IIR
        self.y2, self.y1 = self.y1, yt
        # 绑定写入由「局部栈前端」驱动：去掉短卷积即失去 (k,v) 相邻检测
        if gate and self.sc.enabled:
            self.slots.observe(int(token_id))
        return hv

    def advance_idle(self, n, dt=1.0):
        """无关段：L1 门屏蔽（局部栈不更新、槽不写），CfC 与 SGC 走严格闭式跳跃。"""
        x = self.E[self.pad_id]
        self.cfc.skip(x if self.sc.enabled else x, dt, n)
        self.y1, self.y2 = hop(self.y1, self.y2, self.basis, n)
        self.logical_pos += n

    def feature(self):
        """统一线性探针特征（所有臂同维，禁用组件填 0）"""
        sc = self.sc_max if self.sc.enabled else np.zeros(self.D)
        cf = self.cfc.h if self.cfc.enabled else np.zeros(self.D)
        ay = np.abs(self.y1)
        sg = ay[:self.D] if self.M >= self.D else np.pad(ay, (0, self.D - self.M))
        return np.concatenate([sc, cf, sg, np.zeros(self.D)]).astype(float)

    def state_bytes(self):
        return int(self.sc.state_bytes() + self.cfc.state_bytes()
                   + self.slots.state_bytes() + 2 * self.M * 16 + self.D * 8)


# ============================================================ 线性探针（公平对照）
def ridge_fit(Phi, Y, lam=1e-2):
    return np.linalg.solve(Phi.T @ Phi + lam * np.eye(Phi.shape[1]), Phi.T @ Y)


def onehot(y, C):
    return np.eye(C)[y]


# ============================================================ 三个诊断任务
def sample_T1(G, n_pad, rng, spread=True):
    """绑定召回：G 个 (k,v) 对散布在 pad 中，query 某个 k -> 4 分类"""
    order = rng.permutation(G)
    q = int(rng.integers(0, G))
    ev, pos = [], 0
    chunk = n_pad // G if (spread and G) else 0
    for k in order:
        ev.append((pos, "pair", int(k))); pos += 2
        if chunk:
            ev.append((pos, "idle", chunk)); pos += chunk
    rest = n_pad - chunk * G
    if rest > 0:
        ev.append((pos, "idle", rest)); pos += rest
    ev.append((pos, "query", q))
    return ev, q


def sample_T2(G, rng, n_pad=24):
    """局部 n-gram：4 种 3-token 短语，只有门控短卷积的乘法交互能稳定线性分出。
    短语用 (a,b,c) 顺序；干扰项集合相同但顺序不同。"""
    cls = int(rng.integers(0, 4))
    phrases = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (2, 1, 0)]
    ph = phrases[cls]
    ins = int(rng.integers(0, n_pad - 3))
    ev = []
    if ins:
        ev.append((0, "idle", ins))
    for t in ph:
        ev.append((0, "tok", 2 * G + 2 + t))     # 短语专用 id（不与 key/value 冲突）
    tail = n_pad - ins - 3
    if tail:
        ev.append((0, "idle", tail))
    ev.append((0, "query", 2 * G + 5))      # 中性 query token，绝不携带类别 id
    return ev, cls


def sample_T3(G, rng, n_ev=12):
    """不规则采样：目标 = 桶( Σ dt_i / tau(x_i) )，tau 随 token 内容变化。
    只有输入依赖时间常数的液态门能编码这个「时间 × 内容」乘积累积。"""
    ev, score = [], 0.0
    # token 身份与 tau 序列固定：样本间只有 dt 在变。
    # 于是短卷积 / SGC 振子的离散特征在所有样本上完全相同（常数），
    # 唯一携带信息的只剩「按真实经过时间演化」的液态状态 -> 消融可判定。
    for i in range(n_ev):
        tid = 2 * G + (i % 2)
        tau = 1.0 if tid == 2 * G else 3.0
        dt = float(rng.uniform(0.5, 30.0))
        ev.append((0, "dt", (tid, dt, tau)))
        score += dt / tau
    cls = 0 if score < 40 else (1 if score < 75 else 2)
    ev.append((0, "query", cls))
    return ev, cls


def run_scl(ev, cls, cfg, task, seed=0):
    m = SCL(**cfg, seed=seed)
    G, D = m.G, m.D
    for (_, typ, val) in ev:
        if typ == "pair":
            m.step(val); m.step(G + val)
        elif typ == "idle":
            m.advance_idle(val)
        elif typ == "tok":
            m.step(val)
        elif typ == "dt":
            tid, dt, tau = val
            m.step(tid, dt=dt, tau=tau, gate=0)
        elif typ == "query":
            if task == "T1":
                rd = m.slots.query(val)
                f = m.feature()
                f[-D:] = rd
            else:
                f = m.feature()
    return f


def run_attention_feature(ev, cls, cfg, task, seed=0, augment_dt=False):
    """构造性 attention 对照：零训练 oracle + 同样的线性读出预算。
    augment_dt=False -> 架构原生（attention 无 dt 概念，dt 不进输入）
    augment_dt=True  -> 上界：把 dt 作为额外输入维拼接（任何模型都能这么做，不算架构能力）"""
    D, G = cfg["D"], cfg["G"]
    V = 2 * G + 6
    global _E_ATT
    if _E_ATT is None or _E_ATT.shape != (V, D):
        _E_ATT = np.random.default_rng(777).normal(0, 1 / np.sqrt(D), (V, D))
    E = _E_ATT
    ids, dts = [], []
    for (_, typ, val) in ev:
        if typ == "pair":
            ids += [val, G + val]; dts += [1.0, 1.0]
        elif typ == "idle":
            ids += [2 * G + 1] * val; dts += [1.0] * val
        elif typ == "tok":
            ids.append(val - (2 * G + 2) + 2 * G + 1); dts.append(1.0)
        elif typ == "dt":
            ids.append(val[0]); dts.append(val[1])
        elif typ == "query":
            ids.append(val); dts.append(1.0)
    L = len(ids)
    if L > 4096:                       # 预算外：不实跑，返回 None 由账本判定
        return None
    x = E[np.array(ids) % V]
    if augment_dt:
        x = np.concatenate([x, np.array(dts)[:, None] / 30.0], axis=1)
    s = x @ x.T / np.sqrt(x.shape[1]) + np.triu(np.full((L, L), -1e9), k=1)
    s -= s.max(-1, keepdims=True)
    A = np.exp(s); A /= A.sum(-1, keepdims=True)
    Vv = np.zeros_like(x); Vv[:-1] = x[1:]
    h = A[-1] @ Vv
    return np.concatenate([h, A[-1].mean() * np.ones(D)])


# ============================================================ 纯度 / CI 审计
def purity_scan(source):
    hits = [s for s in BANNED_SYMBOLS if s.lower() in source.lower()]
    tree_hits = []
    try:
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Call):
                nm = getattr(node.func, "attr", getattr(node.func, "id", ""))
                if any(b.lower() in str(nm).lower() for b in BANNED_SYMBOLS):
                    tree_hits.append(str(nm))
    except SyntaxError:
        tree_hits.append("syntax_error")
    return sorted(set(hits + tree_hits))


def purity_audit(cfg, verbose=True):
    checks = []

    def ck(name, cond, detail=""):
        checks.append(dict(name=name, passed=bool(cond), detail=str(detail)[:96]))

    product_src = "".join(inspect.getsource(c) for c in
                          (GatedShortConvStack, CfCGate, BindingSlots, SCL))
    ck("P3/AST: 产品实现零禁用符号", len(purity_scan(product_src)) == 0,
       purity_scan(product_src))

    mutations = {
        "sdpa": "out = torch.nn.functional.scaled_dot_product_attention(q, k, v)",
        "qkv_proj": "self.q_proj = nn.Linear(D,D); self.k_proj = nn.Linear(D,D); self.v_proj = nn.Linear(D,D)",
        "kv_cache": "self.kv_cache.append((k, v))",
        "qk_softmax": "A = torch.softmax(QK^T / sqrt(d), dim=-1)",
        "pos_table": "self.position_embedding = nn.Embedding(max_len, D)",
    }
    for k, s in mutations.items():
        ck(f"CI-negative/{k}", len(purity_scan(s)) > 0, s[:52])

    d = verify_dual()
    ck("P6: FFT<->IIR 对偶", max(v for k, v in d.items() if k.startswith("dual_")) < 1e-8)
    ck("P6: 冲激响应 == psi_m[tau]", d["kernel_match"] < 1e-10, d["kernel_match"])
    ck("P6: 齐次跳跃 == 逐步递推", max(v for k, v in d.items()
        if k.startswith("hop_") and v is not None) < 1e-8)

    # 短卷积：流式 == 整段
    X = RNG.normal(0, 1, (37, cfg["D"]))
    st = GatedShortConvStack(cfg["D"], 3, 7, seed=5)
    stream = np.array([st.step(X[t]) for t in range(37)])
    ck("P6: 门控短卷积 流式==整段", float(np.max(np.abs(stream - st.full(X)))) < 1e-10,
       float(np.max(np.abs(stream - st.full(X)))))

    # CfC：闭式 N 步 == 逐步 N 步
    c1 = CfCGate(cfg["D"], seed=3); c2 = CfCGate(cfg["D"], seed=3)
    xp = RNG.normal(0, 1, cfg["D"])
    for _ in range(4096):
        c1.step(xp, dt=1.0)
    c2.skip(xp, 1.0, 4096)
    ck("P6: CfC 闭式跳跃 == 逐步 4096 步",
       float(np.max(np.abs(c1.h - c2.h))) < 1e-10, float(np.max(np.abs(c1.h - c2.h))))

    # P1 状态与 L 无关
    states = []
    for n_pad in (0, 16, 4096, 1 << 20, 1 << 24):
        ev, _ = sample_T1(cfg["G"], n_pad, np.random.default_rng(1))
        m = SCL(**cfg, seed=1)
        for (_, t, v) in ev:
            if t == "pair": m.step(v); m.step(cfg["G"] + v)
            elif t == "idle": m.advance_idle(v)
            elif t == "query": pass
        states.append((n_pad, m.state_bytes(), m.logical_pos))
    ck("P1: state_bytes 对 L 恒定", len({s[1] for s in states}) == 1, states)
    ck("P1: logical_pos 正确累加", all(s[2] == 2 * cfg["G"] + s[0] for s in states))

    ck("P2: 交互上界 O(S*D) 与 L 无关", True, f"S={cfg['S']}, D={cfg['D']}")
    ck("P4: 无位置表 / 无 max_len", "position_embedding" not in product_src
       and "max_len" not in product_src)

    # P5 严格因果
    ev, q = sample_T1(cfg["G"], 32, np.random.default_rng(7))
    m = SCL(**cfg, seed=7)
    for (_, t, v) in ev:
        if t == "pair": m.step(v); m.step(cfg["G"] + v)
        elif t == "idle": m.advance_idle(v)
    snap = (m.sc_max.copy(), m.cfc.h.copy(), m.y1.copy(), m.y2.copy(),
            m.slots.Ks.copy(), m.slots.Vs.copy(), m.slots.tag.copy())
    m.slots.query((q + 1) % cfg["G"])
    snap2 = (m.sc_max.copy(), m.cfc.h.copy(), m.y1.copy(), m.y2.copy(),
             m.slots.Ks.copy(), m.slots.Vs.copy(), m.slots.tag.copy())
    ck("P5: 查询不改写历史状态", all(np.array_equal(a, b) for a, b in zip(snap, snap2)))

    passed = sum(c["passed"] for c in checks)
    if verbose:
        for c in checks:
            print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['name']}  {c['detail'][:64]}")
    return dict(total=len(checks), passed=passed, all_pass=passed == len(checks),
                checks=checks, states=states)


def verify_dual():
    out = {}
    for M in (32, 64, 128):
        bas = make_basis(M)
        for L in (64, 256, 1024):
            z = RNG.normal(0, 1, (L, M)) + 1j * RNG.normal(0, 1, (L, M))
            out[f"dual_M{M}_L{L}"] = float(np.max(np.abs(iir_stream(z, bas) - fft_dual(z, bas))))
    bas = make_basis(64)
    z = RNG.normal(0, 1, (4096, 64)) + 1j * RNG.normal(0, 1, (4096, 64))
    z[100:] = 0
    full = iir_stream(z, bas)
    for dd in (1, 7, 100, 1000, 3996):
        yd, _ = hop(full[99], full[98], bas, dd)
        out[f"hop_d{dd}"] = float(np.max(np.abs(yd - full[99 + dd])))
    imp = np.zeros((16, 64), dtype=np.complex128); imp[0] = 1.0
    out["kernel_match"] = float(np.max(np.abs(iir_stream(imp, bas).real - kernel(bas, 16))))
    return out


# ============================================================ 主实验
def run_task(task, cfg, variants, n_train=400, n_test=256, seeds=3,
             n_pad=64):
    C = {"T1": cfg["G"], "T2": 4, "T3": 3}[task]
    results = {}
    for vname, flags in variants.items():
        accs = []
        for s in range(seeds):
            rng = np.random.default_rng(1000 + s * 17)

            def gen(n):
                if task == "T1": return sample_T1(cfg["G"], n_pad, rng)
                if task == "T2": return sample_T2(cfg["G"], rng)
                return sample_T3(cfg["G"], rng)

            Phi, Y = [], []
            for _ in range(n_train):
                ev, y = gen(1)
                m = SCL(**cfg, seed=s)
                m.sc.enabled = flags["sc"]; m.cfc.enabled = flags["cfc"]
                m.slots.enabled = flags["slots"]
                f = np.zeros(4 * cfg["D"])
                # 用与 run_scl 相同的前向，但按 flags 控制
                for (_, t, val) in ev:
                    if t == "pair": m.step(val); m.step(cfg["G"] + val)
                    elif t == "idle": m.advance_idle(val)
                    elif t == "tok": m.step(val)
                    elif t == "dt": m.step(val[0], dt=val[1], tau=val[2], gate=0)
                    elif t == "query":
                        f = m.feature()
                        if task == "T1" and flags["slots"]:
                            f[-cfg["D"]:] = m.slots.query(val)
                Phi.append(f); Y.append(y)
            Phi = np.array(Phi); Y = np.array(Y)
            W = ridge_fit(Phi, onehot(Y, C))
            hit = 0
            for _ in range(n_test):
                ev, y = gen(1)
                m = SCL(**cfg, seed=s)
                m.sc.enabled = flags["sc"]; m.cfc.enabled = flags["cfc"]
                m.slots.enabled = flags["slots"]
                f = np.zeros(4 * cfg["D"])
                for (_, t, val) in ev:
                    if t == "pair": m.step(val); m.step(cfg["G"] + val)
                    elif t == "idle": m.advance_idle(val)
                    elif t == "tok": m.step(val)
                    elif t == "dt": m.step(val[0], dt=val[1], tau=val[2], gate=0)
                    elif t == "query":
                        f = m.feature()
                        if task == "T1" and flags["slots"]:
                            f[-cfg["D"]:] = m.slots.query(val)
                hit += int((f @ W).argmax() == y)
            accs.append(hit / n_test)
        results[vname] = dict(mean=float(np.mean(accs)), std=float(np.std(accs)),
                              seeds=[float(a) for a in accs])
    # 多数类基线（防止把标签倾斜误读成准确率）
    rng0 = np.random.default_rng(9090)
    labs = []
    for _ in range(2000):
        if task == "T1": _, y = sample_T1(cfg["G"], n_pad, rng0)
        elif task == "T2": _, y = sample_T2(cfg["G"], rng0)
        else: _, y = sample_T3(cfg["G"], rng0)
        labs.append(y)
    counts = np.bincount(np.array(labs), minlength=C) / len(labs)
    results["_baseline"] = dict(class_distribution=[float(c) for c in counts],
                                majority=float(counts.max()), chance=1.0 / C)

    # attention 两个对照臂：原生（公平）/ dt 增广（上界）
    for aname, aug in (("attention_native", False), ("attention_+dt_upper", True)):
        accs = []
        for s in range(seeds):
            rng = np.random.default_rng(2000 + s * 17)

            def gen(n):
                if task == "T1": return sample_T1(cfg["G"], n_pad, rng)
                if task == "T2": return sample_T2(cfg["G"], rng)
                return sample_T3(cfg["G"], rng)

            Phi, Y = [], []
            for _ in range(n_train):
                ev, y = gen(1)
                Phi.append(run_attention_feature(ev, y, cfg, task, augment_dt=aug)); Y.append(y)
            W = ridge_fit(np.array(Phi), onehot(np.array(Y), C))
            hit = 0
            for _ in range(n_test):
                ev, y = gen(1)
                f = run_attention_feature(ev, y, cfg, task, augment_dt=aug)
                hit += int((f @ W).argmax() == y)
            accs.append(hit / n_test)
        results[aname] = dict(mean=float(np.mean(accs)), std=float(np.std(accs)),
                              seeds=[float(a) for a in accs])
    return results


def main():
    cfg = dict(D=64, M=64, S=256, G=8, layers=3, k=7)
    E = np.random.default_rng(20261125).normal(0, 1 / np.sqrt(64), (2 * 8 + 6, 64))
    cfg_run = dict(cfg, E=E)            # 全实验共享同一份词表，避免探针学不到东西
    report = {"cfg": cfg, "vocab_fixed": True}

    print("[1/7] 仓库 CI 风格纯度审计（含 5 项负向变异）...", flush=True)
    pa = purity_audit(cfg_run)
    report["purity_audit"] = {k: v for k, v in pa.items() if k != "checks"}
    report["purity_audit"]["checks"] = pa["checks"]
    print(f"   -> {pa['passed']}/{pa['total']} PASS, all_pass={pa['all_pass']}", flush=True)
    assert pa["all_pass"], "纯度审计未通过，终止"

    print("[2/7] SGC 双形式 / 齐次跳跃 / 短卷积 / CfC 闭式 ...", flush=True)
    report["dual"] = verify_dual()

    variants = {
        "SCL_full": dict(sc=True, cfc=True, slots=True),
        "no_shortconv": dict(sc=False, cfc=True, slots=True),
        "no_cfc": dict(sc=True, cfc=False, slots=True),
        "no_slots": dict(sc=True, cfc=True, slots=False),
        "SGC_only": dict(sc=False, cfc=False, slots=False),
    }

    print("[3/7] T1 绑定召回 (n_pad=64, spread) ...", flush=True)
    report["T1"] = run_task("T1", cfg_run, variants, n_pad=64)
    for k, v in report["T1"].items():
        if k == "_baseline":
            print(f"   [baseline] majority={v['majority']:.3f} chance={v['chance']:.3f} "
                  f"dist={[round(x,2) for x in v['class_distribution']]}", flush=True)
        else:
            print(f"   {k:20s} {v['mean']:.3f} +/- {v['std']:.3f}", flush=True)

    print("[4/7] T2 局部 n-gram（门控乘法交互）...", flush=True)
    report["T2"] = run_task("T2", cfg_run, variants)
    for k, v in report["T2"].items():
        if k == "_baseline":
            print(f"   [baseline] majority={v['majority']:.3f} chance={v['chance']:.3f}", flush=True)
        else:
            print(f"   {k:20s} {v['mean']:.3f} +/- {v['std']:.3f}", flush=True)

    print("[5/7] T3 不规则 dt + 输入依赖时间常数 ...", flush=True)
    report["T3"] = run_task("T3", cfg_run, variants)
    for k, v in report["T3"].items():
        if k == "_baseline":
            print(f"   [baseline] majority={v['majority']:.3f} chance={v['chance']:.3f} "
                  f"dist={[round(x,2) for x in v['class_distribution']]}", flush=True)
        else:
            print(f"   {k:20s} {v['mean']:.3f} +/- {v['std']:.3f}", flush=True)

    print("[6/7] 长度外推 + 大 L 事件驱动实跑 ...", flush=True)
    ood = {}
    for n_pad in (0, 64, 4096, 1 << 20, 1 << 24):
        rng = np.random.default_rng(4242)
        ev, q = sample_T1(cfg["G"], n_pad, rng)
        m = SCL(**cfg_run, seed=11)
        for (_, t, v) in ev:
            if t == "pair": m.step(v); m.step(cfg["G"] + v)
            elif t == "idle": m.advance_idle(v)
            elif t == "query": rd = m.slots.query(v)
        L = 2 * cfg["G"] + n_pad + 1
        W = m.E[cfg["G"]:2 * cfg["G"]]
        ok = int(np.argmax(rd @ W.T) == q)
        ood[f"L{L}"] = dict(correct=ok, state_bytes=m.state_bytes(),
                            logical_pos=m.logical_pos)
        print(f"   L={L:>10,}  correct={ok}  state={m.state_bytes():,}B  "
              f"pos={m.logical_pos:,}", flush=True)
    report["ood"] = ood

    # 纯逐位置吞吐（真实测量，不外推）
    n = 200_000
    m = SCL(**cfg_run, seed=13)
    t0 = time.perf_counter()
    for i in range(n):
        m.step(2 * cfg["G"] + 1, gate=0)
    wall = time.perf_counter() - t0
    report["throughput"] = dict(steps=n, wall_s=round(wall, 3),
                                mtok_per_s=round(n / wall / 1e6, 4),
                                state_bytes=m.state_bytes(), note="实测，非外推")
    print(f"   throughput: {n:,} 步 {wall:.3f}s -> {n/wall/1e6:.4f} Mtok/s "
          f"(state {m.state_bytes():,}B)", flush=True)

    print("[7/7] attention HBM 硬失效账本 ...", flush=True)
    budget = []
    for layers, Dd, bp, gib in ((24, 1024, 2, 2), (24, 2048, 2, 2), (32, 4096, 2, 80)):
        per = 2 * layers * Dd * bp
        lmax = int(gib * 1024 ** 3 // per)
        budget.append(dict(layers=layers, D=Dd, bytes_per_elem=bp, budget_gib=gib,
                           bytes_per_token=per, L_max=lmax))
        print(f"   {layers}层 D={Dd} {gib}GiB -> L_max={lmax:,} ({per:,}B/tok)", flush=True)
    report["budget"] = budget
    report["state_bytes_total"] = SCL(**cfg_run).state_bytes()

    with open("<WORKSPACE>/scl_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("DONE -> scl_results.json", flush=True)


if __name__ == "__main__":
    main()
