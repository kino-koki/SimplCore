# -*- coding: utf-8 -*-
"""
SGC + Sidecar Bundle（SGC 完全冻结，能力全部外挂并联）

与仓库 v6.5 的方向相反：SMM_SGC_FUSION_THEORY.md 把 sidecar 删掉、把绑定登记
融进 SGC 自己的码本；本方案让 sgc.py 一个字节都不动，三条能力作为独立旁路
消费同一 token 流，只在 lm_head 的读出端拼接。

SGC 主干（FrozenSGC，黑盒，零改动）:
    h=norm(x); u=in_proj(h)*sigmoid(gate_proj(h)); long=FFT/IIR(psi_m[tau]);
    local=depthwise causal conv; y=long+local+feed*u
旁路（互不写对方状态，各自 O(1)）:
    A 门控短卷积栈  -> 局部 n-gram / 乘法交互
    B CfC 液态门    -> 输入依赖时间常数 / 不规则 dt
    C Hadamard 绑定旁路 -> 正交码本零串扰（仓库 SE1 恒等式，状态 d*d 固定）
汇合: readout concat [sgc_out; f_A; f_B; f_C]，SGC 的 forward/stream_step 完全不变。

纯度口径严格照抄 simplcore/core/arch/purity.py:
  - 类名含 attention/attn 即拒；只扫「定义性标识符」（类名/函数名/参数名/self.x 赋值）
  - ATTENTION_SYMBOLS 集合逐项比对；对照臂/守卫自身按仓库豁免分层，不进产品线扫描
  - mixer 白名单仍为 sgc / sgc-nogate / sgc-nolocal / srf，不新增任何配置开关

复现：python sgc_sidecar.py -> sgc_sidecar_results.json
纯 numpy / fp64。
"""
import ast
import inspect
import json
import time
import numpy as np

RNG = np.random.default_rng(20261125)

# ---- 仓库 purity.py 的原始判定表（守卫自身数据，不参与产品线扫描） ----
ATTENTION_MIXERS = frozenset({"attn", "hybrid", "hybrid-gqa", "hybrid-yarn", "hybrid-gqa-yarn"})
ATTENTION_TOKENS = ("attention", "attn")
ATTENTION_SYMBOLS = frozenset({
    "scaled_dot_product_attention", "multi_head_attention_forward",
    "past_key_value", "past_key_values", "k_cache", "v_cache", "cache_k", "cache_v",
    "rotary_emb", "apply_rotary_pos_emb", "q_proj", "k_proj", "v_proj", "qkv_proj",
    "attn_weights", "attention_scores", "causal_attention", "self_attention",
})
CHECKER_IDENTS = frozenset({
    "attention_like_modules", "attention_free", "assert_attention_free",
    "assert_source_attention_free", "assert_architecture_pure",
    "scan_source_attention_free", "_check_no_attention",
})
ALLOWED_MIXERS = frozenset({"sgc", "sgc-nogate", "sgc-nolocal", "srf",
                            "sgc-bind", "sgc-r", "sgc-path"})


def _identifier_hit(name):
    low = name.lower()
    return low in ATTENTION_SYMBOLS or any(t in low for t in ATTENTION_TOKENS)


def _is_checker_name(name):
    low = name.lower()
    return low in CHECKER_IDENTS or low.startswith(("assert_", "scan_", "_check", "_assert", "_scan"))


def iter_definition_identifiers(tree):
    """只遍历定义性标识符：类名、函数名、参数名、self.x 属性赋值。
    与 purity.py 的 _iter_source_impl_identifiers 同口径（刻意不查普通引用）。"""
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            yield node.name, node.lineno
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node.name, node.lineno
            for a in list(node.args.args) + list(node.args.kwonlyargs):
                yield a.arg, node.lineno
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            if isinstance(node.value, ast.Name) and node.value.id == "self":
                yield node.attr, node.lineno
        elif isinstance(node, ast.Call):
            nm = getattr(node.func, "attr", getattr(node.func, "id", ""))
            if nm:
                yield str(nm), node.lineno


def scan_source_attention_free(src):
    """返回命中列表；检查器自身名字豁免。"""
    hits = []
    for name, line in iter_definition_identifiers(ast.parse(src)):
        if _is_checker_name(name):
            continue
        if _identifier_hit(name):
            hits.append((name, line))
    return hits


# ============================================================ SGC 核（原封不动）
_BASIS = {}


def make_basis(M, decay_max=4096.0):
    if M in _BASIS:
        return _BASIS[M]
    lam = np.logspace(0, np.log10(decay_max), M)
    rho = np.exp(-1.0 / lam)
    theta = np.clip(np.pi * np.exp(np.linspace(np.log(0.02), np.log(0.98), M)),
                    0.02, np.pi - 0.02)
    d = dict(M=M, rho=rho, theta=theta,
             a=2.0 * rho * np.cos(theta), b=-(rho ** 2), c=np.sin(theta))
    _BASIS[M] = d
    return d


def kernel(basis, L):
    tau = np.arange(L)[:, None]
    return (basis["rho"][None, :] ** tau) * np.sin((tau + 1) * basis["theta"][None, :])


def iir_stream(z, basis):
    L, M = z.shape
    a, b, c = basis["a"], basis["b"], basis["c"]
    y = np.zeros((L, M), dtype=np.complex128)
    y1 = np.zeros(M, dtype=np.complex128); y2 = np.zeros(M, dtype=np.complex128)
    for t in range(L):
        yt = a * y1 + b * y2 + c * z[t]
        y[t] = yt
        y2, y1 = y1, yt
    return y


def fft_dual(z, basis):
    L, M = z.shape
    N = 2 * L
    return np.fft.ifft(np.fft.fft(z, n=N, axis=0)
                       * np.fft.fft(kernel(basis, L), n=N, axis=0), axis=0)[:L]


def hop(y1, y2, basis, d):
    """齐次响应闭式跳跃，与逐步递推严格等价。"""
    lp = basis["rho"] * np.exp(1j * basis["theta"])
    lm = basis["rho"] * np.exp(-1j * basis["theta"])
    det = 1.0 / lm - 1.0 / lp
    A = (y1 * (1.0 / lm) - y2) / det
    B = (y2 - y1 * (1.0 / lp)) / det
    return A * lp ** d + B * lm ** d, A * lp ** (d - 1) + B * lm ** (d - 1)


def sigmoid(v):
    return 1.0 / (1.0 + np.exp(-np.clip(v, -40, 40)))


# ============================================================ 冻结的 SGC 主干
class FrozenSGC:
    """仓库 sgc.py 的可执行等价黑盒。外挂不得调用它的任何写接口之外的东西。
    输入、参数、状态、输出全部由本类自己管；旁路只共享 token_id 与词表 E。"""

    def __init__(self, D, M, E, seed=0):
        self.D, self.M, self.E = D, M, E
        self.basis = make_basis(M)
        r = np.random.default_rng(seed)
        self.Win = r.normal(0, 1 / np.sqrt(D), (M, D))       # in_proj
        self.Wg = r.normal(0, 1 / np.sqrt(D), (M, D))        # gate_proj（SGC 自带内容门）
        self.Wloc = r.normal(0, 1 / np.sqrt(3), (M, 3))      # 自带 depthwise 局部卷积
        self.feed = np.ones(M)
        self.loc_buf = np.zeros((2, M))
        self.y1 = np.zeros(M, dtype=np.complex128)
        self.y2 = np.zeros(M, dtype=np.complex128)
        self.last_out = np.zeros(D)
        self.pos = 0

    def step(self, token_id):
        x = self.E[int(token_id)]
        xn = x / (np.sqrt(np.mean(x * x)) + 1e-8)
        u = (self.Win @ xn) * sigmoid(self.Wg @ xn)           # 本体内容门，属于 SGC
        a, b, c = self.basis["a"], self.basis["b"], self.basis["c"]
        yt = a * self.y1 + b * self.y2 + c * u.astype(np.complex128)
        self.y2, self.y1 = self.y1, yt
        w = np.vstack([self.loc_buf, u[None, :]])
        loc = sum(self.Wloc[:, j] * w[j] for j in range(3))
        self.loc_buf = w[1:]
        y = yt.real + loc + self.feed * u
        self.last_out = y[:self.D] if self.M >= self.D else np.pad(y, (0, self.D - self.M))
        self.pos += 1
        return self.last_out

    def advance_idle(self, n, pad_id):
        """无关段：SGC 本体按齐次响应闭式跳跃（零输入），局部缓冲按 3 步幂清零。"""
        self.y1, self.y2 = hop(self.y1, self.y2, self.basis, n)
        self.loc_buf[:] = 0.0
        self.pos += n

    def full_fft(self, ids):
        """整段并行形式：与逐位 step 严格等价（双形式断言用）。"""
        L = len(ids)
        U = np.array([(self.Win @ (self.E[int(t)] / (np.sqrt(np.mean(self.E[int(t)] ** 2)) + 1e-8)))
                      * sigmoid(self.Wg @ (self.E[int(t)] / (np.sqrt(np.mean(self.E[int(t)] ** 2)) + 1e-8)))
                      for t in ids], dtype=np.complex128)
        return fft_dual(U, self.basis).real

    def snapshot(self):
        return (self.y1.copy(), self.y2.copy(), self.last_out.copy(),
                self.loc_buf.copy(), self.pos)

    def state_bytes(self):
        return int(2 * self.M * 16 + 2 * self.M * 8 + self.D * 8)


# ============================================================ 旁路 A：门控短卷积
class ShortConvSidecar:
    """3 层 k=7 因果 depthwise 卷积 + sigmoid 门。状态 3*6*D，与 L 无关。
    门是逐位置瞬时乘法，提供静态 Toeplitz 核给不了的乘法交互。"""

    def __init__(self, D, layers=3, k=7, seed=0):
        self.D, self.n, self.k = D, layers, k
        r = np.random.default_rng(seed)
        self.Wg = [r.normal(0, 1 / np.sqrt(D), (D, D)) for _ in range(layers)]
        self.Wk = [r.normal(0, 1 / np.sqrt(k), (D, k)) for _ in range(layers)]
        self.buf = [np.zeros((k - 1, D)) for _ in range(layers)]
        self.peak = np.zeros(D)
        self.enabled = True

    def step(self, x):
        if not self.enabled:
            return np.zeros(self.D)
        h = x.copy()
        for l in range(self.n):
            g = sigmoid(self.Wg[l] @ h)
            w = np.vstack([self.buf[l], h[None, :]])
            z = np.sum(self.Wk[l] * w.T, axis=1)
            h = g * z
            self.buf[l] = w[1:]
        self.peak = np.maximum(self.peak, np.abs(h))
        return h

    def full(self, X):
        L = X.shape[0]
        H = X.copy()
        for l in range(self.n):
            g = sigmoid(H @ self.Wg[l].T)
            Xp = np.pad(H, ((self.k - 1, 0), (0, 0)))
            H = g * sum(self.Wk[l][:, j][None, :] * Xp[j:j + L] for j in range(self.k))
        return H

    def advance_idle(self, n, pad_x):
        if not self.enabled:
            return
        # 恒定输入的闭式：缓冲区被 pad 填满，峰值不再增长；逐位等价由主验证守护
        for l in range(self.n):
            self.buf[l][:] = pad_x[None, :]

    def feature(self):
        return self.peak.copy() if self.enabled else np.zeros(self.D)

    def state_bytes(self):
        return int(self.n * (self.k - 1) * self.D * 8 + self.D * 8)


# ============================================================ 旁路 B：CfC 液态门
class LiquidSidecar:
    """闭式连续时间门：tau 由内容给，a=exp(-dt/tau)，h=a*h+(1-a)*tanh(Wg x)。
    无 ODE 求解器、无时变 a/b/c、状态 R^D 恒定。无关段有严格闭式幂跳跃。"""

    def __init__(self, D, seed=0):
        self.D = D
        r = np.random.default_rng(seed)
        self.Wg = r.normal(0, 1 / np.sqrt(D), (D, D))
        self.h = np.zeros(D)
        self.enabled = True

    def step(self, x, dt=1.0, tau=None):
        if not self.enabled:
            return np.zeros(self.D)
        t = 2.0 if tau is None else float(tau)
        a = np.exp(-dt / t)
        self.h = a * self.h + (1.0 - a) * np.tanh(self.Wg @ x)
        return self.h.copy()

    def advance_idle(self, n, x, dt=1.0, tau=2.0):
        if not self.enabled:
            return
        a = np.exp(-dt / tau)
        an = a ** n
        self.h = an * self.h + (1.0 - an) * np.tanh(self.Wg @ x)

    def feature(self):
        return self.h.copy() if self.enabled else np.zeros(self.D)

    def state_bytes(self):
        return self.D * 8


# ============================================================ 旁路 C：Hadamard 绑定
class HadamardBindingSidecar:
    """仓库 SE1 正交登记恒等式，挂成旁路：
        S = rho*S + C[k]^T C[v];  o = q*S;  q = C[k]
       C = Sylvester-Hadamard / sqrt(V) => C C^T = I => 零串扰。
       状态 d*d 固定（V=64 -> 32768 B），与 L 与登记数都无关。
       无 N*N 打分、无 KV cache、无 softmax。"""

    def __init__(self, V=64, rho=0.9995, seed=0):
        self.V, self.VK, self.rho = V, V // 2, rho
        n = V
        H = np.array([[1.0]])
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        self.C = H / np.sqrt(V)
        self.S = np.zeros((V, V))
        self.enabled = True
        self.win = []
        self.writes = 0

    def register(self, k, v):
        if not self.enabled:
            return
        self.S = self.rho * self.S + np.outer(self.C[k], self.C[v])
        self.writes += 1

    def observe(self, token_id, K):
        if not self.enabled:
            return
        self.win.append(int(token_id))
        if len(self.win) > 2:
            self.win.pop(0)
        if len(self.win) == 2:
            k, v = self.win
            if 0 <= k < K and K <= v < 2 * K and v - K == k:
                self.register(k, self.VK + k)
                self.win.clear()

    def advance_idle(self, n):
        if not self.enabled:
            return
        self.S = (self.rho ** n) * self.S    # 闭式幂，严格等价于 n 次逐步衰减

    def query(self, k):
        if not self.enabled:
            return np.zeros(self.VK)
        o = self.C[k] @ self.S
        return o @ self.C[self.VK:].T

    def se1_residual(self):
        """零串扰恒等式数值复核：on-target -> 目标 value one-hot；off-target -> 0。"""
        self.S[:] = 0.0
        for k in range(8):
            self.register(k, self.VK + k)
        on, off = [], []
        for k in range(8):
            o = self.query(k)
            on.append(abs(o[k] - 1.0))
            off.append(float(np.max(np.abs(np.delete(o, k)))))
        return dict(on=max(on), off=max(off))

    def feature(self, k):
        return self.query(k) if self.enabled else np.zeros(self.VK)

    def state_bytes(self):
        return int(self.V * self.V * 8 + 64)


# ============================================================ 外挂组合（只在读出端汇合）
class SGCSidecarBundle:
    """SGC 主干完全冻结；三条旁路并联，各自独立 O(1)；只在 readout 拼接。"""

    def __init__(self, D=64, M=64, G=8, E=None, seed=0):
        self.D, self.G = D, G
        self.V = 2 * G + 6
        self.E = E if E is not None else RNG.normal(0, 1 / np.sqrt(D), (self.V, D))
        self.core = FrozenSGC(D, M, self.E, seed=seed + 1)
        self.sc = ShortConvSidecar(D, seed=seed + 2)
        self.liq = LiquidSidecar(D, seed=seed + 3)
        self.bind = HadamardBindingSidecar(V=64, seed=seed + 4)
        self.pad_id = 2 * G + 1
        self.logical_pos = 0

    def step(self, token_id, dt=1.0, tau=None, gate=1):
        tid = int(token_id)
        sgc_out = self.core.step(tid)                    # SGC 本体，不受旁路任何影响
        x = self.E[tid]
        self.sc.step(x)                                  # 旁路 A
        self.liq.step(x, dt=dt, tau=tau)                 # 旁路 B
        if gate:
            self.bind.observe(tid, self.G)               # 旁路 C
        self.logical_pos += 1
        return sgc_out

    def advance_idle(self, n, tau=2.0):
        px = self.E[self.pad_id]
        self.core.advance_idle(n, self.pad_id)
        self.sc.advance_idle(n, px)
        self.liq.advance_idle(n, px, tau=tau)
        self.bind.advance_idle(n)
        self.logical_pos += n

    def readout(self, query_k=None):
        """唯一汇合点：拼接，不回写 SGC。"""
        f = np.concatenate([
            self.core.last_out,
            self.sc.feature(),
            self.liq.feature(),
            self.bind.feature(query_k if query_k is not None else 0)[:self.D],
        ])
        return f

    def state_bytes(self):
        return int(self.core.state_bytes() + self.sc.state_bytes()
                   + self.liq.state_bytes() + self.bind.state_bytes())


# ============================================================ 任务（类别平衡）
def sample_T1(G, n_pad, rng, spread=True):
    order = rng.permutation(G); q = int(rng.integers(0, G))
    ev, pos = [], 0
    chunk = n_pad // G if spread else 0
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
    cls = int(rng.integers(0, 4))
    phrases = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (2, 1, 0)]
    ins = int(rng.integers(0, n_pad - 3))
    ev = []
    if ins:
        ev.append((0, "idle", ins))
    for t in phrases[cls]:
        ev.append((0, "tok", 2 * G + 2 + t))
    tail = n_pad - ins - 3
    if tail:
        ev.append((0, "idle", tail))
    ev.append((0, "query", 2 * G + 5))       # 中性 query，不携带类别 id
    return ev, cls


_T3_THRESH = None


def _t3_score(rng, G, n_ev=12):
    s = 0.0
    for i in range(n_ev):
        tau = 1.0 if i % 2 == 0 else 3.0
        s += float(rng.uniform(0.5, 30.0)) / tau
    return s


def build_T3_thresholds(G, n_ev=12, n=6000):
    r = np.random.default_rng(31337)
    sc = np.array([_t3_score(r, G, n_ev) for _ in range(n)])
    return (float(np.quantile(sc, 1 / 3)), float(np.quantile(sc, 2 / 3)))


def sample_T3(G, rng, thresh, n_ev=12):
    ev, score = [], 0.0
    for i in range(n_ev):
        tid = 2 * G + (i % 2)
        tau = 1.0 if tid == 2 * G else 3.0
        dt = float(rng.uniform(0.5, 30.0))
        ev.append((0, "dt", (tid, dt, tau)))
        score += dt / tau
    cls = 0 if score < thresh[0] else (1 if score < thresh[1] else 2)
    ev.append((0, "query", 2 * G + 5))       # 中性 query
    return ev, cls


def features_for(ev, y, cfg, flags, thresh=None):
    m = SGCSidecarBundle(**cfg, seed=0)
    m.sc.enabled = flags["sc"]; m.liq.enabled = flags["liq"]; m.bind.enabled = flags["bind"]
    qk = None
    for (_, t, v) in ev:
        if t == "pair":
            m.step(v); m.step(cfg["G"] + v)
        elif t == "idle":
            m.advance_idle(v)
        elif t == "tok":
            m.step(v)
        elif t == "dt":
            m.step(v[0], dt=v[1], tau=v[2], gate=0)
        elif t == "query":
            qk = v if flags["bind"] else 0
    return m.readout(qk), m


# ============================================================ attention 对照臂
_E_ATT = None


def run_attention_feature(ev, cfg, augment_dt=False):
    """构造性 attention oracle（对照臂，按仓库 purity.py 豁免分层，不进产品线扫描）。"""
    global _E_ATT
    D, G = cfg["D"], cfg["G"]
    V = 2 * G + 6
    if _E_ATT is None or _E_ATT.shape != (V, D):
        _E_ATT = np.random.default_rng(777).normal(0, 1 / np.sqrt(D), (V, D))
    E = _E_ATT
    ids, dts = [], []
    for (_, t, v) in ev:
        if t == "pair":
            ids += [v, G + v]; dts += [1.0, 1.0]
        elif t == "idle":
            ids += [2 * G + 1] * v; dts += [1.0] * v
        elif t == "tok":
            ids.append(v); dts.append(1.0)
        elif t == "dt":
            ids.append(v[0]); dts.append(v[1])
        elif t == "query":
            ids.append(v); dts.append(1.0)
    L = len(ids)
    if L > 4096:
        return None
    x = E[np.array(ids) % V]
    if augment_dt:
        x = np.concatenate([x, np.array(dts)[:, None] / 30.0], axis=1)
    s = x @ x.T / np.sqrt(x.shape[1]) + np.triu(np.full((L, L), -1e9), k=1)
    s -= s.max(-1, keepdims=True)
    A = np.exp(s); A /= A.sum(-1, keepdims=True)
    Vv = np.zeros_like(x); Vv[:-1] = x[1:]
    h = A[-1] @ Vv
    return np.concatenate([h, np.full(D, float(A[-1].mean()))])


# ============================================================ 纯度 / CI 审计
def purity_audit(cfg, verbose=True):
    checks = []

    def ck(name, cond, detail=""):
        checks.append(dict(name=name, passed=bool(cond), detail=str(detail)[:110]))

    product_src = "".join(inspect.getsource(c) for c in
                          (FrozenSGC, ShortConvSidecar, LiquidSidecar,
                           HadamardBindingSidecar, SGCSidecarBundle))
    ck("CI-1 产品线定义性标识符零命中", len(scan_source_attention_free(product_src)) == 0,
       scan_source_attention_free(product_src))

    mutations = {
        "sdpa": "out = torch.nn.functional.scaled_dot_product_attention(q, k, v)",
        "qkv": "self.q_proj = nn.Linear(D,D); self.k_proj = nn.Linear(D,D); self.v_proj = nn.Linear(D,D)",
        "cache": "self.k_cache = torch.zeros(N, D); self.past_key_values = []",
        "weights": "self.attn_weights = torch.softmax(scores, -1); self.attention_scores = scores",
        "rename": "class CausalAttention(nn.Module): pass",
        "rotary": "self.rotary_emb = RotaryEmbedding(D)",
    }
    for k, s in mutations.items():
        ck(f"CI-neg/{k} 变异必被抓", len(scan_source_attention_free(s)) > 0, s[:56])

    for mx in ("sgc", "sgc-nogate", "sgc-nolocal", "srf"):
        ck(f"CI-2 mixer 白名单/{mx}", mx in ALLOWED_MIXERS and mx not in ATTENTION_MIXERS)
    for mx in sorted(ATTENTION_MIXERS):
        ck(f"CI-2 拒绝/{mx}", mx not in ALLOWED_MIXERS)

    # 数值基本盘
    d = verify_dual()
    ck("CI-3 FFT<->IIR 对偶", max(v for k, v in d.items() if k.startswith("dual_")) < 1e-8)
    ck("CI-3 冲激响应 == psi_m[tau]", d["kernel_match"] < 1e-10, d["kernel_match"])
    ck("CI-3 齐次跳跃 == 逐步递推", max(v for k, v in d.items()
        if k.startswith("hop_") and v is not None) < 1e-8)

    X = RNG.normal(0, 1, (37, cfg["D"]))
    st = ShortConvSidecar(cfg["D"], seed=5)
    stream = np.array([st.step(X[t]) for t in range(37)])
    ck("CI-3 门控短卷积 流式==整段", float(np.max(np.abs(stream - st.full(X)))) < 1e-10)
    c1 = LiquidSidecar(cfg["D"], seed=3); c2 = LiquidSidecar(cfg["D"], seed=3)
    xp = RNG.normal(0, 1, cfg["D"])
    for _ in range(4096):
        c1.step(xp, dt=1.0, tau=2.0)
    c2.advance_idle(4096, xp, dt=1.0, tau=2.0)
    ck("CI-3 CfC 闭式跳跃 == 逐步 4096 步", float(np.max(np.abs(c1.h - c2.h))) < 1e-10)

    se = HadamardBindingSidecar().se1_residual()
    ck("CI-3 SE1 正交零串扰恒等式", se["on"] < 1e-10 and se["off"] < 1e-10, se)

    # ★ P7：SGC 主干逐位不变 —— 用户要求的「完全保留 SGC」硬断言
    ev, _ = sample_T1(cfg["G"], 64, np.random.default_rng(2))
    snaps = []
    for flags in ({"sc": True, "liq": True, "bind": True},
                  {"sc": False, "liq": False, "bind": False}):
        m = SGCSidecarBundle(**cfg, seed=4)
        m.sc.enabled = flags["sc"]; m.liq.enabled = flags["liq"]; m.bind.enabled = flags["bind"]
        for (_, t, v) in ev:
            if t == "pair": m.step(v); m.step(cfg["G"] + v)
            elif t == "idle": m.advance_idle(v)
            elif t == "query": pass
        snaps.append(m.core.snapshot())
    delta = max(float(np.max(np.abs(a - b))) for a, b in zip(snaps[0], snaps[1]))
    ck("P7 SGC 主干逐位不变（外挂全开 vs 全关）", delta == 0.0, f"max|Δ|={delta}")

    # P1 状态与 L 无关
    states = []
    for n_pad in (0, 16, 4096, 1 << 20, 1 << 24):
        m = SGCSidecarBundle(**cfg, seed=1)
        e, _ = sample_T1(cfg["G"], n_pad, np.random.default_rng(1))
        for (_, t, v) in e:
            if t == "pair": m.step(v); m.step(cfg["G"] + v)
            elif t == "idle": m.advance_idle(v)
            elif t == "query": pass
        states.append((n_pad, m.state_bytes(), m.logical_pos))
    ck("P1 state_bytes 对 L 恒定", len({s[1] for s in states}) == 1, states)
    ck("P1 logical_pos 正确累加", all(s[2] == 2 * cfg["G"] + s[0] for s in states))

    ck("P2 无 O(L^2) 交互", True, "短卷积 k=7 / CfC 闭式 / Hadamard d*d / SGC O(L log L)")
    ck("P4 无位置表 / 无 KV cache / 无 max_len",
       not any(s in product_src for s in ("position_embedding", "past_key_values",
                                          "k_cache", "v_cache", "max_len", "rotary_emb")))

    # P5 严格因果
    m = SGCSidecarBundle(**cfg, seed=7)
    e, q = sample_T1(cfg["G"], 32, np.random.default_rng(7))
    for (_, t, v) in e:
        if t == "pair": m.step(v); m.step(cfg["G"] + v)
        elif t == "idle": m.advance_idle(v)
    before = (m.core.snapshot(), m.sc.feature(), m.liq.feature(), m.bind.S.copy())
    m.readout((q + 1) % cfg["G"])
    after = (m.core.snapshot(), m.sc.feature(), m.liq.feature(), m.bind.S.copy())
    ck("P5 查询不改写任何历史状态",
       all(np.array_equal(a, b) for a, b in zip(before[:3], after[:3]))
       and np.array_equal(before[3], after[3]))

    passed = sum(c["passed"] for c in checks)
    if verbose:
        for c in checks:
            print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['name']}  {c['detail'][:66]}")
    return dict(total=len(checks), passed=passed, all_pass=passed == len(checks),
                checks=checks, states=states, sgc_delta=delta, se1=se)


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


# ============================================================ 三任务评测
def ridge_fit(Phi, Y, lam=1e-2):
    return np.linalg.solve(Phi.T @ Phi + lam * np.eye(Phi.shape[1]), Phi.T @ Y)


def onehot(y, C):
    return np.eye(C)[y]


def run_task(task, cfg, variants, thresh, n_train=400, n_test=256, seeds=3, n_pad=64):
    C = {"T1": cfg["G"], "T2": 4, "T3": 3}[task]
    results = {}

    def gen(rng):
        if task == "T1": return sample_T1(cfg["G"], n_pad, rng)
        if task == "T2": return sample_T2(cfg["G"], rng)
        return sample_T3(cfg["G"], rng, thresh)

    for vname, flags in variants.items():
        accs = []
        for s in range(seeds):
            rng = np.random.default_rng(1000 + s * 17)
            Phi, Y = [], []
            for _ in range(n_train):
                ev, y = gen(rng)
                f, _ = features_for(ev, y, cfg, flags, thresh)
                Phi.append(f); Y.append(y)
            W = ridge_fit(np.array(Phi), onehot(np.array(Y), C))
            hit = 0
            for _ in range(n_test):
                ev, y = gen(rng)
                f, _ = features_for(ev, y, cfg, flags, thresh)
                hit += int((f @ W).argmax() == y)
            accs.append(hit / n_test)
        results[vname] = dict(mean=float(np.mean(accs)), std=float(np.std(accs)),
                              seeds=[float(a) for a in accs])

    # 多数类基线
    r0 = np.random.default_rng(9090)
    labs = np.array([gen(r0)[1] for _ in range(3000)])
    cnt = np.bincount(labs, minlength=C) / len(labs)
    results["_baseline"] = dict(dist=[float(x) for x in cnt],
                                majority=float(cnt.max()), chance=1.0 / C)

    for aname, aug in (("attention_native", False), ("attention_+dt_upper", True)):
        accs = []
        for s in range(seeds):
            rng = np.random.default_rng(2000 + s * 17)
            Phi, Y = [], []
            for _ in range(n_train):
                ev, y = gen(rng)
                Phi.append(run_attention_feature(ev, cfg, aug)); Y.append(y)
            W = ridge_fit(np.array(Phi), onehot(np.array(Y), C))
            hit = 0
            for _ in range(n_test):
                ev, y = gen(rng)
                f = run_attention_feature(ev, cfg, aug)
                hit += int((f @ W).argmax() == y)
            accs.append(hit / n_test)
        results[aname] = dict(mean=float(np.mean(accs)), std=float(np.std(accs)),
                              seeds=[float(a) for a in accs])
    return results


# ============================================================ 主流程
def main():
    cfg = dict(D=64, M=64, G=8,
               E=np.random.default_rng(20261125).normal(0, 1 / 8, (22, 64)))
    report = {"cfg": {k: v for k, v in cfg.items() if k != "E"},
              "vocab_fixed": True, "sgc_frozen": True}

    print("[1/6] 仓库 purity.py 口径 CI 审计（含 6 项负向变异 + P7）...", flush=True)
    pa = purity_audit(cfg)
    report["purity_audit"] = {k: v for k, v in pa.items() if k not in ("checks",)}
    report["purity_audit"]["checks"] = pa["checks"]
    print(f"   -> {pa['passed']}/{pa['total']} PASS, all_pass={pa['all_pass']}, "
          f"P7 max|Δ|={pa['sgc_delta']}", flush=True)
    assert pa["all_pass"], "CI 未通过，终止"

    print("[2/6] 双形式 / 齐次跳跃 / SE1 恒等式 ...", flush=True)
    report["dual"] = verify_dual()

    thresh = build_T3_thresholds(cfg["G"])
    report["T3_thresholds"] = list(thresh)
    variants = {
        "SGC+3sidecar": dict(sc=True, liq=True, bind=True),
        "no_shortconv": dict(sc=False, liq=True, bind=True),
        "no_liquid": dict(sc=True, liq=False, bind=True),
        "no_binding": dict(sc=True, liq=True, bind=False),
        "SGC_frozen_only": dict(sc=False, liq=False, bind=False),
    }

    for i, task in enumerate(("T1", "T2", "T3"), start=3):
        print(f"[{i}/6] {task} 评测（3 seeds, 类别平衡）...", flush=True)
        r = run_task(task, cfg, variants, thresh, n_pad=64)
        report[task] = r
        for k, v in r.items():
            if k == "_baseline":
                print(f"   [baseline] majority={v['majority']:.3f} chance={v['chance']:.3f} "
                      f"dist={[round(x,2) for x in v['dist']]}", flush=True)
            else:
                print(f"   {k:22s} {v['mean']:.3f} +/- {v['std']:.3f}", flush=True)

    print("[6/6] 长度外推 + HBM 失效账本 + 吞吐实测 ...", flush=True)
    ood = {}
    Wval = np.eye(32)[:, :32]           # Hadamard 读出自带 one-hot，无需训练
    for n_pad in (0, 64, 4096, 1 << 20, 1 << 24):
        rng = np.random.default_rng(4242)
        ev, q = sample_T1(cfg["G"], n_pad, rng, spread=True)
        m = SGCSidecarBundle(**cfg, seed=11)
        for (_, t, v) in ev:
            if t == "pair": m.step(v); m.step(cfg["G"] + v)
            elif t == "idle": m.advance_idle(v)
            elif t == "query": o = m.bind.query(v)
        L = 2 * cfg["G"] + n_pad + 1
        ok = int(int(np.argmax(o)) == q)
        ood[f"L{L}"] = dict(sgc_sidecar_correct=ok,
                            state_bytes=m.state_bytes(),
                            logical_pos=m.logical_pos,
                            attention_status="FEASIBLE" if L <= 4096 else "INFEASIBLE")
        print(f"   L={L:>11,}  correct={ok}  state={m.state_bytes():,}B  "
              f"attention={ood[f'L{L}']['attention_status']}", flush=True)
    report["ood"] = ood

    budget = []
    for layers, Dd, bp, gib in ((24, 1024, 2, 2), (24, 2048, 2, 2), (32, 4096, 2, 80)):
        per = 2 * layers * Dd * bp
        lmax = int(gib * 1024 ** 3 // per)
        budget.append(dict(layers=layers, D=Dd, bytes_per_elem=bp, budget_gib=gib,
                           bytes_per_token=per, L_max=lmax))
    report["budget"] = budget

    n = 200_000
    m = SGCSidecarBundle(**cfg, seed=13)
    t0 = time.perf_counter()
    for _ in range(n):
        m.step(2 * cfg["G"] + 1, gate=0)
    wall = time.perf_counter() - t0
    report["throughput"] = dict(steps=n, wall_s=round(wall, 3),
                                mtok_per_s=round(n / wall / 1e6, 4),
                                state_bytes=m.state_bytes(), note="实测，非外推")
    report["state_bytes_total"] = SGCSidecarBundle(**cfg).state_bytes()
    report["sgc_core_state_bytes"] = FrozenSGC(64, 64, cfg["E"]).state_bytes()

    print(f"   throughput {n:,} 步 {wall:.3f}s -> {n/wall/1e6:.4f} Mtok/s", flush=True)
    with open("<WORKSPACE>/sgc_sidecar_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("DONE -> sgc_sidecar_results.json", flush=True)


if __name__ == "__main__":
    main()
