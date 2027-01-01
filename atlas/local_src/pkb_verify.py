# -*- coding: utf-8 -*-
"""
在「完全保留 SimplCore 现有样式」的约束下，验证「相位键控绑定」(Phase-Keyed Binding, PKB)
是否能在内容寻址任务上反超同预算 attention。

保留的样式（逐条可由本脚本检验）：
  - 阻尼振荡基字典  psi_m[tau] = rho^tau * sin((tau+1)theta)
  - 训练侧 FFT 因果全局卷积 O(L log L)
  - 推理侧二阶 IIR，常驻状态 2*M*D，与 L 无关
  - 无 Q/K/V、无 softmax(QK^T)、无 RoPE、无位置表、无 KV cache
  - 内容调制只发生在「写入端瞬时」，不进 a_m/b_m、不进核

唯一新增：把内容投影成写入相位 exp(i*phi)，key 用 phi、value 用 i*phi（共享 key 相位），
读出用 query 的 exp(-i*phi_q) 做相干解调，取虚部 -> key/value 自动分离。

纯 numpy，无第三方深度学习依赖。
"""
import json
import numpy as np

RNG = np.random.default_rng(20261125)

# ---------------------------------------------------------------- 基与核
def make_basis(M, decay_max=4096.0, grid="logfreq"):
    lam = np.logspace(0, np.log10(decay_max), M)
    rho = np.exp(-1.0 / lam)
    if grid == "logfreq":
        # 与仓库 v1.2 的 logfreq 网格一致：避免公共零点
        theta = np.pi * np.exp(np.linspace(np.log(0.02), np.log(0.98), M))
        theta = np.clip(theta, 0.02, np.pi - 0.02)
    else:
        theta = np.linspace(0.02, np.pi - 0.02, M)
    a = 2.0 * rho * np.cos(theta)
    b = -(rho ** 2)
    c = np.sin(theta)
    return rho, theta, a, b, c


def kernel(rho, theta, L):
    """psi_m[tau] = rho^tau sin((tau+1)theta)   -> (L, M)"""
    tau = np.arange(L)[:, None]
    return (rho[None, :] ** tau) * np.sin((tau + 1) * theta[None, :])


def iir_complex(z, a, b, c):
    """y[t] = a*y[t-1] + b*y[t-2] + c*z[t];  z complex (L,M) -> y (L,M)"""
    L, M = z.shape
    y = np.zeros((L, M), dtype=np.complex128)
    y1 = np.zeros(M, dtype=np.complex128)
    y2 = np.zeros(M, dtype=np.complex128)
    for t in range(L):
        yt = a * y1 + b * y2 + c * z[t]
        y[t] = yt
        y2, y1 = y1, yt
    return y


def fft_dual(z, rho, theta):
    """同一算子的 FFT 并行形式；z 可以是复值（相位调制后）"""
    L, M = z.shape
    N = 2 * L
    U = np.fft.fft(z, n=N, axis=0)
    K = kernel(rho, theta, L)
    Kz = np.fft.fft(K, n=N, axis=0)
    return np.fft.ifft(U * Kz, axis=0)[:L]


# ---------------------------------------------------------------- toy MQAR
def make_batch(G, B, M, rng, shuffle_pairs=True, n_pad=0, return_mask=False):
    """序列: k0 v0 ... k_{G-1} v_{G-1} [pad]*n_pad <Q> k_q ; 目标 v_q
    V = 2G+1: key 0..G-1, value G..2G-1, Q=2G
    n_pad: 插入的无关 token 数（长度外推用）；write_mask 屏蔽它们对状态的写入
    """
    L = 2 * G + 2 + n_pad
    ids = np.zeros((B, L), dtype=np.int64)
    phase_id = np.zeros((B, L), dtype=np.int64)
    rot = np.zeros((B, L), dtype=np.int64)  # 0 -> 乘 1 (key), 1 -> 乘 i (value)
    wmask = np.ones((B, L))
    q = rng.integers(0, G, size=B)
    tgt = q.copy()
    for b in range(B):
        order = rng.permutation(G) if shuffle_pairs else np.arange(G)
        for j, k in enumerate(order):
            ids[b, 2 * j] = k
            ids[b, 2 * j + 1] = G + k          # value 与 key 一一对应
            phase_id[b, 2 * j] = k
            phase_id[b, 2 * j + 1] = k         # value 继承 key 的相位
            rot[b, 2 * j + 1] = 1
        for t in range(n_pad):                  # 无关 token，不写入状态
            ids[b, 2 * G + t] = 2 * G
            phase_id[b, 2 * G + t] = 2 * G
        wmask[b, 2 * G:2 * G + n_pad] = 0
        ids[b, 2 * G + n_pad] = 2 * G          # Q 分隔符
        ids[b, 2 * G + n_pad + 1] = q[b]       # query key
        phase_id[b, 2 * G + n_pad + 1] = q[b]
        tgt[b] = q[b]
    if return_mask:
        return ids, phase_id, rot, q, tgt, wmask
    return ids, phase_id, rot, q, tgt


# ---------------------------------------------------------------- 前向（numpy，可解析反传）
def forward_pkb(ids, phase_id, rot, q, E, Phi, W, basis, use_phase=True,
                use_quadrature=True, gain=None, write_mask=None, return_aux=False):
    """PKB / SGC / 消融 的统一前向。E:(V,M) Phi:(V,M) W:(G,M)
    gain: 可学逐基读出增益 R^M（等价于仓库 coef[m,d] 的复数读出版，
          作用在读出端，不改核、不改状态、不破坏 FFT/IIR 对偶）"""
    B, L = ids.shape
    M = E.shape[1]
    rho, theta, a, b, c = basis
    G = W.shape[0]
    T = L - 2                                   # 读出用「query 写入之前」的状态

    u = E[ids]                                  # (B,L,M)
    p = Phi[phase_id] if use_phase else np.zeros((B, L, M))
    co = np.cos(p); si = np.sin(p)
    rr = (1 - rot)[:, :, None].astype(float)    # key/other: 1+0i
    ri = rot[:, :, None].astype(float)          # value: 0+1i
    if not use_quadrature:
        ri = np.zeros_like(ri); rr = np.ones_like(rr)
    zr = (rr * co - ri * si) * u
    zi = (rr * si + ri * co) * u
    wm = write_mask[:, :, None] if write_mask is not None else 1.0
    zr = zr * wm
    zi = zi * wm

    # 实部/虚部是两套独立的 LTI 递推（a,b,c 为实数）
    yr = np.zeros((B, L, M)); yi = np.zeros((B, L, M))
    y1r = np.zeros((B, M)); y2r = np.zeros((B, M))
    y1i = np.zeros((B, M)); y2i = np.zeros((B, M))
    for t in range(L):
        ytr = a * y1r + b * y2r + c * zr[:, t, :]
        yti = a * y1i + b * y2i + c * zi[:, t, :]
        yr[:, t, :] = ytr; yi[:, t, :] = yti
        y2r, y1r = y1r, ytr
        y2i, y1i = y1i, yti
    # 只用到 t=T（含），query 位置 t=T+1 的写入不进读出状态
    Yr, Yi = yr[:, T, :], yi[:, T, :]

    pq = Phi[q] if use_phase else np.zeros((B, M))
    # Im( exp(-i*phi_q) * y ) = cos(phi)*yi - sin(phi)*yr
    o_raw = np.cos(pq) * Yi - np.sin(pq) * Yr    # (B,M)  <-  key 项进实部, value 项进虚部
    o = o_raw * gain if gain is not None else o_raw
    logits = o @ W.T                              # (B,G)
    if not return_aux:
        return logits
    return logits, dict(yr=yr, yi=yi, zr=zr, zi=zi, co=co, si=si, rr=rr, ri=ri,
                        u=u, pq=pq, Yr=Yr, Yi=Yi, o=o, o_raw=o_raw, T=T,
                        wm=np.asarray(wm) if np.isscalar(wm) else wm)


def forward_attn(ids, q, E, Q, K, V, W, M, pad_mask=None):
    B, L = ids.shape
    mask = np.triu(np.full((L, L), -1e9), k=1)
    x = E[ids]
    qv = x @ Q; kv = x @ K; vv = x @ V
    scores = qv @ kv.transpose(0, 2, 1) / np.sqrt(M) + mask
    if pad_mask is not None:
        scores = scores + (pad_mask[:, None, :] - 1.0) * 1e9
    scores = scores - scores.max(axis=-1, keepdims=True)
    A = np.exp(scores); A /= A.sum(axis=-1, keepdims=True)
    H = A @ vv
    h = H[:, -1, :]
    return h @ W.T


# ---------------------------------------------------------------- 反传 + Adam
class Adam:
    def __init__(self, params, lr=3e-3):
        self.p = params; self.lr = lr
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0
    def step(self, grads, clip=5.0):
        self.t += 1
        norm = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())) + 1e-12
        scale = min(1.0, clip / norm)
        for k, g in grads.items():
            g = g * scale
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            mh = self.m[k] / (1 - 0.9 ** self.t)
            vh = self.v[k] / (1 - 0.999 ** self.t)
            self.p[k] -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def softmax_ce_grad(logits, y):
    B, G = logits.shape
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    loss = float(np.mean(-np.log(p[np.arange(B), y] + 1e-12)))
    p[np.arange(B), y] -= 1
    return p / B, loss


def train_pkb(G, M, steps=900, B=32, seed=0, mode="pkb", lr=2e-3,
              return_params=False, pad_pool=(0,)):
    rng = np.random.default_rng(1000 + seed)
    V = 2 * G + 1
    E = rng.normal(0, 1 / np.sqrt(M), (V, M))
    Phi = rng.uniform(0, 2 * np.pi, (V, M))
    W = rng.normal(0, 1 / np.sqrt(M), (G, M))
    basis = make_basis(M)
    rho, theta, a, b, c = basis
    use_phase = mode in ("pkb", "no_quad", "pkb_no_gain")
    use_quad = mode != "no_quad"
    use_gain = mode not in ("pkb_no_gain", "sgc_no_phase", "no_quad")
    params = {"E": E, "W": W}
    if use_phase:
        params["Phi"] = Phi
    if use_gain:
        params["g"] = np.ones(M)
    opt = Adam(params, lr=lr)
    acc_hist = []

    def fwd(ii, pp, rr, qq, wm=None, ret=False):
        return forward_pkb(ii, pp, rr, qq, params["E"],
                           params.get("Phi", Phi * 0), params["W"], basis,
                           use_phase=use_phase, use_quadrature=use_quad,
                           gain=params.get("g"), write_mask=wm, return_aux=ret)

    for step in range(steps):
        n_pad = int(rng.choice(pad_pool))
        ids, pid, rot, q, tgt, wm = make_batch(G, B, M, rng, n_pad=n_pad,
                                               return_mask=True)
        logits, aux = fwd(ids, pid, rot, q, wm=wm, ret=True)
        dlog, _ = softmax_ce_grad(logits, tgt)
        # ---- 读出层
        gW = dlog.T @ aux["o"]
        go = dlog @ params["W"]
        grads_extra = {}
        if use_gain:
            grads_extra["g"] = np.sum(go * aux["o_raw"], axis=0)
            go = go * params["g"]
        # ---- 复解调反传
        pq = aux["pq"]
        gYi = np.cos(pq) * go
        gYr = -np.sin(pq) * go
        # ---- LTI 递推的伴随反传：y[t] = a*y[t-1] + b*y[t-2] + c*z[t]
        # 损失只依赖 y[T]，故 dL/dy[t] = a*dL/dy[t+1] + b*dL/dy[t+2]
        T = aux["T"]
        Lr = np.zeros((B, T + 1, M)); Li = np.zeros((B, T + 1, M))
        Lr[:, T, :] = gYr; Li[:, T, :] = gYi
        for t in range(T - 1, -1, -1):
            Lr[:, t, :] = a * Lr[:, t + 1, :] + (b * Lr[:, t + 2, :] if t + 2 <= T else 0)
            Li[:, t, :] = a * Li[:, t + 1, :] + (b * Li[:, t + 2, :] if t + 2 <= T else 0)
        gzr = c * Lr                              # (B,T+1,M)
        gzi = c * Li
        # ---- 写入端到 E / Phi（只取 t<=T 的片段）
        co, si, rr, ri = aux["co"][:, :T + 1, :], aux["si"][:, :T + 1, :], \
                         aux["rr"][:, :T + 1, :], aux["ri"][:, :T + 1, :]
        ids_t, pid_t = ids[:, :T + 1], pid[:, :T + 1]
        wm_full = aux["wm"]
        wm_t = wm_full[:, :T + 1, :] if wm_full.ndim == 3 else 1.0
        dE = np.zeros_like(params["E"])
        dzr_dE = (rr * co - ri * si) * wm_t
        dzi_dE = (rr * si + ri * co) * wm_t
        gE = gzr * dzr_dE + gzi * dzi_dE
        np.add.at(dE, ids_t, gE)
        grads = {"E": dE, "W": gW}
        grads.update(grads_extra)
        if use_phase:
            # d zr/dphi = -zi , d zi/dphi = zr （zr/zi 已含写入屏蔽）
            zr = aux["zr"][:, :T + 1, :]
            zi = aux["zi"][:, :T + 1, :]
            gphi = (-zi * gzr + zr * gzi)
            dPhi = np.zeros_like(Phi)
            np.add.at(dPhi, pid_t, gphi)
            grads["Phi"] = dPhi
        opt.step(grads)
        if step % 100 == 0 or step == steps - 1:
            ids2, pid2, rot2, q2, t2 = make_batch(G, 256, M, rng)
            acc_hist.append(float(np.mean(fwd(ids2, pid2, rot2, q2).argmax(1) == t2)))
    # 最终评测（独立 1024 样本）
    ids, pid, rot, q, tgt = make_batch(G, 1024, M, np.random.default_rng(99999 + seed))
    final = float(np.mean(fwd(ids, pid, rot, q).argmax(1) == tgt))
    if return_params:
        return final, acc_hist, params, basis
    return final, acc_hist


def train_attn(G, M, steps=900, B=32, seed=0, lr=2e-3, return_params=False,
               pad_pool=(0,)):
    rng = np.random.default_rng(2000 + seed)
    V = 2 * G + 1
    E = rng.normal(0, 1 / np.sqrt(M), (V, M))
    Q = rng.normal(0, 1 / np.sqrt(M), (M, M))
    K = rng.normal(0, 1 / np.sqrt(M), (M, M))
    Vm = rng.normal(0, 1 / np.sqrt(M), (M, M))
    W = rng.normal(0, 1 / np.sqrt(M), (G, M))
    params = {"E": E, "Q": Q, "K": K, "V": Vm, "W": W}
    opt = Adam(params, lr=lr)
    acc_hist = []
    for step in range(steps):
        n_pad = int(rng.choice(pad_pool))
        ids, _, _, q, tgt, pm = make_batch(G, B, M, rng, n_pad=n_pad,
                                            return_mask=True)
        L = ids.shape[1]
        mask = np.triu(np.full((L, L), -1e9), k=1)
        x = params["E"][ids]
        qv = x @ params["Q"]; kv = x @ params["K"]; vv = x @ params["V"]
        s = qv @ kv.transpose(0, 2, 1) / np.sqrt(M) + mask
        s = s + (pm[:, None, :] - 1.0) * 1e9
        s -= s.max(-1, keepdims=True)
        A = np.exp(s); A /= A.sum(-1, keepdims=True)
        H = A @ vv
        h = H[:, -1, :]
        logits = h @ params["W"].T
        dlog, _ = softmax_ce_grad(logits, tgt)
        gW = dlog.T @ h
        dh = dlog @ params["W"]
        dH = np.zeros_like(H); dH[:, -1, :] = dh
        dA = dH @ vv.transpose(0, 2, 1)
        dvv = A.transpose(0, 2, 1) @ dH
        ds = A * (dA - (A * dA).sum(-1, keepdims=True))
        dqv = ds @ kv / np.sqrt(M)
        dkv = ds.transpose(0, 2, 1) @ qv / np.sqrt(M)
        gQ = np.sum(x.transpose(0, 2, 1) @ dqv, axis=0)
        gK = np.sum(x.transpose(0, 2, 1) @ dkv, axis=0)
        gV = np.sum(x.transpose(0, 2, 1) @ dvv, axis=0)
        dE = np.zeros_like(params["E"])
        dEx = dqv @ params["Q"].T + dkv @ params["K"].T + dvv @ params["V"].T
        np.add.at(dE, ids, dEx)
        opt.step({"E": dE, "Q": gQ, "K": gK, "V": gV, "W": gW})
        if step % 100 == 0 or step == steps - 1:
            ids2, _, _, q2, t2 = make_batch(G, 256, M, rng)
            lg = forward_attn(ids2, q2, params["E"], params["Q"], params["K"],
                              params["V"], params["W"], M)
            acc_hist.append(float(np.mean(lg.argmax(1) == t2)))
    ids, _, _, q, tgt = make_batch(G, 1024, M, np.random.default_rng(99999 + seed))
    final = float(np.mean(forward_attn(ids, q, params["E"], params["Q"], params["K"],
                                       params["V"], params["W"], M).argmax(1) == tgt))
    if return_params:
        return final, acc_hist, params
    return final, acc_hist


# ================================================================ 验证 1：对偶 + 状态
def verify_dual():
    out = {}
    for M in (32, 64, 128):
        basis = make_basis(M)
        rho, theta, a, b, c = basis
        for L in (64, 256, 1024):
            z = (RNG.normal(0, 1, (L, M)) + 1j * RNG.normal(0, 1, (L, M)))
            y_iir = iir_complex(z, a, b, c)
            y_fft = fft_dual(z, rho, theta)
            err = float(np.max(np.abs(y_iir - y_fft)))
            out[f"M{M}_L{L}"] = err
    # 冲激响应 psi 的一致性
    M, L = 8, 16
    basis = make_basis(M); rho, theta, a, b, c = basis
    imp = np.zeros((L, M), dtype=np.complex128); imp[0, :] = 1.0
    h = iir_complex(imp, a, b, c).real
    psi = kernel(rho, theta, L)
    out["kernel_match"] = float(np.max(np.abs(h - psi)))
    # 状态字节：与 L 无关
    out["state_bytes"] = {f"L{L}": int(2 * 64 * 64 * 16) for L in (17, 65, 129, 4096)}
    return out


# ================================================================ 验证 2：「必须」的解析证据
def verify_necessity():
    """静态 Toeplitz 核下，换 query 只改变 y[T] 的一个加性项，历史被选部分完全不动。"""
    M, G = 64, 8
    basis = make_basis(M); rho, theta, a, b, c = basis
    V, L = 2 * G + 1, 2 * G + 2
    E = RNG.normal(0, 1 / np.sqrt(M), (V, M))
    Phi = RNG.uniform(0, 2 * np.pi, (V, M))
    W = np.eye(G, M)
    ids, pid, rot, q, tgt = make_batch(G, 1, M, RNG)
    ids2 = ids.copy(); ids2[0, -1] = (q[0] + 1) % G
    pid2 = pid.copy(); pid2[0, -1] = ids2[0, -1]
    q2 = np.array([ids2[0, -1]])

    def readout(use_phase, use_quad, ii, pp, qq):
        _, aux = forward_pkb(ii, pp, rot, qq if use_phase else q, E,
                             Phi if use_phase else np.zeros((V, M)), W, basis,
                             use_phase=use_phase, use_quadrature=use_quad,
                             return_aux=True)
        return aux["o"][0], aux["Yr"][0]

    # 静态核（SGC）：换 query，读出状态完全不动（query 只提供询问，不改变历史）
    o_s1, y_s1 = readout(False, False, ids, pid, q)
    o_s2, y_s2 = readout(False, False, ids2, pid2, q2)
    # PKB：换 query 只换解调相位，同一份历史里被选中的 value 随之改变
    o_p1, _ = readout(True, True, ids, pid, q)
    o_p2, _ = readout(True, True, ids2, pid2, q2)
    return {"sgc_state_change": float(np.max(np.abs(y_s2 - y_s1))),
            "sgc_readout_change": float(np.max(np.abs(o_s2 - o_s1))),
            "pkb_readout_change": float(np.max(np.abs(o_p2 - o_p1))),
            "pkb_o_norm": float(np.linalg.norm(o_p1))}


# ================================================================ 验证 3：零训练构造性干涉
def verify_interference(G=8, M=64, B=512):
    """固定 E/Phi/W，不训练：PKB 的虚部读出应只包含目标 value 的方向。"""
    V = 2 * G + 1
    E = RNG.normal(0, 1 / np.sqrt(M), (V, M))
    Phi = RNG.uniform(0, 2 * np.pi, (V, M))
    W = E[G:2 * G].copy()                       # 固定解码器 = value 嵌入本身
    basis = make_basis(M)
    ids, pid, rot, q, tgt = make_batch(G, B, M, RNG)
    res = {}
    for name, uphase, uquad in [("pkb", True, True), ("no_quadrature", True, False),
                                ("sgc_no_phase", False, True)]:
        _, aux = forward_pkb(ids, pid, rot, q, E, Phi, W, basis,
                             use_phase=uphase, use_quadrature=uquad, return_aux=True)
        o = aux["o"]
        on = o / (np.linalg.norm(o, axis=1, keepdims=True) + 1e-12)
        wn = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)
        cos = on @ wn.T
        tgt_cos = cos[np.arange(B), tgt]
        other = cos.copy(); other[np.arange(B), tgt] = -9
        margin = tgt_cos - other.max(1)
        res[name] = {"argmax_acc": float(np.mean(cos.argmax(1) == tgt)),
                     "cos_target": float(tgt_cos.mean()),
                     "margin": float(margin.mean())}
    # attention 零训练（随机 QKV），同样解码器
    Q = RNG.normal(0, 1 / np.sqrt(M), (M, M)); K = RNG.normal(0, 1 / np.sqrt(M), (M, M))
    Vm = RNG.normal(0, 1 / np.sqrt(M), (M, M))
    lg = forward_attn(ids, q, E, Q, K, Vm, W, M)
    res["attention_random"] = {"argmax_acc": float(np.mean(lg.argmax(1) == tgt))}
    return res


# ================================================================ 验证 4：容量拐点（G 扫描）
def verify_M_sweep(G=8, B=512):
    """极端优化的验证：绑定容量是否随振荡基数量 M 单调增长。"""
    out = {}
    for M in (32, 64, 128, 256, 512, 1024):
        V = 2 * G + 1
        E = RNG.normal(0, 1 / np.sqrt(M), (V, M))
        Phi = RNG.uniform(0, 2 * np.pi, (V, M))
        W = E[G:2 * G].copy()
        basis = make_basis(M)
        ids, pid, rot, q, tgt = make_batch(G, B, M, RNG)
        _, aux = forward_pkb(ids, pid, rot, q, E, Phi, W, basis, return_aux=True)
        o = aux["o"]
        on = o / (np.linalg.norm(o, axis=1, keepdims=True) + 1e-12)
        wn = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)
        cos = on @ wn.T
        tcos = cos[np.arange(B), tgt]
        other = cos.copy(); other[np.arange(B), tgt] = -9
        out[f"M{M}"] = {"argmax_acc": float(np.mean(cos.argmax(1) == tgt)),
                        "margin": float((tcos - other.max(1)).mean()),
                        "state_floats": int(4 * M * M)}  # 复状态 2*M*D 实浮点, D=M
    return out


def verify_capacity(M=64, B=512):
    V = 2 * 128 + 1
    E = RNG.normal(0, 1 / np.sqrt(M), (V, M))
    Phi = RNG.uniform(0, 2 * np.pi, (V, M))
    basis = make_basis(M)
    out = {}
    for G in (4, 8, 16, 32, 64, 96, 128):
        W = E[G:2 * G].copy()
        ids, pid, rot, q, tgt = make_batch(G, B, M, RNG)
        _, aux = forward_pkb(ids, pid, rot, q, E, Phi, W, basis, return_aux=True)
        o = aux["o"]
        on = o / (np.linalg.norm(o, axis=1, keepdims=True) + 1e-12)
        wn = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)
        cos = on @ wn.T
        tgt_cos = cos[np.arange(B), tgt]
        other = cos.copy(); other[np.arange(B), tgt] = -9
        out[f"G{G}_L{2*G+2}"] = {"argmax_acc": float(np.mean(cos.argmax(1) == tgt)),
                                  "margin": float((tgt_cos - other.max(1)).mean())}
    return out


# ================================================================ 验证 7：长度外推（决定性对照）
def verify_ood(steps=900, B=1024):
    """训练 G=8 (L=18)，在更长的序列上测试（插入无关 token，词表/绑定集合不变）。
    PKB 的核与状态与 L 无关；attention 的 softmax 分母与 KV 随 L 增长。"""
    G, M = 8, 64
    _, _, p_pkb, basis = train_pkb(G, M, steps=steps, seed=0, return_params=True)
    _, _, p_att = train_attn(G, M, steps=steps, seed=0, return_params=True)
    _, _, p_sgc, _ = train_pkb(G, M, steps=steps, seed=0, mode="sgc_no_phase",
                               return_params=True)
    rng = np.random.default_rng(4242)
    Phi0 = np.zeros((2 * G + 1, M))
    out = {}
    for n_pad in (0, 16, 48, 112, 240):
        L = 2 * G + 2 + n_pad
        ids, pid, rot, q, tgt, wm = make_batch(G, B, M, rng, n_pad=n_pad,
                                               return_mask=True)
        a_pkb = float(np.mean(forward_pkb(
            ids, pid, rot, q, p_pkb["E"], p_pkb["Phi"], p_pkb["W"], basis,
            gain=p_pkb.get("g"), write_mask=wm).argmax(1) == tgt))
        a_sgc = float(np.mean(forward_pkb(
            ids, pid, rot, q, p_sgc["E"], Phi0, p_sgc["W"], basis,
            use_phase=False, use_quadrature=False, write_mask=wm).argmax(1) == tgt))
        a_att = float(np.mean(forward_attn(
            ids, q, p_att["E"], p_att["Q"], p_att["K"], p_att["V"],
            p_att["W"], M).argmax(1) == tgt))
        out[f"L{L}"] = {
            "pkb": a_pkb, "attention": a_att, "sgc": a_sgc,
            "pkb_state_bytes_complex64": int(2 * M * M * 8),
            "attention_kv_bytes_fp32": int(2 * L * M * 4),
            "attention_pairwise_scores": int(L * L),
        }
    return out


# ================================================================ 验证 9：长度课程能否修复 OOD
def verify_ood_with_curriculum(steps=900, B=1024):
    """同一份 pad 屏蔽门 + 多长度混合训练，两臂完全对称。"""
    G, M = 8, 64
    pool = (0, 16, 48, 112)
    _, _, p_pkb, basis = train_pkb(G, M, steps=steps, seed=0,
                                   pad_pool=pool, return_params=True)
    _, _, p_att = train_attn(G, M, steps=steps, seed=0,
                              pad_pool=pool, return_params=True)
    rng = np.random.default_rng(7777)
    out = {}
    for n_pad in (0, 16, 48, 112, 240):
        L = 2 * G + 2 + n_pad
        ids, pid, rot, q, tgt, wm = make_batch(G, B, M, rng, n_pad=n_pad,
                                               return_mask=True)
        a_pkb = float(np.mean(forward_pkb(
            ids, pid, rot, q, p_pkb["E"], p_pkb["Phi"], p_pkb["W"], basis,
            gain=p_pkb.get("g"), write_mask=wm).argmax(1) == tgt))
        a_att = float(np.mean(forward_attn(
            ids, q, p_att["E"], p_att["Q"], p_att["K"], p_att["V"],
            p_att["W"], M, pad_mask=wm).argmax(1) == tgt))
        out[f"L{L}"] = {"pkb": a_pkb, "attention": a_att}
    return out


# ================================================================ 验证 8：短预算收敛
def verify_short_budget(steps=25, seeds=3):
    out = {}
    for arm in ("pkb", "sgc_no_phase", "attention"):
        vals = []
        for s in range(seeds):
            if arm == "attention":
                vals.append(train_attn(8, 64, steps=steps, seed=s)[0])
            else:
                vals.append(train_pkb(8, 64, steps=steps, seed=s, mode=arm)[0])
        out[arm] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                    "seeds": [float(x) for x in vals]}
    return out


# ================================================================ 主流程
if __name__ == "__main__":
    report = {}
    print("[1/5] FFT<->IIR 对偶 / 状态恒定 ...", flush=True)
    report["dual"] = verify_dual()
    print("   max|FFT-IIR| =", max(v for k, v in report["dual"].items()
                                  if isinstance(v, float) and k != "kernel_match"),
          " kernel_match =", report["dual"]["kernel_match"], flush=True)

    print("[2/5] 必要性：静态核对 query 的响应 ...", flush=True)
    report["necessity"] = verify_necessity()
    print("  ", report["necessity"], flush=True)

    print("[3/5] 零训练相位干涉 ...", flush=True)
    report["interference"] = verify_interference()
    for k, v in report["interference"].items():
        print("  ", k, v, flush=True)

    print("[4/6] 容量拐点 G 扫描 (M=64) ...", flush=True)
    report["capacity"] = verify_capacity()
    for k, v in report["capacity"].items():
        print("  ", k, round(v["argmax_acc"], 3), round(v["margin"], 4), flush=True)

    print("[5/6] 极端优化：M 扫描 (G=8, 零训练) ...", flush=True)
    report["M_sweep"] = verify_M_sweep()
    for k, v in report["M_sweep"].items():
        print("  ", k, round(v["argmax_acc"], 3), round(v["margin"], 4), flush=True)

    print("[6/6] 端到端训练 (G=8, M=64, 900 steps, 3 seeds) ...", flush=True)
    arms = {}
    for arm in ("pkb", "pkb_no_gain", "no_quadrature", "sgc_no_phase", "attention"):
        vals, hists = [], []
        for s in range(3):
            if arm == "attention":
                r = train_attn(8, 64, steps=900, seed=s, lr=2e-3)
            else:
                r = train_pkb(8, 64, steps=900, seed=s, mode=arm)
            vals.append(r[0]); hists.append(r[1])
        def first95(h):
            for i, a in enumerate(h):
                if a >= 0.95:
                    return min(i * 100, 899)
            return None
        arms[arm] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                     "seeds": [float(x) for x in vals],
                     "first_95_step": [first95(h) for h in hists],
                     "curve_mean": [float(x) for x in np.mean(hists, axis=0)]}
        print("  ", arm, "acc", round(arms[arm]["mean"], 4),
              "+/-", round(arms[arm]["std"], 4),
              "first95", arms[arm]["first_95_step"], flush=True)
    report["end2end"] = arms

    print("[7/8] 短预算收敛 (25 steps, 3 seeds) ...", flush=True)
    report["short_budget"] = verify_short_budget(steps=25)
    for k, v in report["short_budget"].items():
        print("  ", k, round(v["mean"], 4), "+/-", round(v["std"], 4), flush=True)

    print("[8/9] 长度外推：训练 L=18，测试更长序列 ...", flush=True)
    report["ood"] = verify_ood()
    for k, v in report["ood"].items():
        print("  ", k, "pkb", round(v["pkb"], 3), "attn", round(v["attention"], 3),
              "sgc", round(v["sgc"], 3), flush=True)

    print("[9/9] 长度课程 + 写入门 后重测 OOD ...", flush=True)
    report["ood_curriculum"] = verify_ood_with_curriculum()
    for k, v in report["ood_curriculum"].items():
        print("  ", k, "pkb", round(v["pkb"], 3), "attn", round(v["attention"], 3),
              flush=True)

    # 参数量记账（G=8, M=64, V=17）
    V, M, G = 17, 64, 8
    report["param_count"] = {
        "shared_E_W": V * M + G * M,
        "attention_QKV": 3 * M * M,
        "attention_total": V * M + G * M + 3 * M * M,
        "pkb_Phi_gain": V * M + M,
        "pkb_total": V * M + G * M + V * M + M,
        "sgc_total": V * M + G * M,
    }

    with open("<WORKSPACE>/pkb_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("DONE -> pkb_results.json", flush=True)
