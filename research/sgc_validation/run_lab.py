"""
SimplCore 缺口的可执行验证台（纯 numpy，与 README 口径对齐的"冻结混合器 + 闭式 ridge 读出头"）。

实验分组：
  E0 长 L 的 FFT/IIR 对偶误差（README 只测 L<=512）与 I2'/I2 的修复
  E1 逐步 IIR vs I3 块式谱态自由衰减：严格等价 + us/token
  E2 旋钮互斥复现：建模台 / 召回台 / 用错开关
  E3 I5 分组读出 + 解析常数融合：一套常数同时打两台
  E4 I4 低秩输入门控：参数量 vs 建模台 bpc
  E5 I6 ridge -> 少量梯度真训（谱核冻结、LTI 状态不变）
"""
from __future__ import annotations
import json, time, sys
import numpy as np
import sgc_core as C

F32, C64 = C.F32, C.C64
V = 32          # 词表
D = 32          # 通道 = V（one-hot 输入，无嵌入表）
M = 64          # 阻尼振荡基个数
S = 128         # 哈希定容表槽数
CDIM = 16       # tag 维
SEED = 0


# ------------------------------------------------------------------ 数据
def make_corpus(n=10240, seed=0, period=96):
    """4 主题，每 period 步发一个唯一主题标记 (0..3)，其后从该主题分布采样。

    局部 1-gram 只给弱信息；把 bpc 从 5 拉下来的关键是记住 <=period 步前的
    主题标记 —— 正好落在 SGC 阻尼振荡基的慢基 (tau~period) 上。
    """
    rng = np.random.default_rng(seed)
    base = rng.dirichlet(np.ones(V) * 0.35, 4).astype(np.float64)
    toks = np.zeros(n, dtype=np.int64)
    topic = 0
    for t in range(n):
        if t % period == 0:
            topic = rng.integers(4)
            toks[t] = topic                      # 唯一主题标记
        else:
            toks[t] = rng.choice(V, p=base[topic])
    return toks


def onehot(toks):
    z = np.zeros((len(toks), V), dtype=F32)
    z[np.arange(len(toks)), toks] = 1.0
    return z


def make_mqar(n=800, L=128, pairs=4, seed=1):
    """MQAR 风格：key 0..15 / value 16..31，(k,v) 相邻成对；末尾 query=k。"""
    rng = np.random.default_rng(seed)
    seqs, labels = [], []
    for _ in range(n):
        ks = rng.choice(16, pairs, replace=False)
        vs = rng.integers(16, 32, pairs)
        pos = np.sort(rng.choice(L - 2, pairs, replace=False))
        seq = rng.integers(0, 16, L)
        for i, p in enumerate(pos):
            seq[p], seq[p + 1] = ks[i], vs[i]
        q = rng.integers(pairs)
        seq[-1] = ks[q]
        seqs.append(seq); labels.append(int(vs[q]) - 16)
    return np.array(seqs, dtype=np.int64), np.array(labels, dtype=np.int64)


# ------------------------------------------------------------------ 旁路：定容哈希表
class HashBank:
    """README §1.1/§6 的极简忠实版：冻结 LSH 位码 -> 确定性桶号 -> 单槽 gather，
    insert-if-absent + 逐槽校验门。定容 (S+1)(code_dim+tag_dim)，与 L 无关，
    无 softmax / 无 QKV / 无跨槽归一化权重 / 无随 L 增长 KV。"""
    def __init__(self, seed=3):
        rng = np.random.default_rng(seed)
        self.R = rng.normal(0, 1, (V, CDIM)).astype(F32) / np.sqrt(V)
        self.R2 = rng.normal(0, 1, (CDIM, 7)).astype(F32) / np.sqrt(CDIM)
        self.pow2 = 1 << np.arange(7, dtype=np.int64)
        self.tag = np.zeros((S, CDIM), dtype=F32)
        self.val = np.zeros((S, V), dtype=F32)
        self.used = np.zeros(S, dtype=bool)

    def code(self, tok):
        c = np.tanh(self.R[tok])
        bits = (np.tanh(c @ self.R2) > 0).astype(np.int64)
        cu = c / (np.linalg.norm(c) + 1e-8)       # tag 单位化
        return cu, int(np.dot(bits, self.pow2))

    def write(self, tok, val_tok):
        c, b = self.code(tok)
        if not self.used[b]:
            self.used[b] = True; self.tag[b] = c
            self.val[b] = 0; self.val[b, val_tok] = 1.0
        elif float(np.dot(self.tag[b], c)) > 0.5:
            pass   # 同 key 复现只加固，insert-if-absent
        # 不同 key 碰撞：不覆写（与预注册证伪的 last-occurrence 一致）

    def read(self, tok):
        c, b = self.code(tok)
        if self.used[b] and float(np.dot(self.tag[b], c)) > 0.5:
            return self.val[b]
        return np.zeros(V, dtype=F32)


def hash_features(seqs):
    """返回 (N, V) 的末位读出；写入仅发生在 (k,v) 绑定处。"""
    out = np.zeros((len(seqs), V), dtype=F32)
    for i, seq in enumerate(seqs):
        h = HashBank()
        # 识别 value token（>=16）及其紧邻的前一个 key token 作为绑定
        for t in range(1, len(seq) - 1):
            if seq[t] >= 16 and seq[t - 1] < 16:
                h.write(int(seq[t - 1]), int(seq[t]))
        out[i] = h.read(int(seq[-1]))
    return out


# ------------------------------------------------------------------ 特征构造
PB = (0.0, 0.5, 0.9, 0.99)      # README POLE_BANK：rho=0 瞬时项 + 实极点退化


def pole_bank_feat(x):
    out = np.zeros((len(x), len(PB) * D), dtype=F32)
    st = np.zeros((len(PB), D), dtype=F32)
    for t in range(len(x)):
        for j, r in enumerate(PB):
            st[j] = r * st[j] + (1 - r) * x[t]
        out[t] = st.reshape(-1)
    return out


def local_conv(x, k=4):
    w = np.array([0.5 ** j for j in range(k)], dtype=F32); w /= w.sum()
    out = np.zeros_like(x)
    for j in range(k):
        out[j:] += w[j] * (x[:len(x) - j] if j else x)
    return out


def spectral_readout(x, rho, th, a, fast_mask):
    """同一份 LTI 谱态，按基分组读出（分组不是新算子，只是 a 的子矩阵）。"""
    y_all = C.fft_forward(x, rho, th, a)
    y_fast = C.fft_forward(x, rho[fast_mask], th[fast_mask], a[fast_mask])
    y_slow = C.fft_forward(x, rho[~fast_mask], th[~fast_mask], a[~fast_mask])
    return y_all, y_fast, y_slow


def build_features(x, rho, th, a, fast_mask, gate=None):
    y_all, y_f, y_s = spectral_readout(x, rho, th, a, fast_mask)
    inst = x
    loc = local_conv(x)
    pb = pole_bank_feat(x)
    return dict(ys=y_all, yf=y_f, yslo=y_s, inst=inst, loc=loc, pb=pb)


# ------------------------------------------------------------------ ridge 与指标
def ridge_fit(F, Y, lam=1e-2):
    F = np.asarray(F, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    G = F.T @ F + lam * np.eye(F.shape[1])
    return np.linalg.solve(G, F.T @ Y).astype(F32)


def bpc_from_logits(logits, toks):
    z = np.asarray(logits, dtype=np.float64)
    z -= z.max(axis=1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-lp[np.arange(len(toks)), toks].mean() / np.log(2))


def acc_from_logits(logits, lab):
    return float((logits.argmax(1) == lab).mean())


def groups(F, which):
    """按组返回特征；组划分是固定的谱/局部/瞬时/实极点/哈希读出子空间。"""
    g = {
        'exact': np.concatenate([F['yf'], F['inst'], F['loc']], axis=1),
        'smooth': np.concatenate([F['yslo'], F['pb']], axis=1),
        'hash': F['hash'],
    }
    return g if which == 'all' else {k: g[k] for k in which}


def joint_feature(G, keys):
    """G 为已分组字典（groups(F,'all') 的结果）。"""
    return np.concatenate([G[k] for k in keys], axis=1)


def group_scales(Gtr, Ws):
    """I5: 每组 logits 的解析尺度 = 训练 logits 标准差（闭式统计，无梯度、无超参、
    无输入依赖、无 softmax 路由）。融合系数固定为 1/G，不按任务挑选任何开关。"""
    return {k: float(np.std(np.asarray(Gtr[k], dtype=np.float64) @ np.asarray(Ws[k], dtype=np.float64)))
            for k in Ws}


def closed_form_weights(Gtr, Y, Ws, scales, mode):
    """闭式融合权重：无梯度、无 softmax、无输入依赖、无人工开关。

    equal 等权 / var ∝ 组 logits 方差 / mse ∝ 1/训练残差 /
    snr ∝ 方差/残差（最优线性融合的解析近似）。
    """
    ks = list(Ws)
    Yd = np.asarray(Y, dtype=np.float64)
    if mode == 'equal':
        raw = {k: 1.0 for k in ks}
    elif mode == 'var':
        raw = {k: scales[k] ** 2 for k in ks}
    elif mode == 'mse':
        raw = {k: 1.0 / max(float(np.mean((np.asarray(Gtr[k], np.float64) @
                np.asarray(Ws[k], np.float64) - Yd) ** 2)), 1e-8) for k in ks}
    elif mode == 'snr':
        raw = {k: scales[k] ** 2 / max(float(np.mean((np.asarray(Gtr[k], np.float64) @
                np.asarray(Ws[k], np.float64) - Yd) ** 2)), 1e-8) for k in ks}
    z = sum(raw.values()) or 1.0
    return {k: v / z for k, v in raw.items()}


def fused_logits(Gs, Ws, scales, coeffs=None):
    n = len(Ws)
    c = coeffs or {k: 1.0 / n for k in Ws}
    return sum(c[k] * (Gs[k] @ Ws[k]) / max(scales[k], 1e-8) for k in Ws)


# ------------------------------------------------------------------ 各实验
def exp_duality():
    rng = np.random.default_rng(SEED)
    out = []
    for mode in ['random', 'layered', 'layered_i2']:
        rho, th = C.make_poles(M, mode, L_ref=4096)
        a = C.normalize_a(rng.normal(0, .1, (M, D)).astype(F32), rho, th,
                          enabled=(mode != 'random'))
        for km in (['analytic', 'recursive'] if mode != 'random' else ['recursive']):
            row = {'mode': mode, 'kernel': km, 'rho_max': float(rho.max())}
            for L in [512, 4096, 8192, 16384]:
                x = rng.normal(0, 1, (L, D)).astype(F32)
                y0 = C.fft_forward(x, rho, th, a, kernel_mode=km)
                y1, _ = C.iir_stepwise(x, rho, th, a)
                row[f'rel_{L}'] = float(np.linalg.norm(y1 - y0) / np.linalg.norm(y0))
            out.append(row)
    return out


def exp_stream():
    """I3 在多档 (M,D) 上的严格等价性与 us/token 收益（含大 D 的反例）。"""
    rng = np.random.default_rng(SEED)
    rows = []
    for M2, D2, L in [(64, 32, 4096), (64, 8, 4096), (16, 16, 4096), (64, 128, 2048)]:
        rho, th = C.make_poles(M2, 'layered', L_ref=4096)
        a = C.normalize_a(rng.normal(0, .1, (M2, D2)).astype(F32), rho, th)
        x = rng.normal(0, 1, (L, D2)).astype(F32)
        y0 = C.fft_forward(x, rho, th, a)
        t = time.perf_counter()
        for _ in range(3): ys, _ = C.iir_stepwise(x, rho, th, a)
        us_s = (time.perf_counter() - t) / 3 / L * 1e6
        for B in [16, 32, 64, 128]:
            t = time.perf_counter()
            for _ in range(3): yb, _ = C.iir_blockwise(x, rho, th, a, B=B)
            us = (time.perf_counter() - t) / 3 / L * 1e6
            rows.append({'M': M2, 'D': D2, 'L': L, 'B': B,
                         'us_stepwise': us_s, 'us_block': us, 'speedup': us_s / us,
                         'rel_vs_fft': float(np.linalg.norm(yb - y0) / np.linalg.norm(y0)),
                         'rel_stepwise_vs_fft': float(np.linalg.norm(ys - y0) / np.linalg.norm(y0))})
    return rows


def exp_purity():
    """E8 纯度回归：改进后内核契约仍成立。"""
    rng = np.random.default_rng(SEED)
    rho, th = C.make_poles(M, 'layered_i2', L_ref=4096)
    a = C.normalize_a(rng.normal(0, .1, (M, D)).astype(F32), rho, th)
    out = {}
    # (1) I4 门控只调制输入：门控后 FFT/IIR 仍严格对偶，状态转移矩阵 p 不变
    params, _ = C.make_gate(D, 4, seed=7, mode='lowrank')
    for L in [256, 2048]:
        x = rng.normal(0, 1, (L, D)).astype(F32)
        g = C.apply_gate(x, params, 'lowrank')
        y0 = C.fft_forward(x * g, rho, th, a)
        y1, s1 = C.iir_stepwise(x, rho, th, a, gate=g)
        out[f'gated_dual_rel_{L}'] = float(np.linalg.norm(y1 - y0) / np.linalg.norm(y0))
        out[f'state_shape_{L}'] = list(s1.shape)   # (M, D) 复数 = 2*M*D 实数，与 L 无关
    # (2) 常驻状态字节数，与 L 无关
    out['state_bytes'] = 2 * M * D * 4
    # (3) 块式与逐步在同一算子上的一致性（含门控）
    x = rng.normal(0, 1, (1024, D)).astype(F32)
    g = C.apply_gate(x, params, 'lowrank')
    ya, _ = C.iir_stepwise(x, rho, th, a, gate=g)
    yb, _ = C.iir_blockwise(x, rho, th, a, B=32, gate=g)
    out['block_vs_step_gated_rel'] = float(np.linalg.norm(yb - ya) / np.linalg.norm(ya))
    return out


def exp_tasks():
    rng = np.random.default_rng(SEED)
    rho, th = C.make_poles(M, 'layered_i2', L_ref=4096)
    a = C.normalize_a(rng.normal(0, .1, (M, D)).astype(F32), rho, th)
    tau = -1.0 / np.log(rho.astype(np.float64))
    fast = tau <= np.median(tau)

    # ---- 建模台
    toks = make_corpus(10240, seed=0)
    tr, ev = toks[:8192], toks[8192:10240]
    xtr, xev = onehot(tr), onehot(ev)
    Ftr, Fev = build_features(xtr, rho, th, a, fast), build_features(xev, rho, th, a, fast)
    Ftr['hash'] = np.zeros((len(tr), V), dtype=F32)   # 建模台无绑定
    Fev['hash'] = np.zeros((len(ev), V), dtype=F32)
    # 下一 token 预测：F[t] -> tok[t+1]
    target_tr, target_ev = tr[1:], ev[1:]
    Ytr = onehot(target_tr); Yev = onehot(target_ev)
    ftr = {k: v[:-1] for k, v in Ftr.items()}
    fev = {k: v[:-1] for k, v in Fev.items()}

    # ---- 召回台（末位特征 -> 16 类 value）
    seqs, labs = make_mqar(800, L=128, pairs=4, seed=1)
    htr = hash_features(seqs[:600]); hev = hash_features(seqs[600:])
    Fmq = []
    for i in range(len(seqs)):
        F = build_features(onehot(seqs[i]), rho, th, a, fast)
        F['hash'] = (htr[i] if i < 600 else hev[i - 600])[None, :]
        Fmq.append({k: v[-1:] for k, v in F.items()})
    Gtr = {k: np.concatenate([Fmq[i][k] for i in range(600)], 0) for k in Fmq[0]}
    Gev = {k: np.concatenate([Fmq[i][k] for i in range(600, 800)], 0) for k in Fmq[0]}
    lab_tr, lab_ev = labs[:600], labs[600:]
    Ym_tr = np.zeros((600, V), dtype=F32); Ym_tr[np.arange(600), lab_tr] = 1
    Ym_ev16 = np.zeros((200, 16), dtype=F32); Ym_ev16[np.arange(200), lab_ev] = 1

    gtr, gev = groups(ftr, 'all'), groups(fev, 'all')
    mtr, mev = groups(Gtr, 'all'), groups(Gev, 'all')
    res = {}
    # --- E2 硬开关复现
    joint_keys_all = ['exact', 'smooth', 'hash']
    joint_keys_exact = ['exact', 'hash']
    for name, keys in [('all', joint_keys_all), ('exact', joint_keys_exact)]:
        W = ridge_fit(joint_feature(gtr, keys), Ytr, lam=1e-2)
        res[f'lm_joint_{name}'] = bpc_from_logits(joint_feature(gev, keys) @ W, target_ev)
        Wm = ridge_fit(joint_feature(mtr, keys), Ym_tr, lam=1e-2)
        res[f'mqar_joint_{name}'] = acc_from_logits((joint_feature(mev, keys) @ Wm)[:, :16], lab_ev)

    # --- E3 分组读出 + 闭式融合（同一套公式打两台，无人工开关）
    GRP = ['exact', 'smooth', 'hash']
    Ws_lm = {k: ridge_fit(gtr[k], Ytr, lam=1e-2) for k in GRP}
    Ws_mq = {k: ridge_fit(mtr[k], Ym_tr, lam=1e-2) for k in GRP}
    sl_lm, sl_mq = group_scales(gtr, Ws_lm), group_scales(mtr, Ws_mq)
    res['group_scale_lm'] = sl_lm; res['group_scale_mqar'] = sl_mq
    for mode in ['equal', 'var', 'mse', 'snr']:
        c_lm = closed_form_weights(gtr, Ytr, Ws_lm, sl_lm, mode)
        c_mq = closed_form_weights(mtr, Ym_tr, Ws_mq, sl_mq, mode)
        res[f'fusion_w_{mode}_lm'] = c_lm; res[f'fusion_w_{mode}_mqar'] = c_mq
        res[f'lm_fused_{mode}'] = bpc_from_logits(fused_logits(gev, Ws_lm, sl_lm, c_lm), target_ev)
        res[f'mqar_fused_{mode}'] = acc_from_logits(
            fused_logits(mev, Ws_mq, sl_mq, c_mq)[:, :16], lab_ev)
    # 各单组单独读数（看融合是否真的靠互补而非某组独大）
    for k in GRP:
        res[f'lm_group_{k}'] = bpc_from_logits(gev[k] @ Ws_lm[k], target_ev)
        res[f'mqar_group_{k}'] = acc_from_logits((mev[k] @ Ws_mq[k])[:, :16], lab_ev)

    # --- I1/I2 极点参数化在两台上的质量影响（joint_all 口径）
    for pmode in ['random', 'layered', 'layered_i2']:
        r2, t2 = C.make_poles(M, pmode, L_ref=4096)
        a2 = C.normalize_a(rng.normal(0, .1, (M, D)).astype(F32), r2, t2,
                           enabled=(pmode != 'random'))
        tau2 = -1.0 / np.log(r2.astype(np.float64)); f2 = tau2 <= np.median(tau2)
        F2 = build_features(xtr, r2, t2, a2, f2); F2['hash'] = ftr['hash']
        E2 = build_features(xev, r2, t2, a2, f2); E2['hash'] = fev['hash']
        tmp2 = {k: v[:-1] for k, v in F2.items()}; tmp2['hash'] = ftr['hash']
        tmp3 = {k: v[:-1] for k, v in E2.items()}; tmp3['hash'] = fev['hash']
        g2, h2 = groups(tmp2, 'all'), groups(tmp3, 'all')
        W = ridge_fit(joint_feature(g2, ['exact', 'smooth', 'hash']), Ytr, 1e-2)
        res[f'lm_poles_{pmode}'] = bpc_from_logits(
            joint_feature(h2, ['exact', 'smooth', 'hash']) @ W, target_ev)
        Gm, Hm = [], []
        for i in list(range(200)) + list(range(600, 700)):
            F = build_features(onehot(seqs[i]), r2, t2, a2, f2)
            F['hash'] = (htr[i] if i < 600 else hev[i - 600])[None, :]
            (Gm if i < 600 else Hm).append(F)
        gg = {k: np.concatenate([F[k][-1:] for F in Gm], 0) for k in Gm[0]}
        hh = {k: np.concatenate([F[k][-1:] for F in Hm], 0) for k in Hm[0]}
        Gi, Hi = groups(gg, 'all'), groups(hh, 'all')
        Wm = ridge_fit(joint_feature(Gi, ['exact', 'smooth', 'hash']), Ym_tr[:200], 1e-2)
        res[f'mqar_poles_{pmode}'] = acc_from_logits(
            (joint_feature(Hi, ['exact', 'smooth', 'hash']) @ Wm)[:, :16], lab_ev[:100])
    return res, dict(rho=rho, th=th, a=a, fast=fast, ftr=ftr, fev=fev, tr=tr, ev=ev,
                     gtr=gtr, gev=gev, mtr=mtr, mev=mev, Ytr=Ytr, Ym_tr=Ym_tr,
                     lab_ev=lab_ev, sl_lm=sl_lm, sl_mq=sl_mq, Ws_lm=Ws_lm, Ws_mq=Ws_mq)


def exp_gate_and_finetune(ctx):
    rho, th, a, fast, ftr, fev, tr, ev = (ctx[k] for k in ['rho','th','a','fast','ftr','fev','tr','ev'])
    gtr, gev, mtr, mev = (ctx[k] for k in ['gtr','gev','mtr','mev'])
    rng = np.random.default_rng(SEED)
    res = {}
    target_ev = ev[1:]; target_tr = tr[1:]
    Ytr = onehot(target_tr)
    # 联合特征（与 E2 'all' 一致）作为基线
    base_keys = ['exact', 'smooth', 'hash']
    Fb_tr, Fb_ev = joint_feature(groups(ftr, 'all'), base_keys), joint_feature(groups(fev, 'all'), base_keys)
    W0 = ridge_fit(Fb_tr, Ytr, lam=1e-2)
    res['lm_ridge_joint_all'] = bpc_from_logits(Fb_ev @ W0, target_ev)

    # --- E4 低秩门控：只调制输入，状态转移仍 LTI；谱态特征重算
    xtr, xev = onehot(tr), onehot(ev)
    for mode, r in [('none', 0), ('lowrank', 4), ('full', D)]:
        if mode == 'none':
            Ftr2, Fev2 = ftr, fev
            nparam = 0
        else:
            params, nparam = C.make_gate(D, r, seed=7, mode=('lowrank' if mode == 'lowrank' else 'full'))
            gate_tr = C.apply_gate(xtr, params, 'lowrank' if mode == 'lowrank' else 'full')
            gate_ev = C.apply_gate(xev, params, 'lowrank' if mode == 'lowrank' else 'full')
            Ftr2 = build_features(xtr * gate_tr, rho, th, a, fast)
            Fev2 = build_features(xev * gate_ev, rho, th, a, fast)
            Ftr2 = {k: v[:-1] for k, v in Ftr2.items()}
            Fev2 = {k: v[:-1] for k, v in Fev2.items()}
            Ftr2['hash'] = ftr['hash']; Fev2['hash'] = fev['hash']
        W = ridge_fit(joint_feature(groups(Ftr2, 'all'), base_keys), Ytr, lam=1e-2)
        res[f'lm_gate_{mode}_params'] = nparam
        res[f'lm_gate_{mode}_bpc'] = bpc_from_logits(joint_feature(groups(Fev2, 'all'), base_keys) @ W, target_ev)

    # --- E6 ridge -> 少量梯度真训（谱核/旁路全冻结）
    W = W0.astype(np.float64).copy()
    Fd = np.asarray(Fb_tr, dtype=np.float64); Yd = np.asarray(Ytr, dtype=np.float64)
    m = np.zeros_like(W); v = np.zeros_like(W)
    lr, steps, bs = 3e-4, 300, 256
    for it in range(1, steps + 1):
        idx = rng.integers(0, len(Fd), bs)
        z = Fd[idx] @ W
        z -= z.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        g = Fd[idx].T @ (p - Yd[idx]) / bs + 1e-4 * W
        m = .9 * m + .1 * g; v = .999 * v + .001 * g * g
        W -= lr * (m / (1 - .9 ** it)) / (np.sqrt(v / (1 - .999 ** it)) + 1e-8)
    res['lm_finetuned_bpc'] = bpc_from_logits(np.asarray(Fb_ev, dtype=np.float64) @ W, target_ev)
    res['finetune_steps'] = steps

    # --- E7 组合：mse 闭式融合 + 分组读出头少量梯度真训
    c_lm = closed_form_weights(gtr, Ytr, ctx['Ws_lm'], ctx['sl_lm'], 'mse')
    lg = finetune_fused(gtr, Ytr, gev, ctx['Ws_lm'], ctx['sl_lm'], c_lm)
    res['lm_fused_mse_finetuned'] = bpc_from_logits(lg, target_ev)
    c_mq = closed_form_weights(mtr, ctx['Ym_tr'], ctx['Ws_mq'], ctx['sl_mq'], 'mse')
    lgm = finetune_fused(mtr, ctx['Ym_tr'], mev, ctx['Ws_mq'], ctx['sl_mq'], c_mq)
    res['mqar_fused_mse_finetuned'] = acc_from_logits(lgm[:, :16], ctx['lab_ev'])
    return res



def finetune_fused(Gtr, Y, Gs_ev, Ws, scales, coeffs, steps=300, lr=3e-4, bs=256, seed=SEED):
    """E7: 分组读出头少量梯度真训；谱核/旁路/融合系数全程冻结，LTI 状态不变。"""
    rng = np.random.default_rng(seed)
    W = {k: np.asarray(Ws[k], np.float64).copy() for k in Ws}
    Gd = {k: np.asarray(Gtr[k], np.float64) for k in Ws}
    Yd = np.asarray(Y, np.float64)
    m = {k: np.zeros_like(W[k]) for k in W}; v = {k: np.zeros_like(W[k]) for k in W}
    for it in range(1, steps + 1):
        idx = rng.integers(0, len(Yd), bs)
        z = sum(coeffs[k] * (Gd[k][idx] @ W[k]) / max(scales[k], 1e-8) for k in W)
        z -= z.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        d = (p - Yd[idx]) / bs
        for k in W:
            g = coeffs[k] / max(scales[k], 1e-8) * (Gd[k][idx].T @ d) + 1e-4 * W[k]
            m[k] = .9 * m[k] + .1 * g; v[k] = .999 * v[k] + .001 * g * g
            W[k] -= lr * (m[k] / (1 - .9 ** it)) / (np.sqrt(v[k] / (1 - .999 ** it)) + 1e-8)
    return fused_logits(Gs_ev, {k: W[k].astype(F32) for k in W}, scales, coeffs)


def main():
    t0 = time.perf_counter()
    out = {'meta': {'M': M, 'D': D, 'V': V, 'S': S, 'seed': SEED,
                    'note': '冻结混合器 + 闭式 ridge 读出头（与 README 机制对照同口径）'}}
    print('[E0] duality ...', flush=True); out['E0_duality'] = exp_duality()
    print('[E1] stream ...', flush=True); out['E1_stream'] = exp_stream()
    print('[E8] purity ...', flush=True); out['E8_purity'] = exp_purity()
    print('[E2/E3] tasks ...', flush=True); t, ctx = exp_tasks(); out['E2_E3_tasks'] = t
    print('[E4/E6/E7] gate + finetune ...', flush=True); out['E4_E6'] = exp_gate_and_finetune(ctx)
    out['meta']['seconds'] = time.perf_counter() - t0
    with open('results.json', 'w') as f: json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print('TOTAL', out['meta']['seconds'], 's')


if __name__ == '__main__':
    main()
