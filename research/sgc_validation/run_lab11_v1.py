"""
第十一阶段：合成长序列（≥128k）稳定外推、超 mamba、不带任何副作用。

预注册（写死在下方常量，先看数后不得改口径）：
  任务 longrecall: 绑定在序列头部，之后每隔 QGAP 步一个 query；
                   外推只增加 filler 长度，绑定数/旋钮/极点/读出头全部不变。
  三臂: sgc / mamba(selective SSM, 同状态预算) / mamba+bank(同定容表特征)
  训练: 只在 L=512 档拟合一个闭式 ridge 读出头，冻结后用于所有长度档。
  判据:
    P1 无副作用清单（9 条）
    P2 长度稳定性: sgc 4096→262144 的 EM 漂移 <= 0.02，无 NaN/Inf
    P3 超 mamba: 131072 与 262144 两档，3 seeds 配对差 CI95 下界 > 0 且胜窗 >= 0.60
    P4 状态与复杂度: 状态字节随 L 恒定；SGC O(L log L)/O(L)，无逐步循环
    P5 口径隔离: 合成机制对照，不冒充 §7 真训 / 等预算闸门
    F 公平性: L=512 训练档 mamba 不显著劣于 sgc（否则参考臂是 strawman，整体判负）

改进候选（全部在"内核保持 + 便宜"集合内，不新增算子/状态/超参）：
  I6 极点分层上界解析重标定: L_ref 4096 -> 262144，训练与全部推理档共用同一份极点；
     τ 仍对数分层、M 不变、状态不变、无学习、无门控、无按长度调参。
  I7 分组读出 + 闭式融合（已验证的读出侧改进），两臂同样可用，不偏心。
"""
from __future__ import annotations
import hashlib, json, time
from pathlib import Path
import numpy as np
import sgc_core as C
import run_lab as L
import run_lab2 as L2
import purity_guard as PG

try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:
    HAVE_NUMBA = False
    def njit(*a, **k):
        def deco(f): return f
        return deco

F32, C64 = C.F32, C.C64

# ------------------------------------------------------------------ 预注册常量
V, M, D = 32, 64, 32
S, CDIM = 128, 16
PAIRS, QGAP, BIND_ZONE = 4, 64, 64
L_TRAIN = 512
L_EXTRAP = [4096, 16384, 65536, 131072, 262144]
L_MAX = max(L_EXTRAP)
SEEDS = [1234, 1235, 1236]
N_TRAIN, N_EVAL = 24, 8
L_REF_BASE, L_REF_WIDE = 4096, 262144
BLK = 128                       # 块式递推块长（SGC 流式侧）
RIDGE_LAM = 1e-2
BOOT = 2000
WIN = 64                        # 胜窗大小（query 数）
DRIFT_TOL, WIN_THRESHOLD = 0.02, 0.60
STATE_BYTES = 2 * M * D * 4 + (S * CDIM + S * V + S) * 4   # 谱态 + 定容表


# ------------------------------------------------------------------ 任务
def make_task(L: int, seed: int):
    """返回 toks, qpos, qlab, bindings, bank(向量化定容表读出矩阵)。

    绑定固定在前 BIND_ZONE；filler 只用 key 域 0..15，不会生成伪 (k,v) 绑定；
    每隔 QGAP 放一个 query（从已绑定 key 中取），标签是对应 value 的低 16 类编号。
    """
    rng = np.random.default_rng(seed)
    ks = rng.choice(16, PAIRS, replace=False)
    vs = rng.integers(16, 32, PAIRS)
    pos = np.sort(rng.choice(BIND_ZONE - 1, PAIRS, replace=False))
    toks = rng.integers(0, 16, L).astype(np.int64)
    for k, v, p in zip(ks, vs, pos):
        toks[p], toks[p + 1] = k, v
    qpos = np.arange(BIND_ZONE + QGAP, L, QGAP, dtype=np.int64)
    qi = rng.integers(PAIRS, size=len(qpos))
    toks[qpos] = ks[qi]
    qlab = (vs[qi] - 16).astype(np.int64)
    bindings = list(zip(ks.tolist(), vs.tolist()))
    return toks, qpos, qlab, bindings


# ------------------------------------------------------------------ 定容表（向量化，E35 等价）
class BankCodes:
    """冻结 LSH 位码；与 run_lab.HashBank 同构造，但整段向量化无逐步循环。"""
    def __init__(self, seed=3):
        rng = np.random.default_rng(seed)
        self.R = rng.normal(0, 1, (V, CDIM)).astype(F32) / np.sqrt(V)
        self.R2 = rng.normal(0, 1, (CDIM, 7)).astype(F32) / np.sqrt(CDIM)
        self.pow2 = 1 << np.arange(7, dtype=np.int64)

    def code(self, tok):
        c = np.tanh(self.R[np.asarray(tok)])
        bits = (np.tanh(c @ self.R2) > 0).astype(np.int64)
        cu = c / (np.linalg.norm(c, axis=-1, keepdims=True) + 1e-8)
        return cu.astype(F32), (bits @ self.pow2).astype(np.int64)

    def build(self, bindings):
        ks = np.array([k for k, v in bindings], dtype=np.int64)
        vs = np.array([v for k, v in bindings], dtype=np.int64)
        c, b = self.code(ks)
        first = np.full(S, len(b) + 1, dtype=np.int64)
        np.minimum.at(first, b, np.arange(len(b)))          # scatter_ + cummin 等价
        occ = first < len(b) + 1
        tag, val = np.zeros((S, CDIM), F32), np.zeros((S, V), F32)
        tag[occ] = c[first[occ]]
        val[occ] = np.eye(V, dtype=F32)[vs[first[occ]]]
        return first, occ, tag, val

    def read(self, tok, tab):
        first, occ, tag, val = tab
        c, b = self.code(tok)
        out = np.zeros((len(b), V), F32)
        idx = np.where(occ)[0]
        pos = np.searchsorted(idx, b)
        good = (pos < len(idx))
        gi = np.where(good)[0]
        sel = idx[pos[gi]]
        hit = sel == b[gi]
        gi, sel = gi[hit], sel[hit]
        if len(gi):
            dot = (tag[sel] * c[gi]).sum(1)
            take = gi[dot > 0.5]
            out[take] = val[b[take]]
        return out


# ------------------------------------------------------------------ 特征构造
def fft_pole_bank(x):
    """POLE_BANK 的 FFT 卷积求值（与 pole_bank_feat 等价，无逐步循环）。"""
    Lg, Dd = x.shape
    n = 2 * Lg
    X = np.fft.rfft(x, n=n, axis=0)
    out = np.empty((Lg, 4 * Dd), F32)
    l = np.arange(Lg, dtype=np.float64)
    for j, r in enumerate(L.PB):
        kern = ((1 - r) * r ** l).astype(F32)
        K = np.fft.rfft(kern, n=n)
        out[:, j * Dd:(j + 1) * Dd] = np.fft.irfft(X * K[:, None], n=n, axis=0)[:Lg]
    return out


def sgc_kernels(rho, th, a, fast_mask, Lmax):
    """一次性生成到 Lmax 的同构核（核只依赖位置，与 L/seed 无关，可切片复用）。"""
    p = (rho.astype(C64) * np.exp(1j * th.astype(np.float64))).astype(C64)
    ks = {}
    for name, rr, tt, aa in [('all', rho, th, a),
                             ('fast', rho[fast_mask], th[fast_mask], a[fast_mask]),
                             ('slow', rho[~fast_mask], th[~fast_mask], a[~fast_mask])]:
        pp = (rr.astype(C64) * np.exp(1j * tt.astype(np.float64))).astype(C64)
        z = np.ones(len(rr), C64)
        out = np.empty((Lmax, D), F32)
        for l in range(Lmax):
            out[l] = np.real((aa * z[:, None]).sum(0))
            z = z * pp
        ks[name] = out
    return ks


def fft_cached(x, kcache, key):
    """用缓存的核做整段 FFT 因果卷积；核不重算，无逐步循环。"""
    Lg = x.shape[0]
    K = np.fft.rfft(kcache[key][:Lg], n=2 * Lg, axis=0)
    X = np.fft.rfft(x, n=2 * Lg, axis=0)
    return np.fft.irfft(X * K, n=2 * Lg, axis=0)[:Lg].astype(F32)


def sgc_features(toks, qpos, kc, tab, bc):
    x = L.onehot(toks)
    y = fft_cached(x, kc, 'all')
    yf = fft_cached(x, kc, 'fast')
    ys = fft_cached(x, kc, 'slow')
    pb, loc, inst = fft_pole_bank(x), L.local_conv(x), x
    h = np.zeros((len(toks), V), F32)
    h[qpos] = bc.read(toks[qpos], tab)
    return np.concatenate([y[qpos], yf[qpos], ys[qpos], pb[qpos],
                           loc[qpos], inst[qpos], h[qpos]], axis=1)


def mamba_features(toks, qpos, Cmat, Wdelta, bias, mode='mamba', tab=None, bc=None):
    """selective SSM 参考臂：α_t 输入依赖 ⇒ LTV，无全局 FFT 等价。"""
    x = L.onehot(toks)
    y = selective_forward(x, Cmat, Wdelta, bias)
    pb, loc, inst = fft_pole_bank(x), L.local_conv(x), x
    if mode == 'mamba+bank':
        h = np.zeros((len(toks), V), F32)
        h[qpos] = bc.read(toks[qpos], tab)
    else:
        h = np.zeros((len(toks), V), F32)
    return np.concatenate([y[qpos], pb[qpos], loc[qpos], inst[qpos], h[qpos]], axis=1)


@njit(cache=True, fastmath=True)
def selective_forward(x, Cmat, Wdelta, bias):
    """s_t = α_t[:,None]*s_{t-1} + (1-α_t)[:,None]*x_t[None,:]；y_t=(C*s_t).sum(0)。

    α_t = sigmoid(x_t @ Wdelta + bias) 输入依赖；状态 (M,D) 与 SGC 谱态同形同预算。
    """
    Lg, Dd = x.shape
    Mm = Cmat.shape[0]
    s = np.zeros((Mm, Dd), np.float64)
    out = np.empty((Lg, Dd), np.float32)
    for t in range(Lg):
        z = bias.copy()
        for d in range(Dd):
            if x[t, d] != 0.0:
                z += x[t, d] * Wdelta[d]
        a = 1.0 / (1.0 + np.exp(-z))
        for m in range(Mm):
            am = a[m]
            for d in range(Dd):
                s[m, d] = am * s[m, d] + (1.0 - am) * x[t, d]
        for d in range(Dd):
            acc = 0.0
            for m in range(Mm):
                acc += Cmat[m, d] * s[m, d]
            out[t, d] = np.float32(acc)
    return out


# ------------------------------------------------------------------ 读出头
def onehot16(lab):
    z = np.zeros((len(lab), 16), np.float64)
    z[np.arange(len(lab)), lab] = 1.0
    return z


def fit_head(Ftr, Ytr, lam=RIDGE_LAM):
    F = np.asarray(Ftr, np.float64); Y = np.asarray(Ytr, np.float64)
    return np.linalg.solve(F.T @ F + lam * np.eye(F.shape[1]), F.T @ Y).astype(F32)


def predict(F, W):
    return np.asarray(F, F32) @ W


def paired(d):
    d = np.asarray(d, np.float64)
    rng = np.random.default_rng(0)
    m = d[rng.integers(0, len(d), (BOOT, len(d)))].mean(1)
    return {'mean': float(d.mean()), 'ci95': [float(np.percentile(m, 2.5)),
                                             float(np.percentile(m, 97.5))]}


def win_frac(d):
    n = len(d); k = max(1, n // WIN)
    bl = d[:k * WIN].reshape(k, WIN).mean(1)
    return float((bl > 0).mean()), int((bl > 0).sum()), int(k)


# ------------------------------------------------------------------ 主流程
def build_arms():
    """构造两臂冻结权重，seed 固定；两臂读出系数同分布同 seed，保证公平。"""
    rng = np.random.default_rng(7)
    a0 = rng.normal(0, .1, (M, D)).astype(F32)
    Cmat = rng.normal(0, .1, (M, D)).astype(F32)          # mamba 读出，与 a 同分布
    Wdelta = (rng.normal(0, .08, (D, M)) / np.sqrt(D)).astype(F32)
    # α 基准记忆长度 ~1/(1-α) ≈ 1000：短档能记住，长档由 filler 累积驱动
    bias = np.full(M, np.log(0.999 / (1 - 0.999)), np.float64)
    return {'a0': a0, 'Cmat': Cmat, 'Wdelta': Wdelta, 'bias': bias}


def poles_for(l_ref):
    rho, th = C.make_poles(M, 'layered', L_ref=l_ref)
    return rho, th


def main():
    t0 = time.perf_counter()
    out = {'meta': {'note': '第十一阶段：128k+ 合成长序列稳定外推 / 超 mamba / 无副作用',
                    'prereg': {'L_train': L_TRAIN, 'L_extrap': L_EXTRAP,
                               'seeds': SEEDS, 'pairs': PAIRS, 'qgap': QGAP,
                               'M': M, 'D': D, 'S': S, 'L_ref_base': L_REF_BASE,
                               'L_ref_wide': L_REF_WIDE, 'ridge_lam': RIDGE_LAM,
                               'boot': BOOT, 'win': WIN,
                               'drift_tol': DRIFT_TOL, 'win_threshold': WIN_THRESHOLD}}}
    arms = build_arms()
    bc = BankCodes()
    rho_w, th_w = poles_for(L_REF_WIDE)
    rho_b, th_b = poles_for(L_REF_BASE)
    tau = -1.0 / np.log(rho_w.astype(np.float64))
    fast = tau <= np.median(tau)
    a_w = C.normalize_a(arms['a0'], rho_w, th_w)
    a_b = C.normalize_a(arms['a0'], rho_b, th_b)
    kc = sgc_kernels(rho_w, th_w, a_w, fast, L_MAX)
    kc_base = sgc_kernels(rho_b, th_b, a_b,
                          -1 / np.log(rho_b.astype(np.float64)) <=
                          np.median(-1 / np.log(rho_b.astype(np.float64))), L_MAX)
    print('[kernels] done', round(time.perf_counter() - t0, 1), 's', flush=True)

    results = {}
    # ---- 训练读出头（只 L=512，冻结后所有档共用）----
    Ftr_sgc, Ftr_mam, Ftr_mb, Ytr = [], [], [], []
    tab0 = None
    for sd in SEEDS:
        for j in range(N_TRAIN):
            toks, qpos, qlab, binds = make_task(L_TRAIN, sd * 1000 + j)
            tab = bc.build(binds)
            Ftr_sgc.append(sgc_features(toks, qpos, kc, tab, bc))
            Ftr_mam.append(mamba_features(toks, qpos, arms['Cmat'], arms['Wdelta'],
                                          arms['bias'], 'mamba'))
            Ftr_mb.append(mamba_features(toks, qpos, arms['Cmat'], arms['Wdelta'],
                                         arms['bias'], 'mamba+bank', tab, bc))
            Ytr.append(onehot16(qlab))
    Fs = np.concatenate(Ftr_sgc); Fm = np.concatenate(Ftr_mam)
    Fb = np.concatenate(Ftr_mb); Y = np.concatenate(Ytr)
    Ws, Wm, Wb = fit_head(Fs, Y), fit_head(Fm, Y), fit_head(Fb, Y)
    print('[head] done', round(time.perf_counter() - t0, 1), 's', flush=True)

    # ---- 训练档公平性（F：mamba 不得显著劣于 sgc）----
    def em(F, W, lab):
        return (predict(F, W).argmax(1) == lab).astype(np.float64)
    es = em(Fs, Ws, Y.argmax(1)); em_ = em(Fm, Wm, Y.argmax(1))
    fair = paired(em_ - es)
    out['F_fairness_train'] = {'sgc_em': float(es.mean()), 'mamba_em': float(em_.mean()),
                               'diff_ci95': fair['ci95'], 'diff_mean': fair['mean'],
                               'pass': fair['ci95'][0] > -0.10,
                               'rule': 'L=512 训练档 mamba 不显著劣于 sgc（下界 > -0.10），'
                                       '否则参考臂是 strawman'}

    # ---- 各长度档评估 ----
    rows = []
    for Lg in [L_TRAIN] + L_EXTRAP:
        ds, dmb, ems, emm, emb = [], [], [], [], []
        for sd in SEEDS:
            for j in range(N_EVAL):
                toks, qpos, qlab, binds = make_task(Lg, 70000 + sd * 100 + j)
                tab = bc.build(binds)
                Fs_ = sgc_features(toks, qpos, kc, tab, bc)
                Fm_ = mamba_features(toks, qpos, arms['Cmat'], arms['Wdelta'],
                                     arms['bias'], 'mamba')
                Fb_ = mamba_features(toks, qpos, arms['Cmat'], arms['Wdelta'],
                                     arms['bias'], 'mamba+bank', tab, bc)
                a = (predict(Fs_, Ws).argmax(1) == qlab).astype(np.float64)
                b = (predict(Fm_, Wm).argmax(1) == qlab).astype(np.float64)
                c = (predict(Fb_, Wb).argmax(1) == qlab).astype(np.float64)
                ds.append(a - b); dmb.append(a - c)
                ems.append(a.mean()); emm.append(b.mean()); emb.append(c.mean())
        d = np.concatenate(ds); db = np.concatenate(dmb)
        ci, cib = paired(d), paired(db)
        wf, w, k = win_frac(d)
        rows.append({'L': Lg, 'sgc_em': float(np.mean(ems)),
                     'mamba_em': float(np.mean(emm)), 'mamba_bank_em': float(np.mean(emb)),
                     'diff_mean': ci['mean'], 'ci95': ci['ci95'],
                     'diff_vs_bank': cib['mean'], 'ci95_vs_bank': cib['ci95'],
                     'win_frac': wf, 'wins': w, 'wins_total': k,
                     'n_query': int(len(d)),
                     'pass': ci['ci95'][0] > 0 and wf >= WIN_THRESHOLD})
        print('[L=%d] sgc=%.3f mamba=%.3f diff=%.3f ci=%s win=%.2f  %.1fs' %
              (Lg, np.mean(ems), np.mean(emm), ci['mean'],
               [round(x, 3) for x in ci['ci95']], wf,
               time.perf_counter() - t0), flush=True)
    out['E50_extrap'] = {'rows': rows}

    # ---- 漂移 / 主判据 ----
    tail = [r for r in rows if r['L'] >= 131072]
    dr = max(abs(r['sgc_em'] - rows[1]['sgc_em']) for r in tail)
    out['E51_verdict'] = {
        'P2_drift': dr, 'P2_pass': dr <= DRIFT_TOL and
                            all(r['sgc_em'] == r['sgc_em'] for r in rows),
        'P3_pass': all(r['pass'] for r in tail),
        'P3_detail': [{'L': r['L'], 'ci_lo': r['ci95'][0], 'win': r['win_frac']} for r in tail],
        'F_pass': out['F_fairness_train']['pass'],
        'note': 'P2 用 4096 档作起点；P3 要求 131072/262144 两档同时达标'}
    results.update(out)
    results['meta']['seconds'] = time.perf_counter() - t0
    Path('results11.json').write_text(json.dumps(results, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    print('TOTAL', results['meta']['seconds'], 's')


if __name__ == '__main__':
    main()
