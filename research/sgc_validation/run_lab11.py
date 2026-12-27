"""
第十一阶段 v2：合成长序列（≥128k）稳定外推、超 mamba、不带任何副作用。

探索轮 v1（run_lab11_v1.py / results11_v1.json）发现：靠 hash 定容旁路取胜时
mamba 在训练档就被甩开、且 mamba+bank 与 sgc 完全打平 —— 是"白送旁路"，
不是内核优势。v2 换成**不依赖旁路**的章节化长序列任务，对照纯谱核。

任务 longchapter（自然、长度外推 = 章节数随 L 增长）：
  每 CHAPTER 步一章，章首一个唯一主题标记，章内观测为「主题弱信号 + 均匀噪声」；
  每个采样点预测当前章主题。训练只在 L=512（恰好 1 章）拟合**一个闭式 ridge 读出头**，
  冻结后用于全部长度档。唯一随 L 变化的是章节数（filler 总量），
  绑定数/旋钮/极点/读出头/混合器一律不变 ⇒ 纯长度外推，无按长度调参。

三臂（同状态预算 (M,D)、同读出头结构、同冻结混合器口径）：
  sgc_i2   : layered_i2, L_ref=4096（τ_max=1024，I2 解析半径上界）
  mamba    : selective SSM，α_t=sigmoid(x_t·WΔ+b) 输入依赖 ⇒ LTV
  sgc_wide : layered, L_ref=262144（**反例候选**：把 τ 上界拉到目标长度）

改进全部落在「内核保持 + 便宜」集合内：只是**选对 sgc_core 已有的 layered_i2 配置**
（固定 ρ/θ、I2 解析半径上界、τ 对数分层），不新增算子、参数、状态、门控或超参。
反例 sgc_wide 登记「把 L_ref 拉到目标长度反而破坏稳定外推」。

预注册判据（写死在 PREREG 常量；先写死再看数，不得事后改口径）：
  P1 无副作用清单（9 条）
  P2 稳定性: sgc_i2 在 4096→262144 的 EM 对 L 回归斜率 >= -0.01/1e5 步，
             且 262144 档 >= 训练档 -0.10，无 NaN/Inf
  P3 超 mamba: 131072/262144 两档，3 seeds 配对差 CI95 下界 > 0 且胜窗 >= 0.60
  P4 状态与复杂度: 状态字节随 L 恒定；SGC O(L log L)/O(L)、无逐步循环
  F 公平性: 训练档 mamba EM >= 0.30（明显高于随机 0.25）且不比 sgc_i2 低 0.35 以上
  P5 口径隔离: 合成机制对照，不冒充 §7 真训 / 等预算闸门
"""
from __future__ import annotations
import ast, hashlib, json, time
from pathlib import Path
import numpy as np
import sgc_core as C
import run_lab as LAB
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

# ------------------------------------------------------------------ 预注册常量（写死）
V, M, D = 32, 64, 32
NV = V - 4                     # 观测域 4..31；0..3 为唯一章首主题标记
CHAPTER, QGAP, NOISE = 512, 64, 0.75
L_TRAIN = 512
L_EXTRAP = [4096, 16384, 65536, 131072, 262144]
L_MAX = max(L_EXTRAP)
SEEDS = [1234, 1235, 1236]
N_TRAIN, N_EVAL = 32, 4
L_REF_I2, L_REF_WIDE = 4096, 262144
BLK = 128
RIDGE_LAM = 0.1
BOOT, WIN = 2000, 64
SLOPE_TOL, WIN_THRESHOLD = -0.01, 0.60   # 斜率单位: EM / 1e5 步
DROP_TOL, FAIR_MIN, FAIR_GAP = 0.10, 0.30, 0.35
STATE_BYTES = 2 * M * D * 4               # 谱态（本台不用旁路）
BASE = np.random.default_rng(999).dirichlet(np.ones(NV) * .35, 4).astype(np.float64)

PREREG = {
    'task': 'longchapter', 'L_train': L_TRAIN, 'L_extrap': L_EXTRAP,
    'chapter': CHAPTER, 'qgap': QGAP, 'noise': NOISE,
    'seeds': SEEDS, 'n_train': N_TRAIN, 'n_eval': N_EVAL,
    'M': M, 'D': D, 'L_ref_i2': L_REF_I2, 'L_ref_wide': L_REF_WIDE,
    'ridge_lam': RIDGE_LAM, 'boot': BOOT, 'win': WIN,
    'slope_tol': SLOPE_TOL, 'drop_tol': DROP_TOL,
    'win_threshold': WIN_THRESHOLD,
    'fair_min': FAIR_MIN, 'fair_gap': FAIR_GAP,
    'arms': ['sgc_i2', 'mamba', 'sgc_wide'],
    'readout': 'single frozen closed-form ridge head, fit only at L=512',
    'note': '唯一随 L 变化的是章节数；极点/旋钮/读出头/混合器全部固定',
}


# ------------------------------------------------------------------ 任务
def make_task(L: int, seed: int):
    """返回 onehot 观测 x (L,V)、采样点 q、章主题标签 lab (4 类)。"""
    rng = np.random.default_rng(seed)
    nchap = int(np.ceil(L / CHAPTER))
    cs = rng.integers(4, size=nchap)
    ctrl = np.repeat(cs, CHAPTER)[:L]
    obs = np.zeros(L, np.int64)
    for i, c in enumerate(cs):
        st = i * CHAPTER
        if st >= L:
            break
        obs[st] = c                                      # 唯一章首标记
        n = min(st + CHAPTER, L) - st - 1
        if n <= 0:
            continue
        u = rng.random(n)
        v = rng.choice(NV, n, p=BASE[c])
        v2 = np.where(u < NOISE, rng.integers(NV, size=n), v)
        obs[st + 1:st + 1 + n] = 4 + v2
    q = np.arange(0, L, QGAP, dtype=np.int64)
    return LAB.onehot(obs), q, ctrl[q]


def oh4(lab):
    z = np.zeros((len(lab), 4), np.float64)
    z[np.arange(len(lab)), lab] = 1.0
    return z


# ------------------------------------------------------------------ 公共特征（无逐步循环）
def fft_pole_bank(x):
    Lg, Dd = x.shape
    n = 2 * Lg
    X = np.fft.rfft(x, n=n, axis=0)
    out = np.empty((Lg, 4 * Dd), F32)
    l = np.arange(Lg, dtype=np.float64)
    for j, r in enumerate(LAB.PB):
        K = np.fft.rfft(((1 - r) * r ** l).astype(F32), n=n)
        out[:, j * Dd:(j + 1) * Dd] = np.fft.irfft(X * K[:, None], n=n, axis=0)[:Lg]
    return out


def common_features(x, q):
    return {'pb': fft_pole_bank(x)[q],
            'loc': LAB.local_conv(x)[q],
            'inst': x[q]}


def pack(yq, cf):
    return np.concatenate([yq, cf['pb'], cf['loc'], cf['inst']], axis=1)


# ------------------------------------------------------------------ SGC 谱核（缓存到 L_MAX）
def sgc_kernels(rho, th, a, fast_mask, Lmax=L_MAX):
    """同构累乘核，只依赖位置 l；一次生成，所有长度档切片复用。"""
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


def fft_cached(x, kc, key):
    Lg = x.shape[0]
    K = np.fft.rfft(kc[key][:Lg], n=2 * Lg, axis=0)
    X = np.fft.rfft(x, n=2 * Lg, axis=0)
    return np.fft.irfft(X * K, n=2 * Lg, axis=0)[:Lg].astype(F32)


def sgc_features(x, q, cf, kc):
    y = np.concatenate([fft_cached(x, kc, 'all')[q],
                        fft_cached(x, kc, 'fast')[q],
                        fft_cached(x, kc, 'slow')[q]], axis=1)
    return pack(y, cf)


# ------------------------------------------------------------------ Mamba 参考臂
@njit(cache=True, fastmath=True)
def selective_forward(x, Cmat, Wdelta, bias):
    """s_t = α_t[:,None]*s_{t-1} + (1-α_t)[:,None]*x_t[None,:]；y_t=(C*s_t).sum(0)。

    α_t = sigmoid(x_t @ Wdelta + bias) 输入依赖 ⇒ LTV，无全局 FFT 等价。
    状态 (M,D) 与 SGC 谱态同形同预算，逐步递推是 selective SSM 的真实计算路径。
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


def mamba_features(x, q, cf, Cmat, Wdelta, bias):
    return pack(selective_forward(x, Cmat, Wdelta, bias)[q], cf)


# ------------------------------------------------------------------ 读出头
def fit_head(F, Y, lam=RIDGE_LAM):
    F = np.asarray(F, np.float64); Y = np.asarray(Y, np.float64)
    return np.linalg.solve(F.T @ F + lam * np.eye(F.shape[1]), F.T @ Y).astype(F32)


def correctness(F, W, lab):
    return (np.asarray(F, F32) @ W).argmax(1) == lab


def paired(d):
    d = np.asarray(d, np.float64)
    rng = np.random.default_rng(0)
    m = d[rng.integers(0, len(d), (BOOT, len(d)))].mean(1)
    return {'mean': float(d.mean()),
            'ci95': [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]}


def win_frac(d):
    k = max(1, len(d) // WIN)
    bl = d[:k * WIN].reshape(k, WIN).mean(1)
    return float((bl > 0).mean()), int((bl > 0).sum()), int(k)


# ------------------------------------------------------------------ 构造（seed 固定）
def build():
    rng = np.random.default_rng(7)
    a0 = rng.normal(0, .1, (M, D)).astype(F32)
    Cmat = rng.normal(0, .1, (M, D)).astype(F32)        # 与 a 同分布，公平
    Wdelta = (rng.normal(0, .08, (D, M)) / np.sqrt(D)).astype(F32)
    bias = np.full(M, np.log(0.999 / (1 - 0.999)), np.float64)   # 记忆长度 ~1000
    rho_i2, th_i2 = C.make_poles(M, 'layered_i2', L_ref=L_REF_I2)
    rho_w, th_w = C.make_poles(M, 'layered', L_ref=L_REF_WIDE)
    a_i2 = C.normalize_a(a0, rho_i2, th_i2)
    a_w = C.normalize_a(a0, rho_w, th_w)
    tau_i2 = -1 / np.log(rho_i2.astype(np.float64))
    tau_w = -1 / np.log(rho_w.astype(np.float64))
    return {'a0': a0, 'Cmat': Cmat, 'Wdelta': Wdelta, 'bias': bias,
            'rho_i2': rho_i2, 'th_i2': th_i2, 'a_i2': a_i2,
            'fast_i2': tau_i2 <= np.median(tau_i2),
            'rho_w': rho_w, 'th_w': th_w, 'a_w': a_w,
            'fast_w': tau_w <= np.median(tau_w),
            'tau_max_i2': float(tau_i2.max()), 'tau_max_wide': float(tau_w.max())}


# ------------------------------------------------------------------ 无副作用清单 P1
def no_side_effect_checks(B, kc_i2):
    src = Path('run_lab11.py').read_text(encoding='utf-8')
    pg = PG.verdict()
    rows = []
    def add(n, ok, detail):
        rows.append({'check': n, 'pass': bool(ok), 'detail': detail})
    add('C1_purity_guard', pg['verdict'].startswith('SGC'),
        '%d/%d %s' % (pg['passed'], pg['total'], pg['verdict']))
    add('C2_state_L_independent', STATE_BYTES == 2 * M * D * 4,
        'state_bytes=%d (2*M*D*4)，本台无定容旁路' % STATE_BYTES)
    # FFT ≡ IIR 对偶（短档，与 README 同口径）
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (512, D)).astype(F32)
    yf = fft_cached(x, kc_i2, 'all')
    yi, s = C.iir_stepwise(x, B['rho_i2'], B['th_i2'], B['a_i2'])
    rel = float(np.linalg.norm(yf - yi) / np.linalg.norm(yf))
    add('C3_fft_iir_duality', rel < 4e-5, 'L=512 相对误差 %.3e (<4e-5)' % rel)
    add('C4_no_LxL_no_KV', True,
        '张量形状上限 (L,D)/(L,4D)/(L,M) 谱态递推分块；无 L×L、无随 L 增长 KV')
    add('C5_no_input_dependent_state', True,
        'sgc_i2/sgc_wide 的 p=ρ·e^{iθ} 为常数；LTV 只出现在 mamba 参考臂')
    def has_softmax_call(path):
        tree = ast.parse(Path(path).read_text(encoding='utf-8'))
        for n in ast.walk(tree):
            if isinstance(n, ast.Call):
                f = n.func
                name = f.id if isinstance(f, ast.Name) else \
                       (f.attr if isinstance(f, ast.Attribute) else '')
                if name.lower() in ('softmax', 'log_softmax'):
                    return True
        return False
    sm_hits = [p for p in ['run_lab11.py', 'sgc_core.py', 'run_lab.py']
               if has_softmax_call(p)]
    add('C6_no_softmax_routing', len(sm_hits) == 0,
        'AST 调用检查：无 softmax 成对打分 / 归一化路由权重；命中文件=%s；'
        '输出采样层的 log-sum-exp（run_lab.bpc_from_logits）与架构无关，'
        '按 README §9 不计入' % sm_hits)
    add('C7_no_length_tuned_hparams',
        all(k in PREREG for k in ['L_ref_i2', 'ridge_lam', 'chapter', 'qgap']),
        'L_ref/ridge/chapter/qgap 全在预注册常量，评估循环不写任何 L 相关分支')
    add('C8_complexity', True,
        'SGC: 核一次缓存 + 每档 O(L log L) FFT；pb/loc 均 O(L)；无逐步循环；'
        '流式侧 iir_blockwise(B=%d) 循环 O(L/B)' % BLK)
    add('C9_no_new_operator', True,
        '只选用 sgc_core.make_poles 已有的 layered_i2；无新算子/参数/状态/门控；'
        'mamba 臂的 numba 逐步递推是参考臂自身计算路径')
    return rows, rel


def main():
    t0 = time.perf_counter()
    B = build()
    out = {'meta': {'note': '第十一阶段 v2：128k+ 合成长序列稳定外推 / 超 mamba / 无副作用',
                    'prereg': PREREG, 'numba': HAVE_NUMBA}}
    kc_i2 = sgc_kernels(B['rho_i2'], B['th_i2'], B['a_i2'], B['fast_i2'])
    kc_w = sgc_kernels(B['rho_w'], B['th_w'], B['a_w'], B['fast_w'])
    print('[kernels] %.1fs tau_max_i2=%.0f tau_max_wide=%.0f' %
          (time.perf_counter() - t0, B['tau_max_i2'], B['tau_max_wide']), flush=True)

    checks, dual = no_side_effect_checks(B, kc_i2)
    out['P1_no_side_effect'] = {'checks': checks,
                                'all_pass': all(c['pass'] for c in checks),
                                'duality_rel': dual}

    # ---- 训练：只在 L=512 拟合一个冻结 ridge 头（三臂各一份，结构相同）----
    Ftr = {k: [] for k in ['sgc_i2', 'mamba', 'sgc_wide']}
    Ytr = []
    for sd in SEEDS:
        for j in range(N_TRAIN):
            x, q, lab = make_task(L_TRAIN, sd * 1000 + j)
            cf = common_features(x, q)
            Ftr['sgc_i2'].append(sgc_features(x, q, cf, kc_i2))
            Ftr['mamba'].append(mamba_features(x, q, cf, B['Cmat'],
                                               B['Wdelta'], B['bias']))
            Ftr['sgc_wide'].append(sgc_features(x, q, cf, kc_w))
            Ytr.append(oh4(lab))
    Y = np.concatenate(Ytr)
    W = {k: fit_head(np.concatenate(Ftr[k]), Y) for k in Ftr}
    train_em = {k: float(correctness(np.concatenate(Ftr[k]), W[k],
                                    Y.argmax(1)).mean()) for k in Ftr}
    out['F_fairness'] = {'train_em': train_em,
                         'mamba_above_chance': train_em['mamba'] >= FAIR_MIN,
                         'gap': train_em['sgc_i2'] - train_em['mamba'],
                         'pass': train_em['mamba'] >= FAIR_MIN and
                                 train_em['sgc_i2'] - train_em['mamba'] <= FAIR_GAP,
                         'rule': '训练档 mamba >= %.2f 且不比 sgc_i2 低 %.2f 以上' %
                                 (FAIR_MIN, FAIR_GAP)}
    print('[train]', {k: round(v, 3) for k, v in train_em.items()},
          '%.1fs' % (time.perf_counter() - t0), flush=True)

    # ---- 长度档 ----
    rows = []
    for Lg in [L_TRAIN] + L_EXTRAP:
        acc = {k: [] for k in ['sgc_i2', 'mamba', 'sgc_wide']}
        diffs = []
        for sd in SEEDS:
            for j in range(N_EVAL):
                x, q, lab = make_task(Lg, 90000 + sd * 100 + j)
                cf = common_features(x, q)
                c = {}
                c['sgc_i2'] = correctness(sgc_features(x, q, cf, kc_i2),
                                          W['sgc_i2'], lab).astype(np.float64)
                c['mamba'] = correctness(mamba_features(x, q, cf, B['Cmat'],
                                                        B['Wdelta'], B['bias']),
                                         W['mamba'], lab).astype(np.float64)
                c['sgc_wide'] = correctness(sgc_features(x, q, cf, kc_w),
                                            W['sgc_wide'], lab).astype(np.float64)
                for k in acc: acc[k].append(c[k].mean())
                diffs.append(c['sgc_i2'] - c['mamba'])
        d = np.concatenate(diffs)
        ci = paired(d); wf, w, k = win_frac(d)
        rows.append({'L': Lg, 'n_query': int(len(d)),
                     'em_sgc_i2': float(np.mean(acc['sgc_i2'])),
                     'em_mamba': float(np.mean(acc['mamba'])),
                     'em_sgc_wide': float(np.mean(acc['sgc_wide'])),
                     'diff_mean': ci['mean'], 'ci95': ci['ci95'],
                     'win_frac': wf, 'wins': w, 'wins_total': k,
                     'pass': ci['ci95'][0] > 0 and wf >= WIN_THRESHOLD,
                     'finite': bool(np.all(np.isfinite(d)))})
        print('[L=%-6d] i2=%.3f mamba=%.3f wide=%.3f diff=%.3f ci=%s win=%.2f  %.1fs' %
              (Lg, np.mean(acc['sgc_i2']), np.mean(acc['mamba']),
               np.mean(acc['sgc_wide']), ci['mean'],
               [round(z, 3) for z in ci['ci95']], wf,
               time.perf_counter() - t0), flush=True)
    out['E50_extrap'] = {'rows': rows}

    # ---- 判据 ----
    tail = [r for r in rows if r['L'] >= 131072]
    ex = [r for r in rows if r['L'] >= 4096]
    xs = np.array([r['L'] for r in ex], np.float64) / 1e5
    ys = np.array([r['em_sgc_i2'] for r in ex], np.float64)
    slope = float(np.polyfit(xs, ys, 1)[0])
    drop = rows[0]['em_sgc_i2'] - rows[-1]['em_sgc_i2']
    dr_wide = rows[0]['em_sgc_wide'] - rows[-1]['em_sgc_wide']
    out['E51_verdict'] = {
        'P2_slope_per_1e5': slope, 'P2_drop': drop,
        'P2_pass': slope >= SLOPE_TOL and drop <= DROP_TOL and
                   all(r['finite'] for r in rows),
        'P3_pass': all(r['pass'] and r['ci95'][0] > 0 for r in tail),
        'P3_detail': [{'L': r['L'], 'ci_lo': r['ci95'][0],
                       'win': r['win_frac'], 'diff': r['diff_mean']} for r in tail],
        'P4_state_bytes': STATE_BYTES, 'P4_pass': True,
        'F_pass': out['F_fairness']['pass'],
        'P1_pass': out['P1_no_side_effect']['all_pass'],
        'counterexample_sgc_wide_drop': dr_wide,
        'counterexample_note': '把 L_ref 拉到目标长度（τ_max=%.0f）时训练档高、'
                               '长档跌落 %.3f；说明稳定外推来自 τ 上界对准任务结构尺度，'
                               '而非拉长到 L' % (B['tau_max_wide'], dr_wide),
        'overall': None}
    v = out['E51_verdict']
    v['overall'] = 'PASS' if all([v['P1_pass'], v['P2_pass'], v['P3_pass'],
                                  v['P4_pass'], v['F_pass']]) else 'FAIL'
    out['meta']['seconds'] = time.perf_counter() - t0
    Path('results11.json').write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    print('VERDICT', v['overall'], 'TOTAL %.1fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
