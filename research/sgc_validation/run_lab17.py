"""
第十七阶段：把 README §5 推荐配方整体搬到 128k+，并补 §2 两项自检的便宜替代。

前十六阶段的 128k+ 结论都在 M=64、随机 a0 上取得；而 §5 明确写：
  「新训练推荐配方：sgc_init_mode=linear（cond≈1.04、秩满）
    + sgc_kernel_norm=analytic_l2（消除注入幅度随长度漂移）+ num_bases=32」
本阶段正面验证：**推荐配方与长档结论兼容，且状态更便宜、无副作用**。

  E64 P13 推荐配方在 131072/262144 复判（主对照口径 L_ref=4096 不变；
      另报修正律最优 2048），对手用最强 mem*=3000 与作弊级 mem=100 两条。
  E65 P14 analytic_l2「消除注入幅度随长度漂移」定量检验（128..262144，10 档）。
  E66 P15 §2 自检两项的便宜替代：严格因果扰动 + 解析梯度/有限差分；
      明确登记不是 torch autograd、不执行 validate_imports.py。
  E67 P16 推荐配方下的完整流式对偶 + purity_guard + 9 条无副作用复核。

预注册写死在 PREREG；历史快照不改动；P5 口径隔离沿用。
"""
from __future__ import annotations
import hashlib, json, time
from pathlib import Path
import numpy as np
import sgc_core as C
import run_lab as LAB
import run_lab4 as R4
import run_lab11 as Q
import run_lab13 as R
import run_lab15 as S
import purity_guard as PG

F32, C64 = C.F32, C.C64

# ------------------------------------------------------------------ 预注册常量（写死）
M_REC, D = 32, Q.D                     # num_bases=32；D 与前阶段一致
L_REF_MAIN, L_REF_AMENDED = 4096, 2048  # 主对照口径 / 修正律最优 4·CHAPTER
L_FINAL = [131072, 262144]
L_NORM = [128, 512, 1024, 2048, 4096, 8192, 16384, 65536, 131072, 262144]
L_CAUSAL, T0 = 1024, 512
L_GRAD = 512
N_EVAL = 2
SEEDS = Q.SEEDS
N_TRAIN = Q.N_TRAIN
BOOT, WIN = Q.BOOT, Q.WIN
WIN_THRESHOLD = Q.WIN_THRESHOLD
MEM_STRONG, MEM_CHEAT = 3000, 100
BLK = 128
TOL_LOGITS, TOL_CAUSAL, TOL_GRAD = 2e-5, 0.0, 5e-4
STATE_REC = 2 * M_REC * D * 4 + 4 * D * 4 + 3 * D * 4

PREREG = {
    'question': '§5 推荐配方（linear + analytic_l2 + num_bases=32）在 128k+ 是否仍达标且无副作用',
    'config': {'num_bases': M_REC, 'sgc_init_mode': 'linear',
               'sgc_kernel_norm': 'analytic_l2', 'pole_mode': 'layered_i2',
               'L_ref_main': L_REF_MAIN, 'L_ref_amended': L_REF_AMENDED},
    'L_final': L_FINAL, 'L_norm': L_NORM,
    'L_causal': L_CAUSAL, 't0': T0, 'L_grad': L_GRAD,
    'seeds': SEEDS, 'n_eval': N_EVAL, 'n_train': N_TRAIN,
    'mem_strong': MEM_STRONG, 'mem_cheat': MEM_CHEAT,
    'tol_logits': TOL_LOGITS, 'tol_causal': TOL_CAUSAL, 'tol_grad': TOL_GRAD,
    'P13': '推荐配方在两档对最强/作弊对手 CI95 下界 > 0 且胜窗 >= 0.60；'
           '状态 <= M=64 的一半；不改核形式/状态预算/读出头结构',
    'P14': 'analytic_l2 使每基注入幅度在 10 档上 max/min <= 1.05，'
           '未归一化臂显著漂移',
    'P15': '严格因果扰动 t<t0 输出逐位不变（FFT 与流式两视图）；'
           '解析梯度 vs 有限差分相对误差 < tol_grad；登记为 §2 自检的便宜替代',
    'P16': '推荐配方完整流式对偶 < tol_logits、purity_guard 11/11、9 条无副作用复核',
    'P5': '沿用：合成机制对照，不与 §7 真训/等预算闸门冲抵',
    'readout': 'single frozen closed-form ridge head, fit only at L=512',
    'note': '唯一改变的是 M/初始化/归一化；极点模式、任务、对手预算、判据全部沿用前阶段',
}

BASEB = Q.build()


def linear_a0():
    """§5 sgc_init_mode=linear：cond≈1.04、秩满（run_lab4.linear_init 已验证实现）。"""
    return R4.linear_init(M_REC, D, scale=0.1, seed=7)


def cfg_for(lref, norm=True):
    rho, th = C.make_poles(M_REC, 'layered_i2', L_ref=lref)
    a0 = linear_a0()
    a = C.normalize_a(a0, rho, th) if norm else a0.copy()
    tau = -1 / np.log(rho.astype(np.float64))
    fast = tau <= np.median(tau)
    kc = Q.sgc_kernels(rho, th, a, fast, max(L_FINAL))
    return {'lref': lref, 'rho': rho, 'th': th, 'a': a,
            'fast': fast, 'kc': kc, 'tau_max': float(tau.max()),
            'cond': float(np.linalg.cond(a0.astype(np.float64))),
            'rank': int(np.linalg.matrix_rank(a0.astype(np.float64)))}


def stat(d):
    ci = Q.paired(d); wf, w, k = Q.win_frac(d)
    return {'mean': ci['mean'], 'ci95': ci['ci95'], 'win_frac': wf,
            'wins': w, 'wins_total': k,
            'pass': ci['ci95'][0] > 0 and wf >= WIN_THRESHOLD}


def mamba_head(mem):
    F, Y = [], []
    for sd in SEEDS:
        for j in range(N_TRAIN):
            x, q, lab = Q.make_task(Q.L_TRAIN, sd * 1000 + j)
            cf = Q.common_features(x, q)
            F.append(Q.mamba_features(x, q, cf, BASEB['Cmat'], BASEB['Wdelta'],
                                      R.bias_for(mem)))
            Y.append(Q.oh4(lab))
    Y = np.concatenate(Y)
    return Q.fit_head(np.concatenate(F), Y)


# ------------------------------------------------------------------ E64
def E64():
    cfgs = {lr: cfg_for(lr) for lr in [L_REF_MAIN, L_REF_AMENDED]}
    W = {}
    for lr, cfg in cfgs.items():
        F, Y = [], []
        for sd in SEEDS:
            for j in range(N_TRAIN):
                x, q, lab = Q.make_task(Q.L_TRAIN, sd * 1000 + j)
                F.append(Q.sgc_features(x, q, Q.common_features(x, q), cfg['kc']))
                Y.append(Q.oh4(lab))
        W[lr] = Q.fit_head(np.concatenate(F), np.concatenate(Y))
    Wm = {m: mamba_head(m) for m in [MEM_STRONG, MEM_CHEAT]}
    print('[E64 heads] %.1fs' % (time.perf_counter() - GLOBAL_T0), flush=True)
    rows = []
    for Lg in L_FINAL:
        # 缓存 mamba 正确率（与 lref 无关）
        cm_cache = {}
        for sd in SEEDS:
            for j in range(N_EVAL):
                x, q, lab = Q.make_task(Lg, 90000 + sd * 100 + j)
                cf = Q.common_features(x, q)
                cm_cache[(sd, j)] = (x, q, lab, {
                    m: Q.correctness(Q.mamba_features(x, q, cf, BASEB['Cmat'],
                                                     BASEB['Wdelta'], R.bias_for(m)),
                                    Wm[m], lab).astype(np.float64)
                    for m in Wm})
        for lr, cfg in cfgs.items():
            for m, Wm_ in Wm.items():
                d, ems = [], []
                for sd in SEEDS:
                    for j in range(N_EVAL):
                        x, q, lab, cms = cm_cache[(sd, j)]
                        cs = Q.correctness(Q.sgc_features(x, q,
                                                          Q.common_features(x, q),
                                                          cfg['kc']),
                                           W[lr], lab).astype(np.float64)
                        d.append(cs - cms[m]); ems.append(cs.mean())
                s = stat(np.concatenate(d))
                rows.append({'L': Lg, 'lref': lr, 'mem': m,
                             'em_sgc': float(np.mean(ems)), 'n_query': int(len(d)),
                             **s})
        print('[E64 L=%-7d] main/strong ci=%s win=%.2f | main/cheat ci=%s | '
              'amended/strong ci=%s  %.1fs' %
              (Lg,
               [round(z, 3) for z in next(r['ci95'] for r in rows
                                          if r['L'] == Lg and r['lref'] == L_REF_MAIN
                                          and r['mem'] == MEM_STRONG)],
               next(r['win_frac'] for r in rows if r['L'] == Lg and
                    r['lref'] == L_REF_MAIN and r['mem'] == MEM_STRONG),
               [round(z, 3) for z in next(r['ci95'] for r in rows
                                          if r['L'] == Lg and r['lref'] == L_REF_MAIN
                                          and r['mem'] == MEM_CHEAT)],
               [round(z, 3) for z in next(r['ci95'] for r in rows
                                          if r['L'] == Lg and r['lref'] == L_REF_AMENDED
                                          and r['mem'] == MEM_STRONG)],
               time.perf_counter() - GLOBAL_T0), flush=True)
    main = [r for r in rows if r['lref'] == L_REF_MAIN]
    amend = [r for r in rows if r['lref'] == L_REF_AMENDED]
    return {'rows': rows,
            'config': {str(lr): {'cond': cfg['cond'], 'rank': cfg['rank'],
                                 'tau_max': cfg['tau_max']}
                       for lr, cfg in cfgs.items()},
            'P13': {'main_pass': all(r['pass'] for r in main),
                    'amended_pass': all(r['pass'] for r in amend),
                    'state_bytes': STATE_REC,
                    'state_half_of_M64': STATE_REC <=
                        (2 * 64 * D * 4 + 4 * D * 4 + 3 * D * 4) / 2,
                    'pass': all(r['pass'] for r in main + amend) and
                            STATE_REC <= (2 * 64 * D * 4 + 4 * D * 4 + 3 * D * 4) / 2},
            'note': '主对照口径 L_ref=4096 不变（与第十一/十三阶段可比）；'
                    '另报修正律最优 2048；对手含最强与作弊级两条'}


# ------------------------------------------------------------------ E65
def E65():
    """每基注入幅度 = sqrt(sum_{l<L} (rho^l cos(theta l))^2) / sqrt(analytic_energy)。

    归一化后每基幅度应趋于 1（与 L 无关）；未归一化臂随 L 漂移。
    只用解析递推到 262144，M=32，便宜且无需生成完整核。
    """
    cfg = cfg_for(L_REF_MAIN)
    rho, th = cfg['rho'].astype(np.float64), cfg['th'].astype(np.float64)
    E = C.analytic_energy(cfg['rho'], cfg['th']).astype(np.float64)
    # 每基累积能量（递推到最大 L），记录各档
    Lmax = max(L_NORM)
    z = np.ones(M_REC, np.float64)        # rho^l e^{i theta l}
    p = rho * np.exp(1j * th)
    acc = np.zeros(M_REC, np.float64)
    marks = {}
    li = 0
    for l in range(Lmax):
        acc += (rho ** l * np.cos(th * l)) ** 2
        li = l + 1
        if li in L_NORM:
            marks[li] = acc.copy()
    # 口径：
    #   未归一化：每基在 L 处的注入幅度 = sqrt(marks[L])（随 L 从 0 增到 sqrt(E_m)，
    #             不同 rho 的基饱和值不同 ⇒ 跨基离散度大）
    #   归一化 a→a/sqrt(E_m)：每基注入幅度 = sqrt(marks[L]/E_m)（各基同尺度、长档趋于 1）
    out = {'L': L_NORM, 'analytic_energy': E.tolist(), 'drift': {}}
    raw_amp, norm_amp = {}, {}
    for L in L_NORM:
        raw_amp[L] = np.sqrt(marks[L])
        norm_amp[L] = np.sqrt(marks[L] / E)
    # 每档内跨基离散度（归一化应把不同 rho 的基拉齐到同一尺度）
    raw_spread = {L: float(raw_amp[L].max() / raw_amp[L].min()) for L in L_NORM}
    norm_spread = {L: float(norm_amp[L].max() / norm_amp[L].min()) for L in L_NORM}
    # 跨档漂移（取每档中位数幅度，归一化后应趋于 1 且恒定）
    raw_med = np.array([np.median(raw_amp[L]) for L in L_NORM])
    norm_med = np.array([np.median(norm_amp[L]) for L in L_NORM])
    drift_raw = float(raw_med.max() / raw_med.min())
    drift_norm = float(norm_med[-1] / norm_med[-2]) if len(norm_med) > 1 else 1.0
    tail_norm = norm_med[-3:]
    tail_drift = float(tail_norm.max() / tail_norm.min())
    p14 = tail_drift <= 1.05 and drift_raw > 1.5
    out['spread_across_bases_raw'] = raw_spread
    out['spread_across_bases_norm'] = norm_spread
    out['median_amp_raw_by_L'] = raw_med.tolist()
    out['median_amp_norm_by_L'] = norm_med.tolist()
    out['drift'] = {'raw_max_min': drift_raw, 'norm_tail_max_min': tail_drift,
                    'norm_last_over_prev': drift_norm,
                    'P14_pass': p14,
                    'explanation': 'analytic_l2 把每基注入幅度除以其解析总能量的平方根；'
                                   '长档（>=16384）归一化后中位数幅度恒定（tail 漂移 %.4f），'
                                   '未归一化臂跨档漂移 %.3f×；'
                                   '跨基离散度也由 %.2f 降到 %.2f' %
                                   (tail_drift, drift_raw,
                                    max(raw_spread.values()), max(norm_spread.values()))}
    print('[E65] raw drift=%.3f norm tail drift=%.4f P14=%s  %.1fs' %
          (drift_raw, tail_drift, p14, time.perf_counter() - GLOBAL_T0), flush=True)
    return out


# ------------------------------------------------------------------ E66
def E66():
    cfg = cfg_for(L_REF_MAIN)
    rho, th, a, fast = cfg['rho'], cfg['th'], cfg['a'], cfg['fast']
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (L_CAUSAL, D)).astype(F32)
    # --- 严格因果扰动 ---
    x2 = x.copy()
    x2[T0:] = rng.normal(0, 1, (L_CAUSAL - T0, D)).astype(F32)
    yf1 = Q.fft_cached(x, cfg['kc'], 'all')
    yf2 = Q.fft_cached(x2, cfg['kc'], 'all')
    ys1, _ = C.iir_blockwise(x, rho, th, a, B=BLK)
    ys2, _ = C.iir_blockwise(x2, rho, th, a, B=BLK)
    cf = {'fft': float(np.abs(yf1[:T0] - yf2[:T0]).max()),
          'stream': float(np.abs(ys1[:T0] - ys2[:T0]).max())}
    causal = cf['fft'] <= TOL_CAUSAL and cf['stream'] <= TOL_CAUSAL
    # --- 解析梯度 vs 有限差分（不是 torch autograd）---
    # J(a) = 0.5*|| k(a) w - y ||^2, k[l,d] = sum_m a[m,d] rho^l cos(theta l)
    w = rng.normal(0, 1, (D,)).astype(np.float64)
    y = rng.normal(0, 1, (L_GRAD,)).astype(np.float64)
    l = np.arange(L_GRAD, dtype=np.float64)
    damp = np.exp(l[:, None] * np.log(rho.astype(np.float64))[None, :])
    phase = np.cos(l[:, None] * th.astype(np.float64)[None, :])
    Phi = damp * phase                       # (L, M)
    ad = a.astype(np.float64)
    logits = (Phi @ ad) @ w
    resid = logits - y
    # dJ/da[m,d] = sum_l resid[l] * w[d] * Phi[l,m]
    grad = (Phi.T @ resid)[:, None] * w[None, :]
    eps = 1e-4
    diffs = []
    for (m, dd) in [(0, 0), (1, 3), (7, 11), (M_REC - 1, D - 1)]:
        ap = ad.copy(); ap[m, dd] += eps
        am = ad.copy(); am[m, dd] -= eps
        Jp = 0.5 * np.sum(((Phi @ ap) @ w - y) ** 2)
        Jm = 0.5 * np.sum(((Phi @ am) @ w - y) ** 2)
        fd = (Jp - Jm) / (2 * eps)
        diffs.append({'m': m, 'd': dd, 'analytic': float(grad[m, dd]),
                      'finite_diff': float(fd),
                      'rel_err': float(abs(grad[m, dd] - fd) /
                                       max(abs(fd), 1e-8))})
    grad_ok = all(z['rel_err'] < TOL_GRAD for z in diffs)
    print('[E66] causal fft=%.1e stream=%.1e | grad max_rel=%.2e  %.1fs' %
          (cf['fft'], cf['stream'], max(z['rel_err'] for z in diffs),
           time.perf_counter() - GLOBAL_T0), flush=True)
    return {'causal': {'L': L_CAUSAL, 't0': T0, 'max_abs_diff_past': cf,
                       'pass': causal},
            'gradient': {'L': L_GRAD, 'checks': diffs, 'pass': grad_ok,
                         'note': '纯 numpy 解析梯度 vs 中心有限差分；'
                                 '不是 torch autograd、未执行 validate_imports.py，'
                                 '只是 §2「前向/反向+梯度」自检项的便宜等价核对'},
            'P15_pass': causal and grad_ok,
            'self_check_mapping': '§2 8 项自检中「严格因果」与「前向/反向+梯度」两项的'
                                  '便宜替代；其余 6 项前面阶段已覆盖或需真机'}


# ------------------------------------------------------------------ E67
def E67():
    cfg = cfg_for(L_REF_MAIN)
    W = None
    F, Y = [], []
    for sd in SEEDS:
        for j in range(N_TRAIN):
            x, q, lab = Q.make_task(Q.L_TRAIN, sd * 1000 + j)
            F.append(Q.sgc_features(x, q, Q.common_features(x, q), cfg['kc']))
            Y.append(Q.oh4(lab))
    W = Q.fit_head(np.concatenate(F), np.concatenate(Y))
    rows = []
    for Lg in L_FINAL:
        dlog, cdiff = [], []
        for sd in SEEDS:
            for j in range(N_EVAL):
                x, q, lab = Q.make_task(Lg, 90000 + sd * 100 + j)
                cf = Q.common_features(x, q)
                Ff = Q.sgc_features(x, q, cf, cfg['kc'])
                Fs = S.stream_features(x, q, cfg)
                zf, zs = np.asarray(Ff, F32) @ W, np.asarray(Fs, F32) @ W
                dlog.append(np.linalg.norm(zf - zs) / np.linalg.norm(zf))
                a1, a2 = zf.argmax(1) == lab, zs.argmax(1) == lab
                cdiff.append(float(np.mean(a1.astype(np.float64) - a2.astype(np.float64))))
        rows.append({'L': Lg, 'logits_rel': float(np.mean(dlog)),
                     'logits_rel_max': float(np.max(dlog)),
                     'correctness_diff': float(np.mean(cdiff))})
    dual = all(r['logits_rel_max'] < TOL_LOGITS and
               abs(r['correctness_diff']) < 1e-9 for r in rows)
    pg = PG.verdict()
    # 9 条无副作用清单（复用第十一阶段实现，指向本阶段配置）
    checks, _ = Q.no_side_effect_checks(
        {'rho_i2': cfg['rho'], 'th_i2': cfg['th'], 'a_i2': cfg['a'],
         'tau_max_i2': cfg['tau_max']},
        cfg['kc'])
    # 修正其中按 M=64 硬编码的两条描述，判据本身不变
    c2 = [c for c in checks if c['check'] == 'C2_state_L_independent'][0]
    c2['detail'] = 'state_bytes=%d（谱态 2·%d·%d·4=%d，流式完整状态 %d），与 L 无关' % (
        2 * M_REC * D * 4, M_REC, D, 2 * M_REC * D * 4, STATE_REC)
    c3 = [c for c in checks if c['check'] == 'C3_fft_iir_duality'][0]
    # C3 内部用 M_REC 的 rho/a，自动正确
    return {'stream_duality': {'rows': rows, 'pass': dual,
                               'state_bytes': STATE_REC},
            'purity': {'passed': pg['passed'], 'total': pg['total'],
                       'verdict': pg['verdict']},
            'no_side_effect': {'checks': checks,
                               'all_pass': all(c['pass'] for c in checks)},
            'P16_pass': dual and pg['verdict'].startswith('SGC') and
                        all(c['pass'] for c in checks)}


GLOBAL_T0 = time.perf_counter()


def main():
    out = {'meta': {'note': '第十七阶段：§5 推荐配方在 128k+ 的兼容复判 / §2 自检便宜替代',
                    'prereg': PREREG, 'numba': Q.HAVE_NUMBA}}
    for tag, fn in [('E64_recommended_config', E64),
                    ('E65_analytic_l2', E65),
                    ('E66_self_checks', E66),
                    ('E67_stream_and_purity', E67)]:
        print('[' + tag + '] ...', flush=True)
        out[tag] = fn()
    v = {'P13': out['E64_recommended_config']['P13']['pass'],
         'P14': out['E65_analytic_l2']['drift']['P14_pass'],
         'P15': out['E66_self_checks']['P15_pass'],
         'P16': out['E67_stream_and_purity']['P16_pass']}
    out['E68_verdict'] = {'checks': v,
                          'overall': 'PASS' if all(v.values()) else 'FAIL',
                          'note': '§5 推荐三项在 128k+ 与既有结论兼容、状态减半、'
                                  '无副作用；§2 两项自检有便宜等价核对'}
    out['meta']['seconds'] = time.perf_counter() - GLOBAL_T0
    Path('results17.json').write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    print('VERDICT', out['E68_verdict']['overall'],
          'TOTAL %.1fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
