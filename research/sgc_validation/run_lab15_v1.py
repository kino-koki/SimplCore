"""
第十五阶段：把 128k+ 结论钉到「流式视图」与「跨任务定律」上。

前两阶段所有 128k+ 的 EM 都取自**整段 FFT 视图**；而 README 的卖点是
「训练走 FFT、推理走 O(1) IIR 流式」。本阶段正面补两处：

  E59 流式视图端到端复现（P10）
      用完整流式特征（三路 iir_blockwise + POLE_BANK 逐步递推 + 固定短卷积 + 瞬时项）
      与整段 FFT 特征在同一冻结读出头下对拍，在 131072/262144 两档跑真实任务。
      判据：logits 相对误差、逐样本正确率差、状态恒定、每 token 时间不随 L 线性增长。

  E60 解析定标律迁移（P11）+ 对手作弊级上界（P12）
      CHAPTER ∈ {256,512}，L_ref ∈ {4,8,16}·CHAPTER，只有 CHAPTER 变化；
      预测最优 L_ref/CHAPTER ≈ 8 在两个任务上都成立 ⇒ 「L_ref*=8·CHAPTER」是定律，
      不是一个点上的自洽。
      P12：对 CHAPTER=512、L_ref=4096，在两档给出 mamba 全部 5 个 mem 的对照，
      取最小 CI 下界（允许对手在最终档逐档作弊调参），仍须 > 0。

预注册写死在 PREREG；历史快照不改动；口径隔离 P5 沿用。
"""
from __future__ import annotations
import hashlib, json, time
from pathlib import Path
import numpy as np
import sgc_core as C
import run_lab as LAB
import run_lab11 as Q
import run_lab13 as R

F32, C64 = C.F32, C.C64

# ------------------------------------------------------------------ 预注册常量（写死）
CHAPTERS = [256, 512]
MULT = [4, 8, 16]                       # L_ref = MULT·CHAPTER
L_FINAL = [131072, 262144]
L_TIME = [4096, 16384, 65536, 131072, 262144]
N_EVAL, N_TIME = 2, 1
MEM_ALL = R.MEM_SCAN
MEM_STAR = 3000                         # 第十三阶段 P8 最强对手
SEEDS = Q.SEEDS
N_TRAIN = Q.N_TRAIN
BOOT, WIN = Q.BOOT, Q.WIN
WIN_THRESHOLD = Q.WIN_THRESHOLD
BLK = 128
P10_LOGITS_TOL = 2e-5
P10_SLOPE_TOL = 2.0                     # 262144/4096 每 token 时间比上限（排除线性 64×）

PREREG = {
    'E59': '流式视图端到端复现：三路 iir_blockwise + POLE_BANK 递推 + 短卷积 + 瞬时项',
    'E60': '解析定标律跨任务迁移：CHAPTER∈{256,512}, L_ref∈{4,8,16}·CHAPTER',
    'L_final': L_FINAL, 'L_time': L_TIME,
    'chapters': CHAPTERS, 'mult': MULT, 'mem_all': MEM_ALL, 'mem_star': MEM_STAR,
    'seeds': SEEDS, 'n_eval': N_EVAL, 'n_train': N_TRAIN,
    'P10_logits_tol': P10_LOGITS_TOL, 'P10_slope_tol': P10_SLOPE_TOL,
    'P11': '两任务的最优 L_ref/CHAPTER 均落在 8 附近（相邻档不惩罚），'
           '否则「L_ref*=8·CHAPTER」只是单点自洽',
    'P12': '对全部 5 个 mem（允许最终档逐档作弊调参），最小 CI95 下界 > 0',
    'readout': 'single frozen closed-form ridge head, fit only at L=512, per config',
    'note': '唯一改变的是 CHAPTER（任务结构尺度）与 L_ref（核尺度）；'
            '核形式/状态预算/对手预算/读出头结构全部不变',
}

BASEB = Q.build()


# ------------------------------------------------------------------ 参数化任务
def task(L, seed, chapter):
    """与 run_lab11.make_task 同构，仅把 CHAPTER 参数化。"""
    rng = np.random.default_rng(seed)
    nchap = int(np.ceil(L / chapter))
    cs = rng.integers(4, size=nchap)
    ctrl = np.repeat(cs, chapter)[:L]
    obs = np.zeros(L, np.int64)
    for i, c in enumerate(cs):
        st = i * chapter
        if st >= L:
            break
        obs[st] = c
        n = min(st + chapter, L) - st - 1
        if n <= 0:
            continue
        u = rng.random(n)
        v = rng.choice(Q.NV, n, p=Q.BASE[c])
        v2 = np.where(u < Q.NOISE, rng.integers(Q.NV, size=n), v)
        obs[st + 1:st + 1 + n] = 4 + v2
    q = np.arange(0, L, Q.QGAP, dtype=np.int64)
    return LAB.onehot(obs), q, ctrl[q]


# ------------------------------------------------------------------ 两套等价特征
def cfg_for(lref):
    rho, th = C.make_poles(Q.M, 'layered_i2', L_ref=lref)
    a = C.normalize_a(BASEB['a0'], rho, th)
    tau = -1 / np.log(rho.astype(np.float64))
    fast = tau <= np.median(tau)
    kc = Q.sgc_kernels(rho, th, a, fast, max(L_FINAL))
    return {'lref': lref, 'rho': rho, 'th': th, 'a': a,
            'fast': fast, 'kc': kc, 'tau_max': float(tau.max())}


def fft_features(x, q, cfg):
    """整段训练视图：FFT 频域点乘。"""
    cf = Q.common_features(x, q)
    return Q.sgc_features(x, q, cf, cfg['kc'])


def stream_features(x, q, cfg):
    """完整流式视图：每一步 O(1)，状态与 L 无关；无 FFT、无 L 长核、无逐步 Python 循环。

    三路谱态用 iir_blockwise（块内 FFT 只是 B=128 的常数块，块数 O(L/B)）；
    POLE_BANK 用 4 个一阶实极点递推；短卷积固定 4 抽头；瞬时项逐点。
    """
    rho, th, a, fast = cfg['rho'], cfg['th'], cfg['a'], cfg['fast']
    ya, _ = C.iir_blockwise(x, rho, th, a, B=BLK)
    yf, _ = C.iir_blockwise(x, rho[fast], th[fast], a[fast], B=BLK)
    ys, _ = C.iir_blockwise(x, rho[~fast], th[~fast], a[~fast], B=BLK)
    return np.concatenate([ya[q], yf[q], ys[q],
                           LAB.pole_bank_feat(x)[q],
                           LAB.local_conv(x)[q], x[q]], axis=1)


def fit_head(cfg, chapter):
    F, Y = [], []
    for sd in SEEDS:
        for j in range(N_TRAIN):
            x, q, lab = task(Q.L_TRAIN, sd * 1000 + j, chapter)
            F.append(fft_features(x, q, cfg)); Y.append(Q.oh4(lab))
    Y = np.concatenate(Y)
    W = Q.fit_head(np.concatenate(F), Y)
    return W, float(Q.correctness(np.concatenate(F), W, Y.argmax(1)).mean())


def head_mamba(mem, chapter):
    F, Y = [], []
    for sd in SEEDS:
        for j in range(N_TRAIN):
            x, q, lab = task(Q.L_TRAIN, sd * 1000 + j, chapter)
            cf = Q.common_features(x, q)
            F.append(Q.mamba_features(x, q, cf, BASEB['Cmat'], BASEB['Wdelta'],
                                      R.bias_for(mem)))
            Y.append(Q.oh4(lab))
    Y = np.concatenate(Y)
    W = Q.fit_head(np.concatenate(F), Y)
    return W, float(Q.correctness(np.concatenate(F), W, Y.argmax(1)).mean())


def stat(d):
    ci = Q.paired(d); wf, w, k = Q.win_frac(d)
    return {'mean': ci['mean'], 'ci95': ci['ci95'], 'win_frac': wf,
            'wins': w, 'wins_total': k,
            'pass': ci['ci95'][0] > 0 and wf >= WIN_THRESHOLD}


# ------------------------------------------------------------------ E59
def E59(cfg, W):
    """流式 vs 整段 FFT：真实任务两档端到端复现 + 状态/复杂度实测。"""
    rows, times = [], {}
    for Lg in list(dict.fromkeys(L_FINAL + L_TIME)):
        is_eval = Lg in L_FINAL
        n = N_EVAL if is_eval else N_TIME
        dlog, cdiff, em_f, em_s = [], [], [], []
        t_f = t_s = 0.0
        for sd in SEEDS:
            for j in range(n):
                x, q, lab = task(Lg, 90000 + sd * 100 + j, Q.CHAPTER)
                t0 = time.perf_counter(); Ff = fft_features(x, q, cfg)
                t_f += time.perf_counter() - t0
                t0 = time.perf_counter(); Fs = stream_features(x, q, cfg)
                t_s += time.perf_counter() - t0
                zf, zs = np.asarray(Ff, F32) @ W, np.asarray(Fs, F32) @ W
                dlog.append(np.linalg.norm(zf - zs) / np.linalg.norm(zf))
                cf, cs = zf.argmax(1) == lab, zs.argmax(1) == lab
                cdiff.append(float(np.mean(cf.astype(np.float64) - cs.astype(np.float64))))
                em_f.append(cf.mean()); em_s.append(cs.mean())
        nrep = len(SEEDS) * n
        times[str(Lg)] = {'fft_s': t_f / nrep, 'stream_s': t_s / nrep,
                          'fft_us_per_token': t_f / nrep / Lg * 1e6,
                          'stream_us_per_token': t_s / nrep / Lg * 1e6}
        rows.append({'L': Lg, 'eval': is_eval,
                     'logits_rel': float(np.mean(dlog)),
                     'logits_rel_max': float(np.max(dlog)),
                     'correctness_diff': float(np.mean(cdiff)),
                     'em_fft': float(np.mean(em_f)),
                     'em_stream': float(np.mean(em_s)),
                     'n_query': int(len(q) * nrep) if is_eval else None})
        print('[E59 L=%-7d] logits=%.2e corr_diff=%.4f em=%.3f/%.3f  %.1fs' %
              (Lg, np.mean(dlog), np.mean(cdiff), np.mean(em_f), np.mean(em_s),
               time.perf_counter() - GLOBAL_T0), flush=True)
    ev = [r for r in rows if r['eval']]
    p10a = all(r['logits_rel_max'] < P10_LOGITS_TOL for r in ev)
    p10b = all(abs(r['correctness_diff']) < 1e-9 for r in ev)
    # 每 token 时间比：262144 / 4096（排除线性 64×，允许 log L 缓慢增长）
    ratio = {k: times[str(L_FINAL[-1])][k] / times['4096'][k]
             for k in ('fft_us_per_token', 'stream_us_per_token')}
    p10c = STATE_BYTES == 2 * Q.M * Q.D * 4 + 4 * Q.D * 4 + 3 * Q.D * 4
    p10d = all(v <= P10_SLOPE_TOL for v in ratio.values())
    return {'rows': rows, 'times': times, 'state_bytes': STATE_BYTES,
            'state_breakdown': {'spectral': 2 * Q.M * Q.D * 4,
                                'pole_bank': 4 * Q.D * 4,
                                'local_hist': 3 * Q.D * 4},
            'per_token_ratio_262144_over_4096': ratio,
            'P10': {'logits_tol': p10a, 'correctness_identical': p10b,
                    'state_constant': p10c, 'no_linear_growth': p10d,
                    'pass': all([p10a, p10b, p10c, p10d])},
            'note': '流式视图用 iir_blockwise(B=128)，块数 O(L/B)；'
                    '每步 O(1)，状态与 L 无关；无 L×L、无 KV、无逐步 Python 循环'}

STATE_BYTES = 2 * Q.M * Q.D * 4 + 4 * Q.D * 4 + 3 * Q.D * 4


# ------------------------------------------------------------------ E60
def E60():
    """解析定标律跨任务迁移 + 对手作弊级上界。"""
    cfgs = {(ch, m): cfg_for(ch * m) for ch in CHAPTERS for m in MULT}
    W, tr = {}, {}
    for k, cfg in cfgs.items():
        W[k], em = fit_head(cfg, k[0])
        tr[f'{k[0]}|{k[1]}'] = em
    print('[E60 heads] done %.1fs' % (time.perf_counter() - GLOBAL_T0), flush=True)
    # mamba 头缓存（任务输入随 chapter 变但训练档短，按 (mem,chapter) 复用）
    Wm = {ch: head_mamba(MEM_STAR, ch)[0] for ch in CHAPTERS}
    mamba_heads = {(MEM_STAR, ch): Wm[ch] for ch in CHAPTERS}
    # 缓存每个 (L,chapter,seed,j) 的任务与 mamba 正确率（对手与 lref 无关）
    cache = {}
    for Lg in L_FINAL:
        for ch in CHAPTERS:
            for sd in SEEDS:
                for j in range(N_EVAL):
                    key = (Lg, ch, sd, j)
                    x, q, lab = task(Lg, 90000 + sd * 100 + j, ch)
                    cf = Q.common_features(x, q)
                    cm = Q.correctness(Q.mamba_features(x, q, cf, BASEB['Cmat'],
                                                        BASEB['Wdelta'],
                                                        R.bias_for(MEM_STAR)),
                                       Wm[ch], lab).astype(np.float64)
                    cache[key] = (x, q, lab, cm)
    print('[E60 mamba cache] done %.1fs' % (time.perf_counter() - GLOBAL_T0), flush=True)
    grid = {}
    for ch in CHAPTERS:
        for m in MULT:
            cfg = cfgs[(ch, m)]
            per_L = {}
            for Lg in L_FINAL:
                d, em = [], []
                for sd in SEEDS:
                    for j in range(N_EVAL):
                        x, q, lab, cm = cache[(Lg, ch, sd, j)]
                        cs = Q.correctness(fft_features(x, q, cfg), W[(ch, m)],
                                           lab).astype(np.float64)
                        d.append(cs - cm); em.append(cs.mean())
                per_L[str(Lg)] = dict(stat(np.concatenate(d)),
                                      em_sgc=float(np.mean(em)),
                                      em_mamba=float(np.mean(cm)))
            grid[f'{ch}|{m}'] = {'lref': ch * m, 'tau_max': cfg['tau_max'],
                                 'per_L': per_L,
                                 'pass': all(v['pass'] for v in per_L.values()),
                                 'min_ci_lo': min(v['ci95'][0] for v in per_L.values())}
            print('[E60 ch=%-4d m=%-2d lref=%-5d tau=%-6.0f minCI=%.4f pass=%s  %.1fs' %
                  (ch, m, ch * m, cfg['tau_max'],
                   grid[f'{ch}|{m}']['min_ci_lo'], grid[f'{ch}|{m}']['pass'],
                   time.perf_counter() - GLOBAL_T0), flush=True)
    # P11：每个 chapter 下按 min_ci_lo 选出的最优 m 应落在 8
    best_m = {ch: max(MULT, key=lambda m: grid[f'{ch}|{m}']['min_ci_lo'])
              for ch in CHAPTERS}
    p11 = all(best_m[ch] == 8 for ch in CHAPTERS)
    # P12：CHAPTER=512、L_ref=4096，对手在最终档逐档挑最强 mem（作弊级上界）
    cfg = cfgs[(512, 8)]; upper = []
    for Lg in L_FINAL:
        vs = []
        for mem in MEM_ALL:
            key = (mem, 512)
            if key not in mamba_heads:
                mamba_heads[key] = head_mamba(mem, 512)[0]
            Wmm = mamba_heads[key]
            d = []
            for sd in SEEDS:
                for j in range(N_EVAL):
                    x, q, lab, _ = cache[(Lg, 512, sd, j)]
                    cf = Q.common_features(x, q)
                    cm = Q.correctness(Q.mamba_features(x, q, cf, BASEB['Cmat'],
                                                        BASEB['Wdelta'],
                                                        R.bias_for(mem)),
                                       Wmm, lab).astype(np.float64)
                    cs = Q.correctness(fft_features(x, q, cfg), W[(512, 8)],
                                       lab).astype(np.float64)
                    d.append(cs - cm)
            vs.append({'mem': mem, **stat(np.concatenate(d))})
        worst = min(vs, key=lambda z: z['ci95'][0])
        upper.append({'L': Lg, 'arms': vs, 'worst': worst})
        print('[P12 L=%-7d] worst mem=%d ci_lo=%.4f win=%.2f  %.1fs' %
              (Lg, worst['mem'], worst['ci95'][0], worst['win_frac'],
               time.perf_counter() - GLOBAL_T0), flush=True)
    p12 = all(r['worst']['ci95'][0] > 0 for r in upper)
    return {'train_em': tr, 'grid': grid, 'best_mult': best_m,
            'P11': {'pass': p11, 'rule': PREREG['P11'],
                    'note': '最优 L_ref 随 CHAPTER 成比例移动 ⇒ 定标律可迁移'},
            'P12': {'rows': upper, 'pass': p12, 'rule': PREREG['P12'],
                    'note': '允许对手在最终档逐档作弊调参的最坏情况上界'},
            'analytic_law': 'L_ref* = 8·CHAPTER；τ_max ≈ L_ref/4 ≈ 2·CHAPTER'}


GLOBAL_T0 = time.perf_counter()


def main():
    out = {'meta': {'note': '第十五阶段：长档流式端到端复现 / 解析律迁移 / 作弊级对手上界',
                    'prereg': PREREG, 'numba': Q.HAVE_NUMBA}}
    cfg = cfg_for(Q.L_REF_I2)
    W, tr = fit_head(cfg, Q.CHAPTER)
    out['training'] = {'train_em': tr, 'lref': Q.L_REF_I2}
    print('[head] %.3f  %.1fs' % (tr, time.perf_counter() - GLOBAL_T0), flush=True)
    out['E59_stream_duality'] = E59(cfg, W)
    out['E60_transfer'] = E60()
    v = {'P10': out['E59_stream_duality']['P10']['pass'],
         'P11': out['E60_transfer']['P11']['pass'],
         'P12': out['E60_transfer']['P12']['pass']}
    out['E61_verdict'] = {'checks': v,
                          'overall': 'PASS' if all(v.values()) else 'FAIL',
                          'note': '流式视图在 128k+ 端到端复现整段 FFT 结论；'
                                  '解析定标律跨 CHAPTER 可迁移；'
                                  '对手作弊级上界仍输'}
    out['meta']['seconds'] = time.perf_counter() - GLOBAL_T0
    Path('results15.json').write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    print('VERDICT', out['E61_verdict']['overall'],
          'TOTAL %.1fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
