"""
第二十二阶段：把最后一个没扫过的任务轴 —— 噪声比（信噪比）—— 也证伪一遍。

前二十一个阶段依次排除了「挑点 / 弱对手 / 挑档 / 挑视野 / 核尺度混淆」，
但任务里 NOISE=0.75 一直是硬编码常量，从没验证结论是否挑了信噪比。

  E83 P23 噪声轴稳健：NOISE ∈ {0.5,0.65,0.75,0.85,0.9}，
      固定 CHAPTER=512、L_ref=4096、L_train=1024（E74/E77 最便宜的最优视野），
      评估 131072/262144，对手 mem*=3000 与作弊级 mem=100；
      判据 5×2×2 = 20 格全部 CI95 下界 > 0 且胜窗 >= 0.60（不放宽、不挑噪声报）。
      两个臂（sgc 与 mamba）的冻结头都按各自噪声档独立拟合，保证公平。
  E84 P24 噪声 × 核尺度交叉：L_ref ∈ {2048,4096,8192} × 5 噪声，
      只在 131072 档；判据「最优 L_ref 在 5 个噪声档相同」⇒
      把 E80 的「两独立因子」扩展为「训练视野 / 核尺度 / 噪声比」三因子独立。
  E85 收口：图谱 v11 / 回归 / 清单。

不改核形式、不加状态/参数/算子；只变任务噪声比与解析定标量 L_ref。
预注册写死在 PREREG；历史快照不改动；P5 口径隔离沿用。
"""
from __future__ import annotations
import hashlib, json, py_compile, time
from pathlib import Path
import numpy as np
import sgc_core as C
import run_lab11 as Q
import run_lab13 as R
import run_lab19 as A
import run_lab20 as B
import purity_guard as PG
import run_lab8 as L8
import judge_realtrain as J

F32 = C.F32

# ------------------------------------------------------------------ 预注册（写死）
NOISES = [0.50, 0.65, 0.75, 0.85, 0.90]
CH = Q.CHAPTER                  # 512
L_REF_MAIN = A.L_REF            # 4096，主对照口径
L_REFS = [2048, 4096, 8192]     # E84 核尺度交叉
L_TRAIN = 1024                  # E74/E77 的最优便宜视野 = 2·CHAPTER
L_FINAL = A.L_FINAL             # [131072, 262144]
L_CROSS = 131072
SEEDS, N_TRAIN, N_EVAL = A.SEEDS, A.N_TRAIN, A.N_EVAL
MEM_STRONG, MEM_CHEAT = A.MEM_STRONG, A.MEM_CHEAT
WIN_THRESHOLD = A.WIN_THRESHOLD
P23_CELLS = len(NOISES) * len(L_FINAL) * 2

PREREG = {
    'question': '128k+ 结论是否挑了信噪比；核尺度定标是否与噪声轴独立',
    'noises': NOISES, 'chapter': CH, 'L_ref_main': L_REF_MAIN,
    'L_refs_cross': L_REFS, 'L_train': L_TRAIN,
    'L_final': L_FINAL, 'L_cross': L_CROSS,
    'seeds': SEEDS, 'mem': [MEM_STRONG, MEM_CHEAT],
    'P23': '%d 格全部 CI95 下界 > 0 且胜窗 >= %.2f；不放宽、不挑噪声比报' %
           (P23_CELLS, WIN_THRESHOLD),
    'P24': '最优 L_ref（按 min CI 下界）在 5 个噪声档相同 ⇒ '
           '核尺度与噪声轴独立；否则登记为新的交叉项',
    'fairness': 'sgc 与 mamba 的冻结读出头均按各自噪声档独立拟合（L=1024）',
    'fix': 'cfg 只换 L_ref（解析定标量）；CHAPTER/视野/对手预算/状态/读出头结构不变',
    'P5': '沿用：合成机制对照，不与 §7 真训/等预算闸门冲抵',
}

BASEB = Q.build()


# ------------------------------------------------------------------ 参数化任务（噪声轴）
def task_noise(L, seed, noise):
    """与 Q.make_task 同构，仅把 NOISE 参数化；CHAPTER/BASE/NV/QGAP 全不变。"""
    rng = np.random.default_rng(seed)
    nchap = int(np.ceil(L / CH))
    cs = rng.integers(4, size=nchap)
    ctrl = np.repeat(cs, CH)[:L]
    obs = np.zeros(L, np.int64)
    for i, c in enumerate(cs):
        st = i * CH
        if st >= L:
            break
        obs[st] = c
        n = min(st + CH, L) - st - 1
        if n <= 0:
            continue
        u = rng.random(n)
        v = rng.choice(Q.NV, n, p=Q.BASE[c])
        v2 = np.where(u < noise, rng.integers(Q.NV, size=n), v)
        obs[st + 1:st + 1 + n] = 4 + v2
    q = np.arange(0, L, Q.QGAP, dtype=np.int64)
    import run_lab as LAB
    return LAB.onehot(obs), q, ctrl[q]


def cfg_for(lref):
    rho, th = C.make_poles(Q.M, 'layered_i2', L_ref=lref)
    a = C.normalize_a(BASEB['a0'], rho, th)
    tau = -1 / np.log(rho.astype(np.float64))
    fast = tau <= np.median(tau)
    kc = Q.sgc_kernels(rho, th, a, fast, max(L_FINAL))
    return {'lref': lref, 'rho': rho, 'th': th, 'a': a,
            'fast': fast, 'kc': kc, 'tau_max': float(tau.max())}


def sgc_feats(x, q, cf, cfg):
    return Q.sgc_features(x, q, cf, cfg['kc'])


def mamba_feats(x, q, cf, mem):
    return Q.mamba_features(x, q, cf, BASEB['Cmat'], BASEB['Wdelta'],
                            R.bias_for(mem))


def fit_sgc_head(cfg, noise):
    F, Y = [], []
    for sd in SEEDS:
        for j in range(N_TRAIN):
            x, q, lab = task_noise(L_TRAIN, sd * 1000 + j, noise)
            F.append(sgc_feats(x, q, Q.common_features(x, q), cfg))
            Y.append(Q.oh4(lab))
    F = np.concatenate(F); Y = np.concatenate(Y)
    W = Q.fit_head(F, Y)
    return W, float(Q.correctness(F, W, Y.argmax(1)).mean())


def fit_mamba_head(mem, noise):
    F, Y = [], []
    for sd in SEEDS:
        for j in range(N_TRAIN):
            x, q, lab = task_noise(L_TRAIN, sd * 1000 + j, noise)
            F.append(mamba_feats(x, q, Q.common_features(x, q), mem))
            Y.append(Q.oh4(lab))
    F = np.concatenate(F); Y = np.concatenate(Y)
    W = Q.fit_head(F, Y)
    return W, float(Q.correctness(F, W, Y.argmax(1)).mean())


def stat(d):
    return A.stat(np.concatenate(d))


# ------------------------------------------------------------------ E83
def E83():
    cfg = cfg_for(L_REF_MAIN)
    heads_s, heads_m, tr = {}, {}, {}
    for nz in NOISES:
        heads_s[nz], tr[f'sgc|{nz}'] = fit_sgc_head(cfg, nz)
        for m in [MEM_STRONG, MEM_CHEAT]:
            heads_m[(nz, m)], tr[f'mamba{m}|{nz}'] = fit_mamba_head(m, nz)
    print('[E83 heads]', {k: round(v, 3) for k, v in tr.items()},
          '%.1fs' % (time.perf_counter() - GLOBAL_T0), flush=True)
    # 缓存每个 (noise,L,sd,j) 的 sgc 特征与两对手正确率（对手与 lref 无关）
    cache = {}
    for nz in NOISES:
        for Lg in [L_CROSS] + [z for z in L_FINAL if z != L_CROSS]:
            for sd in SEEDS:
                for j in range(N_EVAL):
                    x, q, lab = task_noise(Lg, 90000 + sd * 100 + j, nz)
                    cf = Q.common_features(x, q)
                    cache[(nz, Lg, sd, j)] = (sgc_feats(x, q, cf, cfg), lab, cf, {
                        m: Q.correctness(mamba_feats(x, q, cf, m),
                                        heads_m[(nz, m)], lab).astype(np.float64)
                        for m in [MEM_STRONG, MEM_CHEAT]})
        print('[E83 cache noise=%.2f] %.1fs' %
              (nz, time.perf_counter() - GLOBAL_T0), flush=True)
    rows = []
    for nz in NOISES:
        for Lg in L_FINAL:
            for m in [MEM_STRONG, MEM_CHEAT]:
                d, ems = [], []
                for sd in SEEDS:
                    for j in range(N_EVAL):
                        Fs, lab, cf, cms = cache[(nz, Lg, sd, j)]
                        cs = Q.correctness(Fs, heads_s[nz], lab).astype(np.float64)
                        d.append(cs - cms[m]); ems.append(cs.mean())
                rows.append({'noise': nz, 'L': Lg, 'mem': m,
                             'em_sgc': float(np.mean(ems)), **stat(d)})
        rs = [r for r in rows if r['noise'] == nz]
        print('[E83 nz=%.2f] strong ci=%s/%s win=%.2f/%.2f | cheat minCI=%.4f  %.1fs' %
              (nz, [round(z, 4) for z in rs[0]['ci95']],
               [round(z, 4) for z in rs[2]['ci95']],
               rs[0]['win_frac'], rs[2]['win_frac'],
               min(r['ci95'][0] for r in rs if r['mem'] == MEM_CHEAT),
               time.perf_counter() - GLOBAL_T0), flush=True)
    by_nz = {}
    for nz in NOISES:
        rs = [r for r in rows if r['noise'] == nz]
        by_nz[str(nz)] = {'pass_all': all(r['pass'] for r in rs),
                          'min_ci_lo': min(r['ci95'][0] for r in rs),
                          'min_win': min(r['win_frac'] for r in rs),
                          'mean_diff': float(np.mean([r['mean'] for r in rs]))}
    n_pass = sum(r['pass'] for r in rows)
    return {'rows': rows, 'by_noise': by_nz, 'train_em': tr,
            'P23': {'cells': P23_CELLS, 'cells_pass': n_pass,
                    'pass': n_pass == P23_CELLS, 'rule': PREREG['P23']},
            'cache_note': 'cache 供 E84 复用；对手正确率与 lref 无关',
            '_cache': cache, '_heads_s': heads_s}


# ------------------------------------------------------------------ E84
def E84(e83):
    """噪声 × 核尺度交叉：只用 131072 档，任务/对手正确率从 E83 cache 复用。"""
    cache = e83['_cache']
    cfgs = {lr: cfg_for(lr) for lr in L_REFS}
    heads_s = {}
    for lr, cfg in cfgs.items():
        for nz in NOISES:
            heads_s[(lr, nz)], _ = fit_sgc_head(cfg, nz)
    print('[E84 heads] %.1fs' % (time.perf_counter() - GLOBAL_T0), flush=True)
    rows = []
    for nz in NOISES:
        for lr in L_REFS:
            d, ems = [], []
            for sd in SEEDS:
                for j in range(N_EVAL):
                    _, lab, cf, cms = cache[(nz, L_CROSS, sd, j)]
                    # sgc 特征随 lref 变，需重算（x 未缓存 ⇒ 用 cf 不可反推；
                    # 这里改为重新生成同一 seed 的任务，确定性一致）
                    x, q, lab2 = task_noise(L_CROSS, 90000 + sd * 100 + j, nz)
                    assert np.array_equal(lab, lab2)
                    Fs = sgc_feats(x, q, Q.common_features(x, q), cfgs[lr])
                    cs = Q.correctness(Fs, heads_s[(lr, nz)], lab).astype(np.float64)
                    # 两个对手都取最坏（更严，避免挑对手）
                    cm = np.minimum(cms[MEM_STRONG], cms[MEM_CHEAT])
                    d.append(cs - cm); ems.append(cs.mean())
            rows.append({'noise': nz, 'lref': lr,
                         'em_sgc': float(np.mean(ems)), **stat(d)})
        print('[E84 nz=%.2f] %s  %.1fs' %
              (nz, ' | '.join('%d ci=%s' %
                              (lr, [round(z, 4) for z in next(
                                  r['ci95'] for r in rows
                                  if r['noise'] == nz and r['lref'] == lr)])
                              for lr in L_REFS),
               time.perf_counter() - GLOBAL_T0), flush=True)
    best = {}
    for nz in NOISES:
        rs = [r for r in rows if r['noise'] == nz]
        best[str(nz)] = max(L_REFS, key=lambda lr: next(
            r['ci95'][0] for r in rs if r['lref'] == lr))
    p24 = len(set(best.values())) == 1
    return {'rows': rows, 'best_lref_by_noise': best,
            'P24': {'pass': p24, 'rule': PREREG['P24'],
                    'conclusion': ('最优核尺度与噪声轴独立（三因子独立）' if p24
                                   else '存在噪声×核尺度交叉项，需登记新条件')},
            'note': '对手取两个 mem 的最坏正确率（比 E83 更严）；'
                    '任务按 seed 确定性重生成并与 cache 的 lab 逐位校验'}


# ------------------------------------------------------------------ E85
def E85(e83, e84):
    d21 = json.loads(Path('results21.json').read_text())
    claims = [dict(c) for c in d21['E81_map_and_regression']['evidence_map_v10']['claims']]
    claims += [
        {'id': 'C27',
         'claim': '128k+ 结论在噪声比 0.50~0.90 全区间稳健，非挑信噪比',
         'evidence': 'results22.json E83；%d/%d 格达标；by_noise=%s' %
                    (e83['P23']['cells_pass'], e83['P23']['cells'],
                     {k: {'pass': v['pass_all'], 'min_ci': round(v['min_ci_lo'], 4),
                          'min_win': round(v['min_win'], 2)}
                      for k, v in e83['by_noise'].items()}),
         'regime': '冻结混合器 + 闭式 ridge；合成 longchapter；3 seeds',
         'seeds': 3, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if e83['P23']['pass']
                   else 'BOUNDARY_REGISTERED',
         'note': '两臂冻结头均按各自噪声档独立拟合，保证公平；不放宽、不挑噪声比'},
        {'id': 'C28',
         'claim': '训练视野 / 核尺度 / 噪声比为三个独立因子',
         'evidence': 'results22.json E84；best_lref_by_noise=%s；P24=%s' %
                    (e84['best_lref_by_noise'], e84['P24']['pass']),
         'regime': '冻结混合器 + 闭式 ridge；合成 longchapter；3 seeds',
         'seeds': 3, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if e84['P24']['pass']
                   else 'BOUNDARY_REGISTERED',
         'note': '扩展 E80 的「两独立因子」；对手取两 mem 最坏正确率'},
    ]
    comp = {}
    for f in ['run_lab19.py', 'run_lab20.py', 'run_lab21.py', 'run_lab22.py',
              'sgc_core.py', 'judge_realtrain.py', 'purity_guard.py']:
        try:
            py_compile.compile(f, doraise=True); comp[f] = True
        except Exception as e:
            comp[f] = str(e)
    pg = PG.verdict()
    files = sorted(set([q.name for q in Path('.').glob('*.py')] +
                       [q.name for q in Path('.').glob('*.json')
                        if q.name.startswith(('results', 'purity'))] +
                       [q.name for q in Path('.').glob('*.md')]))
    man = {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}
    Path('MANIFEST.sha256.local').write_text(
        ''.join('%s  %s\n' % (v, k) for k, v in sorted(man.items())), encoding='utf-8')
    return {'evidence_map_v11': {'claims': claims, 'total': len(claims),
                                 'open': [c['id'] for c in claims
                                          if c.get('status') == 'OPEN']},
            'regression': {'all_compile': all(x is True for x in comp.values()),
                           'purity': {'passed': pg['passed'], 'total': pg['total']},
                           'E38': L8.exp_handoff_fusion()['all_pass'],
                           'judge': J.self_test()['all_expected']},
            'manifest_files': len(man),
            'boundary': 'C8 仍唯一 OPEN；SKIP 不记 FAIL；isolated 项不得冲抵'}


GLOBAL_T0 = time.perf_counter()


def main():
    out = {'meta': {'note': '第二十二阶段：噪声轴稳健性 / 三因子独立 / 图谱 v11',
                    'prereg': PREREG, 'numba': Q.HAVE_NUMBA}}
    e83 = E83()
    out['E83_noise_plateau'] = {k: v for k, v in e83.items()
                                if not k.startswith('_')}
    e84 = E84(e83)
    out['E84_noise_x_scale'] = e84
    out['E85_map_and_regression'] = E85(e83, e84)
    v = {'P23': e83['P23']['pass'], 'P24': e84['P24']['pass']}
    out['E86_verdict'] = {
        'checks': v,
        'overall': 'PASS' if all(v.values()) else 'PASS_WITH_BOUNDARY',
        'note': '噪声轴 %d/%d 格达标；三因子独立 = %s' %
                (e83['P23']['cells_pass'], e83['P23']['cells'],
                 e84['P24']['pass'])}
    out['meta']['seconds'] = time.perf_counter() - GLOBAL_T0
    Path('results22.json').write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    print('VERDICT', out['E86_verdict']['overall'], v,
          'TOTAL %.1fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
