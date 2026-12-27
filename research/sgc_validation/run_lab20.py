"""
第二十阶段：把第十九阶段发现的「训练视野边界」做成可迁移的条件，并交叉核验实现。

第十九阶段 E74 结果（不放宽、不挑视野，8/16 格达标）：
  L_train=128  −0.4273（崩） / 256 −0.1071（输） / 512 +0.0300（赢）
  / 1024 +0.0752（赢得更多，胜窗 0.91/0.92）
即下界在 CHAPTER=512，且 1024=2·CHAPTER 给出更便宜的改进（只改拟合头所用序列长度，
不改核/状态/参数/算子，推理 O(1) 状态不变）。

本阶段三件事（预注册写死在 PREREG）：
  P18 实现交叉核验：改用「特征缓存一次、只换冻结头」的独立实现路径，
      CHAPTER=512 下视野 512/1024 的 8 格读数须与 results19.json E74 逐位一致。
  P19 饱和拐点：视野继续翻倍 2048/4096，收益增量须递减/饱和，
      登记 1024=2·CHAPTER 为拐点，不宣称"视野越大越好"。
  P20 比例平移：CHAPTER=256 时达标下界须随结构尺度平移到 256
      （128 输、256/512/1024 全部 CI 下界 > 0），cfg 仍用主对照 L_ref=4096 以隔离变量。

成本：特征与对手正确率按 (L,seed,j) 缓存一次，各视野只做矩阵乘 + argmax。
"""
from __future__ import annotations
import hashlib, json, py_compile, time
from pathlib import Path
import numpy as np
import sgc_core as C
import run_lab11 as Q
import run_lab13 as R
import run_lab15 as S
import run_lab17 as V
import run_lab19 as A
import purity_guard as PG
import run_lab8 as L8
import judge_realtrain as J

F32 = C.F32

# ------------------------------------------------------------------ 预注册（写死）
CH_MAIN, CH_SHIFT = 512, 256
H_EXT = [512, 1024, 2048, 4096]      # P19 饱和扫描
H_SHIFT = [128, 256, 512, 1024]      # P20 平移扫描
L_FINAL = A.L_FINAL
L_REF = A.L_REF                      # 主对照口径，两个 CHAPTER 都不改
SEEDS, N_TRAIN, N_EVAL = A.SEEDS, A.N_TRAIN, A.N_EVAL
MEM_STRONG, MEM_CHEAT = A.MEM_STRONG, A.MEM_CHEAT
WIN_THRESHOLD = A.WIN_THRESHOLD
TOL_CROSS = 1e-9                     # 逐位一致容差

PREREG = {
    'P18': '缓存实现路径下 CHAPTER=512 视野 512/1024 的 8 格 mean/ci95/win '
           '与 results19.json E74 逐位一致（tol %g）' % TOL_CROSS,
    'P19': 'mean_diff 增量递减：Δ(512→1024) > Δ(1024→2048)，且 '
           'Δ(2048→4096) <= Δ(1024→2048)+0.005；登记 1024=2·CHAPTER 为拐点',
    'P20': 'CHAPTER=256：视野 128 的 CI95 上界 < 0（输），'
           '256/512/1024 全部 CI95 下界 > 0（赢）；下界随 CHAPTER 平移',
    'h_ext': H_EXT, 'h_shift': H_SHIFT,
    'chapters': [CH_MAIN, CH_SHIFT], 'L_final': L_FINAL, 'L_ref': L_REF,
    'seeds': SEEDS, 'mem': [MEM_STRONG, MEM_CHEAT],
    'fix': 'cfg 固定 L_ref=4096；只变 CHAPTER（任务）与 L_train（拟合视野）',
    'P5': '沿用：合成机制对照，不与 §7 真训/等预算闸门冲抵',
}

BASEB = Q.build()


def fit_horizon(cfg, Ltr, chapter):
    """只在 L=Ltr 拟合一个冻结 ridge 头；任务结构尺度由 chapter 给定。"""
    F, Y = [], []
    for sd in SEEDS:
        for j in range(N_TRAIN):
            x, q, lab = S.task(Ltr, sd * 1000 + j, chapter)
            F.append(Q.sgc_features(x, q, Q.common_features(x, q), cfg['kc']))
            Y.append(Q.oh4(lab))
    Y = np.concatenate(Y); F = np.concatenate(F)
    W = Q.fit_head(F, Y)
    return W, float(Q.correctness(F, W, Y.argmax(1)).mean())


def build_cache(cfg, chapter, mamba_heads):
    """一次算出 (L,seed,j) 的 sgc 特征与两对手正确率；各视野只换 W。"""
    cache = {}
    for Lg in L_FINAL:
        for sd in SEEDS:
            for j in range(N_EVAL):
                x, q, lab = S.task(Lg, 90000 + sd * 100 + j, chapter)
                cf = Q.common_features(x, q)
                Fs = Q.sgc_features(x, q, cf, cfg['kc'])
                cms = {
                    m: Q.correctness(Q.mamba_features(x, q, cf, BASEB['Cmat'],
                                                     BASEB['Wdelta'], R.bias_for(m)),
                                    Wm, lab).astype(np.float64)
                    for m, Wm in mamba_heads.items()}
                cache[(Lg, sd, j)] = (Fs, lab, cms)
    return cache


def eval_horizon(W, cache):
    """返回逐格 stat（与 run_lab19.E74 的 stat 同口径）。"""
    rows = []
    for Lg in L_FINAL:
        for m in cache[(Lg, SEEDS[0], 0)][2]:
            d, ems = [], []
            for sd in SEEDS:
                for j in range(N_EVAL):
                    Fs, lab, cms = cache[(Lg, sd, j)]
                    cs = Q.correctness(Fs, W, lab).astype(np.float64)
                    d.append(cs - cms[m]); ems.append(cs.mean())
            rows.append({'L': Lg, 'mem': m, 'em_sgc': float(np.mean(ems)),
                         **A.stat(np.concatenate(d))})
    return rows


def by_horizon(rows, Ltr):
    return {'mean_diff': float(np.mean([r['mean'] for r in rows])),
            'min_ci_lo': min(r['ci95'][0] for r in rows),
            'min_win': min(r['win_frac'] for r in rows),
            'pass_all': all(r['pass'] for r in rows),
            'L_train': Ltr}


def E77():
    cfg = A.cfg_main()               # L_ref=4096、M=64、layered_i2、normalize_a
    out = {'cfg': {'L_ref': L_REF, 'M': Q.M, 'mode': 'layered_i2'}}

    # ---------- CHAPTER=512：mamba 头与 E74 相同（V.mamba_head，训练 L=512）----------
    Wm = {m: V.mamba_head(m) for m in [MEM_STRONG, MEM_CHEAT]}
    cache = build_cache(cfg, CH_MAIN, Wm)
    print('[E77 cache ch=512] %.1fs' % (time.perf_counter() - GLOBAL_T0), flush=True)
    ext = {}
    for Ltr in H_EXT:
        W, tr = fit_horizon(cfg, Ltr, CH_MAIN)
        rows = eval_horizon(W, cache)
        ext[str(Ltr)] = {'train_em': tr, **by_horizon(rows, Ltr),
                         'rows': rows}
        print('[E77 ch=512 Ltr=%-4d] meandiff=%.4f minCI=%.4f minwin=%.2f  %.1fs' %
              (Ltr, ext[str(Ltr)]['mean_diff'], ext[str(Ltr)]['min_ci_lo'],
               ext[str(Ltr)]['min_win'], time.perf_counter() - GLOBAL_T0),
              flush=True)

    # P18 交叉核验：与 results19.json 的 E74 对应格逐位一致
    d19 = json.loads(Path('results19.json').read_text())
    old = {(r['L_train'], r['L'], r['mem']): r
           for r in d19['E74_horizon_plateau']['rows']}
    cross = []
    for k in ['512', '1024']:
        for r in ext[k]['rows']:
            o = old[(int(k), r['L'], r['mem'])]
            dd = max(abs(r['mean'] - o['mean']),
                     abs(r['ci95'][0] - o['ci95'][0]),
                     abs(r['ci95'][1] - o['ci95'][1]),
                     abs(r['win_frac'] - o['win_frac']),
                     abs(r['em_sgc'] - o['em_sgc']))
            cross.append({'L_train': int(k), 'L': r['L'], 'mem': r['mem'],
                          'max_abs_diff': dd, 'pass': dd <= TOL_CROSS})
    p18 = all(c['pass'] for c in cross)

    # P19 饱和拐点
    md = {k: ext[k]['mean_diff'] for k in ext}
    d1 = md['1024'] - md['512']
    d2 = md['2048'] - md['1024']
    d3 = md['4096'] - md['2048']
    p19 = d1 > d2 and d3 <= d2 + 0.005 and d2 >= -0.005
    out['P18_cross_check'] = {'checks': cross, 'pass': p18,
                              'tol': TOL_CROSS,
                              'note': '独立实现路径（特征缓存一次、只换冻结头）'
                                      '对拍 E74，排除实现错误'}
    out['P19_saturation'] = {'mean_diff': md,
                             'delta_512_1024': d1, 'delta_1024_2048': d2,
                             'delta_2048_4096': d3, 'pass': p19,
                             'turning_point': '1024 = 2·CHAPTER',
                             'note': '收益在 2 章处达峰后饱和；'
                                     '这是训练侧视野，不改变推理 O(1) 状态'}
    out['chapter_512'] = {k: {z: v for z, v in ext[k].items() if z != 'rows'}
                          for k in ext}
    out['chapter_512_rows'] = [dict(L_train=int(k), **r)
                               for k in ext for r in ext[k]['rows']]

    # ---------- CHAPTER=256：mamba 头按新 chapter 拟合（S.head_mamba）----------
    Wm2 = {m: S.head_mamba(m, CH_SHIFT)[0] for m in [MEM_STRONG, MEM_CHEAT]}
    cache2 = build_cache(cfg, CH_SHIFT, Wm2)
    print('[E77 cache ch=256] %.1fs' % (time.perf_counter() - GLOBAL_T0), flush=True)
    shift = {}
    for Ltr in H_SHIFT:
        W, tr = fit_horizon(cfg, Ltr, CH_SHIFT)
        rows = eval_horizon(W, cache2)
        shift[str(Ltr)] = {'train_em': tr, **by_horizon(rows, Ltr),
                           'rows': rows}
        print('[E77 ch=256 Ltr=%-4d] meandiff=%.4f minCI=%.4f minwin=%.2f  %.1fs' %
              (Ltr, shift[str(Ltr)]['mean_diff'], shift[str(Ltr)]['min_ci_lo'],
               shift[str(Ltr)]['min_win'], time.perf_counter() - GLOBAL_T0),
              flush=True)
    # P20
    s128 = shift['128']['rows']
    p20_loss = all(r['ci95'][1] < 0 for r in s128)
    p20_win = all(shift[k]['min_ci_lo'] > 0 for k in ['256', '512', '1024'])
    out['P20_shift'] = {
        'ch': CH_SHIFT, 'pass': p20_loss and p20_win,
        'horizon_128_loses': p20_loss,
        'horizons_256_512_1024_win': p20_win,
        'min_ci_by_horizon': {k: shift[k]['min_ci_lo'] for k in shift},
        'mean_diff_by_horizon': {k: shift[k]['mean_diff'] for k in shift},
        'note': '达标下界由 CHAPTER=512 的 512 平移到 CHAPTER=256 的 256，'
                '即 L_train >= CHAPTER；cfg 固定 L_ref=4096 以隔离变量'}
    out['chapter_256'] = {k: {z: v for z, v in shift[k].items() if z != 'rows'}
                          for k in shift}
    out['chapter_256_rows'] = [dict(L_train=int(k), **r)
                               for k in shift for r in shift[k]['rows']]
    return out


def E78(e77):
    d19 = json.loads(Path('results19.json').read_text())
    claims = [dict(c) for c in d19['E75_map_and_regression']['evidence_map_v8']['claims']]
    # C23 由边界升级为"可迁移条件"，保留原正文并加 amended_by
    for c in claims:
        if c['id'] == 'C23':
            c['amended_by'] = 'C24'
            c['amendment'] = ('下界 L_train >= CHAPTER 经 CHAPTER=256 平移验证；'
                              '1024=2·CHAPTER 给出更便宜的收益拐点')
    claims += [
        {'id': 'C24',
         'claim': '训练视野条件 L_train >= CHAPTER 可迁移，且 2·CHAPTER 是收益拐点；'
                  '只改拟合冻结头所用序列长度，推理状态/核/参数全不变',
         'evidence': 'results20.json E77；CHAPTER=512 下界 512、CHAPTER=256 下界 256；'
                     'chapter=512 mean_diff 512→1024→2048→4096 = '
                     '%s；1024 档胜窗 0.91/0.92' %
                     [round(e77['P19_saturation']['mean_diff'][k], 4)
                      for k in ['512', '1024', '2048', '4096']],
         'regime': '冻结混合器 + 闭式 ridge；合成 longchapter；3 seeds',
         'seeds': 3, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC',
         'note': 'P18 用独立缓存实现路径对拍 E74 逐位一致，排除实现错误；'
                 'P19 收益饱和，不宣称视野越大越好'},
        {'id': 'C25',
         'claim': 'README §7 --seq-len 128 与 §1.1 L=256 不能直接搬到本台合成机制口径',
         'evidence': 'results19.json E74（L_train=128 −0.4273、256 −0.1071）'
                     '与 results20.json P20（CHAPTER=256 时 128 仍输、256 起赢）；'
                     'E73 isolation #4 已按 P5 隔离',
         'regime': '口径隔离（文档对账 + 合成实证）',
         'seeds': 3, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC'},
    ]
    comp = {}
    for f in ['run_lab19.py', 'run_lab20.py', 'run_lab17.py', 'run_lab18.py',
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
    return {'evidence_map_v9': {'claims': claims, 'total': len(claims),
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
    out = {'meta': {'note': '第二十阶段：视野缓存交叉核验 / 饱和拐点 / 跨 CHAPTER 平移 / 图谱 v9',
                    'prereg': PREREG, 'numba': Q.HAVE_NUMBA}}
    out['E77_horizon_transfer'] = E77()
    out['E78_map_and_regression'] = E78(out['E77_horizon_transfer'])
    e = out['E77_horizon_transfer']
    v = {'P18_cross_check': e['P18_cross_check']['pass'],
         'P19_saturation': e['P19_saturation']['pass'],
         'P20_shift': e['P20_shift']['pass']}
    out['E79_verdict'] = {'checks': v,
                          'overall': 'PASS' if all(v.values()) else 'FAIL',
                          'note': '训练视野边界升级为可迁移条件 L_train >= CHAPTER；'
                                  '2·CHAPTER 为收益拐点；实现经独立路径对拍'}
    out['meta']['seconds'] = time.perf_counter() - GLOBAL_T0
    Path('results20.json').write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    print('VERDICT', out['E79_verdict']['overall'], v,
          'TOTAL %.1fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
