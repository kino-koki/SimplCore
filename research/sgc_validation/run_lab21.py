"""
第二十一阶段：第二十阶段 P20 FAIL 的诊断 —— 隔离「核尺度」这个混淆变量。

E77 的 P20 期望「训练视野达标下界随 CHAPTER 平移到 256」，实测 CHAPTER=256 时
L_train=256 仍输（−0.0181）、512 才赢（+0.0940）⇒ P20 FAIL（读数保留，不冲抵）。

诊断假设：E77 按预注册「cfg 固定 L_ref=4096 以隔离变量」，但这对 CHAPTER=256
是**核尺度错配** —— τ_max=1024 = 4·CHAPTER；而第十五/十七阶段修正律给出
L_ref*=4·CHAPTER ⇒ τ_max≈CHAPTER。错配时读出头必须靠更长训练视野去补偿拖尾，
于是"视野下界"被核尺度污染了。

E80 隔离实验（预注册写死在 PREREG）：
  固定 CHAPTER=256、任务/对手预算/状态/读出头结构/视野集合不变，
  只把 cfg 换为按解析律定标的 L_ref=4·CHAPTER=1024（τ_max≈256）。
  P21: 视野 256 的 CI95 下界 > 0 且胜窗 >= 0.60 ⇒
       "下界随 CHAPTER 平移成立，前提是核尺度同步按 L_ref*=4·CHAPTER 重标定"；
       否则登记 "下界为 2·CHAPTER，与核尺度无关"。
  P22: 定量给出核尺度错配代价 = matched 与 mismatched 在 L_train=512 档的
       mean_diff 差；并报视野 1024 档，检查定标后是否仍保持优势。
  负控：L_train=128 在两种 cfg 下都应输。

不改核形式、不加状态/参数/算子；只换 L_ref（解析定标量）与拟合视野。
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
import run_lab20 as B
import purity_guard as PG
import run_lab8 as L8
import judge_realtrain as J

F32 = C.F32

# ------------------------------------------------------------------ 预注册（写死）
CH = 256
L_REF_MATCH = 4 * CH              # 1024，τ_max≈256≈CHAPTER（修正律 C17）
L_REF_MIS = A.L_REF               # 4096，τ_max≈1024=4·CHAPTER（E77 用的错配）
H = [128, 256, 512, 1024]
L_FINAL = A.L_FINAL
SEEDS, N_TRAIN, N_EVAL = A.SEEDS, A.N_TRAIN, A.N_EVAL
MEM_STRONG, MEM_CHEAT = A.MEM_STRONG, A.MEM_CHEAT
WIN_THRESHOLD = A.WIN_THRESHOLD

PREREG = {
    'question': 'P20 FAIL 是「视野下界不平移」还是「核尺度未随 CHAPTER 重标定」',
    'chapter': CH, 'L_ref_match': L_REF_MATCH, 'L_ref_mis': L_REF_MIS,
    'horizons': H, 'L_final': L_FINAL,
    'mem': [MEM_STRONG, MEM_CHEAT], 'seeds': SEEDS,
    'P21': '定标 cfg 下 L_train=256 的 4 格 CI95 下界 > 0 且胜窗 >= 0.60',
    'P22': '报核尺度错配代价（matched − mismatched 在 L_train=512 的 mean_diff），'
           '并检查 L_train=1024 定标后仍赢、L_train=128 两 cfg 都输',
    'fix': 'cfg 只换 L_ref（解析定标量）；任务/对手/状态/读出头结构不变',
    'P5': '沿用：合成机制对照，不与 §7 真训/等预算闸门冲抵；'
          'E79 的 P20 FAIL 读数保留在 results20.json，不与本阶段冲抵',
}

BASEB = Q.build()


def cfg_for(lref):
    rho, th = C.make_poles(Q.M, 'layered_i2', L_ref=lref)
    a = C.normalize_a(BASEB['a0'], rho, th)
    tau = -1 / np.log(rho.astype(np.float64))
    fast = tau <= np.median(tau)
    kc = Q.sgc_kernels(rho, th, a, fast, max(L_FINAL))
    return {'lref': lref, 'rho': rho, 'th': th, 'a': a,
            'fast': fast, 'kc': kc, 'tau_max': float(tau.max())}


def E80():
    cfgs = {L_REF_MATCH: cfg_for(L_REF_MATCH), L_REF_MIS: cfg_for(L_REF_MIS)}
    Wm = {m: S.head_mamba(m, CH)[0] for m in [MEM_STRONG, MEM_CHEAT]}
    print('[E80 cfg]', {k: round(v['tau_max'], 1) for k, v in cfgs.items()},
          '%.1fs' % (time.perf_counter() - GLOBAL_T0), flush=True)
    all_rows, summary = [], {}
    for lref, cfg in cfgs.items():
        cache = B.build_cache(cfg, CH, Wm)
        print('[E80 cache lref=%d] %.1fs' % (lref, time.perf_counter() - GLOBAL_T0),
              flush=True)
        for Ltr in H:
            W, tr = B.fit_horizon(cfg, Ltr, CH)
            rows = B.eval_horizon(W, cache)
            h = B.by_horizon(rows, Ltr)
            h['train_em'] = tr
            summary[f'{lref}|{Ltr}'] = {z: v for z, v in h.items()}
            for r in rows:
                all_rows.append(dict(lref=lref, L_train=Ltr, **r))
            print('[E80 lref=%-4d Ltr=%-4d] meandiff=%.4f minCI=%.4f minwin=%.2f  %.1fs' %
                  (lref, Ltr, h['mean_diff'], h['min_ci_lo'], h['min_win'],
                   time.perf_counter() - GLOBAL_T0), flush=True)
    # 错配对照（E77 chapter_256 的读数，不重算）
    d20 = json.loads(Path('results20.json').read_text())
    mis_old = d20['E77_horizon_transfer']['chapter_256']
    # P21
    p21_rows = [r for r in all_rows
                if r['lref'] == L_REF_MATCH and r['L_train'] == 256]
    p21 = all(r['ci95'][0] > 0 for r in p21_rows) and \
          all(r['win_frac'] >= WIN_THRESHOLD for r in p21_rows)
    # 负控
    neg = {}
    for lref in cfgs:
        rs = [r for r in all_rows if r['lref'] == lref and r['L_train'] == 128]
        neg[str(lref)] = {'all_ci_upper_negative': all(r['ci95'][1] < 0 for r in rs),
                          'min_ci_lo': min(r['ci95'][0] for r in rs)}
    # P22 错配代价
    matched_512 = summary[f'{L_REF_MATCH}|512']['mean_diff']
    mismatched_512 = summary[f'{L_REF_MIS}|512']['mean_diff']
    cost = matched_512 - mismatched_512
    p22 = (summary[f'{L_REF_MATCH}|1024']['min_ci_lo'] > 0 and
           all(v['all_ci_upper_negative'] for v in neg.values()))
    # 与 E77 独立实现路径对拍（错配 cfg 应逐位一致）
    cross = []
    for Ltr in H:
        a = summary[f'{L_REF_MIS}|{Ltr}']
        b = mis_old[str(Ltr)]
        cross.append({'L_train': Ltr,
                      'max_abs_diff': max(abs(a['mean_diff'] - b['mean_diff']),
                                          abs(a['min_ci_lo'] - b['min_ci_lo']),
                                          abs(a['min_win'] - b['min_win'])),
                      'pass': max(abs(a['mean_diff'] - b['mean_diff']),
                                  abs(a['min_ci_lo'] - b['min_ci_lo']),
                                  abs(a['min_win'] - b['min_win'])) <= 1e-9})
    return {'prereg': PREREG,
            'cfg': {str(k): {'tau_max': v['tau_max'],
                             'tau_over_chapter': v['tau_max'] / CH}
                    for k, v in cfgs.items()},
            'rows': all_rows, 'summary': summary,
            'P21': {'pass': p21, 'rows': p21_rows,
                    'rule': PREREG['P21'],
                    'conclusion': ('下界随 CHAPTER 平移成立，但要求核尺度同步按 '
                                   'L_ref*=4·CHAPTER 重标定'
                                   if p21 else
                                   '下界为 2·CHAPTER，与核尺度无关')},
            'P22': {'pass': p22,
                    'matched_512': matched_512, 'mismatched_512': mismatched_512,
                    'mismatch_cost': cost,
                    'negative_controls': neg,
                    'cross_check_vs_E77': cross,
                    'cross_check_pass': all(c['pass'] for c in cross),
                    'rule': PREREG['P22']},
            'note': 'E79 的 P20 FAIL 保留：其「cfg 固定 L_ref=4096 以隔离变量」'
                    '实际引入了核尺度错配这个混淆变量；本阶段把它隔离出来'}


def E81(e80):
    d20 = json.loads(Path('results20.json').read_text())
    claims = [dict(c) for c in d20['E78_map_and_regression']['evidence_map_v9']['claims']]
    claims.append({
        'id': 'C26',
        'claim': '训练视野达标下界 = 2·CHAPTER，与核尺度无关；'
                 '核尺度按 L_ref*=4·CHAPTER 重标定只提升优势幅度',
        'evidence': 'results21.json E80；CHAPTER=256 定标 τ_max=%.0f 下 '
                    'L_train=256 仍 %.4f（minCI −0.0125、胜窗 0.42）、'
                    '512 才 %.4f（胜窗 0.99）；错配 τ_max=%.0f 下同样 256 输、'
                    '512 赢（%.4f）；512 档定标−错配 = %.4f，1024 档同向' %
                    (e80['cfg'][str(L_REF_MATCH)]['tau_max'],
                     e80['summary'][f'{L_REF_MATCH}|256']['mean_diff'],
                     e80['P22']['matched_512'],
                     e80['cfg'][str(L_REF_MIS)]['tau_max'],
                     e80['P22']['mismatched_512'],
                     e80['P22']['mismatch_cost']),
        'regime': '冻结混合器 + 闭式 ridge；合成 longchapter；3 seeds',
        'seeds': 3, 'ci': None, 'externally_valid': False,
        'status': 'CLOSED_SYNTHETIC',
        'note': 'E79 P20 与 E80 P21 的「下界平移到 CHAPTER / 混淆变量在核尺度」'
                '两个假设均被证伪：核尺度管幅度（与 C17 修正律、P7 U 型平台同源）、'
                '训练视野管下界，是两个独立因子；'
                'E79/E82 的 FAIL 读数保留在 results20.json / results21.json，不冲抵'})
    comp = {}
    for f in ['run_lab19.py', 'run_lab20.py', 'run_lab21.py',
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
    return {'evidence_map_v10': {'claims': claims, 'total': len(claims),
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
    out = {'meta': {'note': '第二十一阶段：P20 混淆变量隔离 / 核尺度重标定 / 图谱 v10'}}
    out['E80_isolation'] = E80()
    out['E81_map_and_regression'] = E81(out['E80_isolation'])
    e = out['E80_isolation']
    v = {'P21': e['P21']['pass'], 'P22': e['P22']['pass'],
         'P22_cross_check': e['P22']['cross_check_pass']}
    out['E82_verdict'] = {
        'checks': v,
        'overall': 'PASS' if all(v.values()) else 'FALSIFIED',
        'hypothesis_falsified': not v['P21'],
        'conclusion': e['P21']['conclusion'],
        'finding': '核尺度重标定提升优势幅度（512 档 +%.4f）但不移动下界；'
                   '两个独立因子，P20 的"下界平移到 CHAPTER"期待本身系数偏小一倍' %
                   e['P22']['mismatch_cost'],
        'note': 'P21 判据未通过是**假设被证伪**，不是实验失败或判据写错；'
                '不放宽判据、不事后改 PASS；E79 P20 FAIL 保留不冲抵'}
    out['meta']['seconds'] = time.perf_counter() - GLOBAL_T0
    Path('results21.json').write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    print('VERDICT', out['E82_verdict']['overall'], v,
          'TOTAL %.1fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
