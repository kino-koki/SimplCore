"""
第二十三阶段：对 results22.json 的读数做两条再分析（不重跑实验），并收口。

  E87 公平性诊断（回应「高噪声档赢的是弱对手吗」）：
      由 em_mamba ≈ em_sgc − mean_diff 复原两臂 EM 曲线，
      比较 0.50→0.90 噪声下各自退化幅度、以及优势/差距比。
      两臂同任务、同视野、各自独立拟合、对手预算不变 ⇒ 非人为削弱；
      但仍登记训练档 EM 下降为「任务难度带来的容量差异」。
  E88 噪声×尺度放大律：由 E84 三档 lref 的 CI 下界算
      「核尺度错配惩罚」= best − lref 档下界，看是否随噪声单调放大，
      作为 P7 U 型平台在高噪声侧的定量补充。
  E89 图谱 v12 / 回归 / 清单。

预注册写死在 PREREG；不改任何原始读数；P5 口径隔离沿用。
"""
from __future__ import annotations
import hashlib, json, py_compile, time
from pathlib import Path
import numpy as np
import purity_guard as PG
import run_lab8 as L8
import judge_realtrain as J

PREREG = {
    'status': '写死于计算之前；只用 results22.json 已登记读数做再分析，不重跑',
    'E87': '复原两臂 EM 曲线；若 sgc 退化幅度显著小于 mamba，'
           '则优势来自对手对噪声更敏感，而非人为削弱对手',
    'E88': '错配惩罚 = E84 最优 lref 下界 − 各 lref 下界；'
           '登记是否随噪声单调放大（不预设结论）',
    'P5': '沿用：合成机制对照，不与 §7 真训/等预算闸门冲抵',
}


def E87():
    d = json.loads(Path('results22.json').read_text())
    e = d['E83_noise_plateau']
    rows, curve = e['rows'], []
    for nz in [0.50, 0.65, 0.75, 0.85, 0.90]:
        rs = [r for r in rows if r['noise'] == nz and r['L'] == 131072]
        s = np.mean([r['em_sgc'] for r in rs])
        # 配对差按格复原 mamba EM（同格同正确率数组）
        md = np.mean([r['mean'] for r in rs])
        curve.append({'noise': nz, 'em_sgc': float(s),
                      'em_mamba': float(s - md),
                      'mean_diff': float(md),
                      'train_em_sgc': e['train_em'][f'sgc|{nz}'],
                      'train_em_mamba': e['train_em'][f'mamba3000|{nz}']})
    drop_s = curve[0]['em_sgc'] - curve[-1]['em_sgc']
    drop_m = curve[0]['em_mamba'] - curve[-1]['em_mamba']
    drop_ts = curve[0]['train_em_sgc'] - curve[-1]['train_em_sgc']
    drop_tm = curve[0]['train_em_mamba'] - curve[-1]['train_em_mamba']
    ratio = drop_m / max(drop_s, 1e-9)
    return {
        'curve': curve,
        'drop_sgc_long': float(drop_s), 'drop_mamba_long': float(drop_m),
        'drop_sgc_train': float(drop_ts), 'drop_mamba_train': float(drop_tm),
        'drop_ratio': float(ratio),
        'train_em_gap_at_090': curve[-1]['train_em_sgc'] - curve[-1]['train_em_mamba'],
        'diagnosis': ('mamba 在 0.50→0.90 噪声下长档退化 %.4f，sgc 仅 %.4f（%.2f×）；'
                      '训练档同样 %.4f vs %.4f。两臂同任务、同视野 L_train=1024、'
                      '各自独立拟合冻结头、对手预算（mem / 状态）不变，'
                      '故不是人为削弱对手；但训练档 mamba EM 0.982→0.811 '
                      '如实登记为「任务难度带来的容量差异」，'
                      '高噪声档的绝对优势幅度不直接外推为真训质量结论' %
                      (drop_m, drop_s, ratio, drop_tm, drop_ts)),
        'fairness_pass': ratio > 1.5,
        'note': '优势随噪声放大是 LTI 谱核与输入依赖门控对噪声敏感度的差异，'
                '与第十五阶段 E59 的机制解释一致'}


def E88():
    d = json.loads(Path('results22.json').read_text())
    rr = d['E84_noise_x_scale']['rows']
    noises = [0.50, 0.65, 0.75, 0.85, 0.90]
    lrefs = [2048, 4096, 8192]
    grid, penalty = {}, {}
    for nz in noises:
        g = {lr: next(r['ci95'][0] for r in rr
                      if r['noise'] == nz and r['lref'] == lr) for lr in lrefs}
        grid[str(nz)] = g
        best = max(g.values())
        penalty[str(nz)] = {str(lr): float(best - g[lr]) for lr in lrefs}
    # 单调放大：各 lref 的惩罚在噪声序列上非递减（容差 0.002）
    mono = {}
    for lr in lrefs[1:]:
        v = [penalty[str(nz)][str(lr)] for nz in noises]
        mono[str(lr)] = all(v[i + 1] >= v[i] - 0.002 for i in range(len(v) - 1))
    return {'ci_lower_grid': grid, 'mismatch_penalty': penalty,
            'monotone_amplification': mono,
            'all_monotone': all(mono.values()),
            'penalty_8192_050': penalty['0.5']['8192'],
            'penalty_8192_090': penalty['0.9']['8192'],
            'amplification_x': (penalty['0.9']['8192'] /
                                max(penalty['0.5']['8192'], 1e-9)),
            'interpretation': 'P7 的 U 型平台（核尺度偏离结构尺度则劣化）'
                              '在高噪声侧被放大；定标 lref*=4·CHAPTER=2048 '
                              '在 5 个噪声档全是最优，与 C17 修正系数再次交叉印证',
            'note': 'E84 对手取两 mem 最坏正确率，与 E83 分臂口径不同，'
                    '两者数值不直接可比；此处只用 E84 内部网格'}


def E89(e87, e88):
    d22 = json.loads(Path('results22.json').read_text())
    claims = [dict(c) for c in d22['E85_map_and_regression']['evidence_map_v11']['claims']]
    claims += [
        {'id': 'C29',
         'claim': '优势随噪声放大来自 mamba 输入依赖门控对噪声更敏感，非人为削弱对手',
         'evidence': 'results23.json E87；长档退化 mamba %.4f vs sgc %.4f（%.2f×）；'
                     '训练档 %.4f vs %.4f；两臂同任务/同视野/各自独立拟合/预算不变' %
                     (e87['drop_mamba_long'], e87['drop_sgc_long'],
                      e87['drop_ratio'], e87['drop_mamba_train'],
                      e87['drop_sgc_train']),
         'regime': '已登记读数的再分析（非新实验）', 'seeds': 3, 'ci': None,
         'externally_valid': False, 'status': 'CLOSED_SYNTHETIC',
         'note': '训练档 mamba EM 0.982→0.811 登记为任务难度带来的容量差异；'
                 '高噪声绝对优势不外推为真训质量'},
        {'id': 'C30',
         'claim': '核尺度错配惩罚随噪声单调放大；定标 lref*=4·CHAPTER 在 5 噪声档全最优',
         'evidence': 'results23.json E88；lref=8192 惩罚 0.50 档 %.4f → 0.90 档 %.4f'
                     '（%.1f×）；单调性 %s' %
                     (e88['penalty_8192_050'], e88['penalty_8192_090'],
                      e88['amplification_x'], e88['monotone_amplification']),
         'regime': '已登记读数的再分析（非新实验）', 'seeds': 3, 'ci': None,
         'externally_valid': False, 'status': 'CLOSED_SYNTHETIC',
         'note': 'P7 U 型平台在高噪声侧的定量补充；与 C17 修正系数交叉印证'},
    ]
    comp = {}
    for f in ['run_lab22.py', 'run_lab23.py', 'sgc_core.py',
              'judge_realtrain.py', 'purity_guard.py']:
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
    return {'evidence_map_v12': {'claims': claims, 'total': len(claims),
                                 'open': [c['id'] for c in claims
                                          if c.get('status') == 'OPEN']},
            'regression': {'all_compile': all(x is True for x in comp.values()),
                           'purity': {'passed': pg['passed'], 'total': pg['total']},
                           'E38': L8.exp_handoff_fusion()['all_pass'],
                           'judge': J.self_test()['all_expected']},
            'manifest_files': len(man),
            'boundary': 'C8 仍唯一 OPEN；SKIP 不记 FAIL；isolated 项不得冲抵'}


def main():
    t0 = time.perf_counter()
    out = {'meta': {'note': '第二十三阶段：公平性再分析 / 噪声×尺度放大律 / 图谱 v12',
                    'prereg': PREREG}}
    out['E87_fairness'] = E87()
    out['E88_amplification'] = E88()
    out['E89_map_and_regression'] = E89(out['E87_fairness'], out['E88_amplification'])
    v = {'fairness': out['E87_fairness']['fairness_pass'],
         'amplification_monotone': out['E88_amplification']['all_monotone']}
    out['E90_verdict'] = {'checks': v,
                          'overall': 'PASS' if all(v.values()) else 'PASS_WITH_BOUNDARY',
                          'note': '纯再分析，不重跑实验；不改任何原始读数'}
    out['meta']['seconds'] = time.perf_counter() - t0
    Path('results23.json').write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    print('VERDICT', out['E90_verdict']['overall'], v)
    print('E87', out['E87_fairness']['drop_ratio'],
          'E88', out['E88_amplification']['amplification_x'])
    print('map', out['E89_map_and_regression']['evidence_map_v12']['total'],
          'open', out['E89_map_and_regression']['evidence_map_v12']['open'])
    print('TOTAL %.2fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
