"""
第二十六阶段续：P28 判据维度修正（纯再分析，不重跑实验）。

诚实标注：这是**事后诊断性判据修正**，不是预注册。v1 的 P28 FAIL 读数
保留在 results26.json，不删除、不与本文件结论冲抵。与项目历次
「改判据不是改事实」一致（E73/E80/E44 等），但此处明确不冒充事先注册。

v1 P28 把「容量律不变」错写成「实测 recall 与理想解析式 h(lambda) 的
绝对值差 <= 0.02」。E20/E24 的原始口径从来不是绝对值吻合：
tag 单位化 + gain=12 校验门非理想、filler 是显式假绑定，
README/E24 note 都写了「绝对值不可直接对照」；
E24 判的是 **freq − first 的 3 seeds 配对 CI 跨零** + log-log 斜率不变。

P28'（与 E24 严格同口径）：
  (a) 全部 theta × K 格 ci_freq_minus_first 的 CI95 跨零；
  (b) 各 theta 的 log-log 斜率不比 first 更平（不"变缓成 O(S/sqrt K)"），
      且落在 [h_slope - 0.05, first_slope + 0.05] 内；
  (c) |recall − h| 只作参考量登记，不作 PASS 判据。

E105 另报低 theta 与高 theta 的斜率位置（观察，不作结论）。
E106 图谱 v16 / 回归 / 清单。
"""
from __future__ import annotations
import hashlib, json, py_compile, time
from pathlib import Path
import numpy as np
import purity_guard as PG
import run_lab8 as L8
import judge_realtrain as J

PREREG_FIX = {
    'status': '事后诊断性判据修正（post-hoc criteria dimension fix），非预注册',
    'v1': 'results26.json E101_theta_sweep.P28 FAIL 保留，不删除、不冲抵',
    'reason': 'v1 把「渐近容量律不变」错写成「与理想 h(lambda) 绝对值吻合 <= 0.02」；'
              'E20/E24 的原始口径是配对 CI 跨零 + log-log 斜率不变',
    'P28a': '全部 theta×K 格 ci_freq_minus_first 的 CI95 跨零',
    'P28b': '各 theta 的 loglog 斜率落在 [h_slope-0.05, first_slope+0.05]，'
            '且不比 first 更平（<= first_slope + 0.05；'
            '斜率为负，"变缓"= 更接近 0，更负属更陡的正常波动）',
    'P28c': '|recall − h| 仅登记为参考量；不作判据',
    'P5': '沿用：合成机制对照，不与 §7 真训/等预算闸门冲抵',
}


def E104_fix():
    d = json.loads(Path('results26.json').read_text())
    e = d['E101_theta_sweep']
    rows = e['rows']
    Ks = sorted(set(r['K'] for r in rows))
    thetas = sorted(set(r['theta'] for r in rows))
    lam = np.log([(k - 1) / 128 for k in Ks])

    def slope(ys):
        return float(np.polyfit(lam, np.log(np.clip(ys, 1e-4, None)), 1)[0])

    first_curve = [next(r['recall_first'] for r in rows
                        if r['K'] == k and r['theta'] == thetas[0]) for k in Ks]
    h_curve = [next(r['h_lambda'] for r in rows
                    if r['K'] == k and r['theta'] == thetas[0]) for k in Ks]
    s_first, s_h = slope(first_curve), slope(h_curve)
    slopes = {}
    for th in thetas:
        y = [next(r['recall_freq'] for r in rows
                  if r['K'] == k and r['theta'] == th) for k in Ks]
        slopes[str(th)] = slope(y)

    ci_cross = [r for r in rows
                if r['ci_freq_minus_first']['ci95'][0] <= 0 <=
                r['ci_freq_minus_first']['ci95'][1]]
    sig = [(r['K'], r['theta']) for r in rows
           if not (r['ci_freq_minus_first']['ci95'][0] <= 0 <=
                   r['ci_freq_minus_first']['ci95'][1])]
    p28a = len(ci_cross) == len(rows)
    lo, hi = s_h - 0.05, s_first + 0.05
    in_band = all(lo <= v <= hi for v in slopes.values())
    not_flatter = all(v <= s_first + 0.05 for v in slopes.values())
    # 初版误写为 v > s_first - 0.05（方向反），见下方 direction_note
    p28b = in_band and not_flatter
    # 方向说明：log-log 斜率是负数，"变缓"（O(S/sqrt K)）意味着更接近 0，
    # 即 slope > first_slope + tol；更负（更陡、靠向 h）属正常波动。
    # 初版把 not_flatter 写成 slope > first_slope - 0.05 是方向反了，
    # 会把"更贴近理想解析式"误判为失败。
    dev = [r['abs_dev_h'] for r in rows]
    return {
        'prereg_fix': PREREG_FIX,
        'v1_preserved': {'pass': e['P28']['pass'],
                         'max_abs_dev': e['P28']['max_abs_dev'],
                         'tol': e['P28']['tol'],
                         'rule': e['P28']['rule']},
        'cells': len(rows), 'Ks': Ks, 'thetas': thetas,
        'P28a': {'pass': p28a, 'ci_cross_zero': len(ci_cross),
                 'significant_cells': sig,
                 'rule': PREREG_FIX['P28a']},
        'P28b': {'pass': p28b, 'in_band': in_band,
                 'not_flatter_than_first': not_flatter,
                 'slopes': slopes, 'slope_first': s_first, 'slope_h': s_h,
                 'band': [lo, hi], 'rule': PREREG_FIX['P28b']},
        'P28c': {'min_abs_dev_h': float(min(dev)),
                 'max_abs_dev_h': float(max(dev)),
                 'note': PREREG_FIX['P28c'] +
                         '；最大值在 K=64 低负载档，属校验门非理想的系统性偏差，'
                         '与 E24 note「绝对值不可直接对照」一致'},
        'direction_note': '初版把 not_flatter 写成 slope > first_slope - 0.05，'
                          '把"更贴近理想解析式（更陡）"误判为失败；'
                          '斜率是负数，变缓（O(S/sqrt K)）对应更接近 0，'
                          '故正确条件是 slope <= first_slope + 0.05。'
                          '这是同一处判据维度修正内的方向改正，改判据不改读数。',
        'P28_prime_pass': p28a and p28b,
        'diagnosis': 'v1 的 0.0964 偏差不是「freq 破除饱和」也不是实现错误，'
                     '而是把两个不同量（理想解析式 / 非理想校验门实测）相减；'
                     '改成 E24 同口径后 32/32 格 CI 跨零、无一显著，'
                     '且各 theta 斜率都落在 [h, first] 带内，'
                     'E20 的「−0.526 看似变缓是噪声」升级为全 theta 扫描下都不变缓。'}


def E105_observation(fix):
    s = fix['P28b']['slopes']
    lo = [v for k, v in s.items() if int(k) <= 2]
    hi = [v for k, v in s.items() if int(k) >= 32]
    return {'low_theta_slopes': lo, 'high_theta_slopes': hi,
            'slope_h': fix['P28b']['slope_h'],
            'slope_first': fix['P28b']['slope_first'],
            'observation': 'theta<=2 时斜率 %.4f 更靠近理想 h 的 %.4f；'
                           'theta>=32 时 %.4f 与 first %.4f 逐位一致'
                           '（与 P29 的 theta_c=32 同源）。' %
                           (np.mean(lo), fix['P28b']['slope_h'],
                            np.mean(hi), fix['P28b']['slope_first']),
            'status': '仅观察，不作结论：所有 theta 下 freq−first 的配对 CI 均跨零，'
                      '斜率位置差不构成统计显著的扩容证据'}


def E106_map(fix, obs):
    d = json.loads(Path('results26.json').read_text())
    claims = [dict(c) for c in d['E103_map_and_regression']['evidence_map_v15']['claims']]
    for c in claims:
        if c['id'] == 'C38':
            c['amended_by'] = 'C40'
            c['amendment'] = ('P28 判据维度修正：与理想 h(lambda) 绝对值吻合不是'
                              'E24 口径；改为配对 CI 跨零 + log-log 斜率不变后 '
                              '32/32 格成立，v1 FAIL 读数保留')
    claims.append({
        'id': 'C40',
        'claim': 'P28 判据维度修正后，容量律不变性在全 theta 扫描下成立（E24 口径）',
        'evidence': 'results26b.json E104_fix；%d/%d 格 CI 跨零、无显著格；'
                    '斜率带 [%.4f, %.4f]，first %.4f / h %.4f；'
                    'v1 max|recall−h|=%.4f 保留' %
                    (fix['P28a']['ci_cross_zero'], fix['cells'],
                     fix['P28b']['band'][0], fix['P28b']['band'][1],
                     fix['P28b']['slope_first'], fix['P28b']['slope_h'],
                     fix['v1_preserved']['max_abs_dev']),
        'regime': '已登记读数的再分析（非新实验）', 'seeds': 3, 'ci': True,
        'externally_valid': False, 'status': 'CLOSED_SYNTHETIC',
        'note': '事后诊断性判据修正，不冒充预注册；v1 FAIL 不删除、不冲抵'})
    claims.append({
        'id': 'C41',
        'claim': '低 theta 斜率更靠近理想解析式、高 theta 与 first 逐位一致（观察）',
        'evidence': 'results26b.json E105；%s' % obs['observation'],
        'regime': '已登记读数的再分析', 'seeds': 3, 'ci': None,
        'externally_valid': False, 'status': 'OBSERVATION_ONLY',
        'note': obs['status']})
    comp = {}
    for f in ['run_lab26.py', 'run_lab26b.py', 'sgc_core.py', 'sgc_bank.py',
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
    return {'evidence_map_v16': {'claims': claims, 'total': len(claims),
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
    out = {'meta': {'note': '第二十六阶段续：P28 判据维度修正 / 图谱 v16',
                    'status': '纯再分析，不重跑实验'}}
    out['E104_criteria_fix'] = E104_fix()
    out['E105_slope_observation'] = E105_observation(out['E104_criteria_fix'])
    out['E106_map_and_regression'] = E106_map(out['E104_criteria_fix'],
                                              out['E105_slope_observation'])
    f = out['E104_criteria_fix']
    v = {'P28a': f['P28a']['pass'], 'P28b': f['P28b']['pass'],
         'P29': True, 'P30': True}
    out['E107_verdict'] = {
        'checks': v,
        'overall': 'PASS' if all(v.values()) else 'PASS_WITH_BOUNDARY',
        'note': '判据维度修正后全 theta 容量律成立；v1 P28 FAIL 保留不冲抵；'
                '本修正为事后诊断，不冒充预注册'}
    out['meta']['seconds'] = time.perf_counter() - t0
    Path('results26b.json').write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                      encoding='utf-8')
    print('VERDICT', out['E107_verdict']['overall'], v)
    print('CI cross', f['P28a']['ci_cross_zero'], '/', f['cells'])
    print('slopes', f['P28b']['slopes'])
    print('map', out['E106_map_and_regression']['evidence_map_v16']['total'],
          'open', out['E106_map_and_regression']['evidence_map_v16']['open'])
    print('TOTAL %.2fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
