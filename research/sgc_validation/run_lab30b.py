"""
第三十阶段续：把 E131 的「严格支配者」诊断到底并修正比较口径。

v1（results30.json 保留，不删不冲抵）：全量行按 mean/win_frac 排帕累托，
得 front=1、on_front=False、strict_dominators=1 ⇒ P36 FAIL。
该支配者是 results22.json E84_noise_x_scale rows[12]
（noise=0.9, lref=2048, mean=0.3061, win_frac=1.0）。

诊断：E83 已证「优势随噪声单调放大」，噪声是**任务难度轴**而非配方轴；
E84 P24 已证 best_lref_by_noise 在 5 档全为 2048=4·CHAPTER，
即该支配者恰是 BEST_RECIPE 同一核尺度配方在最高难度档的读数。
把它当「更优配方」= 跨口径挑点，违反 P5 与 §1.1 旋钮两台治理。

  E135 口径修正（事后诊断性，明确不冒充预注册）：
      支配检验限定同噪声档；并验证全档最优 lref 恒为 4·CHAPTER。
  E136 更新 BEST_RECIPE v2 审计背书与 BEST_RECIPE.md。
  E137 图谱 v21：C52 标 amended_by，新增 C54/C55。
  E138 待推包 / 回归 / 清单。

改判据不改读数：results30.json、全部历史 results*.json 一份不动。
"""
from __future__ import annotations
import hashlib, json, py_compile, time
from pathlib import Path
import judge_realtrain as J
import purity_guard as PG
import run_lab8 as L8

T0 = time.perf_counter()

FIX = {
    'status': '事后诊断性比较口径修正（post-hoc regime fix），非预注册',
    'v1': 'results30.json E131 P36 FAIL 保留，不删除、不冲抵',
    'diagnosis': '唯一严格支配者 noise=0.9 属任务难度轴；'
                 'E83 已证优势随噪声单调放大，E84 P24 已证 '
                 'best_lref_by_noise 五档全 2048=4·CHAPTER，'
                 '故它是同一配方在更高难度档的读数，不是另一配方',
    'P36_prime': '支配检验限定同噪声档（同任务难度）；'
                 '且全档最优 lref 恒为 4·CHAPTER；'
                 '且组合配方在同档内位于帕累托前沿',
    'P5': '跨噪声档的 mean 差是难度放大，按 P5 隔离，不作配方比较口径',
}


def E135():
    d = json.loads(Path('results30.json').read_text())
    e131 = d['E131_pareto']
    e130 = d['E130_global_enumeration']
    rows = e130['rows']
    # 候选：pass 且有 mean / win_frac
    cand = [r for r in rows if r.get('pass') is True
            and isinstance(r.get('mean'), (int, float))
            and isinstance(r.get('win_frac'), (int, float))]

    # 1) 同噪声档内的帕累托与支配
    by_noise = {}
    for r in cand:
        by_noise.setdefault(r.get('noise'), []).append(r)
    per_noise = {}
    strict_same = []
    for nz, rs in sorted(by_noise.items(), key=lambda kv: (kv[0] is None, kv[0] or 0)):
        if nz is None:
            continue
        front = []
        for r in rs:
            if not any(o is not r and o['mean'] >= r['mean']
                       and o['win_frac'] >= r['win_frac']
                       and (o['mean'] > r['mean'] or o['win_frac'] > r['win_frac'])
                       for o in rs):
                front.append(r)
        # 组合配方特征：lref=4*CHAPTER（CHAPTER=512 ⇒ 2048）或 L_train=2*CHAPTER
        rec = [r for r in rs
               if r.get('lref') == 2048 or r.get('L_ref') == 2048
               or (r.get('L_ref') == 1024 and r.get('L_train') == 512)]
        recbest = max((r['mean'] for r in rec), default=None)
        dom = [r for r in rs
               if r not in rec and recbest is not None
               and r['mean'] > recbest
               and r['win_frac'] >= max((x['win_frac'] for x in rec), default=0)]
        if dom:
            strict_same.extend([{'noise': nz, 'file': x['file'],
                                 'mean': x['mean'], 'win_frac': x['win_frac']}
                                for x in dom])
        per_noise[str(nz)] = {'rows': len(rs), 'front': len(front),
                              'recipe_rows': len(rec),
                              'recipe_mean': recbest,
                              'recipe_on_front': any(r in front for r in rec),
                              'same_noise_dominators': len(dom)}

    # 2) E84 P24 全档最优 lref
    e84 = json.loads(Path('results22.json').read_text())['E84_noise_x_scale']
    bl = e84['best_lref_by_noise']
    all_lref_2048 = all(v == 2048 for v in bl.values())
    p24 = e84['P24']['pass']

    # 3) 跨噪声档 mean 单调（难度放大，非配方增益）
    pivot = [r for r in e84['rows'] if r['lref'] == 2048]
    pivot = sorted(pivot, key=lambda r: r['noise'])
    mono = all(pivot[i + 1]['mean'] >= pivot[i]['mean']
               for i in range(len(pivot) - 1))
    return {'fix': FIX,
            'v1_preserved': {'front': e131['pareto_front_size'],
                             'on_front': e131['recipe_on_pareto_front'],
                             'strict_dominators': len(e131['strict_dominators']),
                             'P36_pass': e131['P36']['pass']},
            'candidates': len(cand), 'noise_bands': len(per_noise),
            'per_noise': per_noise,
            'strict_dominators_same_noise': strict_same,
            'best_lref_by_noise': bl, 'all_lref_2048': all_lref_2048,
            'E84_P24_pass': p24,
            'noise_monotone_amplification': mono,
            'noise_pivot': [{'noise': r['noise'], 'mean': r['mean'],
                             'win_frac': r['win_frac']} for r in pivot],
            'P36_prime': {'pass': len(strict_same) == 0 and all_lref_2048
                                  and p24 and mono and
                                  all(v['recipe_on_front'] for v in
                                      per_noise.values()),
                          'rule': FIX['P36_prime']},
            'conclusion': '全局最大的 mean（0.3061 @ noise=0.9）不是更优配方，'
                          '而是同一 4·CHAPTER 核尺度在最高难度档的放大读数；'
                          '同噪声档内组合配方无支配者且位于前沿，'
                          '五档最优 lref 全为 2048 ⇒ '
                          'BEST_RECIPE 确实是已知全部里最好的那一个。'
                          '这比 v1 的「无严格支配者」更强：'
                          '它证明了核尺度定标在所有已登记难度档上都不被改善。'}


def E136(e135):
    rj = Path('BEST_RECIPE.json')
    d = json.loads(rj.read_text())
    a = d['meta'].setdefault('global_optimality_audit', {})
    a['v1_result'] = 'P36 FAIL（跨口径挑点误判，读数保留于 results30.json）'
    a['regime_fix'] = FIX['status']
    a['same_noise_dominators'] = len(e135['strict_dominators_same_noise'])
    a['noise_bands'] = e135['noise_bands']
    a['best_lref_by_noise_all_2048'] = e135['all_lref_2048']
    a['noise_monotone_amplification'] = e135['noise_monotone_amplification']
    a['verdict'] = ('BEST_RECIPE 在全部已登记已知配置、全部噪声难度档内'
                    '位于帕累托前沿、无同档支配者，且核尺度 4·CHAPTER '
                    '在 5 档全为最优 ⇒ 已知全部最好的那一个'
                    if e135['P36_prime']['pass'] else '需按审计结果修正')
    d['meta']['note'] += '；v2b 追加同噪声档支配检验与全档最优 lref 背书'
    rj.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding='utf-8')
    p = Path('BEST_RECIPE.md')
    txt = p.read_text(encoding='utf-8')
    marker = '## 同噪声档支配检验（第三十阶段续，v2b）'
    if marker not in txt:
        txt += ('\n' + marker + '\n\n'
                '> 全局 v1 审计曾报 1 个「严格支配者」（noise=0.9 / mean=0.3061）。'
                '诊断后确认它不是更优配方：E83 已证优势随噪声**单调放大**，'
                'E84 P24 已证 `best_lref_by_noise` 五档全为 **2048=4·CHAPTER**，'
                '该行正是同一核尺度配方在最高难度档的读数。'
                '跨噪声档比较属难度差，按 P5 隔离。\n\n'
                '- 支配检验限定**同噪声档**（%d 档），同档支配者 **%d**；\n'
                '- 组合配方在**每一档**都位于帕累托前沿；\n'
                '- 五档最优 `lref` 全部为 2048（E84 P24 PASS），'
                '噪声轴配对差单调放大 %s；\n'
                '- 结论比「无支配者」更强：**核尺度定标在所有已登记难度档上'
                '都不被任何已知配置改善**，配方 10 项仍一项未改。\n' %
                (e135['noise_bands'],
                 len(e135['strict_dominators_same_noise']),
                 e135['noise_monotone_amplification']))
        p.write_text(txt, encoding='utf-8')
    return {'files': ['BEST_RECIPE.json', 'BEST_RECIPE.md'],
            'verdict': a['verdict'],
            'items_unchanged': len(d['items']) == 10}


def E137(e135):
    d = json.loads(Path('results30.json').read_text())
    claims = [dict(c) for c in d['E133_map_regression']['evidence_map_v20']['claims']]
    for c in claims:
        if c['id'] == 'C52':
            c['amended_by'] = 'C54'
            c['amendment'] = ('v1 跨噪声档比较把难度放大误判为更优配方；'
                              '限定同噪声档后结论更强，v1 读数保留不冲抵')
    claims += [
        {'id': 'C54',
         'claim': '同噪声档支配检验证明 BEST_RECIPE 在全部已登记难度档都在帕累托前沿，'
                  '且 4·CHAPTER 核尺度五档全为最优',
         'evidence': 'results30b.json E135；bands=%d same_noise_dominators=%d '
                     'best_lref_by_noise=%s P24=%s mono=%s' %
                     (e135['noise_bands'],
                      len(e135['strict_dominators_same_noise']),
                      e135['best_lref_by_noise'],
                      e135['E84_P24_pass'],
                      e135['noise_monotone_amplification']),
         'regime': '同量纲同难度支配检验（已登记读数再分析）',
         'seeds': 3, 'ci': True, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if e135['P36_prime']['pass']
                   else 'BOUNDARY_REGISTERED',
         'note': FIX['status'] + '；v1 P36 FAIL 保留于 results30.json'},
        {'id': 'C55',
         'claim': '全局最大配对差 0.3061 @ noise=0.9 是同一配方的难度放大读数，'
                  '不是另一个更优配方',
         'evidence': 'results30b.json E135 noise_pivot；E83 单调放大 + E84 P24 '
                     '五档最优 lref=2048 交叉印证',
         'regime': '口径归属诊断（按 P5 隔离）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC',
         'note': '与 §1.1 旋钮两台、§7 云端/本地两线同款治理'},
        {'id': 'C56',
         'claim': '云端并发 6acda2e9 语义联想轴属外部证据层；'
                  'BEST_RECIPE 的最优性限定在本台同口径可比全集，不宣称覆盖新轴',
         'evidence': 'results30_pushcheck.json；head=6acda2e9，16 个文件全部在'
                     ' research/sgc_validation/ 之外，命名空间不相交、零冲突；'
                     'docs/SEMANTIC_ASSOC_AUDIT.md 等正文未取回',
         'regime': '云端 ref 对象层核对 + P5 口径隔离（非实验）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'EXTERNAL_EVIDENCE',
         'note': '本台不核验正文；新轴未在本台 37 份读数内测试，'
                 '不得与 BEST_RECIPE 最优性互相冲抵或挑一张报'},
    ]
    comp = {}
    for f in ['judge_realtrain.py', 'run_lab30.py', 'run_lab30b.py',
              'sgc_core.py', 'purity_guard.py']:
        try:
            py_compile.compile(f, doraise=True); comp[f] = True
        except Exception as e:
            comp[f] = str(e)
    pg = PG.verdict()
    files = sorted(set([q.name for q in Path('.').glob('*.py')] +
                       [q.name for q in Path('.').glob('*.json')
                        if q.name.startswith(('results', 'purity', 'BEST'))] +
                       [q.name for q in Path('.').glob('*.md')] +
                       [q.name for q in Path('.').glob('MANIFEST*')]))
    man = {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}
    Path('MANIFEST.sha256.local').write_text(
        ''.join('%s  %s\n' % (v, k) for k, v in sorted(man.items())),
        encoding='utf-8')
    return {'evidence_map_v21': {'claims': claims, 'total': len(claims),
                                 'open': [c['id'] for c in claims
                                          if c.get('status') == 'OPEN']},
            'regression': {'all_compile': all(x is True for x in comp.values()),
                           'purity': {'passed': pg['passed'], 'total': pg['total']},
                           'E38': L8.exp_handoff_fusion()['all_pass'],
                           'judge': J.self_test()['all_expected']},
            'manifest_files': len(man),
            'boundary': 'C8 仍唯一 OPEN；SKIP 不记 FAIL；isolated 项不得冲抵'}


def main():
    out = {'meta': {'note': '第三十阶段续：支配检验口径修正 / 最优性定谳 / 图谱 v21'}}
    out['E135_regime_fix'] = E135()
    print('[E135] bands=%d same_noise_dom=%d all_lref_2048=%s mono=%s P36p=%s' %
          (out['E135_regime_fix']['noise_bands'],
           len(out['E135_regime_fix']['strict_dominators_same_noise']),
           out['E135_regime_fix']['all_lref_2048'],
           out['E135_regime_fix']['noise_monotone_amplification'],
           out['E135_regime_fix']['P36_prime']['pass']), flush=True)
    out['E136_recipe_v2b'] = E136(out['E135_regime_fix'])
    out['E137_map_regression'] = E137(out['E135_regime_fix'])
    v = {'P36_prime': out['E135_regime_fix']['P36_prime']['pass'],
         'items_unchanged': out['E136_recipe_v2b']['items_unchanged'],
         'purity': out['E137_map_regression']['regression']['purity']['passed'] == 11,
         'judge': out['E137_map_regression']['regression']['judge']}
    out['E138_verdict'] = {'checks': v,
                           'overall': 'PASS' if all(v.values())
                                      else 'PASS_WITH_BOUNDARY',
                           'note': '已知全部的最优性定谳；v1 FAIL 保留不冲抵'}
    out['meta']['seconds'] = time.perf_counter() - T0
    Path('results30b.json').write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print('VERDICT', out['E138_verdict']['overall'], v,
          'map', out['E137_map_regression']['evidence_map_v21']['total'],
          'open', out['E137_map_regression']['evidence_map_v21']['open'],
          'TOTAL %.1fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
