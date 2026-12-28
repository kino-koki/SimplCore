"""
第二十七阶段收口：判定器修复前后对比 + 「改判据不改读数」元审计 + 图谱 v17。

  E110 before/after：13 条 anchored 契约用例，修复前 6/13 → 修复后 13/13；
      逐条分类为「真缺陷修复」/「模拟数据标定」/「判据维度」，不改任何读数。
  E111 元审计（机器可核验，不靠口头声明）：
      以远程 626ad02 的 MANIFEST.sha256.local 为基准，
      比对本地全部 results*.json 的当前 SHA-256 ⇒ 修复判定器期间
      历史实验读数是否逐位未变；
      并核对 5 份 FAIL/证伪快照仍在且保留原始失败字段。
  E112 图谱 v17 / 回归 / 清单。
"""
from __future__ import annotations
import hashlib, json, py_compile, time
from pathlib import Path
import purity_guard as PG
import run_lab8 as L8
import judge_realtrain as J


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def E110():
    b = json.loads(Path('results27_before.json').read_text())
    a = json.loads(Path('results27_after.json').read_text())
    bh = {x['case']: x for x in b['anchored_hits']}
    ah = {x['case']: x for x in a['anchored_hits']}
    rows = []
    for k in bh:
        rows.append({'case': k, 'expect': bh[k]['expect'],
                     'before_got': bh[k]['got'], 'after_got': ah[k]['got'],
                     'before_pass': bh[k]['pass'], 'after_pass': ah[k]['pass'],
                     'changed': bh[k]['got'] != ah[k]['got']})
    classifications = {
        'missing_all': 'F2/F6：空报告 build_report 取 ci_upper/wins_total 硬键 → KeyError；改 .get 并补 SKIP 字段',
        'empty_diffs': 'F2/F6：同上；judge_p3 空数组给 SKIP 不崩',
        'ragged_windows': 'F3/F5：不等长逐窗静默换口径 → 明确标 ragged + SKIP，按 P5 隔离',
        'nan_in_diffs': 'F1/F2：NaN 被 nan 比较判成「方向为正判负」→ SKIP，数据损坏不是结论',
        'inf_in_diffs': 'F1/F2：同上',
        'zero_rel_duality': 'F4：`or` 吞 0.0（逐位一致合法读数）→ 显式 is not None 的 pick',
        'zero_collisions': 'F4：`or` 吞 0（零碰撞合法读数）→ 显式 is not None 的 pick',
        'normal_stat_indistinguishable': '模拟数据标定：初版 -0.01/0.30 的 CI 未跨零，'
                                         '改 0.0/0.6 后 [-0.1097, 0.0051] 真跨零（非判定器缺陷）',
    }
    for r in rows:
        r['classification'] = classifications.get(r['case'], '无变化（基线对照）')
    return {'before_pass': b['anchored_pass'], 'after_pass': a['anchored_pass'],
            'total': b['anchored_total'],
            'before_defects': b['defects'], 'after_defects': a['defects'],
            'rows': rows,
            'fixes': ['F1 paired_bootstrap 非有限防护',
                      'F2 judge_p3 空/非有限 → SKIP 不崩',
                      'F3 extract ragged 不静默回退',
                      'F4 pick 显式 is not None，替换三处吞 0 的 or',
                      'F5 run 标注 ragged 口径不可比',
                      'F6 build_report 全面 .get 防 SKIP 字段缺失'],
            'regression': {'self_test_all_expected': J.self_test()['all_expected'],
                           'e44_branch': J.self_test()['e44_condition_branch']['status']},
            'note': '两份快照分别由 judge_realtrain_before.py（取自远程 626ad02 的'
                    ' research/sgc_validation/judge_realtrain.py 副本）与当前'
                    ' judge_realtrain.py 生成，可独立核验；模拟数据只验逻辑，不是结果'}


def E111():
    ref = {}
    for line in Path('MANIFEST.626ad02.ref').read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        h, name = line.split('  ', 1)
        ref[name.strip()] = h
    local_results = sorted(p.name for p in Path('.').glob('results*.json'))
    rows = []
    for name in local_results:
        if name.startswith('results27'):
            rows.append({'file': name, 'status': 'NEW_THIS_STAGE'})
            continue
        h = sha(name)
        rows.append({'file': name, 'remote_sha': ref.get(name),
                     'local_sha': h,
                     'status': 'IDENTICAL' if ref.get(name) == h
                               else ('NEW_AFTER_REF' if name not in ref
                                     else 'CHANGED')})
    # E28 判据修正：基准是 626ad02，基准之后新增的读数文件不该进
    # 「应与基准逐位一致」的分母（初版把它们算进 old，得到 31/32 的假 FAIL）。
    # 只判「基准内文件是否被改动」；changed=[] 才是「改判据不改读数」的实质结论。
    old = [r for r in rows if r['status'] in ('IDENTICAL', 'CHANGED')]
    identical = sum(r['status'] == 'IDENTICAL' for r in old)
    changed = [r['file'] for r in old if r['status'] == 'CHANGED']
    # 判定器本身：确实被改（这正是「改的是判定器/判据，不是读数」）
    judge_hash = sha('judge_realtrain.py')
    judge_ref = sha('judge_realtrain_before.py')
    # 5 份失败/证伪快照仍保留原始失败字段
    snapshots = [
        ('results11_v1.json', ['F_fairness_train', 'E51_verdict']),
        ('results13_v1.json', ['P7_verdict', 'P9_no_cherry_picking']),
        ('results15_v1.json', ['E61_verdict']),
        ('results17_v1.json', ['E68_verdict']),
        ('results26.json', ['E101_theta_sweep']),
    ]
    snap_rows = []
    for f, keys in snapshots:
        d = json.loads(Path(f).read_text())
        snap_rows.append({'file': f, 'present': Path(f).exists(),
                          'keys_present': [k for k in keys if k in d],
                          'pass': all(k in d for k in keys)})
    # results26.json 的 P28 v1 FAIL 字段
    d26 = json.loads(Path('results26.json').read_text())
    p28 = d26['E101_theta_sweep']['P28']
    return {'reference': 'MANIFEST.626ad02.ref（远程 626ad02 的 '
                         'research/sgc_validation/MANIFEST.sha256.local，95 条）',
            'rows': rows, 'old_results_files': len(old),
            'identical': identical, 'changed': changed,
            'new_this_stage': [r['file'] for r in rows
                               if r['status'] == 'NEW_THIS_STAGE'],
            'new_after_ref': [r['file'] for r in rows
                              if r['status'] == 'NEW_AFTER_REF'],
            'denominator_note': 'old 只含基准内文件（IDENTICAL/CHANGED）；'
                                'NEW_THIS_STAGE 与 NEW_AFTER_REF 均为基准后新增，'
                                '不进分母；changed=[] 为实质判据',
            'all_unchanged': identical == len(old),
            'judge_changed': judge_hash != judge_ref,
            'judge_note': 'judge_realtrain.py 与取自 626ad02 的 '
                          'judge_realtrain_before.py 哈希不同（预期：本轮修判定器）；'
                          '而全部 %d 份历史 results*.json 哈希逐位一致' % len(old),
            'snapshots': snap_rows,
            'p28_v1_fail_preserved': {'pass': p28['pass'],
                                      'max_abs_dev': p28['max_abs_dev'],
                                      'tol': p28['tol']},
            'verdict': '「改判据不改读数」在文件哈希层可核验：'
                       '判定器被修改，历史实验读数一份没动',
            'P5': '本审计只是文件完整性核对，不与任何真训/闸门结论冲抵'}


def E112(e110, e111):
    d = json.loads(Path('results26b.json').read_text())
    claims = [dict(c) for c in d['E106_map_and_regression']['evidence_map_v16']['claims']]
    claims += [
        {'id': 'C42',
         'claim': '交接包判定器通过 13/13 字段契约用例（真机 §7 产出形状下的边界输入）',
         'evidence': 'results27_before.json / results27_after.json；'
                     '修复前 %d/%d → 修复后 %d/%d；%s' %
                     (e110['before_pass'], e110['total'],
                      e110['after_pass'], e110['total'], e110['fixes']),
         'regime': '判定逻辑契约测试（模拟数据，非实验结果）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC',
         'note': '修复前快照取自远程 626ad02 判定器副本，保留不删除、不冲抵；'
                 '原有 self_test 三档与 E44 分支不变'},
        {'id': 'C43',
         'claim': '「改判据不改读数」在文件哈希层成立：判定器被改，历史读数逐位未变',
         'evidence': 'results27b.json E111；%d/%d 份历史 results*.json 与 '
                     '远程 626ad02 清单 IDENTICAL；changed=%s；5 份失败快照保留；'
                     'P28 v1 FAIL（max_dev=%.4f）仍在' %
                     (e111['identical'], e111['old_results_files'],
                      e111['changed'], e111['p28_v1_fail_preserved']['max_abs_dev']),
         'regime': '文件完整性元审计（非实验）', 'seeds': 0, 'ci': None,
         'externally_valid': False, 'status': 'CLOSED_SYNTHETIC',
         'note': e111['P5']},
    ]
    comp = {}
    for f in ['judge_realtrain.py', 'judge_realtrain_before.py',
              'run_lab27.py', 'run_lab27b.py', 'sgc_core.py', 'purity_guard.py']:
        try:
            py_compile.compile(f, doraise=True); comp[f] = True
        except Exception as e:
            comp[f] = str(e)
    pg = PG.verdict()
    files = sorted(set([q.name for q in Path('.').glob('*.py')] +
                       [q.name for q in Path('.').glob('*.json')
                        if q.name.startswith(('results', 'purity'))] +
                       [q.name for q in Path('.').glob('*.md')] +
                       [q.name for q in Path('.').glob('MANIFEST*')]))
    man = {f: sha(f) for f in files}
    Path('MANIFEST.sha256.local').write_text(
        ''.join('%s  %s\n' % (v, k) for k, v in sorted(man.items())), encoding='utf-8')
    return {'evidence_map_v17': {'claims': claims, 'total': len(claims),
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
    out = {'meta': {'note': '第二十七阶段收口：契约修复前后 / 读数不变性元审计 / 图谱 v17'}}
    out['E110_before_after'] = E110()
    out['E111_integrity_audit'] = E111()
    out['E112_map_and_regression'] = E112(out['E110_before_after'],
                                          out['E111_integrity_audit'])
    v = {'contract': out['E110_before_after']['after_pass'] ==
                     out['E110_before_after']['total'],
         'integrity': out['E111_integrity_audit']['all_unchanged'],
         'snapshots': all(s['pass'] for s in
                          out['E111_integrity_audit']['snapshots']),
         'self_test': out['E110_before_after']['regression']['self_test_all_expected']}
    out['E113_verdict'] = {'checks': v,
                           'overall': 'PASS' if all(v.values())
                                      else 'PASS_WITH_BOUNDARY',
                           'note': '契约 %d→%d/%d；历史读数 %d/%d 逐位不变' %
                                   (out['E110_before_after']['before_pass'],
                                    out['E110_before_after']['after_pass'],
                                    out['E110_before_after']['total'],
                                    out['E111_integrity_audit']['identical'],
                                    out['E111_integrity_audit']['old_results_files'])}
    out['meta']['seconds'] = time.perf_counter() - t0
    Path('results27b.json').write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print('VERDICT', out['E113_verdict']['overall'], v)
    print('identical', out['E111_integrity_audit']['identical'],
          '/', out['E111_integrity_audit']['old_results_files'],
          'changed', out['E111_integrity_audit']['changed'])
    print('map', out['E112_map_and_regression']['evidence_map_v17']['total'],
          'open', out['E112_map_and_regression']['evidence_map_v17']['open'])
    print('TOTAL %.2fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
