"""
收口（配合第十三阶段报告）：E56 证据图谱 v5、E57 全量回归、E58 清单重算。

不新增实验口径，只把第十三阶段达标结论传播到图谱与回归；历史快照不改动。
"""
from __future__ import annotations
import hashlib, json, py_compile, time
from pathlib import Path
import purity_guard as PG
import run_lab8 as L8
import judge_realtrain as J

HERE = Path('.')


def E56():
    d13 = json.loads(Path('results13.json').read_text())
    d12 = json.loads(Path('results12.json').read_text())
    claims = [dict(c) for c in d12['E52_verdict_and_map']['evidence_map_v4']['claims']]
    v = d13['E55_verdict']
    p7, p8 = d13['P7_verdict'], d13['P8_final']
    claims.append({
        'id': 'C14',
        'claim': 'L_ref 不是事后挑点：由章节结构解析定标 L_ref*=8·CHAPTER=4096，'
                 'τ_max≈L_ref/4=1024≈2·CHAPTER',
        'evidence': 'results13.json P6；observed τ_max=%.5f 与解析值 1024 一致；'
                    '该值正是第十一阶段使用的 L_ref_i2' %
                    d13['P6_analytic_calibration']['observed_tau_max'],
        'regime': '解析推导（不看评估读数）',
        'seeds': 0, 'ci': None, 'externally_valid': False,
        'status': 'CLOSED_SYNTHETIC',
        'note': '4096 并非平台内最优点（1024/2048 的 CI 下界更高），'
                '反而反驳了「挑最优点」'})
    claims.append({
        'id': 'C15',
        'claim': '超参平台稳健且对手经扫描取最强后仍输（Q1/Q2 证伪）',
        'evidence': 'results13.json P7/P8/P9；达标平台 %s（连续、含 4096、跨度 %.0f×）；'
                    '最强 mem*=%d 在 131072/262144 档 CI 下界 %.3f/%.3f，胜窗 %.2f/%.2f；'
                    '平台最差 L_ref=%d 结果更强' %
                    (p7['qualified_L_ref'], p7['span_x'],
                     d13['P8_best_opponent']['mem_star'],
                     p8['rows'][0]['stat']['ci95'][0],
                     p8['rows'][1]['stat']['ci95'][0],
                     p8['rows'][0]['stat']['win_frac'],
                     p8['rows'][1]['stat']['win_frac'],
                     p8['rows'][0]['conservative_L_ref']),
        'regime': '冻结混合器 + 闭式 ridge；合成 longchapter；3 seeds',
        'seeds': 3, 'ci': [r['stat']['ci95'] for r in p8['rows']],
        'externally_valid': False, 'status': 'CLOSED_SYNTHETIC',
        'note': 'v1 用「逐档最强 mem」被诊断为噪声驱动的逐档对手调参，'
                '失败读数保留在 results13_v1.json；C8 仍唯一 OPEN'})
    return {'verdict': v, 'evidence_map_v5': {
                'claims': claims, 'total': len(claims),
                'open': [c['id'] for c in claims if c.get('status') == 'OPEN']},
            'history_preserved': ['results11_v1.json', 'results13_v1.json'],
            'boundary': '不与 §7 真训/等预算闸门、云端 sgc_u_* 统一档冲抵（P5）'}


def E57():
    comp = {}
    for f in ['sgc_core.py', 'sgc_torch.py', 'train_real.py',
              'run_lab11.py', 'run_lab11_v1.py', 'run_lab12.py',
              'run_lab13.py', 'run_lab13_v1.py', 'run_lab14.py',
              'judge_realtrain.py', 'purity_guard.py']:
        try:
            py_compile.compile(f, doraise=True); comp[f] = True
        except Exception as e:
            comp[f] = str(e)
    pg = PG.verdict()
    return {'py_compile': comp, 'all_compile': all(x is True for x in comp.values()),
            'purity': {'passed': pg['passed'], 'total': pg['total'],
                       'verdict': pg['verdict']},
            'E38_handoff_fusion': L8.exp_handoff_fusion()['all_pass'],
            'judge_self_test': J.self_test()['all_expected'],
            'note': 'run_lab13.py 固定 seed/BASE；完整重跑 ~118s，读数留痕 results13.json'}


def E58():
    files = sorted(set([q.name for q in HERE.glob('*.py')] +
                       [q.name for q in HERE.glob('*.json')
                        if q.name.startswith(('results', 'purity'))] +
                       [q.name for q in HERE.glob('*.md')]))
    man = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files}
    Path('MANIFEST.sha256.local').write_text(
        ''.join('%s  %s\n' % (v, k) for k, v in sorted(man.items())), encoding='utf-8')
    return {'files': len(man), 'manifest': 'MANIFEST.sha256.local'}


def main():
    t0 = time.perf_counter()
    out = {'meta': {'note': '第十三阶段收口：图谱 v5 / 回归 / 清单'}}
    for tag, fn in [('E56_map_v5', E56), ('E57_regression', E57), ('E58_manifest', E58)]:
        print('[' + tag + '] ...', flush=True)
        out[tag] = fn()
    out['meta']['seconds'] = time.perf_counter() - t0
    Path('results14.json').write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    print('TOTAL %.2fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
