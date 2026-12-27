"""
第十二阶段（收口）：把第十一阶段达标结论传播到证据图谱，做全量回归与清单。

  E52 判据摘要 + 证据图谱 v4（历史快照不改动）
  E53 全量回归：py_compile / purity_guard / E38 / 复现自检
  E54 MANIFEST.sha256.local 重算
"""
from __future__ import annotations
import hashlib, json, py_compile, subprocess, sys, time
from pathlib import Path
import numpy as np
import purity_guard as PG
import run_lab8 as L8
import judge_realtrain as J

HERE = Path('.')


def E52():
    d11 = json.loads(Path('results11.json').read_text())
    d10 = json.loads(Path('results10.json').read_text())
    v = d11['E51_verdict']
    rows = d11['E50_extrap']['rows']
    claims = [dict(c) for c in d10['E49_contract_and_map']['evidence_map_v3']['claims']]
    claims.append({
        'id': 'C12',
        'claim': '合成章节化长序列上，128k+ 稳定可外推且超 mamba（无副作用）',
        'evidence': 'results11.json E50/E51；run_lab11.py（预注册常量 + 三臂 + 9 条无副作用清单）',
        'regime': '冻结混合器 + 闭式 ridge 读出头；合成任务 longchapter',
        'seeds': d11['meta']['prereg']['seeds'],
        'ci': [r['ci95'] for r in rows if r['L'] >= 131072],
        'externally_valid': False,
        'status': 'CLOSED_SYNTHETIC',
        'note': 'P1/P2/P3/P4/F 全过；不解除 C8 OPEN（端到端真训），'
                '不与 §7 真训/等预算闸门互相冲抵（P5）'})
    claims.append({
        'id': 'C13',
        'claim': '把极点分层上界拉到目标长度是反例：稳定外推来自 τ 上界对准任务结构尺度',
        'evidence': 'results11.json sgc_wide 从 1.000 跌到 %.3f（drop %.3f）；'
                    'sgc_i2 τ_max=%.0f' % (rows[-1]['em_sgc_wide'],
                                           v['counterexample_sgc_wide_drop'],
                                           1024.0),
        'regime': '同一合成任务、同读出头、同状态预算的反例臂',
        'seeds': 3, 'ci': None, 'externally_valid': False,
        'status': 'COUNTEREXAMPLE_REGISTERED'})
    return {'verdict': v, 'rows': rows,
            'fairness': d11['F_fairness'],
            'no_side_effect': d11['P1_no_side_effect']['checks'],
            'evidence_map_v4': {'claims': claims, 'total': len(claims),
                                'open': [c['id'] for c in claims
                                         if c.get('status') == 'OPEN']},
            'history_preserved': 'results11_v1.json 探索轮读数保留（失败配置不删不藏）'}


def E53():
    comp = {}
    for f in ['sgc_core.py', 'sgc_torch.py', 'train_real.py',
              'run_lab11.py', 'run_lab11_v1.py', 'run_lab12.py',
              'judge_realtrain.py', 'purity_guard.py']:
        try:
            py_compile.compile(f, doraise=True); comp[f] = True
        except Exception as e:
            comp[f] = str(e)
    pg = PG.verdict()
    audit = L8.exp_handoff_fusion()
    st = J.self_test()
    # 复现自检：run_lab12 自身不含随机；判定器自检三档必过
    return {'py_compile': comp, 'all_compile': all(x is True for x in comp.values()),
            'purity': {'passed': pg['passed'], 'total': pg['total'],
                       'verdict': pg['verdict']},
            'E38_handoff_fusion': audit['all_pass'],
            'judge_self_test': st['all_expected'],
            'note': 'run_lab11.py 固定 seed、BASE 固定；完整重跑 ~233s，'
                    '读数由 results11.json 留痕，不冒充真训'}


def E54():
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
    out = {'meta': {'note': '第十二阶段：第十一阶段收口与证据图谱 v4'}}
    for tag, fn in [('E52_verdict_and_map', E52),
                    ('E53_regression', E53), ('E54_manifest', E54)]:
        print('[' + tag + '] ...', flush=True)
        out[tag] = fn()
    out['meta']['seconds'] = time.perf_counter() - t0
    Path('results12.json').write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    print('TOTAL %.2fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
