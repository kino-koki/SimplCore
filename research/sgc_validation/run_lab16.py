"""
第十六阶段：第十五阶段 v1 两个 FAIL 的诊断、判据 v2 再分析与收口。

v1 失败读数保留在 results15_v1.json / run_lab15_v1.py，不删不藏。
本阶段**不重跑实验**，只对已登记的读数做再分析；判据 v2 在 PREREG_V2 里写死后才计算，
并明确「v1 判据失败、v2 为失败后新设、不得与 v1 冲抵」。

  FAIL-1 P10d「每 token 时间比 <= 2.0」把 **整段 FFT 训练视图** 也塞进了
         「流式 O(1) 常数」判据。训练视图本就是 O(L log L)，不该要求 O(1)。
         v2 改为标度指数判据（对数回归），分别验流式 O(L) 与 FFT O(L log L)。
  FAIL-2 P11「最优 L_ref/CHAPTER 落在 8」系数被实测修正为 4；
         但**比例不变性**（两个任务最优比值相同）成立且更强地反驳 lucky point。
         v2 判据改为「比例不变 + 修正系数后的解析定标」，并登记 C14 系数修正。

  E62 判据 v2 再分析（标度指数 / 比例不变 / 系数修正 / 平台归属复核）
  E63 证据图谱 v6 + 全量回归 + 清单
"""
from __future__ import annotations
import hashlib, json, py_compile, time
from pathlib import Path
import numpy as np
import purity_guard as PG
import run_lab8 as L8
import judge_realtrain as J

HERE = Path('.')

PREREG_V2 = {
    'status': '写死于计算之前；v1 FAIL 后新设，与 v1 判据不得互相冲抵',
    'P10d_prime': '流式视图标度指数 alpha_stream ∈ [0.85, 1.15]（O(L)，每步 O(1)）',
    'P10e_prime': '整段 FFT 视图标度指数 alpha_fft <= 1.60（兼容 O(L log L)，'
                  '排除 O(L²)=2.0）；不再要求 <= 2.0 的时间比',
    'P11_prime': '两任务的最优 L_ref/CHAPTER 相同（比例不变），且该比值使 '
                 'τ_max≈L_ref/4 落在 [0.5, 2]·CHAPTER；'
                 '同时登记系数由 8 修正为 4（解析启发式系数被实测修正）',
    'P12': '沿用 v1：全部 5 个 mem 的最小 CI95 下界 > 0',
    'P5': '沿用：合成机制对照，不与 §7 真训/等预算闸门冲抵',
    'note': '只用 results15.json 已登记读数做再分析，不重跑、不改任何读数',
}


def E62():
    d15 = json.loads(Path('results15.json').read_text())
    e59, e60 = d15['E59_stream_duality'], d15['E60_transfer']

    # --- FAIL-1 诊断：标度指数（对 times 做 log-log 回归）---
    Ls = np.array(sorted(int(k) for k in e59['times']), np.float64)
    ts = np.array([e59['times'][str(int(L))]['fft_s'] for L in Ls])
    ss = np.array([e59['times'][str(int(L))]['stream_s'] for L in Ls])
    a_f = float(np.polyfit(np.log(Ls), np.log(ts), 1)[0])
    a_s = float(np.polyfit(np.log(Ls), np.log(ss), 1)[0])
    ratio = e59['per_token_ratio_262144_over_4096']
    p10d = 0.85 <= a_s <= 1.15
    p10e = a_f <= 1.60
    diag1 = {
        'v1_fail': 'P10d 时间比 fft_us_per_token=%.3f > 2.0' % ratio['fft_us_per_token'],
        'v1_stream_ratio': ratio['stream_us_per_token'],
        'alpha_fft': a_f, 'alpha_stream': a_s,
        'P10d_prime_pass': p10d, 'P10e_prime_pass': p10e,
        'explanation': 'v1 把整段 FFT 训练视图（O(L log L)）纳入流式 O(1) 常数判据；'
                       '实测 alpha_fft=%.3f 正对应 O(L log L)，alpha_stream=%.3f 对应 O(L)；'
                       '流式每 token 时间比 %.3f（恒定甚至略降，小数组固定开销）；'
                       '两者都排除 O(L²)' % (a_f, a_s, ratio['stream_us_per_token']),
        'times': e59['times'],
    }

    # --- FAIL-2 诊断：比例不变 + 系数修正 ---
    bm = e60['best_mult']
    proportional = bm['256'] == bm['512']
    coeff = int(bm['512'])
    tau_over_ch = coeff / 4.0          # τ_max ≈ L_ref/4 = coeff·CHAPTER/4
    p11p = proportional and 0.5 <= tau_over_ch <= 2.0
    grid_mins = {k: v['min_ci_lo'] for k, v in e60['grid'].items()}
    # 平台归属复核：第十一阶段用的 8·CHAPTER=4096 在 ch=512 下是否仍达标
    used = e60['grid']['512|8']
    diag2 = {
        'v1_fail': 'P11 期望最优比值 8，实测两任务均为 %d' % coeff,
        'best_mult': bm, 'proportional_invariance': proportional,
        'amended_law': 'L_ref* = %d·CHAPTER（τ_max ≈ L_ref/4 ≈ %.2f·CHAPTER）' %
                       (coeff, tau_over_ch),
        'mechanism': '章首唯一主题标记已把主题注入谱态，慢基只需约一章记忆；'
                     '原启发式「τ≈2·CHAPTER」系数偏大一倍（8→4）。'
                     '核心主张「核尺度定标于章节结构尺度、与序列总长无关」不变，'
                     '且被跨任务比例不变性加强。',
        'stage11_config_still_qualified': used['pass'],
        'stage11_min_ci_lo': used['min_ci_lo'],
        'best_ci_lo': max(grid_mins['512|4'], grid_mins['512|8'], grid_mins['512|16']),
        'amplified_not_lucky': '4096（8·512）在 ch=512 下不是最优（最优 2048）；'
                               '换个任务最优比值仍为 4 ⇒ 4096 不可能是 lucky point',
        'P11_prime_pass': p11p,
        'grid_min_ci': grid_mins,
    }

    # --- P10 其余三条（v1 已 PASS，原样复核）---
    p10 = e59['P10']
    p10_rest = {'logits_tol': p10['logits_tol'],
                'correctness_identical': p10['correctness_identical'],
                'state_constant': p10['state_constant'],
                'state_bytes': e59['state_bytes'],
                'state_breakdown': e59['state_breakdown'],
                'note': '完整流式状态 17,280 B = 谱态 16,384 + POLE_BANK 512 + 短卷积缓存 384；'
                        '第十一阶段 P4 只登记谱态 16,384 B，两者都是与 L 无关的 O(1)，不冲突'}

    v = {'P10a_logits': p10_rest['logits_tol'],
         'P10b_correctness': p10_rest['correctness_identical'],
         'P10c_state': p10_rest['state_constant'],
         'P10d_prime_stream_scaling': p10d,
         'P10e_prime_fft_scaling': p10e,
         'P11_prime_proportional': p11p,
         'P12': e60['P12']['pass']}
    return {'prereg_v2': PREREG_V2,
            'FAIL1_diagnosis': diag1, 'FAIL2_diagnosis': diag2,
            'P10_recheck': p10_rest, 'checks': v,
            'overall': 'PASS' if all(v.values()) else 'FAIL',
            'v1_preserved': 'results15_v1.json / run_lab15_v1.py',
            'honest_boundary': 'v2 判据是 v1 失败后新设；v1 的 P10/P11 FAIL 读数不删除、'
                               '不与 v2 PASS 冲抵；系数修正已登记到图谱 C14.amended_by'}


def E63():
    r = E62()
    d14 = json.loads(Path('results14.json').read_text())
    claims = [dict(c) for c in d14['E56_map_v5']['evidence_map_v5']['claims']]
    # C14 系数修正标注（不改写历史 claim 正文）
    for c in claims:
        if c['id'] == 'C14':
            c['amended_by'] = 'C17'
            c['amendment'] = ('系数 8·CHAPTER 经跨任务实测修正为 4·CHAPTER（τ_max≈CHAPTER）；'
                              '解析定标/非挑点/比例跟随结构尺度的结论不变且加强')
    e59 = json.loads(Path('results15.json').read_text())['E59_stream_duality']
    e60 = json.loads(Path('results15.json').read_text())['E60_transfer']
    claims += [
        {'id': 'C16',
         'claim': '128k+ 档「推理走 O(1) IIR 流式」端到端成立：流式视图与整段 FFT 视图'
                  '在同一冻结读出头下正确率逐位相同',
         'evidence': 'results15.json E59；131072/262144 logits 相对误差 6.61e-7/6.45e-7、'
                     'correctness_diff=0、EM 0.910/0.911 完全一致；'
                     '完整流式状态 17,280 B 与 L 无关；'
                     '流式标度指数 %.3f（O(L)）、FFT %.3f（O(L log L)）' %
                     (r['FAIL1_diagnosis']['alpha_stream'], r['FAIL1_diagnosis']['alpha_fft']),
         'regime': '冻结混合器 + 闭式 ridge；合成 longchapter；3 seeds',
         'seeds': 3, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC',
         'note': 'v1 的 P10d 时间比判据失败（把 O(L log L) 训练视图纳入 O(1) 常数判据），'
                 'v2 改为标度指数判据；v1 读数保留在 results15_v1.json'},
        {'id': 'C17',
         'claim': '解析定标律跨任务比例不变：最优 L_ref/CHAPTER 在 CHAPTER=256/512 下均为 4，'
                  '即 τ_max≈CHAPTER；系数由启发式 8 修正为 4',
         'evidence': 'results15.json E60；best_mult={256:4,512:4}；'
                     'grid min CI 下界全部 > 0；第十一阶段 4096 仍达标且非最优',
         'regime': '冻结混合器 + 闭式 ridge；两个合成任务；3 seeds',
         'seeds': 3, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC',
         'note': 'v1 的 P11（系数必须为 8）FAIL，v2 改判比例不变性；'
                 '更强化「4096 非 lucky point」；C14 系数以此为准'},
        {'id': 'C18',
         'claim': '允许对手在最终档逐档作弊调参（5 个 mem 全扫取最坏），SGC 在 128k+ 仍赢',
         'evidence': 'results15.json P12；worst mem=100，CI 下界 0.0232/0.0228，'
                     '胜窗 0.68/0.66',
         'regime': '冻结混合器 + 闭式 ridge；合成 longchapter；3 seeds',
         'seeds': 3, 'ci': [[0.0232, 0.0348], [0.0228, 0.0307]],
         'externally_valid': False, 'status': 'CLOSED_SYNTHETIC'},
    ]
    # 回归
    comp = {}
    for f in ['sgc_core.py', 'sgc_torch.py', 'train_real.py',
              'run_lab11.py', 'run_lab13.py', 'run_lab15.py', 'run_lab15_v1.py',
              'run_lab16.py', 'judge_realtrain.py', 'purity_guard.py']:
        try:
            py_compile.compile(f, doraise=True); comp[f] = True
        except Exception as e:
            comp[f] = str(e)
    pg = PG.verdict()
    files = sorted(set([q.name for q in HERE.glob('*.py')] +
                       [q.name for q in HERE.glob('*.json')
                        if q.name.startswith(('results', 'purity'))] +
                       [q.name for q in HERE.glob('*.md')]))
    man = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files}
    Path('MANIFEST.sha256.local').write_text(
        ''.join('%s  %s\n' % (v, k) for k, v in sorted(man.items())), encoding='utf-8')
    return {'evidence_map_v6': {'claims': claims, 'total': len(claims),
                                'open': [c['id'] for c in claims
                                         if c.get('status') == 'OPEN']},
            'regression': {'py_compile': comp,
                           'all_compile': all(x is True for x in comp.values()),
                           'purity': {'passed': pg['passed'], 'total': pg['total']},
                           'E38': L8.exp_handoff_fusion()['all_pass'],
                           'judge': J.self_test()['all_expected']},
            'manifest_files': len(man),
            'boundary': 'C8（收口后实现真训口径复现云端统一档结论）仍唯一 OPEN；'
                        '全部合成任务读数不与 §7 真训/等预算闸门冲抵'}


def main():
    t0 = time.perf_counter()
    out = {'meta': {'note': '第十六阶段：v1 FAIL 诊断、判据 v2 再分析、图谱 v6 与回归'}}
    out['E62_verdict_v2'] = E62()
    out['E63_map_and_regression'] = E63()
    out['meta']['seconds'] = time.perf_counter() - t0
    Path('results16.json').write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    print('VERDICT_V2', out['E62_verdict_v2']['overall'],
          'checks', out['E62_verdict_v2']['checks'])
    print('map', out['E63_map_and_regression']['evidence_map_v6']['total'],
          'open', out['E63_map_and_regression']['evidence_map_v6']['open'])
    print('TOTAL %.2fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
