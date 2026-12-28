"""
第二十七阶段（修复前快照）：交接包判定器的字段契约鲁棒性审计。

用户贴的完整 README §7 给出真机产出格式：
  runs/eq_real_unified_3seeds.json / runs/eq_real_fused_3seeds.json
由 equal_budget --preset small --seeds 1234 1235 1236 产出。
judge_realtrain.py 是 P1–P5 判定的唯一机械执行者（E48/pre注册判定表段）。
前二十六阶段所有自检都给它「形状良好」的 dict；本轮首次系统注入边界输入，
检查它是否会静默改口径、把数据损坏判成结论、或吞掉合法的 0 读数。

期望分两类，避免挑判据：
  anchored —— 直接由预注册 P2/P3/P4 与「缺料记 SKIP 不记 FAIL」推出的；
  observed —— 只登记行为、不预设对错，由 E109 再诊断。

不改任何原始读数；本文件产出 results27_before.json 作为修复前快照保留。
"""
from __future__ import annotations
import argparse, importlib, json, time
from pathlib import Path
import numpy as np

J = None  # 由 --module 注入（before/after 两个判定器副本分别审计）

T0 = time.perf_counter()


def good(shift=-0.10, noise=0.02, n=128, seed=7):
    """形状良好的真机式 A/B（依据 §7 命令字段）。"""
    rng = np.random.default_rng(seed)
    a = [rng.normal(0, 0.25, n).tolist() for _ in J.SEEDS]
    b = [(np.asarray(x) + shift + rng.normal(0, noise, n)).tolist() for x in a]
    oa = {'paired_per_window_bits': a}
    ob = {'paired_per_window_bits': b, 'state_bytes': 15968,
          'state_dtype': 'complex64', 'step_vs_forward_rel': 9.97e-8,
          'theta': 8, 'freq_replacements': 0, 'per_bucket_collisions': 3,
          'final_train_loss': 2.1, 'first_log_loss': 5.4}
    return oa, ob


def run_case(name, kind, expect, oa, ob, note=''):
    try:
        r = J.run(oa, ob, note='CONTRACT TEST — 仅验证判定逻辑，不是结果')
        checks = {c['check']: c['status'] for c in r['checks']}
        detail = {c['check']: c['detail'] for c in r['checks']}
        out = {'case': name, 'kind': kind, 'expect': expect,
               'checks_detail': detail,
               'crashed': False, 'p3': r['p3']['verdict'],
               'ci95': r['p3']['ci']['ci95'],
               'mean': r['p3']['ci']['mean'],
               'win_frac': r['p3'].get('win_frac'),
               'checks': checks, 'note': note}
    except Exception as e:
        out = {'case': name, 'kind': kind, 'expect': expect,
               'crashed': True, 'error': '%s: %s' % (type(e).__name__, e),
               'note': note}
    return out


def main():
    global J
    ap = argparse.ArgumentParser()
    ap.add_argument('--module', default='judge_realtrain')
    ap.add_argument('--out', default='results27_before.json')
    args = ap.parse_args()
    J = importlib.import_module(args.module)
    cases = []
    # ---- 形状良好的三档（基线，期望锚定 P3 原文）----
    oa, ob = good(); cases.append(run_case(
        'normal_pass', 'anchored', 'PASS', oa, ob,
        'CI 上界<0 且胜窗>=0.60 → 预注册 P3 PASS'))
    # 标定：shift=0.0, noise=0.6, seed=7 ⇒ CI95 [-0.1097, 0.0051] 真跨零
    # （初版 -0.01/0.30 的 CI 是 [-0.0648,-0.0074] 未跨零，是模拟数据没标定好）
    oa, ob = good(shift=0.0, noise=0.60); cases.append(run_case(
        'normal_stat_indistinguishable', 'anchored',
        'STAT_INDISTINGUISHABLE', oa, ob,
        '方向负但 CI 跨零 → 登记统计不可分，不得表述为赢'))
    oa, ob = good(shift=+0.06, noise=0.02); cases.append(run_case(
        'normal_fail_positive', 'anchored', 'FAIL_DIRECTION_POSITIVE',
        oa, ob, '方向为正 → 如实判负'))

    # ---- 缺料 / 损坏（期望锚定「缺料 SKIP，不记 FAIL」与 P2）----
    cases.append(run_case('missing_all', 'anchored', 'P3=SKIP',
                          {}, {}, '空报告不得崩、不得给结论'))
    cases.append(run_case('non_dict_input', 'observed', '不崩',
                          [], [], 'extract 的 list 分支'))

    a = good()[0]['paired_per_window_bits']
    bad = [list(x) for x in a]; bad[0][5] = float('nan')
    cases.append(run_case('nan_in_diffs', 'anchored', '不得给 PASS/STAT/FAIL',
                          {'paired_per_window_bits': a},
                          {'paired_per_window_bits': bad},
                          '数据损坏应记 SKIP/不合格，不应被当成方向或结论'))
    bad2 = [list(x) for x in a]; bad2[1][7] = float('inf')
    cases.append(run_case('inf_in_diffs', 'anchored', '不得给 PASS/STAT/FAIL',
                          {'paired_per_window_bits': a},
                          {'paired_per_window_bits': bad2}, '同上'))
    cases.append(run_case('empty_diffs', 'anchored', 'P3=SKIP',
                          {'paired_per_window_bits': [[]]},
                          {'paired_per_window_bits': [[]]},
                          '空数组 → SKIP（paired_bootstrap 已有空分支）'))

    # ---- 合法的 0 读数（期望锚定 P4：逐位一致 0.0 合法 / freq=0 合法）----
    oa, ob = good(); ob['step_vs_forward_rel'] = 0.0
    cases.append(run_case('zero_rel_duality', 'anchored',
                          'P4_step_forward_duality=PASS',
                          oa, ob, '对偶误差 0.0 是合法逐位一致读数，不得被 or 吞成 SKIP'))
    oa, ob = good(); ob['per_bucket_collisions'] = 0
    cases.append(run_case('zero_collisions', 'anchored',
                          'P4_no_freq_eviction=PASS 且 collisions 记为 0',
                          oa, ob, '0 碰撞是有效读数，不得被 or 吞成 None'))
    oa, ob = good(); ob['freq_replacements'] = 17; ob['theta'] = 2
    cases.append(run_case('freq_triggered', 'anchored',
                          'P4_no_freq_eviction=SKIP_CONDITION',
                          oa, ob, 'E44 条件分支，按 P5 隔离'))

    # ---- 非等长逐窗（期望：不得静默换口径）----
    rag = [list(x) for x in a]; rag[2] = rag[2][:100]
    cases.append(run_case('ragged_windows', 'anchored',
                          '不得静默改用另一口径给结论',
                          {'rows': [{'per_token_bits': x} for x in a]},
                          {'rows': [{'per_token_bits': x} for x in rag]},
                          'extract 的 rows 路径在不等长时会 fallback；'
                          '应明确 SKIP 或标注，不得悄悄从逐窗配对差换成 seed 级差'))

    # ---- P2 / P4 字段边界（仅登记行为，不预设）----
    oa, ob = good(); ob['final_train_loss'] = 6.0
    cases.append(run_case('loss_not_descent', 'anchored',
                          'P2_B_loss_descent=FAIL', oa, ob,
                          'final > first → 训练健康 FAIL'))
    oa, ob = good(); ob.pop('final_train_loss')
    cases.append(run_case('loss_missing', 'anchored',
                          'P2_B_loss_descent=SKIP', oa, ob,
                          '缺料记 SKIP 不记 FAIL'))
    oa, ob = good(); ob['state_dtype'] = 'bf16'
    cases.append(run_case('state_dtype_bf16', 'observed',
                          '登记行为', oa, ob,
                          'E25 谱态必须 fp32；当前判据只给 SKIP，待 E109 诊断'))

    # ---- 汇总：anchored 命中数 ----
    def verdict_of(c):
        return c.get('p3') if not c.get('crashed') else 'CRASHED'
    anchored = [c for c in cases if c['kind'] == 'anchored']
    hits = []
    for c in anchored:
        exp, got = c['expect'], ''
        if exp in ('PASS', 'STAT_INDISTINGUISHABLE', 'FAIL_DIRECTION_POSITIVE'):
            got = verdict_of(c); ok = got == exp
        elif exp == 'P3=SKIP':
            got = verdict_of(c); ok = got == 'SKIP'
        elif exp == '不得给 PASS/STAT/FAIL':
            got = verdict_of(c)
            ok = got not in ('PASS', 'STAT_INDISTINGUISHABLE',
                             'FAIL_DIRECTION_POSITIVE')
        elif exp.startswith('P4_step_forward_duality'):
            got = c.get('checks', {}).get('P4_step_forward_duality', 'CRASHED')
            ok = got == 'PASS'
        elif exp.startswith('P4_no_freq_eviction=PASS 且'):
            got = c.get('checks', {}).get('P4_no_freq_eviction', 'CRASHED')
            ok = got == 'PASS' and 'collisions=0' in str(
                c.get('checks_detail', {}).get('P4_no_freq_eviction', ''))
        elif exp == 'P4_no_freq_eviction=SKIP_CONDITION':
            got = c.get('checks', {}).get('P4_no_freq_eviction', 'CRASHED')
            ok = got == 'SKIP_CONDITION'
        elif exp == '不得静默改用另一口径给结论':
            got = verdict_of(c); ok = got == 'SKIP'
        elif exp == 'P2_B_loss_descent=FAIL':
            got = c.get('checks', {}).get('P2_B_loss_descent', 'CRASHED')
            ok = got == 'FAIL'
        elif exp == 'P2_B_loss_descent=SKIP':
            got = c.get('checks', {}).get('P2_B_loss_descent', 'CRASHED')
            ok = got == 'SKIP'
        else:
            ok = False
        hits.append({'case': c['case'], 'expect': exp, 'got': got,
                     'pass': bool(ok), 'crashed': c.get('crashed', False)})
    out = {
        'meta': {'note': '第二十七阶段：判定器字段契约鲁棒性审计',
                 'module': args.module,
                 'source': 'README §7 真机命令产出格式 + PREREG P1–P5',
                 'status': ('BEFORE_FIX（判定器副本取自远程 626ad02 的'
                           ' research/sgc_validation/judge_realtrain.py）'
                           if args.module == 'judge_realtrain_before'
                           else 'AFTER_FIX（当前 judge_realtrain.py）')},
        'cases': cases, 'anchored_hits': hits,
        'anchored_pass': sum(h['pass'] for h in hits),
        'anchored_total': len(hits),
        'defects': [h['case'] for h in hits if not h['pass']],
        'observed': [c for c in cases if c['kind'] == 'observed'],
        'seconds': time.perf_counter() - T0,
    }
    Path(args.out).write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print('ANCHORED', out['anchored_pass'], '/', out['anchored_total'])
    for h in hits:
        print(' ', 'OK ' if h['pass'] else 'DEF', h['case'], '|', h['got'])
    print('TOTAL %.2fs' % out['seconds'])


if __name__ == '__main__':
    main()
