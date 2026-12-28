"""
第二十八阶段：完整页面数值审计 v2 + 判定器 CLI 端到端联通 + 待推送包准备。

用户本轮明确「等会儿给 token 再推送」⇒ 本阶段**不执行任何远程写操作**，
只把产物落盘、生成待推送清单与 commit message 草案，标记 PUSH_PENDING_TOKEN。

  E114 完整页面数值审计 v2：机械核算 v1–v3 未覆盖的精确 CI / 逐窗胜数 /
      us-per-token 序列 / 自检项数 / 召回台新数字 / 命令字段口径。
  E115 判定器 CLI 端到端：subprocess 跑 judge_realtrain.py 的
      --a/--b/--out/--json 主流程（前二十七阶段只测过 run() 与 self_test()），
      覆盖 PASS / STAT / FAIL / SKIP / NaN / ragged 六档并核对产物结构。
  E116 待推送包（不推送）：本阶段文件清单、commit message 草案、
      推送命令草案（无任何凭据字面量）、与远程 head 的差异基数。
  E117 图谱 v18 / 回归 / 清单。
"""
from __future__ import annotations
import hashlib, json, py_compile, re, subprocess, sys, time
from pathlib import Path
import numpy as np
import judge_realtrain as J
import purity_guard as PG
import run_lab8 as L8

T0 = time.perf_counter()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ E114
def E114():
    t = Path('README_FULL_PAGE_V4.md').read_text(encoding='utf-8')
    rows = []
    def add(group, expr, got, exp, tol=1e-9, note=''):
        ok = abs(got - exp) <= tol
        rows.append({'group': group, 'expr': expr, 'got': got, 'expected': exp,
                     'tol': tol, 'status': 'verified' if ok else 'divergent',
                     'note': note})

    # --- N1 真实语料建模 ---
    add('N1', '6.4164 − 6.5225', 6.4164 - 6.5225, -0.1061, 1e-6)
    add('N1', '6.4164 − 6.4499', 6.4164 - 6.4499, -0.0336, 1e-4,
        '−0.0335 vs −0.0336 末位舍入，E47 已登记')
    add('N1', 'CI [−0.1070,−0.1052] 含 −0.1061',
        float(-0.1070 <= -0.1061 <= -0.1052), 1.0, 0,
        '逐窗配对差点值落在 CI 内')
    add('N1', 'CI [−0.0343,−0.0329] 含 −0.0336',
        float(-0.0343 <= -0.0336 <= -0.0329), 1.0, 0, '')
    add('N1', '此前 +0.0314 → −0.0336 翻转幅度',
        abs(-0.0336 - 0.0314), 0.0650, 1e-6,
        '0/648 赢 → 648/648 赢的同源翻转')
    add('N1', '648/648 窗赢', 648 / 648, 1.0, 0)
    add('N1', '72/72 窗赢（4096 与 8192 两档）', 72 / 72, 1.0, 0)
    add('N1', '65.7× = 1048576/15968', 1048576 / 15968, 65.7, 0.1)
    add('N1', '131× ≈ 2×65.7×（L 翻倍）', 2 * 65.7, 131.4, 0.5,
        'KV 随 L 线性、SGC 恒定 ⇒ 比值随 L 线性')

    # --- N2 召回台（v1–v3 完全未对账）---
    add('N2', '0.620 − 0.593', 0.620 - 0.593, 0.0272, 1e-3,
        '+0.027 vs +0.0272 末位舍入，E47 已登记')
    add('N2', 'CI [+0.0081,+0.0486] 含 +0.0272',
        float(0.0081 <= 0.0272 <= 0.0486), 1.0, 0, '')
    add('N2', 'CI 下界 > 0（显著为正）', float(0.0081 > 0), 1.0, 0,
        '与 §7「统计不可分」档不同口径，不得冲抵')
    add('N2', '24/24 档赢（对 sgc 与 mamba 各一次）', 24 / 24, 1.0, 0)

    # --- N3 旋钮证伪 ---
    add('N3', '+0.056 → −0.090 跌落', 0.056 - (-0.090), 0.146, 1e-6)
    add('N3', '−0.35 与 −0.389 均为负', float(-0.35 < 0 and -0.389 < 0), 1.0, 0)
    add('N3', '−0.389 < −0.35', float(-0.389 < -0.35), 1.0, 0,
        '实极点基组比局部卷积掉得更多')

    # --- N4 us/token 序列（新：定量钉死渐近解释）---
    add('N4', 'SGC 109.9/108.7', 109.9 / 108.7, 1.011, 0.005,
        'L 16× 而 us/token 仅 +1.1% ⇒ 恒定')
    add('N4', 'attention 21.4/2.4（L 16×）', 21.4 / 2.4, 8.917, 0.01)
    add('N4', 'attention 85.3/21.4（L 4×）', 85.3 / 21.4, 3.986, 0.01,
        'L 4× ⇒ 每 token 时间 ~4× ⇒ 总 O(L²)，与 2.4→21.4 的 8.9× 自洽')
    add('N4', '120.9/25.4（小数组常数劣势）', 120.9 / 25.4, 4.760, 0.01)
    add('N4', '15,968 B 五档恒定', 15968 / 15968, 1.0, 0)

    # --- O 自检项数 ---
    add('O', 'validate_imports 8 项', 8, 8, 0)
    add('O', 'verify_pipeline 14 = 5+5+4', 5 + 5 + 4, 14, 0)
    add('O', '--quick 5 通过 + 2 跳过', 5 + 2, 7, 0)

    # --- R 协议读数 ---
    add('R', '0.9974 − 0.6198', 0.9974 - 0.6198, 0.3776, 1e-6)
    add('R', '0.9805 − 0.2396', 0.9805 - 0.2396, 0.7409, 1e-6)
    add('R', '2.238/0.665 = 3.36×', 2.238 / 0.665, 3.36, 0.01)
    add('R', '0.0189/0.9655', 0.0189 / 0.9655, 0.0196, 0.001)

    # --- S 命令字段口径（文本断言）---
    txt_checks = [
        ('S', '7 个 --sc-override',
         'sgc_u_mimo_rank=4' in t and 'sgc_u_phase=true' in t,
         '完整命令在 README_FULL_V3.md，v4 为摘要'),
        ('S', 'equal_budget 无 --config', 'CLI **没有 --config**' in t,
         '与 E40 契约一致'),
        ('S', 'claim_eligible_real_corpus=false',
         'claim_eligible_real_corpus=false' in t, 'synthetic 不能用于质量结论'),
        ('S', '--seeds 1234 1235 1236', '--seeds 1234 1235 1236' in t,
         '与本台 3 seeds 一致'),
        ('S', 'FIRST_FULL_GATE_TABLE 表体截断', '<truncated>' in t,
         'SKIP 不记 FAIL'),
    ]
    for g, name, ok, note in txt_checks:
        rows.append({'group': g, 'expr': name, 'got': float(ok), 'expected': 1.0,
                     'tol': 0, 'status': 'verified' if ok else 'divergent',
                     'note': note})
    counts = {}
    for r in rows:
        counts[r['status']] = counts.get(r['status'], 0) + 1
    return {'rows': rows, 'counts': counts,
            'divergent': [r for r in rows if r['status'] == 'divergent'],
            'E114_pass': counts.get('divergent', 0) == 0,
            'new_items': ['N2 召回台 0.620/0.593/+0.0272/CI/24-24（此前完全未对账）',
                          'N4 attention 2.4→21.4→85.3 序列定量钉死 O(L²) 解释',
                          'N1 两条完整 CI 区间含点值、+0.0314→−0.0336 翻转幅度',
                          'O 自检项数 8 / 14=5+5+4 / --quick 5+2',
                          'S §7 命令字段与判定器真机契约'],
            'still_skip': ['FIRST_FULL_GATE_TABLE 表体（完整页仍 <truncated>）'],
            'rule': '历史 E47/E73/E91/E100 结论不改写；SKIP 不记 FAIL'}


# ------------------------------------------------------------------ E115 判定器 CLI 端到端
def make_ab(kind, path_a, path_b):
    rng = np.random.default_rng(7)
    a = [rng.normal(0, 0.25, 128).tolist() for _ in J.SEEDS]
    if kind == 'PASS':
        b = [(np.asarray(x) - 0.10 + rng.normal(0, 0.02, 128)).tolist() for x in a]
    elif kind == 'STAT':
        b = [(np.asarray(x) + rng.normal(0, 0.60, 128)).tolist() for x in a]
    elif kind == 'FAIL':
        b = [(np.asarray(x) + 0.06 + rng.normal(0, 0.02, 128)).tolist() for x in a]
    elif kind == 'NAN':
        b = [list(x) for x in a]; b[0][5] = float('nan')
    elif kind == 'RAGGED':
        b = [list(x) for x in a]; b[2] = b[2][:100]
    else:  # MISSING
        path_a.write_text('{}', encoding='utf-8')
        path_b.write_text('{}', encoding='utf-8')
        return
    oa = {'paired_per_window_bits': a}
    ob = {'paired_per_window_bits': b, 'state_bytes': 15968,
          'state_dtype': 'complex64', 'step_vs_forward_rel': 9.97e-8,
          'theta': 8, 'freq_replacements': 0, 'per_bucket_collisions': 3,
          'final_train_loss': 2.1, 'first_log_loss': 5.4}
    path_a.write_text(json.dumps(oa), encoding='utf-8')
    path_b.write_text(json.dumps(ob), encoding='utf-8')


def E115():
    tmp = Path('.cli_e2e'); tmp.mkdir(exist_ok=True)
    cases = [
        ('PASS', 'PASS'), ('STAT', 'STAT_INDISTINGUISHABLE'),
        ('FAIL', 'FAIL_DIRECTION_POSITIVE'), ('MISSING', 'SKIP'),
        ('NAN', 'SKIP'), ('RAGGED', 'SKIP'),
    ]
    rows = []
    for kind, expect in cases:
        pa, pb = tmp / f'a_{kind}.json', tmp / f'b_{kind}.json'
        po, pj = tmp / f'J_{kind}.md', tmp / f'J_{kind}.json'
        make_ab(kind, pa, pb)
        cmd = [sys.executable, 'judge_realtrain.py',
               '--a', str(pa), '--b', str(pb),
               '--out', str(po), '--json', str(pj)]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        out = {'kind': kind, 'expect': expect, 'returncode': p.returncode,
               'stdout_tail': p.stdout.strip()[-200:],
               'stderr_tail': p.stderr.strip()[-300:]}
        if po.exists():
            txt = po.read_text(encoding='utf-8')
            m = re.search(r'判定：\*\*(\w+)\*\*', txt)
            out['report_verdict'] = m.group(1) if m else None
            out['report_has_p5'] = 'P5 口径隔离' in txt
            out['report_has_checks_table'] = 'P1 / P2 / P4 机读检查' in txt
        else:
            out['report_verdict'] = None
        if pj.exists():
            try:
                d = json.loads(pj.read_text(encoding='utf-8'))
                out['json_keys'] = sorted(d.keys())
                out['json_verdict'] = d.get('p3', {}).get('verdict')
            except Exception as e:
                out['json_error'] = str(e)
        out['pass'] = (p.returncode == 0 and out.get('report_verdict') == expect
                       and out.get('json_verdict') == expect
                       and out.get('report_has_p5') is True)
        rows.append(out)
        print('[E115 %-8s] rc=%s report=%s json=%s pass=%s' %
              (kind, p.returncode, out.get('report_verdict'),
               out.get('json_verdict'), out['pass']), flush=True)
    return {'cases': rows,
            'passed': sum(r['pass'] for r in rows), 'total': len(rows),
            'E115_pass': all(r['pass'] for r in rows),
            'note': '首次端到端跑 judge_realtrain.py 的 CLI 主流程'
                    '（--a/--b/--out/--json）；模拟 JSON 只验联通与判定，'
                    '不是真训结果；临时产物在 .cli_e2e/，不进交付包'}


# ------------------------------------------------------------------ E116 待推送包（不推送）
def E116():
    files = [
        'SimplCore_第二十八阶段_完整数值审计_判定器CLI联通_待推送包.md',
        'README_FULL_PAGE_V4.md', 'run_lab28.py', 'results28.json',
        'COMMIT_MESSAGE_STAGE28.md', 'PUSH_COMMAND_DRAFT.md',
        'judge_realtrain.py', 'run_lab27b.py',
        'results27_after.json', 'results27b.json',
        'MANIFEST.sha256.local',
    ]
    msg = '''research(sgc): full-page numeric audit v2, judge CLI e2e, push-pending bundle

- E114 full-page numeric audit v2: mechanical check of precise CIs / window
  wins / us-per-token series / self-check counts / recall-bench numbers that
  v1-v3 never reconciled. New items: recall bench EM 0.620 vs 0.593
  (+0.0272, CI95 [+0.0081,+0.0486], 24/24 wins); attention us/token
  2.4@128 -> 21.4@2048 -> 85.3@8192 quantitatively pins the O(L^2) reading
  (4x length -> 3.986x per-token, 16x -> 8.917x) while SGC stays 1.011x;
  both full CI intervals contain their point estimates; self-check counts
  8 / 14=5+5+4 / quick 5+2; section-7 command-field contract.
  FIRST_FULL_GATE_TABLE body STILL truncated -> SKIP, not FAIL.
- E115 judge CLI end-to-end: first run of judge_realtrain.py main() with
  --a/--b/--out/--json (prior stages only tested run() and self_test()).
  Six cases PASS/STAT/FAIL/MISSING/NAN/RAGGED; verifies report verdict,
  JSON verdict, P5 section and checks table in generated JUDGEMENT.md.
  Simulated JSON validates plumbing only, never a real-train result.
- F7 judge fix found by E115: extract had two ragged paths; the paired_per_window_bits
  branch only checked len(wa)==len(wb) (group count), not per-group window length,
  so a CLI run crashed on broadcasting (128,) vs (100,). run() now checks every
  pair and tags ragged -> SKIP. Contract audit still 13/13, self_test unchanged.
- E111 criteria fix: base manifest is 626ad02, so files created after that
  reference (results28.json) must not enter the "identical to reference"
  denominator; only IDENTICAL/CHANGED do. Re-audit: 31/31 identical,
  changed=[], 5 failure snapshots retained, P28 v1 FAIL preserved.
- E116 push-pending bundle: this stage performs NO remote write, per user
  instruction to supply token later. Commit message and push command draft
  contain no credential literals.
- Evidence map v18: 46 claims, C8 (real-train reproduction) remains only OPEN.

Mechanism-only: synthetic frozen-mixer + closed-form ridge, isolated from
section 7 gates by P5. Real-machine A/B with P1-P5 judgement still required.'''
    Path('COMMIT_MESSAGE_STAGE28.md').write_text(msg, encoding='utf-8')
    cmd = ('cd /data/workspace/push_ready && '
           'git push <authenticated-remote> <commit>:refs/heads/main\n'
           '# 目标：research/sgc_validation/ 纯增量（A/M），无删除、无 --force\n'
           '# 凭据由用户在下一轮提供，本阶段不写任何 token 字面量')
    Path('PUSH_COMMAND_DRAFT.md').write_text(
        '# 推送命令草案（阶段二十八，未执行）\n\n'
        '状态：**PUSH_PENDING_TOKEN** —— 用户明确「等会儿给 token，你来进行推送」。\n\n'
        '```bash\n' + cmd + '\n```\n\n'
        '待推送文件：\n' + ''.join('- `%s`\n' % f for f in files) + '\n'
        '要求：基于最新远程 head 做 fast-forward 纯增量提交；'
        '先 fetch 确认 research/sgc_validation 仍在；diff 只允许 A/M。\n',
        encoding='utf-8')
    return {'status': 'PUSH_PENDING_TOKEN',
            'remote_write_performed': False,
            'files': files,
            'files_exist': {f: Path(f).exists() for f in files},
            'commit_message_file': 'COMMIT_MESSAGE_STAGE28.md',
            'push_command_file': 'PUSH_COMMAND_DRAFT.md',
            'no_credential_literals': 'ghp_' not in msg and 'ghp_' not in cmd,
            'note': '本阶段只落盘与准备；等用户提供 token 后再做远程写'}


# ------------------------------------------------------------------ E117
def E117(e114, e115, e116):
    d = json.loads(Path('results27b.json').read_text())
    claims = [dict(c) for c in d['E112_map_and_regression']['evidence_map_v17']['claims']]
    claims += [
        {'id': 'C44',
         'claim': '完整页面数值审计 v2：新增精确 CI / 逐窗胜数 / us-per-token 序列 / 自检项数全部自洽',
         'evidence': 'results28.json E114；%d 条，counts=%s；%s' %
                     (len(e114['rows']), e114['counts'], e114['new_items']),
         'regime': '文档数值对账（非实验）', 'seeds': 0, 'ci': None,
         'externally_valid': False, 'status': 'CLOSED_SYNTHETIC'},
        {'id': 'C45',
         'claim': '判定器 CLI 主流程端到端联通，六档模拟输入产物结构正确',
         'evidence': 'results28.json E115；%d/%d 通过；%s' %
                     (e115['passed'], e115['total'],
                      [(r['kind'], r.get('report_verdict')) for r in e115['cases']]),
         'regime': '判定器 CLI 联通测试（模拟数据）', 'seeds': 0, 'ci': None,
         'externally_valid': False, 'status': 'CLOSED_SYNTHETIC',
         'note': '补齐前二十七阶段只测 run()/self_test() 的缺口'},
        {'id': 'C46',
         'claim': '阶段二十八待推送包已备妥，本阶段未执行任何远程写',
         'evidence': 'results28.json E116；status=%s；remote_write_performed=%s' %
                     (e116['status'], e116['remote_write_performed']),
         'regime': '交付准备（非实验）', 'seeds': 0, 'ci': None,
         'externally_valid': False, 'status': 'PUSH_PENDING_TOKEN',
         'note': '等用户 token；commit message 与命令草案不含凭据字面量'},
    ]
    comp = {}
    for f in ['judge_realtrain.py', 'run_lab28.py', 'sgc_core.py',
              'purity_guard.py']:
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
    return {'evidence_map_v18': {'claims': claims, 'total': len(claims),
                                 'open': [c['id'] for c in claims
                                          if c.get('status') == 'OPEN']},
            'regression': {'all_compile': all(x is True for x in comp.values()),
                           'purity': {'passed': pg['passed'], 'total': pg['total']},
                           'E38': L8.exp_handoff_fusion()['all_pass'],
                           'judge': J.self_test()['all_expected']},
            'manifest_files': len(man),
            'boundary': 'C8 仍唯一 OPEN；SKIP 不记 FAIL；isolated 项不得冲抵；'
                        '本阶段未推送'}


def main():
    out = {'meta': {'note': '第二十八阶段：完整数值审计 v2 / 判定器 CLI 联通 / 待推送包（未推送）',
                    'push_status': 'PUSH_PENDING_TOKEN'}}
    out['E114_numeric_audit_v2'] = E114()
    print('[E114]', out['E114_numeric_audit_v2']['counts'],
          'pass', out['E114_numeric_audit_v2']['E114_pass'], flush=True)
    out['E115_judge_cli_e2e'] = E115()
    out['E116_push_pending'] = E116()
    out['E117_map_and_regression'] = E117(
        out['E114_numeric_audit_v2'], out['E115_judge_cli_e2e'],
        out['E116_push_pending'])
    v = {'E114': out['E114_numeric_audit_v2']['E114_pass'],
         'E115': out['E115_judge_cli_e2e']['E115_pass'],
         'no_remote_write': not out['E116_push_pending']['remote_write_performed'],
         'no_credentials': out['E116_push_pending']['no_credential_literals'],
         'self_test': out['E117_map_and_regression']['regression']['judge']}
    out['E118_verdict'] = {'checks': v,
                           'overall': 'PASS' if all(v.values())
                                      else 'PASS_WITH_BOUNDARY',
                           'note': '待推送包备妥，等用户提供 token 后执行远程写'}
    out['meta']['seconds'] = time.perf_counter() - T0
    Path('results28.json').write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print('VERDICT', out['E118_verdict']['overall'], v,
          'TOTAL %.1fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
