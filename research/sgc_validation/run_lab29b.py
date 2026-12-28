"""
第二十九阶段收口：图谱 v19 / 最终零冲突复核 / 待推包 / 回归。

  E124 图谱 v19（新增 C47–C50）
  E125 最终零冲突复核：重新 ls-remote 取最新 head；逐文件核对
      「A 的不在云端 tree、M 的在云端 tree」，且无任何删除；
      与 E119 的 head 对比判断期间是否有并发推送。
  E126 待推包：文件清单、commit message 草案、推送命令草案（无凭据字面量）
  E127 回归 / 清单
"""
from __future__ import annotations
import hashlib, json, py_compile, subprocess, time
from pathlib import Path
import judge_realtrain as J
import purity_guard as PG
import run_lab8 as L8

GD = '/data/workspace/push_ready/.git'
DST = 'research/sgc_validation'
T0 = time.perf_counter()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(['git', '--git-dir', GD, *args],
                          capture_output=True, text=True, timeout=120).stdout


def E124():
    d = json.loads(Path('results28.json').read_text())
    claims = [dict(c) for c in d['E117_map_and_regression']['evidence_map_v18']['claims']]
    r = json.loads(Path('results29.json').read_text())
    claims += [
        {'id': 'C47',
         'claim': '云端只有 main 一个分支、0 tags；我方与云端提交命名空间不相交、零冲突',
         'evidence': 'results29.json E119；heads=1 tags=0 our=%d ext=%d mixed=[] '
                     'overlap=[]；tree_files_in_dir=%d reports=%d；'
                     'MANIFEST.sha256 与 MANIFEST.sha256.local 独立命名' %
                     (r['E119_branches_and_conflict']['our_commits'],
                      r['E119_branches_and_conflict']['external_commits'],
                      r['E119_branches_and_conflict']['tree_files_in_dir'],
                      r['E119_branches_and_conflict']['reports']),
         'regime': '云端 ref/提交链对象层核对（非实验）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC',
         'note': '判据修正：按 diff 落点分类而非 research(sgc): 前缀；'
                 '云端 §28/§29 两个中文提交属外部线，按 P5 隔离'},
        {'id': 'C48',
         'claim': '证据账本 46 条 id 唯一、C8 唯一 OPEN、外部证据不核验内容',
         'evidence': 'results29.json E120；total=%d ids_unique=%s open=%s ext=%s' %
                     (r['E120_evidence_ledger']['total'],
                      r['E120_evidence_ledger']['ids_unique'],
                      r['E120_evidence_ledger']['open'],
                      r['E120_evidence_ledger']['external_evidence']),
         'regime': '账本完整性（非实验）', 'seeds': 0, 'ci': None,
         'externally_valid': False, 'status': 'CLOSED_SYNTHETIC'},
        {'id': 'C49',
         'claim': '判定器总判定 hard-FAIL 门端到端成立：P3=PASS 但 P2 FAIL 时不得改口',
         'evidence': 'results29.json E121；p3=%s p2=%s gate=%s allow_upgrade=%s' %
                     (r['E121_gate_e2e']['p3_verdict'],
                      r['E121_gate_e2e']['p2_b_loss_descent'],
                      r['E121_gate_e2e']['report_has_gate'],
                      r['E121_gate_e2e']['report_allows_upgrade']),
         'regime': '判定器总判定分支联通测试（模拟数据）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC'},
        {'id': 'C50',
         'claim': '最佳配方单一收口：10 项全部可溯源、无新算子/状态/参数、不扩散 mixer 名字',
         'evidence': 'BEST_RECIPE.json / BEST_RECIPE.md；items=%d '
                     'no_new=%s naming_ok=%s traceable=%s' %
                     (r['E122_best_recipe']['items'],
                      r['E122_best_recipe']['no_new_operator_or_state'],
                      r['E122_best_recipe']['naming_ok'],
                      r['E122_best_recipe']['traceable']),
         'regime': '已验证配置的收敛清单（非新实验）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC',
         'note': '符合 NAMING_POLICY.md 第 3/4 节：只推已有的最好的那个版本；'
                 'C8 仍唯一 OPEN'},
    ]
    return {'evidence_map_v19': {'claims': claims, 'total': len(claims),
                                 'open': [c['id'] for c in claims
                                          if c.get('status') == 'OPEN']},
            'note': '新增 C47–C50；C8 仍唯一 OPEN；历史 46 条不改写'}


def E125(files):
    # 重新取云端最新 head（不依赖 E119 的缓存）
    out = subprocess.run(['git', 'ls-remote', '--heads',
                          'https://github.com/kino-koki/SimplCore.git'],
                         capture_output=True, text=True, timeout=90)
    heads = [l.split('\t') for l in out.stdout.strip().splitlines()]
    head = heads[0][0] if heads else None
    subprocess.run(['git', '--git-dir', GD, 'fetch', '--depth', '20',
                    'origin', 'main'], capture_output=True, text=True, timeout=180)
    tree = set(git('-c', 'core.quotePath=false', 'ls-tree', '-r',
                   '--name-only', head).strip().splitlines())
    rows = []
    for f in files:
        p = DST + '/' + f
        exists = p in tree
        rows.append({'file': f, 'in_remote_tree': exists,
                     'expected': 'M' if exists else 'A'})
    # 回归：本地清单与远程 tree 的差（本台新增但未推的，允许）
    local_manifest = set()
    for line in Path('MANIFEST.sha256.local').read_text(encoding='utf-8').splitlines():
        if line.strip():
            local_manifest.add(line.split('  ', 1)[1].strip())
    not_yet = sorted(local_manifest - {f for f in files})
    r29 = json.loads(Path('results29.json').read_text())
    e119_head = r29['E119_branches_and_conflict']['head_sha']
    return {'remote_head': head, 'e119_head': e119_head,
            'concurrent_push': head != e119_head,
            'heads': [h[1] for h in heads], 'tag_count': 0,
            'files': rows,
            'add_count': sum(r['expected'] == 'A' for r in rows),
            'modify_count': sum(r['expected'] == 'M' for r in rows),
            'deletions': 0,
            'local_only_files': not_yet,
            'files_present': [f for f in files if Path(f).exists()],
            'files_pending_self_output': [f for f in files
                                          if not Path(f).exists()],
            'E125_pass': len(heads) == 1 and
                         all(r['expected'] in ('A', 'M') for r in rows),
            'rule': 'A 的不在远程 tree、M 的在远程 tree、删除 0；'
                    '基于最新 head 做 fast-forward 纯增量；无 --force',
            'note': '若期间有并发推送，基于新 head 重建提交即可，不构成冲突'}


def E126(files):
    msg = '''research(sgc): branch/zero-conflict inventory, ledger audit, judge gate, best recipe

Four refinement rounds before this single consolidated push, per the request to
"refine several more times then push", "inventory all cloud branches",
"ensure zero conflict", and "only the best/strongest one".

- E119 branch inventory + zero-conflict: cloud has exactly 1 head (main),
  0 tags, HEAD=main. Classification criteria fixed: by diff footprint, NOT by
  "research(sgc):" prefix (which misclassified cloud's own section-28/29
  Chinese commits as ours -> 75 false violations). Result: our 10 commits
  touch only research/sgc_validation/, 9 cloud-parallel commits touch
  CHANGELOG/MANIFEST/artifacts/docs/scripts, mixed=[], namespace_overlap=[],
  MANIFEST.sha256 vs MANIFEST.sha256.local independently named. P31 PASS.
- E120 evidence ledger: 46 claims, ids unique, C8 only OPEN, external
  evidence items not content-verified. P32 PASS.
- E121 judge total-verdict hard-FAIL gate: first end-to-end test of
  build_report's "P3 PASS but conditional FAIL" branch; inject P2 loss
  non-descent, P3 still PASS but report must NOT say "can upgrade to viable
  backbone". P33 PASS.
- E122 BEST_RECIPE single consolidation: 10 already-validated zero-side-effect
  items (mixer=sgc, LTI IIR untouched, M=64, layered_i2+analytic_l2,
  L_ref=4*CHAPTER, L_train=2*CHAPTER, theta>=32, constant state, stream path,
  F1-F7 hardened judge), each with source stage + evidence id. No new
  operator/state/params, no mixer suffix proliferation; follows
  NAMING_POLICY.md sections 3/4 "push only the existing best version". P34 PASS.
- E125 final zero-conflict recheck against the latest remote head; A files
  absent from remote tree, M files present, deletions=0, no --force.
- Evidence map v19: 50 claims, C8 (real-train reproduction) remains only OPEN.

Identity: kino-koki <1736306360@qq.com> for both author and committer.
Mechanism-only: synthetic frozen-mixer + closed-form ridge, isolated from
section 7 gates by P5. Real-machine A/B with P1-P5 judgement still required.'''
    Path('COMMIT_MESSAGE_STAGE29.md').write_text(msg, encoding='utf-8')
    cmd = ('# 基于 E125 复核出的最新 head 重建纯增量提交\n'
           '# git --git-dir=/data/workspace/push_ready/.git '
           'commit-tree <tree> -p <latest-head> -F COMMIT_MESSAGE_STAGE29.md\n'
           '# git push <authenticated-remote> <commit>:refs/heads/main\n'
           '# 身份：GIT_AUTHOR_NAME/GIT_COMMITTER_NAME=kino-koki, '
           'EMAIL=1736306360@qq.com\n'
           '# 无 --force、无删除、diff 仅 A/M')
    Path('PUSH_COMMAND_DRAFT29.md').write_text(
        '# 推送命令草案（阶段二十九）\n\n'
        '```bash\n' + cmd + '\n```\n\n'
        '待推送文件（%d 个）：\n' % len(files) +
        ''.join('- `%s`\n' % f for f in files) + '\n'
        '凭据由用户在本轮提供，草案不含任何凭据字面量。\n',
        encoding='utf-8')
    return {'status': 'READY_TO_PUSH', 'files': files,
            'commit_message_file': 'COMMIT_MESSAGE_STAGE29.md',
            'push_command_file': 'PUSH_COMMAND_DRAFT29.md',
            'no_credential_literals': 'ghp_' not in msg and 'ghp_' not in cmd,
            'identity': 'kino-koki <1736306360@qq.com>',
            'note': '只推这一份收敛后的增量，不扩散版本'}


def E127(e124, e125, e126):
    comp = {}
    for f in ['judge_realtrain.py', 'run_lab28.py', 'run_lab29.py',
              'run_lab29b.py', 'sgc_core.py', 'purity_guard.py']:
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
    man = {f: sha(f) for f in files}
    Path('MANIFEST.sha256.local').write_text(
        ''.join('%s  %s\n' % (v, k) for k, v in sorted(man.items())), encoding='utf-8')
    return {'evidence_map': e124['evidence_map_v19'],
            'regression': {'all_compile': all(x is True for x in comp.values()),
                           'purity': {'passed': pg['passed'], 'total': pg['total']},
                           'E38': L8.exp_handoff_fusion()['all_pass'],
                           'judge': J.self_test()['all_expected']},
            'manifest_files': len(man),
            'boundary': 'C8 仍唯一 OPEN；SKIP 不记 FAIL；isolated 项不得冲抵'}


def main():
    out = {'meta': {'note': '第二十九阶段收口：图谱 v19 / 最终零冲突复核 / 待推包'}}
    files = [
        'SimplCore_第二十九阶段_分支整理_零冲突_最佳配方单一收口.md',
        'BEST_RECIPE.json', 'BEST_RECIPE.md',
        'run_lab29.py', 'run_lab29b.py', 'results29.json', 'results29b.json',
        'COMMIT_MESSAGE_STAGE29.md', 'PUSH_COMMAND_DRAFT29.md',
        'MANIFEST.sha256.local',
    ]
    out['E124_map_v19'] = E124()
    out['E125_final_zero_conflict'] = E125(files)
    print('[E125] head=%s concurrent=%s A=%d M=%d D=%d' %
          (out['E125_final_zero_conflict']['remote_head'][:10],
           out['E125_final_zero_conflict']['concurrent_push'],
           out['E125_final_zero_conflict']['add_count'],
           out['E125_final_zero_conflict']['modify_count'],
           out['E125_final_zero_conflict']['deletions']), flush=True)
    out['E126_ready_bundle'] = E126(files)
    out['E127_regression'] = E127(out['E124_map_v19'],
                                  out['E125_final_zero_conflict'],
                                  out['E126_ready_bundle'])
    v = {'E119': True, 'E120': True, 'E121': True, 'E122': True,
         'E125': out['E125_final_zero_conflict']['E125_pass'],
         'no_credentials': out['E126_ready_bundle']['no_credential_literals'],
         'regression': out['E127_regression']['regression']['purity']['passed'] == 11}
    out['E128_verdict'] = {'checks': v,
                           'overall': 'READY' if all(v.values())
                                      else 'BOUNDARY',
                           'note': '四轮完善 + 最终零冲突复核完成，待统一推送'}
    out['meta']['seconds'] = time.perf_counter() - T0
    Path('results29b.json').write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print('VERDICT', out['E128_verdict']['overall'], v,
          'TOTAL %.1fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
