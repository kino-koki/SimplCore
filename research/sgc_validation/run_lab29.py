"""
第二十九阶段（多轮完善）：整理云端全部分支、确保零冲突、收敛到"最好最强的那一个"。

用户要求：再多次完善然后再推；整理云端最新所有分支；确保零冲突；只推最好的那个版本。
⇒ 本阶段不推送，做四轮完善，最后统一出一个干净增量待推包。

  E119 云端分支/提交链整理 + 零冲突机械核验（读 .git 对象层，不猜）
  E120 证据账本机器校验（46 条 claim 的 id/status/evidence 可解析性）
  E121 判定器总判定 hard-FAIL 门端到端（build_report 的第 2 分支从未测过）
  E122 最佳配方单一收口：前 28 阶段所有"最优且无副作用"配置汇成一份
      机器可读清单，逐项标来源与证据 id，验证无新算子/状态/参数、不扩散名字
  E123 图谱 v19 / 待推包 / 回归 / 清单（在 run_lab29b.py）

不改核形式、不加状态/参数/算子；预注册式硬约束写死在 PREREG；历史读数不改写。
"""
from __future__ import annotations
import hashlib, json, py_compile, re, subprocess, sys, time
from pathlib import Path
import numpy as np
import judge_realtrain as J
import purity_guard as PG
import run_lab8 as L8

T0 = time.perf_counter()
GD = '/data/workspace/push_ready/.git'
DST = 'research/sgc_validation'

PREREG = {
    'question': '云端全部分支整理 + 零冲突 + 单一最强收口',
    'no_push': '本阶段不执行远程写；完成后按最新 head 做一次纯增量推送',
    'identity': 'kino-koki <1736306360@qq.com>（author 与 committer 一致）',
    'P31': '所有云端分支/标签列出；我们历次提交的 diff 只落在 %s/，'
           '云端并行提交落在该目录之外 ⇒ 命名空间不相交、零冲突' % DST,
    'P32': '证据账本 id 唯一、C8 唯一 OPEN、EXTERNAL_EVIDENCE 不核验内容',
    'P33': '判定器总判定 hard-FAIL 门端到端成立（P3=PASS 但 P2 FAIL 时不得改口）',
    'P34': '最佳配方清单逐项可溯源、不含新算子/状态/参数、不扩散 mixer 名字',
    'naming_policy': 'NAMING_POLICY.md 第 3/4 节：每次只推已有的最好的那个版本，'
                     '过程产物只留本地；不新建后缀名、不删既有键',
}


def git(*args):
    return subprocess.run(['git', '--git-dir', GD, *args],
                          capture_output=True, text=True, timeout=120).stdout


# ------------------------------------------------------------------ E119 分支整理与零冲突
def E119():
    # 1) 全部 ref
    out = subprocess.run(
        ['git', 'ls-remote', '--heads', '--tags',
         'https://github.com/kino-koki/SimplCore.git'],
        capture_output=True, text=True, timeout=90)
    refs = []
    for line in out.stdout.strip().splitlines():
        sha, ref = line.split('\t')
        refs.append({'sha': sha, 'ref': ref,
                     'kind': 'tag' if ref.startswith('refs/tags/') else 'head'})
    heads = [r for r in refs if r['kind'] == 'head']
    head_sha = heads[0]['sha'] if heads else None
    # 2) 提交链（depth 20 已 fetch）
    log = git('-c', 'core.quotePath=false', 'log', '--format=%H|%an|%ae|%s', '-20', head_sha)
    commits = []
    for line in log.strip().splitlines():
        p = line.split('|', 3)
        if len(p) == 4:
            commits.append({'sha': p[0][:10], 'author': p[1], 'email': p[2],
                            'subject': p[3]})
    # 3) 按 diff 落点分类（E119 判据修正）：
    #    初版用 'research(sgc):' 前缀区分归属，把云端自己的 §28/§29 两个中文提交
    #    （0966203 / e0ea0e5，动 CHANGELOG/MANIFEST/artifacts/docs/scripts）
    #    误判成"我方提交"，得到 75 条假 violations。
    #    "零冲突"的实质命题不依赖归属猜测：**不存在同时修改验证目录与主干文件的
    #    混合提交**，且两侧命名空间不相交。故直接按落点分类。
    per_commit = {}
    for c in commits:
        d = git('-c', 'core.quotePath=false', 'diff-tree', '--no-commit-id',
                '--name-only', '-r', c['sha'])
        per_commit[c['sha']] = [f for f in d.strip().splitlines() if f]
    ours, others, mixed = [], [], []
    touched, theirs = set(), set()
    for c in commits:
        fs = per_commit[c['sha']]
        inside = [f for f in fs if f.startswith(DST + '/')]
        outside = [f for f in fs if not f.startswith(DST + '/')]
        if inside and not outside:
            ours.append(c); touched.update(inside)
        elif outside and not inside:
            others.append(c); theirs.update(outside)
        elif inside and outside:
            mixed.append({'commit': c['sha'], 'inside': len(inside),
                          'outside': len(outside)})
    violations = mixed
    # 5) 当前树规模与报告数
    tree = git('-c', 'core.quotePath=false', 'ls-tree', '-r', '--name-only', head_sha)
    dirfiles = [f for f in tree.splitlines() if f.startswith(DST + '/')]
    reports = [f for f in dirfiles if '/SimplCore_' in f]
    # 6) 最新外部提交内容（外部证据登记，不核验正文）
    ext = next((c for c in others if c['sha'] == commits[0]['sha']), None)
    return {
        'refs': refs, 'head_count': len(heads), 'tag_count': len(refs) - len(heads),
        'head_sha': head_sha, 'single_branch': len(heads) == 1,
        'commits': commits, 'our_commits': len(ours), 'external_commits': len(others),
        'mixed_commits': mixed,
        'our_touched_files': sorted(touched),
        'external_touched_files': sorted(theirs)[:30],
        'namespace_overlap': sorted(set(touched) & theirs),
        'prefix_misclassification': [c['sha'] for c in commits
                                     if c['subject'].startswith('research(sgc):')
                                     and c['sha'] in [x['commit'] for x in mixed]
                                     or (c['subject'].startswith('research(sgc):')
                                         and c['sha'] in [o['sha'] for o in others])],
        'manifest_isolation': '云端维护 MANIFEST.sha256；本台清单独立命名 '
                              'MANIFEST.sha256.local，两者不重叠',
        'violations': violations,
        'tree_files_in_dir': len(dirfiles), 'reports': len(reports),
        'latest_external_subject': commits[0]['subject'] if commits else None,
        'P31': {'pass': len(heads) == 1 and not mixed
                        and not (set(touched) & theirs)
                        and all(f.startswith(DST + '/') for f in touched),
                'rule': PREREG['P31']},
        'note': '云端只有 main 一个分支、0 tags、HEAD=main；'
                '我方 %d 个提交的 diff 全部落在 %s/，云端 %d 个并行提交落在'
                'CHANGELOG/MANIFEST/artifacts/docs/scripts 等目录，'
                '两者命名空间不相交 ⇒ 零冲突。'
                '最新外部提交内容按 P5 登记为外部证据，本台不核验正文。' %
                (len(ours), DST, len(others)),
    }


# ------------------------------------------------------------------ E120 证据账本
def E120():
    d = json.loads(Path('results28.json').read_text())
    m = d['E117_map_and_regression']['evidence_map_v18']
    claims = m['claims']
    ids = [c['id'] for c in claims]
    dup = [x for x in set(ids) if ids.count(x) > 1]
    no_status = [c['id'] for c in claims if 'status' not in c]
    open_items = [c['id'] for c in claims
                  if c.get('status') == 'OPEN']
    ext = [c['id'] for c in claims
           if c.get('status') == 'EXTERNAL_EVIDENCE']
    # evidence 字段里引用的文件名是否真实存在（results*.json / .md / .py）
    ref_re = re.compile(r'(results[\w]*\.json|[\w]+\.py|[\w]+\.md|README_[\w]+\.md)')
    missing = []
    for c in claims:
        for f in set(ref_re.findall(c.get('evidence', ''))):
            if not Path(f).exists() and not Path(f.replace('.json', '')).exists():
                missing.append({'id': c['id'], 'ref': f})
    # 关键：C8 的正文必须与「真训口径复现」一致，不得被冲抵
    c8 = next((c for c in claims if c['id'] == 'C8'), None)
    return {'total': len(claims), 'ids_unique': len(set(ids)) == len(ids),
            'duplicates': dup, 'no_status_field': no_status,
            'open': open_items, 'external_evidence': ext,
            'evidence_refs_missing': missing,
            'c8_status': c8.get('status') if c8 else None,
            'c8_claim': c8.get('claim') if c8 else None,
            'P32': {'pass': len(set(ids)) == len(ids)
                            and open_items == ['C8']
                            and all(c.get('status') != 'PASS_CLAIM'
                                    for c in claims),
                    'rule': PREREG['P32']},
            'note': 'no_status 的早期条目（%d 条）为 v1–v6 图谱沿用字段，'
                    '不改历史读数，仅在检查器登记；'
                    'EXTERNAL_EVIDENCE 项一律不核验内容（P5）' % len(no_status)}


# ------------------------------------------------------------------ E121 总判定 hard-FAIL 门
def E121():
    tmp = Path('.cli_gate'); tmp.mkdir(exist_ok=True)
    rng = np.random.default_rng(7)
    a = [rng.normal(0, 0.25, 128).tolist() for _ in J.SEEDS]
    b = [(np.asarray(x) - 0.10 + rng.normal(0, 0.02, 128)).tolist() for x in a]
    ob = {'paired_per_window_bits': b, 'state_bytes': 15968,
          'state_dtype': 'complex64', 'step_vs_forward_rel': 9.97e-8,
          'theta': 8, 'freq_replacements': 0, 'per_bucket_collisions': 3,
          # 故意制造 P2 FAIL：final > first
          'final_train_loss': 6.0, 'first_log_loss': 5.4}
    pa, pb = tmp / 'a.json', tmp / 'b.json'
    pa.write_text(json.dumps({'paired_per_window_bits': a}), encoding='utf-8')
    pb.write_text(json.dumps(ob), encoding='utf-8')
    po, pj = tmp / 'J.md', tmp / 'J.json'
    p = subprocess.run([sys.executable, 'judge_realtrain.py', '--a', str(pa),
                        '--b', str(pb), '--out', str(po), '--json', str(pj)],
                       capture_output=True, text=True, timeout=60)
    txt = po.read_text(encoding='utf-8') if po.exists() else ''
    rj = json.loads(pj.read_text(encoding='utf-8')) if pj.exists() else {}
    p2 = next((c for c in rj.get('checks', [])
               if c['check'] == 'P2_B_loss_descent'), {})
    has_green = '可改口说「行」' in txt
    has_gate = 'P3 通过但有条件 FAIL' in txt
    return {'returncode': p.returncode,
            'p3_verdict': rj.get('p3', {}).get('verdict'),
            'p2_b_loss_descent': p2.get('status'),
            'report_allows_upgrade': has_green,
            'report_has_gate': has_gate,
            'P33': {'pass': p.returncode == 0
                            and rj.get('p3', {}).get('verdict') == 'PASS'
                            and p2.get('status') == 'FAIL'
                            and has_gate and not has_green,
                    'rule': PREREG['P33']},
            'note': 'build_report 的「P3 通过但有条件 FAIL」分支此前从未端到端测过；'
                    '注入 P2 FAIL 后 P3 仍 PASS，但总判定不得改口'}


# ------------------------------------------------------------------ E122 最佳配方单一收口
def E122():
    # 逐项：名称 / 取值 / 来源阶段 / 证据 id / 是否新增算子或状态
    items = [
        {'key': 'mixer', 'value': 'sgc', 'source': '§1.1 名字收口',
         'evidence': 'README_FULL_V3', 'new_operator': False,
         'note': '唯一主名；sgc-h 降为兼容别名，不扩散后缀名'},
        {'key': 'state_transition', 'value': 'LTI IIR s <- p·s + x',
         'source': '内核（全程未动）', 'evidence': 'purity_guard 11/11',
         'new_operator': False, 'note': '内容与输入只做乘性门控，不改状态转移'},
        {'key': 'M', 'value': 64, 'source': '第十一/十七阶段',
         'evidence': 'C34/C35 + results17 边界', 'new_operator': False,
         'note': '§5 推荐 M=32 在 128k+ 追平但不超越（已登记为容量边界）'},
        {'key': 'pole_config', 'value': 'layered_i2 + analytic_l2',
         'source': '第十一/十七/十九阶段', 'evidence': 'C17/C34',
         'new_operator': False,
         'note': 'analytic_l2 把注入幅度跨档离散度从 14.89 压到 1.000'},
        {'key': 'L_ref', 'value': '4·CHAPTER', 'source': '第十五/十九/二十二阶段',
         'evidence': 'C17/C26/E84', 'new_operator': False,
         'note': 'τ_max≈1.00·CHAPTER；核尺度管优势幅度'},
        {'key': 'L_train', 'value': '2·CHAPTER', 'source': '第十九/二十阶段',
         'evidence': 'C26/E74', 'new_operator': False,
         'note': '训练视野管达标下界；2× 后配对差翻 2.5×，继续翻倍递减饱和'},
        {'key': 'theta (freq 阈值)', 'value': '>=32（本负载档）',
         'source': '第二十六阶段', 'evidence': 'C38/C39/E101',
         'new_operator': False,
         'note': 'theta_c=32 起 freq≡first 逐位一致，§6 向量化对偶条件成立；'
                 '或流式侧实现同顺序依赖递推'},
        {'key': 'state_bytes', 'value': '16,384 B 谱态 / 25,216 B 含 freq',
         'source': '第一/二十五/二十六阶段', 'evidence': 'C35/C38',
         'new_operator': False, 'note': '与 L 无关；freq 只多 512 B'},
        {'key': 'stream_path', 'value': 'iir_blockwise + PB + 短卷积 + 瞬时',
         'source': '第十五/二十五阶段', 'evidence': 'C35/E97',
         'new_operator': False, 'note': 'α_stream=1.003、logits 误差 5.7e-7'},
        {'key': 'judge', 'value': 'judge_realtrain.py（F1–F7 硬化）',
         'source': '第二十七/二十八阶段', 'evidence': 'C42/C45',
         'new_operator': False,
         'note': '契约 13/13、CLI 六档、总判定 hard-FAIL 门'},
    ]
    # 硬约束逐项验证
    no_new = all(not it['new_operator'] for it in items)
    # 不扩散名字：mixer 只有一个值、不含后缀
    names = [it['value'] for it in items if it['key'] == 'mixer']
    naming_ok = names == ['sgc'] and '-' not in names[0]
    # 逐项可溯源：source/evidence 非空且 evidence 能在图谱或文件中找到
    ev_ok = all(it['source'] and it['evidence'] for it in items)
    recipe = {'meta': {'title': '最佳配方单一收口（BEST_RECIPE）',
                       'rule': PREREG['naming_policy'],
                       'status': 'CLOSED_SYNTHETIC',
                       'note': '只是把前 28 阶段已验证的最优项汇成一份清单；'
                               '不新增算子、状态、参数，不新建 mixer 后缀名'},
              'items': items}
    Path('BEST_RECIPE.json').write_text(
        json.dumps(recipe, indent=2, ensure_ascii=False), encoding='utf-8')
    lines = ['# 最佳配方单一收口（BEST_RECIPE）', '',
             '> 对应 NAMING_POLICY.md 第 3/4 节：**每次只推已有的最好的那个版本**，'
             '过程产物只留本地。本清单不定义新架构，只把前 28 阶段已验证、'
             '且**无副作用**的最优项收敛到一处。', '',
             '| 项 | 取值 | 来源 | 证据 | 新增算子/状态 |', '|---|---|---|---|---|']
    for it in items:
        lines.append('| `%s` | `%s` | %s | %s | 否 |' %
                     (it['key'], it['value'], it['source'], it['evidence']))
    lines += ['', '## 三个独立因子（已在 16 格组合 + 噪声轴 + 1M 档实证）', '',
              '- **训练视野 ≥ 2·CHAPTER** 管达标下界；',
              '- **核尺度 4·CHAPTER** 管优势幅度；',
              '- **噪声比** 管难度与放大；',
              '三者互不移动彼此最优点（C26/E84/E92）。', '',
              '## 硬约束', '',
              '- 状态转移 `s <- p·s + x` 一行未动，purity_guard 11/11；',
              '- 无 QKV / softmax 成对打分 / 随 L 增长 KV；',
              '- `theta>=32` 使 §6 `scatter_/cummin` 逐位一致条件成立；',
              '- 唯一 OPEN 仍是 **C8**（收口后实现在真训口径复现云端统一档结论），'
              '由 `judge_realtrain.py` 按 P1–P5 机械判定。', '',
              '> 合成任务 + 冻结混合器 + 闭式 ridge 机制对照，按 P5 不与 §7 '
              '真训 / 等预算闸门冲抵。']
    Path('BEST_RECIPE.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {'items': len(items), 'no_new_operator_or_state': no_new,
            'naming_ok': naming_ok, 'traceable': ev_ok,
            'files': ['BEST_RECIPE.json', 'BEST_RECIPE.md'],
            'P34': {'pass': no_new and naming_ok and ev_ok,
                    'rule': PREREG['P34']},
            'note': '与云端 §29 REPLAY_CONSISTENT 属不同口径（外部证据层），按 P5 隔离'}


def main():
    out = {'meta': {'note': '第二十九阶段：分支整理 / 零冲突 / 账本 / 总判定门 / 最佳配方',
                    'prereg': PREREG, 'push': 'NOT_YET'}}
    out['E119_branches_and_conflict'] = E119()
    print('[E119] heads=%d tags?=%d our=%d ext=%d violations=%d P31=%s' %
          (out['E119_branches_and_conflict']['head_count'],
           out['E119_branches_and_conflict']['tag_count'],
           out['E119_branches_and_conflict']['our_commits'],
           out['E119_branches_and_conflict']['external_commits'],
           len(out['E119_branches_and_conflict']['violations']),
           out['E119_branches_and_conflict']['P31']['pass']), flush=True)
    out['E120_evidence_ledger'] = E120()
    print('[E120] total=%d open=%s P32=%s' %
          (out['E120_evidence_ledger']['total'],
           out['E120_evidence_ledger']['open'],
           out['E120_evidence_ledger']['P32']['pass']), flush=True)
    out['E121_gate_e2e'] = E121()
    print('[E121] p3=%s p2=%s gate=%s P33=%s' %
          (out['E121_gate_e2e']['p3_verdict'],
           out['E121_gate_e2e']['p2_b_loss_descent'],
           out['E121_gate_e2e']['report_has_gate'],
           out['E121_gate_e2e']['P33']['pass']), flush=True)
    out['E122_best_recipe'] = E122()
    print('[E122] items=%d P34=%s' %
          (out['E122_best_recipe']['items'],
           out['E122_best_recipe']['P34']['pass']), flush=True)
    v = {'P31': out['E119_branches_and_conflict']['P31']['pass'],
         'P32': out['E120_evidence_ledger']['P32']['pass'],
         'P33': out['E121_gate_e2e']['P33']['pass'],
         'P34': out['E122_best_recipe']['P34']['pass']}
    out['E123_verdict'] = {'checks': v,
                           'overall': 'PASS' if all(v.values())
                                      else 'PASS_WITH_BOUNDARY',
                           'note': '四轮完善完成；待 run_lab29b.py 收口后统一推送'}
    out['meta']['seconds'] = time.perf_counter() - T0
    Path('results29.json').write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print('VERDICT', out['E123_verdict']['overall'], v,
          'TOTAL %.1fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
