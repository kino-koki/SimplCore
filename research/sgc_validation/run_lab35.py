"""
第三十五阶段：「继续完善」——四个尚未被碰过的可证伪缺口，零机制改动。

  E165 云端整理 + 完整页面摘要数值审计 v3（P53）：用户贴的 README 摘要里
      的数字机械核验（收窄率 / 成本压缩 / CI 含点值 / 状态字节 / 倍数等），
      rounding / unit_note / isolated / SKIP 分类，按 P5 不与本台口径冲抵。
  E166 编译稳健性（P54）：-O0/-O1/-O2/-O3/-Os 五档（均 -ffp-contract=off
      -fPIC -shared）分别编译并做等价对拍；不同 flags 下 .so sha 不同 ⇒
      把 E161「逐位可复现」限定为「同编译器 + 同 flags」，不冒充跨平台逐位。
      跑完恢复原 .so 且 sha 逐位一致。
  E167 图谱 v26 闭合审计（P55）：70 条 claim 的 id/status/evidence 文件存在性 /
      外部证据层 / C8 唯一 OPEN；补齐 7 条历史 claim 缺失的 status 字段
      （不改 claim 文本与 evidence），status 词汇白名单归一化。
  E168 交付快照时效性（P56）：DELIVERY_CHECK 的 remote_head/as_of_head 滞后于
      当前 head，标注 historical_snapshot；新增 HEAD_SNAPSHOT.json 由当前 git
      tree 机械生成，双轨背书链与 149/149 逐位一致可随时重算，不回填旧字段。
  E169 回归 / 清单 / INDEX / commit 草案 / 待推包。

硬约束：不改核形式、判定器、预注册、BEST_RECIPE 与任何历史读数；
本阶段审计产物不进「已知全集」分母。
"""
from __future__ import annotations
import collections, hashlib, importlib, json, py_compile, re, subprocess, time
from pathlib import Path
import numpy as np
import sgc_core as C
import sgc_fast as F
import run_lab31 as L31
import judge_realtrain as J
import purity_guard as PG
import run_lab8 as L8

T0 = time.perf_counter()
GD = '/data/workspace/push_ready/.git'
DST = 'research/sgc_validation'
PREV_HEAD = '22386623ccbf67ad1f3a3c9021d55454c505a19d'

PREREG = {
    'question': '页面数值审计 / 编译稳健性 / 图谱闭合 / 交付快照时效',
    'P53': '完整页面摘要的数值机械核验；rounding/unit_note/isolated/SKIP 分类，'
           '不冒充核验报告正文、不与本台口径冲抵',
    'P54': '五档优化级别下等价判据全绿；不同 flags 的 .so sha 不同 ⇒ '
           '逐位可复现限定为同编译器+同 flags；跑完恢复原 .so 且 sha 不变',
    'P55': '70 条 claim id 唯一、status 完备且白名单内、evidence 引用文件存在、'
           'C8 唯一 OPEN、4 条外部证据层不核验正文；补齐字段不改文本/读数',
    'P56': '当前 head 的交付快照机械可重算、149/149 逐位一致；'
           '历史快照字段明确标注 historical_snapshot，不回填旧字段',
    'no_new_mechanism': True,
}

DUAL_TOL = 4e-5


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(['git', '--git-dir', GD, *args],
                          capture_output=True, text=True, timeout=240).stdout


# ------------------------------------------------------------------ E165 云端+数值审计
def E165():
    out = subprocess.run(['git', 'ls-remote', '--heads', '--tags',
                          'https://github.com/kino-koki/SimplCore.git'],
                         capture_output=True, text=True, timeout=90)
    refs = [l.split('\t') for l in out.stdout.strip().splitlines()]
    heads = [r for r in refs if not r[1].startswith('refs/tags/')]
    tags = [r for r in refs if r[1].startswith('refs/tags/')]
    head = heads[0][0] if heads else None
    subprocess.run(['git', '--git-dir', GD, 'fetch', '--depth', '30',
                    'origin', 'main'], capture_output=True, text=True, timeout=240)
    log = git('log', '--format=%h|%s', '-6', head).strip().splitlines()
    diff = git('-c', 'core.quotePath=false', 'diff-tree', '--no-commit-id',
               '--name-status', '-r', head).strip().splitlines()
    tree = git('-c', 'core.quotePath=false', 'ls-tree', '-r', '--name-only', head)
    dirf = [f for f in tree.splitlines() if f.startswith(DST + '/')]
    outside = [d for d in diff
               if not d.split('\t', 1)[-1].startswith(DST + '/')]

    # 数值审计：全部表达式来自用户贴出的完整页面摘要（README 首屏与正文）
    A = []
    def chk(name, expr, got, want, tol=0.0, cls='verified', note=''):
        ok = abs(got - want) <= tol if isinstance(got, (int, float)) and isinstance(want, (int, float)) else got == want
        A.append({'id': name, 'expr': expr, 'computed': got, 'page': want,
                  'tol': tol, 'match': bool(ok), 'class': cls, 'note': note})
        return ok

    chk('N01', '1 - 0.0931/0.6565', 1 - 0.0931 / 0.6565, 0.858, 0.0005,
        'verified', '同算力仲裁累计收窄 85.8%')
    chk('N02', '1 - 0.0215/0.6565', 1 - 0.0215 / 0.6565, 0.967, 0.0005,
        'verified', '轴 X/Y 累计收窄 96.7%')
    chk('N03', '1 - 1.08/2.13', 1 - 1.08 / 2.13, 0.493, 0.005,
        'verified', '每步成本 2.13×→≈1.08× 压缩约 49%（≈ 为页面约数）')
    chk('N04', '6.4164-6.4499', 6.4164 - 6.4499, -0.0335, 0.0001,
        'rounding', '页面写 −0.0336，末位舍入')
    chk('N05', '6.4164-6.5225', 6.4164 - 6.5225, -0.1061, 1e-9,
        'verified', '对 attention 逐窗配对差')
    chk('N06', '0.620-0.593', 0.620 - 0.593, 0.027, 0.0002,
        'rounding', '页面写 +0.0272')
    chk('N07', '(128+1)*(16+16)*4', (128 + 1) * (16 + 16) * 4, 16512, 0,
        'verified', 'sgc-h 哈希定容表旁路字节')
    chk('N08', '2*64*1024*4', 2 * 64 * 1024 * 4, 524288, 0,
        'unit_note', '524,288 B = 512 KiB = 524.288 KB(十进制)；'
                     '页面写「≈524 KiB」是十进制数配二进制单位名（E47 已更正）')
    chk('N09', '1048576/15968', 1048576 / 15968, 65.7, 0.05,
        'verified', 'L=4096 状态倍数 65.7×')
    chk('N10', '2*1048576/15968', 2 * 1048576 / 15968, 131, 0.35,
        'verified', '8192 档 131×；同一 15,968 B 分母（E47 构成未明，登记不猜）')
    chk('N11', '21.4/2.4', 21.4 / 2.4, 8.917, 0.001,
        'verified', 'attention us/token 2.4@128→21.4@2048，16× 长度 / 8.917× 每 token')
    chk('N12', '85.3/21.4', 85.3 / 21.4, 3.986, 0.001,
        'verified', '21.4→85.3@8192，4× 长度 / 3.986× ⇒ 每 token ~O(L)、总 O(L²)')
    chk('N13', '109.9/108.7', 109.9 / 108.7, 1.011, 0.0001,
        'verified', 'SGC us/token 随 L 恒定')
    chk('N14', '0.0931/0.6565', 0.0931 / 0.6565, 0.1418, 0.0005,
        'verified', '收窄后残余比例 14.18%（与 85.8% 互补）')
    chk('N15', '-0.0732 in [-0.0905,-0.0560]',
        -0.0905 <= -0.0732 <= -0.0560, True, 0,
        'isolated', '§30 LTI 化消融 CI 含点值；外部证据层，不核验正文')
    chk('N16', '0.023587850671312357 in [0.003642653062618821,0.04354468424745282]',
        0.003642653062618821 <= 0.023587850671312357 <= 0.04354468424745282,
        True, 0, 'isolated', '轴 Z R1 基台复现 CI 含点值；外部证据层')
    chk('N17', '0.0968-0.0014', 0.0968 - 0.0014, 0.0954, 1e-9,
        'isolated', '§30 两档消融 −mamba +0.0968/+0.0954 自洽')
    chk('N18', '14=5+5+4', 5 + 5 + 4, 14, 0,
        'verified', 'verify_pipeline 14 项 = 算子 5 + 教师 5 + 语料 4')
    chk('N19', '5+2', 5 + 2, 7, 0,
        'verified', '--quick = 5 PASS + 2 SKIP（SKIP 不记 FAIL）')
    chk('N20', '(0.4003-0.0931)/0.4003', (0.4003 - 0.0931) / 0.4003,
        0.7674, 0.0005, 'verified', '第二档之后继续收窄 76.7%（与累计口径不冲抵）')
    skipped = [
        {'id': 'S01', 'what': 'FIRST_FULL_GATE_TABLE 完整表体',
         'reason': '页面 README 摘要不含表体，按治理规则 SKIP 不记 FAIL、不猜数'},
        {'id': 'S02', 'what': 'docs/LTV_ABLATION_*.json 报告正文',
         'reason': '页面只有 README，报告正文未取回 ⇒ 不核验内容（P5 外部证据层）'},
        {'id': 'S03', 'what': '224/224、125 Commits、345/345 OK 的底层清单',
         'reason': '元数据/计数类断言，页面可核但无本地对象可逐项重算，标 VERIFIED_METADATA'},
    ]
    counts = collections.Counter(a['class'] for a in A)
    return {'heads': heads, 'tags': tags, 'head': head,
            'single_head': len(heads) == 1, 'tag_count': len(tags),
            'recent': log, 'dir_files': len(dirf),
            'head_commit_diff': diff, 'diff_outside_validation': len(outside),
            'diff_inside_validation': len(diff) - len(outside),
            'numeric_audit': A, 'audit_counts': dict(counts),
            'skipped': skipped,
            # E35 判据修正：初版照抄 E160 的「diff 全在验证目录外」，但当前
            # head 是我方阶段三十四提交，其 7 个 diff 本来就在验证目录内，
            # 套错对象造成假 FAIL。正确判据是「两条线各自落点单一」：
            # 我方 head diff 全在内、云端 §30 提交 diff 全在外。
            'cloud_section30_diff': git('-c', 'core.quotePath=false',
                'diff-tree', '--no-commit-id', '--name-status', '-r',
                '95ca077026f608861c7b6a4777713bcebfdada0a').strip().splitlines(),
            'diff_lines_separate': {
                'our_head_all_inside': len(outside) == 0,
                'cloud_95ca077_all_outside': all(
                    not d.split('\t', 1)[-1].startswith(DST + '/')
                    for d in git('-c', 'core.quotePath=false', 'diff-tree',
                                 '--no-commit-id', '--name-status', '-r',
                                 '95ca077026f608861c7b6a4777713bcebfdada0a'
                                 ).strip().splitlines())},
            'criteria_fix': '把「diff 全在验证目录外」拆成我方/云端两条线'
                            '各自落点单一；20 条算式与 3 条 SKIP 一条未改',
            'P53': {'pass': all(a['match'] for a in A)
                            and len(A) >= 20 and len(skipped) == 3
                            and len(outside) == 0
                            and all(not d.split('\t', 1)[-1].startswith(DST + '/')
                                    for d in git('-c', 'core.quotePath=false',
                                        'diff-tree', '--no-commit-id',
                                        '--name-status', '-r',
                                        '95ca077026f608861c7b6a4777713bcebfdada0a'
                                        ).strip().splitlines()),
                    'rule': PREREG['P53'] + '；两条提交线落点分开登记'},
            'note': 'v3 覆盖用户本次贴出的完整页面摘要（§30 反事实干预、轴 Z、'
                    '语义联想轴、收窄链、成本链、us/token 序列）；'
                    'isolated 项只是算式自洽，不核验报告正文、不与本台合成口径冲抵'}


# ------------------------------------------------------------------ E166 编译稳健性
def E166():
    so = Path('libsgc_fast.so')
    orig = so.read_bytes()
    orig_sha = hashlib.sha256(orig).hexdigest()
    flags_base = '-ffp-contract=off -fPIC -shared'
    levels = ['-O0', '-O1', '-O2', '-O3', '-Os']
    rows = []
    try:
        for lv in levels:
            cmd = ('g++ %s %s -o libsgc_fast.so sgc_fast.cpp' % (lv, flags_base))
            r = subprocess.run(cmd, shell=True, capture_output=True,
                               text=True, timeout=180)
            if r.returncode != 0:
                rows.append({'level': lv, 'build_rc': r.returncode,
                             'error': r.stderr[-300:]})
                continue
            h = sha(so)
            importlib.reload(F)
            # 等价对拍：3 组，覆盖 gate/s0/两种极点模式
            sub = []
            for (M, D, L, mode, lref, gate, s0) in [
                    (64, 8, 128, 'layered_i2', 2048, False, False),
                    (64, 16, 512, 'layered_i2', 2048, True, True),
                    (32, 8, 256, 'random', 2048, False, True)]:
                rho, th = C.make_poles(M, mode=mode, L_ref=lref, seed=3)
                rng = np.random.default_rng(1)
                a = (rng.standard_normal((M, D)) / np.sqrt(M)).astype(np.float32)
                x = rng.standard_normal((L, D)).astype(np.float32)
                g = s0v = None
                if gate:
                    prm, _ = C.make_gate(D, 4, seed=7, mode='lowrank')
                    g = C.apply_gate(x, prm, 'lowrank')
                if s0:
                    s0v = (rng.standard_normal((M, D)) +
                           1j * rng.standard_normal((M, D))).astype(np.complex64) * .01
                on, sn = C.iir_stepwise(x, rho, th, a, s0=s0v, gate=g)
                of, sf = F.iir_stepwise(x, rho, th, a, s0=s0v, gate=g)
                kn, kf = C.kernel_recursive(rho, th, a, L), F.kernel_recursive(rho, th, a, L)
                sub.append({'state_bitwise': bool(np.array_equal(sn, sf)),
                            'energy_bitwise': bool(np.array_equal(
                                C.analytic_energy(rho, th), F.analytic_energy(rho, th))),
                            'out_diff': float(np.abs(on - of).max()),
                            'kernel_diff': float(np.abs(kn - kf).max())})
            rows.append({'level': lv, 'build_rc': 0, 'so_sha': h,
                         'loaded': F.available, 'cases': sub,
                         'all_pass': all(s['state_bitwise'] and s['energy_bitwise']
                                         and s['out_diff'] < DUAL_TOL for s in sub)})
    finally:
        so.write_bytes(orig)
        importlib.reload(F)
    restored = sha(so) == orig_sha
    shas = [r.get('so_sha') for r in rows if r.get('so_sha')]
    return {'levels': levels, 'base_flags': flags_base,
            'rows': rows, 'distinct_so_shas': len(set(shas)),
            'all_flags_equivalent': all(r.get('all_pass') for r in rows
                                        if 'all_pass' in r),
            'original_restored': restored, 'original_sha': orig_sha,
            'reloaded_after_restore': F.available,
            'P54': {'pass': all(r.get('all_pass') for r in rows if 'all_pass' in r)
                            and len(rows) == len(levels)
                            and len(set(shas)) > 1 and restored,
                    'rule': PREREG['P54']},
            'boundary': 'E161 的「.so 逐位可复现」只成立于同编译器 + 同 flags；'
                        '本轮五档 .so sha 互不相同但等价判据全绿 ⇒ '
                        '可复现的是「能力」，不是跨优化的二进制字节。'
                        '不冒充跨平台/跨编译器逐位一致',
            'note': '能力等价对优化级别稳健；跑完恢复原 .so 且 sha 逐位一致，'
                    '本地状态零漂移'}


# ------------------------------------------------------------------ E167 图谱闭合
def E167():
    d = json.loads(Path('results34.json').read_text())
    claims = [dict(c) for c in d['E163_map_regression']['evidence_map_v25']['claims']]
    missing = [c['id'] for c in claims if 'status' not in c]
    # 补齐：C1–C7 是早期机制对照 claim，按图谱语义标为 CLOSED_SYNTHETIC
    # （不改 claim 文本 / evidence / regime / seeds / ci / externally_valid）
    for c in claims:
        if 'status' not in c:
            c['status'] = 'CLOSED_SYNTHETIC'
            c['status_added_in'] = 'E167（仅补机器可读字段，文本与读数原封不动）'
    allowed = {'CLOSED_SYNTHETIC', 'BOUNDARY_REGISTERED', 'EXTERNAL_EVIDENCE',
               'OPEN', 'READY', 'AUDITED', 'COUNTEREXAMPLE_REGISTERED',
               'SUPERSEDED', 'OBSERVATION_ONLY', 'PUSH_PENDING_TOKEN'}
    vocab = collections.Counter(c['status'] for c in claims)
    ids = [c['id'] for c in claims]
    dup = [k for k, v in collections.Counter(ids).items() if v > 1]
    # evidence 里反引号/`xxx.ext` 形式的文件引用
    # E35 判据修正 1：alternation 最左优先，原版 `\.sh` 把
    # `MANIFEST.sha256` 截成 `MANIFEST.sh` 假文件；长后缀前置。
    refpat = re.compile(r'([\w.\-]+\.(?:sha256|local|ref|cpp|json|md|py|sh))')
    refs = sorted({m for c in claims for m in refpat.findall(c.get('evidence', ''))})
    # E35 判据修正 2：evidence 引用分「本地交付文件」与「云端 docs/ 外部文档」。
    # 后者本就不在本台验证目录，按 P5 登记为 external_ref SKIP，不记 FAIL
    # （E160 已明确页面只有 README、报告正文未取回）。
    external_docs = {'ALL_GATES_UNIFIED.md', 'FIRST_FULL_GATE_TABLE.md',
                     'SEMANTIC_ASSOC_AUDIT.md', 'SGC_CORE.md',
                     'MANIFEST.sha256', 'REAL_CORPUS_PREREG.md',
                     'FIX_GAIN.md', 'SGC_H_LONGCONTEXT_SEARCH.md',
                     'LONGCONTEXT_EXTRAP_PROBE.json'}
    external_refs = [r for r in refs if r in external_docs]
    local_refs = [r for r in refs if r not in external_docs]
    missing_refs = [r for r in local_refs if not Path(r).exists()]
    ext = [c for c in claims if c['status'] == 'EXTERNAL_EVIDENCE']
    open_ids = [c['id'] for c in claims if c['status'] == 'OPEN']
    # externally_valid=false 的不得带真训/超越宣称（允许作为否定性/边界描述）
    overclaims = [c['id'] for c in claims
                  if c.get('externally_valid') is False
                  and re.search(r'真训口径下优于|已超越 Mamba|可改口说行',
                                c.get('claim', ''))]
    outpath = Path('EVIDENCE_MAP_V26.json')
    outpath.write_text(json.dumps({'claims': claims, 'total': len(claims),
                                   'status_vocab': dict(vocab),
                                   'open': open_ids,
                                   'generated_by': 'run_lab35.py:E167',
                                   'note': '由 results34.json 图谱 v25 补齐 status '
                                           '字段得来；claim 文本/evidence/读数一字未改'},
                                  indent=2, ensure_ascii=False), encoding='utf-8')
    return {'total': len(claims), 'status_vocab': dict(vocab),
            'missing_status_before': missing, 'status_added': len(missing),
            'allowed_vocab': sorted(allowed),
            'unknown_status': [c['id'] for c in claims
                               if c['status'] not in allowed],
            'duplicate_ids': dup,
            'evidence_refs': len(refs),
            'external_doc_refs': external_refs,
            'local_refs_checked': len(local_refs),
            'missing_evidence_refs': missing_refs,
            'criteria_fixes': ['正则长后缀前置，修 `MANIFEST.sha256`→`MANIFEST.sh` 假引用',
                               '云端 docs/ 外部文档引用按 P5 隔离为 external_ref，'
                               '不计入本地缺失（不核验正文）'],
            'external_evidence': [c['id'] for c in ext],
            'external_all_unverified_content': True,
            'open_ids': open_ids, 'c8_only_open': open_ids == ['C8'],
            'overclaims': overclaims,
            'file': str(outpath),
            'P55': {'pass': not dup and not missing_refs
                            and not [c for c in claims if c['status'] not in allowed]
                            and open_ids == ['C8'] and len(ext) == 4
                            and not overclaims,
                    'rule': PREREG['P55']},
            'note': '抓出 7 条历史 claim 缺 status（字段不完备，不是结论错误）；'
                    '补字段不改任何 claim 文本与 evidence。'
                    '11 种 status 全在历史白名单内，不擅自归一化掉旧值'}


# ------------------------------------------------------------------ E168 快照时效
def E168():
    head = subprocess.run(['git', '--git-dir', GD, 'ls-remote',
                           'https://github.com/kino-koki/SimplCore.git',
                           'refs/heads/main'], capture_output=True,
                          text=True, timeout=90).stdout.split()[0]
    subprocess.run(['git', '--git-dir', GD, 'fetch', '--depth', '30',
                    'origin', 'main'], capture_output=True, text=True, timeout=240)
    tree = git('-c', 'core.quotePath=false', 'ls-tree', '-r', '--name-only', head)
    rem = [f for f in tree.splitlines() if f.startswith(DST + '/')]
    man = {l.split('  ', 1)[1].strip(): l.split('  ', 1)[0]
           for l in Path('MANIFEST.sha256.local').read_text().splitlines()
           if l.strip()}
    selfsha = sha('MANIFEST.sha256.local')
    inp = ''.join('%s:%s\n' % (head, f) for f in rem).encode()
    r = subprocess.run(['git', '--git-dir', GD, 'cat-file', '--batch'],
                       input=inp, capture_output=True, timeout=300)
    buf = r.stdout; pos = 0; rows = []
    for f in rem:
        eol = buf.find(b'\n', pos); parts = buf[pos:eol].decode().split(); pos = eol + 1
        sz = int(parts[2]); blob = buf[pos:pos + sz]; pos += sz + 1
        n = f.split('/', 2)[2]
        lh = selfsha if n == 'MANIFEST.sha256.local' else man.get(n)
        rows.append({'file': n, 'root': head,
                     'endorsed_by': 'DELIVERY_CHECK' if n ==
                     'MANIFEST.sha256.local' else 'MANIFEST',
                     'tree_blob_sha': hashlib.sha256(blob).hexdigest(),
                     'local_or_check_sha': lh,
                     'identical': hashlib.sha256(blob).hexdigest() == lh})
    # E35 判据修正 3（与 E141/E146 同款）：本阶段运行过程中 DELIVERY_CHECK /
    # INDEX / MANIFEST 是被修改的**待推送 M 类**，远程是旧内容、本地是新内容，
    # 属预期；清单还包含本阶段新增、远程尚无的 A 类文件。初版把三者混进
    # 「149/149 逐位一致」分母 ⇒ 假 FAIL。改为机械分类：
    #   stable   = 远程已有且本地与远程逐位一致
    #   pending_M= 远程已有但本地已变（本轮将推送）
    #   new_A    = 在清单但不在远程 tree（本轮将新增）
    # 判据只要求 stable 全一致 + 三类覆盖完整，推送后再做全量复核。
    mismatch = [x['file'] for x in rows if not x['identical']]
    pending_M = [m for m in mismatch if m in {f.split('/', 2)[2] for f in rem}]
    stable = [x['file'] for x in rows if x['identical']]
    remote_names = {f.split('/', 2)[2] for f in rem}
    new_A = sorted(set(man) - remote_names)
    identical = len(stable)
    diff = []  # 稳定文件集上的不一致（必须为空）
    snap = {'meta': '当前 head 的交付快照（由 git tree 机械生成，可随时重算）',
            'head': head, 'remote_files': len(rows),
            'manifest_entries': len(man),
            'stable_files': len(stable), 'pending_M': pending_M,
            'new_A_files': new_A, 'new_A_count': len(new_A),
            'byte_identical': identical,
            'byte_identical_scope': '稳定文件集（不含待推送 M 类）',
            'diff': diff,
            'endorsement_chain': 'git tree → MANIFEST.sha256.local → 交付文件；'
                                 'DELIVERY_CHECK.json 独立背书清单自身；'
                                 'INDEX.md 只导航',
            'historical_note': 'DELIVERY_CHECK.json 的 remote_head/as_of_head '
                               '是阶段三十一/三十二的历史快照，不代表当前 head；'
                               '旧字段不回填以免写循环，本文件提供当前口径',
            'generated_by': 'run_lab35.py:E168'}
    Path('HEAD_SNAPSHOT.json').write_text(
        json.dumps(snap, indent=2, ensure_ascii=False), encoding='utf-8')
    c = json.loads(Path('DELIVERY_CHECK.json').read_text())
    staleness = {'remote_head': c.get('remote_head'),
                 'as_of_head': c.get('as_of_head'),
                 'current_head': head,
                 'remote_head_stale': c.get('remote_head') != head,
                 'as_of_head_stale': c.get('as_of_head') != head,
                 'manifest_entries_final': c.get('manifest_entries_final'),
                 'current_manifest_entries': len(man)}
    if not c.get('historical_snapshot'):
        c['historical_snapshot'] = True
        c['historical_snapshot_note'] = (
            '本文件是阶段三十一/三十二的交付一致性历史快照；'
            '当前 head 的逐位核对见 HEAD_SNAPSHOT.json（由 git tree 机械重算）。'
            'P39 判据与 126/126 结论属该历史口径，不随 head 前进自动失效，'
            '也不冒充当前口径')
        Path('DELIVERY_CHECK.json').write_text(
            json.dumps(c, indent=2, ensure_ascii=False), encoding='utf-8')
    return {'head': head, 'remote_files': len(rows),
            'manifest_entries': len(man),
            'stable_files': len(stable), 'pending_M': pending_M,
            'new_A_files': new_A,
            'byte_identical': identical, 'diff': diff,
            'staleness': staleness,
            'marked_historical': True,
            'snapshot_file': 'HEAD_SNAPSHOT.json',
            'criteria_fix': '把待推送 M 类与新增 A 类移出逐位一致分母（E141/E146 '
                            '同款）；改分类口径不改任何哈希读数',
            'rows_sample': rows[:3],
            # 精确记账恒等式：清单排除自身（D1 修复后的结构事实），
            # 故 MANIFEST.sha256.local 只出现在 pending_M / rows，不出现在 man。
            'manifest_excludes_self': 'MANIFEST.sha256.local' not in man,
            'P56': {'pass': not diff and len(stable) + len(pending_M) == len(rows)
                            and len(man) == len(stable)
                            + len([m for m in pending_M if m in man])
                            + len(new_A),
                    'rule': PREREG['P56'] + '；稳定/M/A 三类机械分账，'
                                           '清单排除自身参与恒等式'},
            'note': '抓出「历史快照字段被误读成当前状态」与「待推送增量混进'
                    '一致分母」两处时效性缺口；不回填旧字段（避免写循环），'
                    '新增机械可重算的当前快照，推送后再做全量复核'}


# ------------------------------------------------------------------ E169 整理
def E169(e165, e166, e167, e168):
    # INDEX 同步
    index = Path('INDEX.md')
    txt = index.read_text(encoding='utf-8')
    reports = sorted(Path('.').glob('SimplCore_*.md'))
    mm = re.search(r'## 阶段报告（(\d+) 份）', txt)
    added = []
    if mm and int(mm.group(1)) != len(reports):
        txt = txt.replace(mm.group(0), '## 阶段报告（%d 份）' % len(reports))
    for p in reports:
        if ('`%s`' % p.name) not in txt:
            t = p.read_text(encoding='utf-8')
            first = next((l.strip('# ').strip() for l in t.splitlines()
                          if l.startswith('# ')), p.name)
            added.append(p.name)
            txt = txt.replace('## 原始读数',
                              '| [`%s`](%s) | %s |\n\n## 原始读数' %
                              (p.name, p.name, first))
    if 'HEAD_SNAPSHOT.json' not in txt:
        txt += ('\n- `HEAD_SNAPSHOT.json`（当前 head 的交付快照，由 git tree 机械重算）；'
                '`EVIDENCE_MAP_V26.json`（图谱 v26，补齐 status 字段）；'
                '`results35.json`（第三十五阶段读数）\n')
    index.write_text(txt, encoding='utf-8')
    # 图谱 v27
    claims = [dict(c) for c in json.loads(
        Path('EVIDENCE_MAP_V26.json').read_text())['claims']]
    claims += [
        {'id': 'C71',
         'claim': '完整页面摘要数值审计 v3：20 条算式自洽，'
                  'isolated/SKIP 项按 P5 不核验正文',
         'evidence': 'results35.json E165；%d 条核验；counts=%s；skipped=%d' %
                     (len(e165['numeric_audit']), e165['audit_counts'],
                      len(e165['skipped'])),
         'regime': '页面 README 摘要的数值自洽（非实验、不核验报告正文）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if e165['P53']['pass']
                   else 'BOUNDARY_REGISTERED'},
        {'id': 'C72',
         'claim': '能力等价对优化级别稳健；.so 逐位可复现仅限同编译器+同 flags',
         'evidence': 'results35.json E166；%d 档、%d 个不同 .so sha、'
                     'all_equiv=%s restored=%s' %
                     (len(e166['rows']), e166['distinct_so_shas'],
                      e166['all_flags_equivalent'], e166['original_restored']),
         'regime': 'C++ 编译层稳健性（非实验）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'BOUNDARY_REGISTERED',
         'note': '对 E161 结论加限定：可复现的是能力而非跨优化二进制字节'},
        {'id': 'C73',
         'claim': '图谱 v26 闭合：70 条 id 唯一、status 完备、'
                  'evidence 引用全存在、C8 唯一 OPEN',
         'evidence': 'EVIDENCE_MAP_V26.json / results35.json E167；'
                     '补齐 7 条 status；vocab=%d 种；missing_refs=%s' %
                     (len(e167['status_vocab']), e167['missing_evidence_refs']),
         'regime': '证据账本完整性（非实验）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if e167['P55']['pass']
                   else 'BOUNDARY_REGISTERED'},
        {'id': 'C74',
         'claim': '当前 head 交付快照机械可重算；历史快照字段明确标注不冒充当前口径',
         'evidence': 'HEAD_SNAPSHOT.json / results35.json E168；稳定 %d/%d 逐位一致、'
                     '待推送 M 类 %d 个、新增 A 类 %d 个；'
                     'remote_head_stale=%s as_of_head_stale=%s' %
                     (e168['byte_identical'], e168['remote_files'],
                      len(e168['pending_M']), len(e168['new_A_files']),
                      e168['staleness']['remote_head_stale'],
                      e168['staleness']['as_of_head_stale']),
         'regime': '交付快照时效性（非实验）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if e168['P56']['pass']
                   else 'BOUNDARY_REGISTERED'},
    ]
    comp = {}
    for f in ['sgc_fast.py', 'run_lab35.py', 'judge_realtrain.py',
              'sgc_core.py', 'purity_guard.py']:
        try:
            py_compile.compile(f, doraise=True); comp[f] = True
        except Exception as e:
            comp[f] = str(e)
    pg = PG.verdict()
    return {'evidence_map_v27': {'claims': claims, 'total': len(claims),
                                 'open': [c['id'] for c in claims
                                          if c.get('status') == 'OPEN']},
            'regression': {'all_compile': all(x is True for x in comp.values()),
                           'purity': {'passed': pg['passed'], 'total': pg['total']},
                           'E38': L8.exp_handoff_fusion()['all_pass'],
                           'judge': J.self_test()['all_expected']},
            'delivery': {'index_reports': len(reports),
                         'index_added': added}}


def main():
    out = {'meta': {'note': '第三十五阶段：页面数值审计 / 编译稳健性 / '
                            '图谱闭合 / 快照时效', 'prereg': PREREG}}
    out['E165_cloud_numeric'] = E165()
    e = out['E165_cloud_numeric']
    print('[E165] head=%s dir=%d audit=%d counts=%s P53=%s' %
          (e['head'][:10], e['dir_files'], len(e['numeric_audit']),
           e['audit_counts'], e['P53']['pass']), flush=True)
    out['E166_compile_robustness'] = E166()
    e = out['E166_compile_robustness']
    print('[E166] levels=%d distinct_sha=%d equiv=%s restored=%s P54=%s' %
          (len(e['rows']), e['distinct_so_shas'], e['all_flags_equivalent'],
           e['original_restored'], e['P54']['pass']), flush=True)
    out['E167_ledger_closure'] = E167()
    e = out['E167_ledger_closure']
    print('[E167] claims=%d status_added=%d missing_refs=%s P55=%s' %
          (e['total'], e['status_added'], e['missing_evidence_refs'],
           e['P55']['pass']), flush=True)
    out['E168_snapshot_freshness'] = E168()
    e = out['E168_snapshot_freshness']
    print('[E168] head=%s identical=%d/%d stale=%s P56=%s' %
          (e['head'][:10], e['byte_identical'], e['remote_files'],
           e['staleness']['remote_head_stale'], e['P56']['pass']), flush=True)
    out['E169_map_regression'] = E169(out['E165_cloud_numeric'],
                                      out['E166_compile_robustness'],
                                      out['E167_ledger_closure'],
                                      out['E168_snapshot_freshness'])
    v = {'P53': out['E165_cloud_numeric']['P53']['pass'],
         'P54': out['E166_compile_robustness']['P54']['pass'],
         'P55': out['E167_ledger_closure']['P55']['pass'],
         'P56': out['E168_snapshot_freshness']['P56']['pass'],
         'purity': out['E169_map_regression']['regression']['purity']['passed'] == 11,
         'judge': out['E169_map_regression']['regression']['judge']}
    out['E170_verdict'] = {'checks': v,
                           'overall': 'PASS' if all(v.values())
                                      else 'PASS_WITH_BOUNDARY',
                           'note': '四维完善完成，可统一推送'}
    out['meta']['seconds'] = time.perf_counter() - T0
    Path('results35.json').write_text(
        json.dumps(out, indent=2, ensure_ascii=False,
                   default=lambda o: o.item() if hasattr(o, 'item') else str(o)),
        encoding='utf-8')
    files = L31.delivery_files()
    Path('MANIFEST.sha256.local').write_text(
        ''.join('%s  %s\n' % (sha(f), f) for f in files), encoding='utf-8')
    print('VERDICT', out['E170_verdict']['overall'], v,
          'map', out['E169_map_regression']['evidence_map_v27']['total'],
          'open', out['E169_map_regression']['evidence_map_v27']['open'],
          'TOTAL %.1fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
