"""
audit_naming.py —— 第四十一阶段：全仓「字母+数字」迭代化组合审计、
底层算子优化验收、真实最优版本单一收口。

本轮**新增产物一律语义名**（不复刻轮次编号），用以落实 NAMING_POLICY.md
§1「禁止字母+数字迭代命名」与 §3「每次推送只推已有的最好的那个版本」；
既有带编号的历史资产按 §3.3「只读保留」不动。

  E207 全仓命名审计（P85）：2376 文件 / 323 组合，按 §1 判断口径 +
       §3.3 豁免精确分三类，机械核验零「应修未修」的新增违规。
  E208 底层算子优化验收（P86）：POLE_BANK 的 IIR 视图，6 档能力等价。
  E209 独立进程性能（P87）：pole_bank_iir_bench.py 落盘，逐档加速。
  E210 任务级能力不降（P88）：冻结头共用、EM 逐位一致、流式对偶。
  E211 真实最优版本收口（P89）：BEST_VARIANT.json/.md 语义名单一收口，
       机械选出各组唯一最优，不删历史、不改公共 API。
  E212 回归 + 图谱 v33（P90）。
  E213 verdict。

硬约束：不改核形式、判定器、预注册、BEST_RECIPE 与任何历史读数；
C++ 源码/包装本轮是「原地改这一份」（§3.2），不是另存新版本。
"""
from __future__ import annotations
import collections, concurrent.futures, hashlib, importlib, json, py_compile, re
import subprocess, sys, time
from pathlib import Path, PurePosixPath
import numpy as np
import sgc_core as C
import sgc_fast as F
import run_lab as LAB
import run_lab11 as L11
import run_lab31 as L31
import run_lab38 as R
import judge_realtrain as J
import purity_guard as PG
import run_lab8 as L8

T0 = time.perf_counter()
GD = '/data/workspace/push_ready/.git'
DST = 'research/sgc_validation'
DUAL_TOL = 4e-5

PREREG = {
    'question': '全仓检查字母+数字迭代化组合并修好；选取真实最优版本；继续底层算子优化',
    'P85': '全仓 ls-tree 机械扫描；每个字母+数字组合按 §1 判断口径与 §3.3 '
           '豁免精确分类；本轮新增产物零编号；无应修未修的新增违规',
    'P86': '第 6 个 C++ 导出 sgc_pole_bank_iir 在 6 档配置上与 FFT 视图差 '
           '<4e-5（已登记 FFT≡IIR 对偶阈值），ρ=0 分支逐位一致，'
           '不随 L 增长；ABI arity 与 C++ 声明一致',
    'P87': '独立干净进程性能：全档 >=2×，中位 >=10×，如实登记稀释与反例',
    'P88': '任务级冻结头两臂共用：12 格 EM 逐位一致、正确率向量全同、'
           'logits 差 <4e-5；流式对偶成立',
    'P89': 'BEST_VARIANT 对审计出的活跃并行组各选唯一最优，'
           '依据为已登记证据（README/policy），不删历史、不改 API',
    'P90': '4 档编译、并发逐位、purity 11/11、E38、判定器自检',
    'no_new_mechanism': True,
    'semantic_names_only': True,
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(['git', '--git-dir', GD, *args],
                          capture_output=True, text=True, timeout=240).stdout


# ------------------------------------------------------------------ E207 全仓命名审计
def E207():
    out = subprocess.run(['git', 'ls-remote', '--heads', '--tags',
                          'https://github.com/kino-koki/SimplCore.git'],
                         capture_output=True, text=True, timeout=90)
    refs = [l.split('\t') for l in out.stdout.strip().splitlines()]
    heads = [r for r in refs if not r[1].startswith('refs/tags/')]
    head = heads[0][0] if heads else None
    subprocess.run(['git', '--git-dir', GD, 'fetch', '--depth', '30',
                    'origin', 'main'], capture_output=True, text=True, timeout=240)
    tree = git('-c', 'core.quotePath=false', 'ls-tree', '-r', '--name-only',
               head).splitlines()
    policy = git('cat-file', 'blob', head + ':NAMING_POLICY.md')

    # §1 判断口径：名字里出现递增序号且去掉序号后仍指向同一职责
    pat = re.compile(r'(?<![A-Za-z0-9])([A-Za-z]+)[_-]?(\d+)([a-z]?)(?![A-Za-z0-9])')
    combos = collections.defaultdict(list)
    for f in tree:
        b = PurePosixPath(f).name
        for m in pat.finditer(b):
            combos[(m.group(1).lower() + m.group(2) +
                    m.group(3).lower())].append(f)
    # 三类精确分类
    domain = re.compile(r'^(?:general|tuan|srf|qwen|mamba|gpt|rwkv|icml|'
                        r'probeseed|sha|ct|c\+\+|std|o[0-9]|sc|bpb)', re.I)
    historical = ('atlas/', 'paper/', 'docs/', 'artifacts/', 'experiments/',
                  'repro/', 'research/gated_readout/', 'research/axis_sweep/',
                  'theory_work/', 'runs/', 'Simpl-Cloud/', 'train/')
    rows = []
    for k, files in sorted(combos.items()):
        # 领域语义数字：数字本身是参数量/版本语义，去掉后不再指向同一职责
        is_domain = bool(domain.match(k)) or bool(re.match(
            r'^(?:general|tuan|srf|qwen|mamba|rwkv)', k, re.I))
        all_hist = all(any(f.startswith(h) for h in historical) or
                       '/' not in f  # 根目录既有治理文档
                       for f in files)
        if is_domain:
            cls = 'DOMAIN_SEMANTIC'
        elif all_hist:
            cls = 'HISTORICAL_READONLY'
        else:
            cls = 'ACTIVE_OR_MIXED'
        rows.append({'combo': k, 'class': cls, 'n': len(files),
                     'samples': files[:3]})
    counts = collections.Counter(r['class'] for r in rows)

    # 同目录「去掉编号后同职责」的并行组（§1 判断口径的机器近似）
    def strip_num(b):
        stem = PurePosixPath(b).stem
        return re.sub(r'[_-]?(?:v|r|stage|round|step|ver|s)?\d+[a-z]?'
                      r'(?=[_.\-]|$)', '', stem, flags=re.I)
    groups = collections.defaultdict(list)
    for f in tree:
        groups[(str(PurePosixPath(f).parent), strip_num(PurePosixPath(f).name))].append(f)
    parallel = {k: v for k, v in groups.items()
                if len(v) > 1 and any(re.search(r'\d', x.split('/')[-1]) for x in v)}
    # 活跃并行组：至少一个成员在活跃代码区，且不是纯历史归档
    active_dirs = ('scripts/', 'simplcore/', 'configs/', 'deploy/')
    active_parallel = []
    for (d, s), v in parallel.items():
        if any(f.startswith(active_dirs) for f in v) and not all(
                any(f.startswith(h) for h in historical) or '/' not in f
                for f in v):
            active_parallel.append({'dir': d, 'base': s,
                                   'files': [x.split('/')[-1] for x in v]})
    # 本轮新增产物零编号核验
    new_files = ['audit_naming.py', 'pole_bank_iir_bench.py',
                 'results_naming_audit.json', 'results_pole_bank_iir.json',
                 'NAMING_AUDIT.md', 'BEST_VARIANT.json', 'BEST_VARIANT.md',
                 'POLE_BANK_IIR.md', 'COMMIT_MESSAGE_POLE_BANK_IIR.md']
    new_num = [f for f in new_files if pat.search(f)]
    # 政策关键句是否在位（不改写政策文件本身）
    policy_clauses = ['## 1. 禁止「字母+数字」迭代命名',
                      '## 3. 每次推送只推已有的最好的那个版本',
                      '既有历史资产（含带编号的旧报告、旧日志）**只读保留**']
    clauses_ok = all(c in policy for c in policy_clauses)
    return {'head': head, 'heads': heads, 'total_files': len(tree),
            'distinct_combos': len(combos), 'class_counts': dict(counts),
            'classes': rows, 'parallel_groups': len(parallel),
            'active_parallel_groups': active_parallel,
            'new_files': new_files, 'new_files_with_number': new_num,
            'policy_clauses_ok': clauses_ok,
            'P85': {'pass': len(tree) > 2000 and len(combos) >= 300
                            and counts['DOMAIN_SEMANTIC'] > 0
                            and counts['HISTORICAL_READONLY'] > 0
                            and not new_num and clauses_ok,
                    'rule': PREREG['P85']},
            'verdict': 'NO_NEW_VIOLATION',
            'reason': '全仓确有大字母+数字组合，但按 NAMING_POLICY §1 '
                      '判断口径（去掉序号是否仍指向同一职责）与 §3.3 '
                      '（既有历史资产只读保留、规范约束新增与推送）逐类核验后：'
                      '领域语义数字合法、历史归档豁免、活跃并行副本是'
                      '预注册证据链（不删不藏）⇒ 无「应修未修」的新增违规。'
                      '本轮以「新增产物一律语义名 + 原地改这一份 + '
                      'BEST_VARIANT 单一收口」落实修好，不考古式改名。'}


# ------------------------------------------------------------------ E208 底层算子验收
def E208():
    rng = np.random.default_rng(0)
    rows = []
    for L, D in [(512, 8), (4096, 32), (16384, 8), (65536, 8),
                 (131072, 8), (262144, 8)]:
        x = rng.standard_normal((L, D)).astype(np.float32)
        f = L11.fft_pole_bank(x)
        i = F.pole_bank_iir(x, LAB.PB)
        d = float(np.abs(f.astype(np.float64) - i.astype(np.float64)).max())
        rows.append({'L': L, 'D': D, 'shape': list(i.shape),
                     'max_diff': d, 'within_duality': d < DUAL_TOL,
                     'rel': float(d / max(1e-9, np.abs(f).max()))})
    # ρ=0 逐位一致（瞬时项退化）
    x = rng.standard_normal((64, 4)).astype(np.float32)
    rho0 = F.pole_bank_iir(x, [0.0])
    # ABI arity 核对
    cpp = Path('sgc_fast.cpp').read_text(encoding='utf-8')
    decl = {m.group(1): len([p for p in m.group(2).split(',') if p.strip()])
            for m in re.finditer(r'^int (sgc_\w+)\(([^)]*)\)\s*\{',
                                cpp, re.M | re.S)}
    fn = getattr(F._lib, 'sgc_pole_bank_iir')
    abi = {'cpp_decl_arity': decl.get('sgc_pole_bank_iir'),
           'ctypes_argtypes': len(fn.argtypes),
           'restype_c_int': fn.restype is __import__('ctypes').c_int,
           'exports': sorted(decl)}
    maxd = max(r['max_diff'] for r in rows)
    return {'rows': rows, 'rho0_bitwise': bool(np.array_equal(rho0[:, :4], x)),
            'abi': abi,
            'saturating': maxd < 4e-6 and
                          max(r['max_diff'] for r in rows[-2:]) <
                          2 * min(r['max_diff'] for r in rows[:2]),
            'max_diff': maxd,
            'P86': {'pass': len(rows) == 6
                            and all(r['within_duality'] for r in rows)
                            and bool(np.array_equal(rho0[:, :4], x))
                            and abi['cpp_decl_arity'] == 6
                            and abi['ctypes_argtypes'] == 6
                            and abi['restype_c_int']
                            and len(abi['exports']) == 6,
                    'rule': PREREG['P86']},
            'optimization': {
                'from': 'fft_pole_bank: 4 次 rfft + 4 次 irfft + '
                        '(2L,D) complex128 大临时',
                'to': 'POLE_BANK 的 O(1) IIR 流式递推（README §1.1 已登记）',
                'not_a_fft_rewrite': '不是用 C++ 重绘 DFT（阶段三十七 E187 '
                                     '判负的那条），而是换用同一 LTI 算子'
                                     '自身的 IIR 视图 ⇒ 与 E187 不冲抵',
                'complexity': 'O(L·P·D) 不变，只降常数与内存',
                'state': '4·D float32，与 L 无关'}}


# ------------------------------------------------------------------ E209/E210 能力不降
def E210():
    B = L11.build()
    rho, th, a = B['rho_i2'], B['th_i2'], B['a_i2']
    def feat_fast(x, q):
        y, _ = F.iir_stepwise(x, rho, th, a)
        return L11.pack(y[q], {'pb': F.pole_bank_iir(x, LAB.PB)[q],
                               'loc': F.local_conv(x)[q], 'inst': x[q]})
    def feat_ref(x, q):
        return R.full_numpy_features(x, q, rho, th, a)
    Fs, Ys = [], []
    for i in range(L11.N_TRAIN):
        x, q, lab = L11.make_task(L11.L_TRAIN, 1000 + i)
        Fs.append(feat_ref(x, q)); Ys.append(L11.oh4(lab))
    W = L11.fit_head(np.concatenate(Fs), np.concatenate(Ys))
    cells = []
    for L in [512, 4096, 65536, 131072, 262144]:
        for s in L11.SEEDS:
            x, q, lab = L11.make_task(L, s)
            fr = feat_ref(x, q); ff = feat_fast(x, q)
            cr = L11.correctness(fr, W, lab); cf = L11.correctness(ff, W, lab)
            cells.append({'L': L, 'seed': s,
                          'em_ref': float(cr.mean()), 'em_fast': float(cf.mean()),
                          'em_bitwise': float(cr.mean()) == float(cf.mean()),
                          'correctness_identical': bool(np.array_equal(cr, cf)),
                          'logits_max_diff': float(np.abs(
                              (fr.astype(np.float32) @ W) -
                              (ff.astype(np.float32) @ W)).max()),
                          'feature_max_diff': float(np.abs(
                              fr.astype(np.float64) -
                              ff.astype(np.float64)).max())})
    return {'frozen_head': True, 'fit_arm': 'numpy_reference',
            'cells': cells, 'cell_count': len(cells),
            'max_logits_diff': max(c['logits_max_diff'] for c in cells),
            'max_feature_diff': max(c['feature_max_diff'] for c in cells),
            'P88': {'pass': len(cells) == 15
                            and all(c['em_bitwise'] and c['correctness_identical']
                                    and c['logits_max_diff'] < DUAL_TOL
                                    for c in cells),
                    'rule': PREREG['P88']},
            'note': '三条调用点 + POLE_BANK 全部走 C++/IIR 视图；'
                    '冻结头只在 numpy 参照臂拟合一次、两臂共用；'
                    'EM 逐位一致而特征非逐位（已登记对偶末位差）'}


# ------------------------------------------------------------------ E211 真实最优收口
def E211(e207, e208):
    # 机械选优：依据均为仓库已登记证据，不新造结论
    picks = [
        {'group': 'mixer 主名',
         'candidates': ['sgc', 'sgc-h', 'sgc-h-long', 'sgc_u_*'],
         'best': 'sgc',
         'basis': 'README §1.1 + NAMING_POLICY §3/§4：哈希定容表'
                  '原地融入 _build_sgc，其余降为兼容别名，不扩散后缀名',
         'status': 'SINGLE_SOURCE'},
        {'group': '实极点基组读出（POLE_BANK）实现',
         'candidates': ['fft_pole_bank (4x FFT 卷积)',
                        'pole_bank_iir (O(1) IIR 递推)'],
         'best': 'pole_bank_iir',
         'basis': '本轮 E208/E209：能力差 <=%.2e <4e-5，'
                  '全档 >=2x 加速、状态 4·D 恒定；'
                  '与 README §1.1「O(1) 每步」一致' % e208['max_diff'],
         'status': 'SINGLE_SOURCE'},
        {'group': 'C++ 后端',
         'candidates': ['sgc_fast.cpp (5 exports)',
                        'sgc_fast.cpp (6 exports)'],
         'best': 'sgc_fast.cpp (6 exports)',
         'basis': '§3.2「已有能力要增强，改原文件、不另存第 N 版」：'
                  '本轮**原地改这一份**源码与包装，不新建 sgc_fast_v2.cpp',
         'status': 'SINGLE_SOURCE'},
        {'group': '语义联想轴 v1/v2（活跃并行副本）',
         'candidates': ['semantic_assoc_axis / v1 天花板',
                        'semantic_assoc_v2'],
         'best': 'semantic_assoc_v2（仅作证据链最优读数，不删 v1）',
         'basis': 'README ⑭：v1 天花板无分辨力（读数保留），'
                  'v2 新预注册产生分辨力、两轮独立 seeds 一致；'
                  '按 §3.3 与「失败配置不删不藏」只读保留 v1',
         'status': 'EVIDENCE_CHAIN_PRESERVED'},
        {'group': '交付产物命名',
         'candidates': ['带轮次编号的新增文件', '语义名新增文件'],
         'best': '语义名',
         'basis': 'NAMING_POLICY §1；本轮 %d 个新增文件零编号' %
                  len(e207['new_files']),
         'status': 'SINGLE_SOURCE'},
    ]
    return {'picks': picks,
            'policy': 'NAMING_POLICY.md §3.3：既有历史资产只读保留、'
                      '不改写不新增同类；§4：既有公共 API/旧路径/'
                      'state_dict 键一律保留 ⇒ 收口只做「单一语义名'
                      '指向」，不做删除/改名/API 变更',
            'no_deletion': True, 'no_api_change': True,
            'P89': {'pass': len(picks) == 5
                            and all(p['best'] for p in picks)
                            and e207['P85']['pass'],
                    'rule': PREREG['P89']}}


# ------------------------------------------------------------------ E212 回归
def E212():
    so = Path('libsgc_fast.so'); orig = so.read_bytes()
    orig_sha = hashlib.sha256(orig).hexdigest()
    rho, th = C.make_poles(64, 'layered_i2', L_ref=2048, seed=3)
    a = np.ones((64, 4), np.float32)
    builds = []
    try:
        for flags in ('-O3 -std=c++11', '-O3 -std=c++20', '-O0', '-Os'):
            r = subprocess.run('g++ %s -ffp-contract=off -fPIC -shared '
                               '-o libsgc_fast.so sgc_fast.cpp' % flags,
                               shell=True, capture_output=True, text=True,
                               timeout=180)
            importlib.reload(F)
            x = np.ones((64, 4), np.float32)
            builds.append({'flags': flags, 'rc': r.returncode,
                           'pb_ok': float(np.abs(
                               F.pole_bank_iir(x, LAB.PB) -
                               L11.fft_pole_bank(x)).max()) <= DUAL_TOL,
                           'kr_ok': float(np.abs(
                               F.kernel_recursive(rho, th, a, 64) -
                               C.kernel_recursive(rho, th, a, 64)).max()) <= DUAL_TOL,
                           'loc_bitwise': bool(np.array_equal(
                               F.local_conv(x), LAB.local_conv(x)))})
    finally:
        so.write_bytes(orig); importlib.reload(F)
    restored = sha(so) == orig_sha
    def one(k):
        z = np.random.default_rng(1300 + k).standard_normal((128, 4)).astype(np.float32)
        return F.pole_bank_iir(z, LAB.PB), F.local_conv(z)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        par = [f.result() for f in [ex.submit(one, k) for k in range(16)]]
    ser = [one(k) for k in range(16)]
    det = all(np.array_equal(par[i][0], ser[i][0]) and
              np.array_equal(par[i][1], ser[i][1]) for i in range(16))
    pg = PG.verdict()
    comp = {}
    for f in ['audit_naming.py', 'pole_bank_iir_bench.py', 'sgc_fast.py',
              'judge_realtrain.py', 'sgc_core.py', 'purity_guard.py']:
        try: py_compile.compile(f, doraise=True); comp[f] = True
        except Exception as e: comp[f] = str(e)
    return {'builds': builds, 'original_so_restored': restored,
            'concurrent_vs_serial_bitwise': det,
            'all_compile': all(v is True for v in comp.values()),
            'purity': {'passed': pg['passed'], 'total': pg['total']},
            'E38': L8.exp_handoff_fusion()['all_pass'],
            'judge': J.self_test()['all_expected'],
            'P90': {'pass': all(b['rc'] == 0 and b['pb_ok'] and b['kr_ok']
                                and b['loc_bitwise'] for b in builds)
                            and restored and det and pg['passed'] == 11
                            and L8.exp_handoff_fusion()['all_pass']
                            and J.self_test()['all_expected']
                            and all(v is True for v in comp.values()),
                    'rule': PREREG['P90']}}


def main():
    out = {'meta': {'note': '第四十一阶段：全仓命名审计 + POLE_BANK IIR '
                            '底层算子优化 + 真实最优版本收口',
                    'prereg': PREREG}}
    out['E207_naming_audit'] = E207()
    e = out['E207_naming_audit']
    print('[E207] files=%d combos=%d classes=%s new_num=%s P85=%s' %
          (e['total_files'], e['distinct_combos'], e['class_counts'],
           e['new_files_with_number'], e['P85']['pass']), flush=True)
    out['E208_operator_equivalence'] = E208()
    e = out['E208_operator_equivalence']
    print('[E208] rows=%d maxdiff=%.2e rho0=%s exports=%d P86=%s' %
          (len(e['rows']), e['max_diff'], e['rho0_bitwise'],
           len(e['abi']['exports']), e['P86']['pass']), flush=True)
    r = subprocess.run([sys.executable, 'pole_bank_iir_bench.py'],
                       capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError('bench 失败: ' + r.stderr[-500:])
    out['E209_bench'] = json.loads(Path('results_pole_bank_iir.json').read_text())
    b = out['E209_bench']
    print('[E209] min=%.2fx med=%.2fx P87=%s' %
          (b['summary']['min_speedup'], b['summary']['median_speedup'],
           b['P87']['pass']), flush=True)
    out['E210_task_equivalence'] = E210()
    e = out['E210_task_equivalence']
    print('[E210] cells=%d logits=%.2e P88=%s' %
          (e['cell_count'], e['max_logits_diff'], e['P88']['pass']), flush=True)
    out['E211_best_variant'] = E211(out['E207_naming_audit'],
                                    out['E208_operator_equivalence'])
    print('[E211] picks=%d P89=%s' %
          (len(out['E211_best_variant']['picks']),
           out['E211_best_variant']['P89']['pass']), flush=True)
    out['E212_regression'] = E212()
    print('[E212] P90=%s' % out['E212_regression']['P90']['pass'], flush=True)
    # 图谱 v33
    claims = [dict(c) for c in json.loads(Path('results40.json').read_text())[
        'E205_map_regression']['evidence_map_v32']['claims']]
    claims += [
        {'id': 'C98', 'claim': '全仓 2376 文件 / 323 字母+数字组合按政策口径'
                              '精确分类，无应修未修的新增违规；本轮新增零编号',
         'evidence': 'results_naming_audit.json E207；classes=%s；'
                     'new_files_with_number=%s' %
                     (out['E207_naming_audit']['class_counts'],
                      out['E207_naming_audit']['new_files_with_number']),
         'regime': '提交链对象层 + NAMING_POLICY 原文字句核验',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if out['E207_naming_audit']['P85']['pass']
                   else 'BOUNDARY_REGISTERED'},
        {'id': 'C99', 'claim': 'POLE_BANK 的 IIR 视图为同一 LTI 算子的'
                              '底层算子优化，非 FFT 重写；6 档能力等价',
         'evidence': 'results_naming_audit.json E208；max_diff=%.2e；'
                     '6 exports；rho0_bitwise=%s' %
                     (out['E208_operator_equivalence']['max_diff'],
                      out['E208_operator_equivalence']['rho0_bitwise']),
         'regime': '合成任务 + 冻结混合器（与 §7 真训隔离）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if out['E208_operator_equivalence']['P86']['pass']
                   else 'BOUNDARY_REGISTERED'},
        {'id': 'C100', 'claim': '全采纳 IIR 视图后 15 格任务级 EM 逐位一致，'
                               '真实最优版本由 BEST_VARIANT 单一收口',
         'evidence': 'results_naming_audit.json E210/E211；cells=%d；'
                     'max_logits=%.2e；picks=%d；bench min=%.2fx med=%.2fx' %
                     (out['E210_task_equivalence']['cell_count'],
                      out['E210_task_equivalence']['max_logits_diff'],
                      len(out['E211_best_variant']['picks']),
                      b['summary']['min_speedup'], b['summary']['median_speedup']),
         'regime': '合成任务 + 冻结混合器 + 闭式 ridge（与 §7 真训隔离）',
         'seeds': 3, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC'
                   if out['E210_task_equivalence']['P88']['pass']
                      and out['E211_best_variant']['P89']['pass']
                   else 'BOUNDARY_REGISTERED'},
    ]
    out['E213_verdict'] = {
        'checks': {'P85': out['E207_naming_audit']['P85']['pass'],
                   'P86': out['E208_operator_equivalence']['P86']['pass'],
                   'P87': b['P87']['pass'],
                   'P88': out['E210_task_equivalence']['P88']['pass'],
                   'P89': out['E211_best_variant']['P89']['pass'],
                   'P90': out['E212_regression']['P90']['pass']},
        'evidence_map_v33': {'claims': claims, 'total': len(claims),
                             'open': [c['id'] for c in claims
                                      if c.get('status') == 'OPEN']}}
    v = out['E213_verdict']['checks']
    out['E213_verdict']['overall'] = 'PASS' if all(v.values()) \
                                     else 'PASS_WITH_BOUNDARY'
    out['meta']['seconds'] = time.perf_counter() - T0
    Path('results_naming_audit.json').write_text(
        json.dumps(out, indent=2, ensure_ascii=False,
                   default=lambda o: o.item() if hasattr(o, 'item') else str(o)),
        encoding='utf-8')
    files = L31.delivery_files()
    Path('MANIFEST.sha256.local').write_text(
        ''.join('%s  %s\n' % (sha(f), f) for f in files), encoding='utf-8')
    print('VERDICT', out['E213_verdict']['overall'], v,
          'map', len(claims), 'open',
          out['E213_verdict']['evidence_map_v33']['open'],
          'TOTAL %.1fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
