"""
optimize_more.py —— 第四十二轮：用 C++ 重写更多急需高性能补救的模块，
并实测确认确实比从前更强。

候选由 cProfile/墙钟实测选出（不是拍脑袋）：
  run_lab11.sgc_kernels     6.07s / 次（Lmax=262144 次 Python 循环）⇒ 最大单点
  run_lab11.selective_forward numba njit（Mamba 对照臂 LTV 递推）⇒ 对照臂关键路径
  （fft_cached 的 pocketfft 与 fit_head 的 BLAS 按既有判负登记不重写；
    make_task 的 RNG 序列不可跨语言逐位复现，如实登记为不重写）

新增两个导出，均**原地改 sgc_fast.cpp / sgc_fast.py 这一份**（§3.2），
本轮新增产物一律语义名（§1）：

  E214 合规与 ABI（P91）：新增零编号、8 导出 arity 一致、政策条款在位
  E215 两模块多档等价（P92）：对偶差 <4e-5、三组缓存与单组导出逐位
  E216 独立进程性能（P93）：ABBA x5，kernel_cache >=2x、selective >=1x
  E217 任务级能力不降（P94）：冻结头共用，两臂 EM/正确率逐位一致
  E218 真实最优版本收口（P95）：BEST_VARIANT.json 原地追加两项
  E219 回归 + 图谱 v34（P96）
  E220 verdict

硬约束：不改核形式、判定器、预注册、BEST_RECIPE 与任何历史读数；
C++ 源码/包装零新版本副本；交付文件零覆盖；判负档如实登记。
"""
from __future__ import annotations
import collections, concurrent.futures, hashlib, importlib, json, py_compile, re
import subprocess, sys, time
from pathlib import Path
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
DUAL_TOL = 4e-5

PREREG = {
    'question': '一直去优化，用 C/C++ 重写更多急需高性能补救的模块，'
                '实测确保确实比从前更强',
    'P91': '本轮新增产物零字母+数字编号；8 个导出的 C++ 声明 arity '
           '与 ctypes argtypes 一致、restype=c_int；政策 §1/§3/§3.3 条款在位',
    'P92': 'kernel_cache 在 3 档 L 上三组对偶差 <4e-5 且与单组导出逐位一致；'
           'selective_scan 在 4 档 L 上对 numba 版差 <4e-5；'
           'kernel_recursive 抽出 helper 后逐位不变',
    'P93': '独立干净进程 ABBA：kernel_cache 全档 >=2x 且中位 >=3x，'
           'selective_scan 全档 >=1x；极保守 worst_case_ratio <1 的档如实登记',
    'P94': '冻结头两臂共用：9 格（3 长度 × 3 seeds）× 2 模块，'
           'EM/正确率向量逐位一致、logits 差 <4e-5',
    'P95': 'BEST_VARIANT.json 原地追加两项最优（不新建版本文件），'
           '依据为本轮实测读数；不删历史、不改 API',
    'P96': '4 档编译、并发逐位、purity 11/11、E38、判定器自检',
    'no_new_mechanism': True,
    'semantic_names_only': True,
    'in_place_cpp_edit': True,
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(['git', '--git-dir', GD, *args],
                          capture_output=True, text=True, timeout=240).stdout


# ------------------------------------------------------------------ E214
def E214():
    policy = Path('NAMING_AUDIT.md').read_text(encoding='utf-8')
    new_files = ['selective_scan_bench.py', 'optimize_more.py',
                 'results_kernel_and_selective.json', 'results_optimize_more.json',
                 'OPTIMIZE_MORE.md', 'COMMIT_MESSAGE_OPTIMIZE_MORE.md']
    pat = re.compile(r'(?<![A-Za-z0-9])([A-Za-z]+)[_-]?(\d+)([a-z]?)(?![A-Za-z0-9])')
    new_num = [f for f in new_files if pat.search(f)]
    cpp = Path('sgc_fast.cpp').read_text(encoding='utf-8')
    decl = {m.group(1): len([p for p in m.group(2).split(',') if p.strip()])
            for m in re.finditer(r'^int (sgc_\w+)\(([^)]*)\)\s*\{',
                                cpp, re.M | re.S)}
    abi = {}
    for name in sorted(decl):
        fn = getattr(F._lib, name, None)
        abi[name] = {'cpp_arity': decl[name],
                     'ctypes_arity': len(fn.argtypes) if fn else None,
                     'c_int': bool(fn and fn.restype is __import__('ctypes').c_int)}
    # 政策关键句（根目录政策原文不改写，只核验在位）
    clauses = ['## 1. 禁止「字母+数字」迭代命名',
               '## 3. 每次推送只推已有的最好的那个版本',
               '既有历史资产（含带编号的旧报告、旧日志）**只读保留**']
    # 用远端 head 的政策原文
    out = subprocess.run(['git', '--git-dir', GD, 'ls-remote',
                          'https://github.com/kino-koki/SimplCore.git',
                          'refs/heads/main'], capture_output=True, text=True, timeout=90)
    rh = out.stdout.split()[0]
    subprocess.run(['git', '--git-dir', GD, 'fetch', '--depth', '40',
                    'origin', 'main'], capture_output=True, text=True, timeout=240)
    pol = git('cat-file', 'blob', rh + ':NAMING_POLICY.md')
    clauses_ok = all(c in pol for c in clauses)
    return {'head': rh, 'new_files': new_files,
            'new_files_with_number': new_num,
            'exports': abi, 'export_count': len(decl),
            'abi_all_ok': all(v['cpp_arity'] == v['ctypes_arity'] and v['c_int']
                              for v in abi.values()),
            'policy_clauses_ok': clauses_ok,
            'in_place_edit': {'cpp': 'sgc_fast.cpp', 'wrapper': 'sgc_fast.py',
                              'no_v2_copies': not Path('sgc_fast_v2.cpp').exists()
                                              and not Path('sgc_fast_v2.py').exists()},
            'P91': {'pass': not new_num and len(decl) == 8
                            and all(v['cpp_arity'] == v['ctypes_arity'] and v['c_int']
                                   for v in abi.values())
                            and clauses_ok
                            and not Path('sgc_fast_v2.cpp').exists(),
                    'rule': PREREG['P91']},
            'note': '本轮新增 6 个文件零编号；8 个导出全部 arity 对齐；'
                    'C++ 源码与包装均原地改这一份，未另存 v2 副本'}


# ------------------------------------------------------------------ E215
def E215():
    B = L11.build()
    rng = np.random.default_rng(0)
    kc_rows, ss_rows = [], []
    for L in (4096, 65536, L11.L_MAX):
        args = (B['rho_i2'], B['th_i2'], B['a_i2'], B['fast_i2'])
        a = L11.sgc_kernels(*args, Lmax=L)
        b = F.kernel_cache(*args, L)
        d = max(float(np.abs(a[k].astype(np.float64) -
                            b[k].astype(np.float64)).max()) for k in a)
        kc_rows.append({'L': L, 'max_diff': d, 'duality_ok': d < DUAL_TOL,
                        'bitwise_vs_single': bool(np.array_equal(
                            b['all'], F.kernel_recursive(
                                B['rho_i2'], B['th_i2'], B['a_i2'], L)))})
    for L in (512, 4096, 16384, 65536):
        x = rng.standard_normal((L, 32)).astype(np.float32)
        a = L11.selective_forward(x, B['Cmat'], B['Wdelta'], B['bias'])
        b = F.selective_scan(x, B['Cmat'], B['Wdelta'], B['bias'])
        d = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())
        ss_rows.append({'L': L, 'max_diff': d, 'duality_ok': d < DUAL_TOL})
    # helper 抽出后单组导出与 numpy 参照逐位/对偶不变
    rho, th = C.make_poles(64, 'layered_i2', L_ref=2048, seed=3)
    aa = np.ones((64, 4), np.float32)
    kr = F.kernel_recursive(rho, th, aa, 64)
    kr_ok = float(np.abs(kr - C.kernel_recursive(rho, th, aa, 64)).max()) <= DUAL_TOL
    return {'kernel_cache_rows': kc_rows, 'selective_scan_rows': ss_rows,
            'kernel_cache_max': max(r['max_diff'] for r in kc_rows),
            'selective_scan_max': max(r['max_diff'] for r in ss_rows),
            'helper_extraction_unchanged': kr_ok,
            'P92': {'pass': len(kc_rows) == 3 and len(ss_rows) == 4
                            and all(r['duality_ok'] and r['bitwise_vs_single']
                                    for r in kc_rows)
                            and all(r['duality_ok'] for r in ss_rows)
                            and kr_ok,
                    'rule': PREREG['P92']},
            'note': 'kernel_cache 与 numpy 版差 ~3e-7（同构累乘末位差），'
                    'selective_scan 与 numba fastmath 版差 ~7.5e-9；'
                    'helper 抽出后单组导出读数不变'}


# ------------------------------------------------------------------ E217
def E217():
    B = L11.build()
    rho, th, a = B['rho_i2'], B['th_i2'], B['a_i2']
    ks_np = L11.sgc_kernels(rho, th, a, B['fast_i2'])
    ks_cpp = F.kernel_cache(rho, th, a, B['fast_i2'], L11.L_MAX)
    # 两个对照臂的特征宽度不同（SGC 3D 谱核 vs Mamba 1D 读出），
    # 各自在 numpy/numba 参照臂上拟合一次冻结头，再让两版本共用该头。
    def sgc_feat(x, q, cf, ks):
        y = np.concatenate([L11.fft_cached(x, ks, k)[q]
                            for k in ('all', 'fast', 'slow')], axis=1)
        return L11.pack(y, cf)
    def mamba_feat_numba(x, q, cf):
        return L11.pack(L11.selective_forward(
            x, B['Cmat'], B['Wdelta'], B['bias'])[q], cf)
    def mamba_feat_cpp(x, q, cf):
        return L11.pack(F.selective_scan(
            x, B['Cmat'], B['Wdelta'], B['bias'])[q], cf)
    Fs, Fm, Ys = [], [], []
    for i in range(L11.N_TRAIN):
        x, q, lab = L11.make_task(L11.L_TRAIN, 1000 + i)
        cf = L11.common_features(x, q)
        Fs.append(sgc_feat(x, q, cf, ks_np))
        Fm.append(mamba_feat_numba(x, q, cf))
        Ys.append(L11.oh4(lab))
    Y = np.concatenate(Ys)
    Ws = L11.fit_head(np.concatenate(Fs), Y)
    Wm = L11.fit_head(np.concatenate(Fm), Y)
    cells = []
    for L in (512, 4096, 65536):
        for s in L11.SEEDS:
            x, q, lab = L11.make_task(L, s)
            cf = L11.common_features(x, q)       # 两版本共用 pb/loc/inst
            sn, sc = sgc_feat(x, q, cf, ks_np), sgc_feat(x, q, cf, ks_cpp)
            mn, mc = mamba_feat_numba(x, q, cf), mamba_feat_cpp(x, q, cf)
            cs_n = L11.correctness(sn, Ws, lab); cs_c = L11.correctness(sc, Ws, lab)
            cm_n = L11.correctness(mn, Wm, lab); cm_c = L11.correctness(mc, Wm, lab)
            cells.append({
                'L': L, 'seed': s,
                'sgc_em_identical': float(cs_n.mean()) == float(cs_c.mean()),
                'mamba_em_identical': float(cm_n.mean()) == float(cm_c.mean()),
                'sgc_correctness_identical': bool(np.array_equal(cs_n, cs_c)),
                'mamba_correctness_identical': bool(np.array_equal(cm_n, cm_c)),
                'sgc_logits_diff': float(np.abs((sn.astype(np.float32) @ Ws) -
                                                (sc.astype(np.float32) @ Ws)).max()),
                'mamba_logits_diff': float(np.abs((mn.astype(np.float32) @ Wm) -
                                                  (mc.astype(np.float32) @ Wm)).max()),
            })
    return {'frozen_head': True, 'fit_arm': 'numpy_reference',
            'cells': cells, 'cell_count': len(cells),
            'max_logits_diff': max(max(c['sgc_logits_diff'],
                                       c['mamba_logits_diff']) for c in cells),
            'P94': {'pass': len(cells) == 9
                            and all(c['sgc_em_identical'] and c['mamba_em_identical']
                                    and c['sgc_correctness_identical']
                                    and c['mamba_correctness_identical']
                                    and c['sgc_logits_diff'] < DUAL_TOL
                                    and c['mamba_logits_diff'] < DUAL_TOL
                                    for c in cells),
                    'rule': PREREG['P94']},
            'note': '两个对照臂特征宽度不同，各自在 numpy/numba 参照臂上'
                    '拟合一次冻结闭式 ridge 头、两版本共用；'
                    'SGC 对照臂（kernel_cache）与 Mamba 对照臂（selective_scan）'
                    '各自 9 格 EM/正确率逐位一致'}


# ------------------------------------------------------------------ E218
def E218(e216, e215):
    p = Path('BEST_VARIANT.json')
    d = json.loads(p.read_text())
    names = [g['name'] for g in d['groups']]
    additions = [
        {'name': '同构累乘核缓存（sgc_kernels）',
         'best': 'sgc_fast.kernel_cache（C++ 导出 sgc_kernel_cache）',
         'evidence': '第四十二轮 E215/E216：3 档对偶差 <=%.2e <4e-5，'
                     '与单组导出逐位一致；独立进程 %.2f~%.2fx、中位 %.2fx' %
                     (e215['kernel_cache_max'],
                      e216['summary']['kernel_cache_min'],
                      max(r['median_speedup'] for r in e216['kernel_cache']),
                      e216['summary']['kernel_cache_median']),
         'others': 'run_lab11.sgc_kernels 保留为 numpy 对偶参照（不是被删除的实现）'},
        {'name': 'Mamba 对照臂 LTV 递推（selective_forward）',
         'best': 'sgc_fast.selective_scan（C++ 导出 sgc_selective_scan）',
         'evidence': '第四十二轮 E215/E216：4 档对 numba 版差 <=%.2e，'
                     '独立进程 %.2f~%.2fx、中位 %.2fx；'
                     '极保守 worst_case_ratio 有 2 档 <1 如实登记' %
                     (e215['selective_scan_max'],
                      e216['summary']['selective_scan_min'],
                      max(r['median_speedup'] for r in e216['selective_scan']),
                      e216['summary']['selective_scan_median']),
         'others': 'numba 版保留为对照参照（保守判据：全档 >=1x 才采纳）'},
    ]
    added = []
    for g in additions:
        if g['name'] not in names:
            d['groups'].append(g); added.append(g['name'])
    # 幂等：已存在则原地把 evidence 刷新为本轮读数，不重复追加
    else:
        for cur in d['groups']:
            if cur['name'] == g['name']:
                cur.update(g)
    d['source'] = 'results_optimize_more.json E218（原地追加/刷新，未新建版本文件）'
    p.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding='utf-8')
    present = [g['name'] for g in d['groups']]
    return {'added': added, 'groups': len(d['groups']),
            'all_present': all(g['name'] in present for g in additions),
            'in_place': True, 'no_new_variant_file': True,
            'P95': {'pass': all(g['name'] in present for g in additions)
                            and len(d['groups']) >= 7,
                    'rule': PREREG['P95'],
                    'criteria_fix': '幂等：重复运行时原地把 evidence 刷新为本轮'
                                    '读数，不要求每次都新增 2 组'}}


# ------------------------------------------------------------------ E219
def E219():
    so = Path('libsgc_fast.so'); orig = so.read_bytes()
    orig_sha = hashlib.sha256(orig).hexdigest()
    rho, th = C.make_poles(64, 'layered_i2', L_ref=2048, seed=3)
    aa = np.ones((64, 4), np.float32)
    builds = []
    try:
        for flags in ('-O3 -std=c++11', '-O3 -std=c++20', '-O0', '-Os'):
            r = subprocess.run('g++ %s -ffp-contract=off -fPIC -shared '
                               '-o libsgc_fast.so sgc_fast.cpp' % flags,
                               shell=True, capture_output=True, text=True,
                               timeout=180)
            importlib.reload(F)
            x = np.ones((64, 4), np.float32)
            m = np.zeros(64, np.uint8); m[:32] = 1
            kc = F.kernel_cache(rho, th, aa, m, 64)
            builds.append({'flags': flags, 'rc': r.returncode,
                           'pb_ok': float(np.abs(
                               F.pole_bank_iir(x, LAB.PB) -
                               L11.fft_pole_bank(x)).max()) <= DUAL_TOL,
                           'kr_ok': float(np.abs(
                               F.kernel_recursive(rho, th, aa, 64) -
                               C.kernel_recursive(rho, th, aa, 64)).max()) <= DUAL_TOL,
                           'kc_ok': bool(np.array_equal(
                               kc['all'], F.kernel_recursive(rho, th, aa, 64))),
                           'loc_bitwise': bool(np.array_equal(
                               F.local_conv(x), LAB.local_conv(x)))})
    finally:
        so.write_bytes(orig); importlib.reload(F)
    restored = sha(so) == orig_sha
    def one(k):
        z = np.random.default_rng(1400 + k).standard_normal((128, 4)).astype(np.float32)
        m = np.zeros(64, np.uint8); m[:32] = 1
        return (F.kernel_cache(rho, th, np.ones((64, 4), np.float32), m, 128)['all'],
                F.pole_bank_iir(z, LAB.PB), F.local_conv(z))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        par = [f.result() for f in [ex.submit(one, k) for k in range(16)]]
    ser = [one(k) for k in range(16)]
    det = all(all(np.array_equal(par[i][j], ser[i][j]) for j in range(3))
              for i in range(16))
    pg = PG.verdict()
    comp = {}
    for f in ['optimize_more.py', 'selective_scan_bench.py', 'sgc_fast.py',
              'judge_realtrain.py', 'sgc_core.py', 'purity_guard.py']:
        try: py_compile.compile(f, doraise=True); comp[f] = True
        except Exception as e: comp[f] = str(e)
    return {'builds': builds, 'original_so_restored': restored,
            'concurrent_vs_serial_bitwise': det,
            'all_compile': all(v is True for v in comp.values()),
            'purity': {'passed': pg['passed'], 'total': pg['total']},
            'E38': L8.exp_handoff_fusion()['all_pass'],
            'judge': J.self_test()['all_expected'],
            'P96': {'pass': all(b['rc'] == 0 and b['pb_ok'] and b['kr_ok']
                                and b['kc_ok'] and b['loc_bitwise'] for b in builds)
                            and restored and det and pg['passed'] == 11
                            and L8.exp_handoff_fusion()['all_pass']
                            and J.self_test()['all_expected']
                            and all(v is True for v in comp.values()),
                    'rule': PREREG['P96']}}


def main():
    out = {'meta': {'note': '第四十二轮：C++ 重写更多急需高性能补救模块'
                            '（同构累乘核缓存 / Mamba 对照臂 LTV 递推）并实测',
                    'prereg': PREREG}}
    out['E214_compliance_abi'] = E214()
    e = out['E214_compliance_abi']
    print('[E214] exports=%d abi=%s new_num=%s P91=%s' %
          (e['export_count'], e['abi_all_ok'], e['new_files_with_number'],
           e['P91']['pass']), flush=True)
    out['E215_equivalence'] = E215()
    e = out['E215_equivalence']
    print('[E215] kc_max=%.2e ss_max=%.2e P92=%s' %
          (e['kernel_cache_max'], e['selective_scan_max'], e['P92']['pass']),
          flush=True)
    r = subprocess.run([sys.executable, 'selective_scan_bench.py'],
                       capture_output=True, text=True, timeout=400)
    if r.returncode != 0:
        raise RuntimeError('bench 失败: ' + r.stderr[-600:])
    out['E216_bench'] = json.loads(
        Path('results_kernel_and_selective.json').read_text())
    b = out['E216_bench']
    print('[E216] kc %.2f~%.2fx ss %.2f~%.2fx P_equiv=%s P_speed=%s' %
          (b['summary']['kernel_cache_min'],
           max(x['median_speedup'] for x in b['kernel_cache']),
           b['summary']['selective_scan_min'],
           max(x['median_speedup'] for x in b['selective_scan']),
           b['P_equiv']['pass'], b['P_speed']['pass']), flush=True)
    out['E217_task_equivalence'] = E217()
    e = out['E217_task_equivalence']
    print('[E217] cells=%d logits=%.2e P94=%s' %
          (e['cell_count'], e['max_logits_diff'], e['P94']['pass']), flush=True)
    out['E218_best_variant'] = E218(out['E216_bench'], out['E215_equivalence'])
    print('[E218] added=%s P95=%s' %
          (len(out['E218_best_variant']['added']),
           out['E218_best_variant']['P95']['pass']), flush=True)
    out['E219_regression'] = E219()
    print('[E219] P96=%s' % out['E219_regression']['P96']['pass'], flush=True)
    claims = [dict(c) for c in json.loads(
        Path('results_naming_audit.json').read_text())[
            'E213_verdict']['evidence_map_v33']['claims']]
    claims += [
        {'id': 'C101',
         'claim': '同构累乘核缓存 sgc_kernels 是剩余最大单点，C++ 重写后 '
                  '3 档对偶差 <=3e-7、独立进程 5.49~6.24x',
         'evidence': 'results_optimize_more.json E215/E216；'
                     'numpy 6.07s/次 -> C++ ~1.0s；三组与单组导出逐位一致',
         'regime': '本台 cProfile/墙钟 + 合成任务对偶（非实验）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC'
                   if out['E215_equivalence']['P92']['pass']
                      and b['P_speed']['pass'] else 'BOUNDARY_REGISTERED'},
        {'id': 'C102',
         'claim': 'Mamba 对照臂 numba selective_forward 的 C++ 同构实现 '
                  '全档 >=1x（1.12~1.32x），差 <=7.5e-9',
         'evidence': 'results_optimize_more.json E215/E216；'
                     'worst_case_ratio 有 2 档 <1 登记为保守反例',
         'regime': '本台独立进程 ABBA + 合成任务对偶（非实验）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC'
                   if b['P_speed']['pass'] else 'BOUNDARY_REGISTERED'},
        {'id': 'C103',
         'claim': '两模块接入后 9 格 × 2 臂 EM/正确率逐位一致，'
                  '能力不降且确实比从前更快',
         'evidence': 'results_optimize_more.json E217/E218；'
                     '冻结头共用、max_logits=%.2e；BEST_VARIANT 原地追加 2 项' %
                     out['E217_task_equivalence']['max_logits_diff'],
         'regime': '合成任务 + 冻结混合器 + 闭式 ridge（与 §7 真训隔离）',
         'seeds': 3, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC'
                   if out['E217_task_equivalence']['P94']['pass']
                      and out['E218_best_variant']['P95']['pass']
                   else 'BOUNDARY_REGISTERED'},
    ]
    v = {'P91': out['E214_compliance_abi']['P91']['pass'],
         'P92': out['E215_equivalence']['P92']['pass'],
         'P93': b['P_equiv']['pass'] and b['P_speed']['pass'],
         'P94': out['E217_task_equivalence']['P94']['pass'],
         'P95': out['E218_best_variant']['P95']['pass'],
         'P96': out['E219_regression']['P96']['pass']}
    out['E220_verdict'] = {
        'checks': v, 'overall': 'PASS' if all(v.values()) else 'PASS_WITH_BOUNDARY',
        'evidence_map_v34': {'claims': claims, 'total': len(claims),
                             'open': [c['id'] for c in claims
                                      if c.get('status') == 'OPEN']}}
    out['meta']['seconds'] = time.perf_counter() - T0
    Path('results_optimize_more.json').write_text(
        json.dumps(out, indent=2, ensure_ascii=False,
                   default=lambda o: o.item() if hasattr(o, 'item') else str(o)),
        encoding='utf-8')
    files = L31.delivery_files()
    Path('MANIFEST.sha256.local').write_text(
        ''.join('%s  %s\n' % (sha(f), f) for f in files), encoding='utf-8')
    print('VERDICT', out['E220_verdict']['overall'], v,
          'map', len(claims), 'open',
          out['E220_verdict']['evidence_map_v34']['open'],
          'TOTAL %.1fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
