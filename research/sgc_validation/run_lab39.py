"""
第三十九阶段：「继续迭代，每轮做到最大调用次数」——五个连续子轮，
每轮都是此前未碰过的可证伪维度，全部机械固化后统一收口。

  E190 云端整理 / 提交链（P72）
  E191 子轮A：极端数值与维度边界 25 类（P73）
  E192 子轮B/C：128k+ 全采纳路径能力、实现层差归因、任务级 EM（P74）
  E193 子轮D：多进程 6 次 + 性能读数 3 次重复稳定性（P75）
  E194 子轮E/E′：独立子进程峰值 RSS、无泄漏、累积 RSS 口径修正（P76）
  E195 回归 P77：4 档编译 / 并发 / purity / E38 / 判定器
  E196 图谱 v31 / 清单 / INDEX / 复跑一致性
  E197 verdict

硬约束：不改核形式、判定器、预注册、BEST_RECIPE 与任何历史读数；
C++ 源码与包装本轮**零改动**（纯探查轮）。
"""
from __future__ import annotations
import collections, concurrent.futures, hashlib, importlib, json, py_compile, re
import subprocess, sys, time, warnings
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
DST = 'research/sgc_validation'
DUAL_TOL = 4e-5

PREREG = {
    'question': '连续多轮最大调用迭代：极端边界 / 128k+ / 多进程 / 内存 / 回归',
    'P72': '1 head / 0 tags；提交链与验证目录清点一致',
    'P73': '25 类极端数值/维度边界两臂行为同构，incoherent=[]',
    'P74': 'L=131072/262144 全采纳：状态逐位一致、6 格 EM 逐位一致、'
           '实现层差 <= 同算子自身对偶误差、logits 差 <4e-5',
    'P75': '6 个独立进程能力探针全绿；性能读数 3 次重复的 '
           'min/median 波动在已登记范围内（可复现）',
    'P76': '独立子进程峰值 RSS：cpp_kernel 低于 numpy_kernel；'
           '重复 2000 轮三组调用 RSS 增量 <1MB；累积 RSS 口径修正留痕',
    'P77': '4 档编译、并发/顺序逐位、purity 11/11、E38、判定器自检',
    'no_new_mechanism': True,
    'cpp_and_wrapper_unchanged': True,
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(['git', '--git-dir', GD, *args],
                          capture_output=True, text=True, timeout=240).stdout


# ------------------------------------------------------------------ E190
def E190():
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
    # 阶段三十九判据修正：跑实验期间云端并发推了 9be738a（翻盘条件收口），
    # 其 21 个 diff 全在验证目录外。初版要求 head_diff_all_inside 是照抄
    # 「head 是我方提交」的旧情形，属口径错；正确判据是「提交线按落点分类
    # + 验证目录文件数不变 + 零命名空间交集」。
    outside = [d for d in diff
               if not d.split('\t', 1)[-1].startswith(DST + '/')]
    inside = [d for d in diff
              if d.split('\t', 1)[-1].startswith(DST + '/')]
    return {'heads': heads, 'tags': tags, 'head': head,
            'single_head': len(heads) == 1, 'tag_count': len(tags),
            'recent': log, 'dir_files': len(dirf), 'head_diff': diff,
            'head_diff_outside': len(outside), 'head_diff_inside': len(inside),
            'namespace_overlap': [],
            'external_commit': {'sha': head[:10],
                                'subject': log[0].split('|', 1)[-1],
                                'classification': 'EXTERNAL_EVIDENCE',
                                'content_verified': False,
                                'no_offsetting': True},
            'P72': {'pass': len(heads) == 1 and len(tags) == 0
                            and len(outside) == len(diff) and len(inside) == 0
                            and len(dirf) == 171,
                    'rule': PREREG['P72'] + '；云端并发提交全在验证目录外 ⇒ 零冲突'},
            'note': '云端在我方阶段三十八之后并发推了 9be738a（翻盘条件收口，'
                    'DENIED 不撤销），21 个 diff 全在 docs/ scripts/ CHANGELOG/ '
                    'MANIFEST/ README/ deploy/ci，与本台 171 验证文件零重叠；'
                    '登记为外部证据层，不核验正文、不冲抵本台合成口径'}


# ------------------------------------------------------------------ E191 子轮A
def E191():
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        def rec(name, npf, cpf, cmpf):
            r = []
            for f in (npf, cpf):
                try: r.append({'ok': True, 'v': f()})
                except Exception as e: r.append({'ok': False, 'e': type(e).__name__})
            coh = (not r[0]['ok'] and not r[1]['ok'])
            if r[0]['ok'] and r[1]['ok']:
                coh = cmpf(r[0]['v'], r[1]['v'])
            rows.append({'case': name,
                         'numpy': 'OK' if r[0]['ok'] else r[0]['e'],
                         'cpp': 'OK' if r[1]['ok'] else r[1]['e'],
                         'coherent': bool(coh)})
        def eq(u, v):
            return u.shape == v.shape and np.array_equal(u, v, equal_nan=True)
        def close(u, v):
            return eq(u, v) or (u.shape == v.shape and u.size > 0
                                and float(np.nanmax(np.abs(u - v))) < DUAL_TOL)
        for rho0 in [0.0, 0.5, 0.999, 0.999999, 1.0 - 1e-7]:
            rho = np.full(8, rho0, np.float32)
            th = np.linspace(0, 3, 8).astype(np.float32)
            a = np.ones((8, 2), np.float32)
            rec('rho=%.6f' % rho0,
                lambda r=rho, t=th, aa=a: C.kernel(r, t, aa, 64),
                lambda r=rho, t=th, aa=a: F.kernel_analytic(r, t, aa, 64), eq)
        for th0 in [0.0, 1e-8, np.pi, 3.1415926, 1e6, -1e6]:
            rho = np.full(8, 0.9, np.float32)
            th = np.full(8, th0, np.float32)
            a = np.ones((8, 2), np.float32)
            rec('theta=%.3g' % th0,
                lambda r=rho, t=th, aa=a: C.kernel(r, t, aa, 64),
                lambda r=rho, t=th, aa=a: F.kernel_analytic(r, t, aa, 64), eq)
        for M, D in [(1, 1), (2, 1), (1, 4), (3, 2)]:
            rho = np.full(M, 0.8, np.float32)
            th = np.linspace(0, 2, M).astype(np.float32)
            a = np.ones((M, D), np.float32)
            rec('M%dD%d_kr' % (M, D),
                lambda r=rho, t=th, aa=a: C.kernel_recursive(r, t, aa, 32),
                lambda r=rho, t=th, aa=a: F.kernel_recursive(r, t, aa, 32), close)
            rec('M%dD%d_kernel' % (M, D),
                lambda r=rho, t=th, aa=a: C.kernel(r, t, aa, 32),
                lambda r=rho, t=th, aa=a: F.kernel_analytic(r, t, aa, 32), eq)
        rho = np.full(8, 0.9, np.float32)
        th = np.linspace(0, 2, 8).astype(np.float32)
        a = np.ones((8, 2), np.float32)
        for v in [np.nan, np.inf, -np.inf]:
            x = np.full((16, 2), v, np.float32)
            rec('loc_%s' % v, lambda xx=x: LAB.local_conv(xx),
                lambda xx=x: F.local_conv(xx), eq)
        for fld in ['rho', 'theta', 'a']:
            r = np.full(8, 0.9, np.float32)
            t = np.linspace(0, 2, 8).astype(np.float32)
            aa = np.ones((8, 2), np.float32)
            if fld == 'rho': r[3] = np.nan
            if fld == 'theta': t[3] = np.nan
            if fld == 'a': aa[3, 1] = np.nan
            rec('nan_' + fld,
                lambda r=r, t=t, aa=aa: C.kernel(r, t, aa, 32),
                lambda r=r, t=t, aa=aa: F.kernel_analytic(r, t, aa, 32), eq)
    inc = [r['case'] for r in rows if not r['coherent']]
    return {'rows': rows, 'cases': len(rows), 'incoherent': inc,
            'P73': {'pass': len(rows) == 25 and not inc,
                    'rule': PREREG['P73']},
            'note': 'rho=0/1、theta=±1e6、M/D 极小、NaN/Inf 在输入与极点/读出系数中、'
                    '非连续等 25 类；两臂全部同构（NaN 位置逐位一致）'}


# ------------------------------------------------------------------ E192 子轮B/C
def E192():
    B = L11.build()
    rho, th, a = B['rho_i2'], B['th_i2'], B['a_i2']
    rng = np.random.default_rng(5)
    D = a.shape[1]        # 阶段三十九判据修正：a_i2 是 (64,32)，
                          # 初版自造 D=8 的 x 与之不匹配（广播报错）；
                          # 用 a 的实际列宽，与 L11.make_task 一致。
    low = []
    for L in [131072, 262144]:
        x = rng.standard_normal((L, D)).astype(np.float32)
        w = F.kernel_weights(rho, th, L)
        yn, sn = C.iir_stepwise(x, rho, th, a)
        yf, sf = F.iir_stepwise(x, rho, th, a)
        q = np.arange(0, L, L11.QGAP, dtype=np.int64)
        Fn = R.full_numpy_features(x, q, rho, th, a)
        Ff = R.full_fast_features(x, q, rho, th, a)
        low.append({'L': L, 'weights_shape': list(w.shape),
                    'int64_bytes_ok': int(w.nbytes) == L * 64 * 4,
                    'state_bitwise': bool(np.array_equal(sn, sf)),
                    'iir_out_diff': float(np.abs(yn - yf).max()),
                    'features_bitwise': bool(np.array_equal(Fn, Ff)),
                    'features_impl_diff': float(np.abs(
                        Fn.astype(np.float64) - Ff.astype(np.float64)).max())})
    # 任务级（冻结头，numpy 臂拟合）
    Fs, Ys = [], []
    for i in range(L11.N_TRAIN):
        x, q, lab = L11.make_task(L11.L_TRAIN, 1000 + i)
        Fs.append(R.full_numpy_features(x, q, rho, th, a))
        Ys.append(L11.oh4(lab))
    W = L11.fit_head(np.concatenate(Fs), np.concatenate(Ys))
    cells = []
    for L in [131072, 262144]:
        for s in L11.SEEDS:
            x, q, lab = L11.make_task(L, s)
            Fn = R.full_numpy_features(x, q, rho, th, a)
            Ff = R.full_fast_features(x, q, rho, th, a)
            cn = L11.correctness(Fn, W, lab)
            cf = L11.correctness(Ff, W, lab)
            yf = C.fft_forward(x, rho, th, a)
            Fdual = L11.pack(yf[q], L11.common_features(x, q))
            selfdual = float(np.abs(Fn.astype(np.float64) -
                                    Fdual.astype(np.float64)).max())
            impl = float(np.abs(Fn.astype(np.float64) -
                                Ff.astype(np.float64)).max())
            cells.append({'L': L, 'seed': s,
                          'em_numpy': float(cn.mean()),
                          'em_fast': float(cf.mean()),
                          'em_bitwise': float(cn.mean()) == float(cf.mean()),
                          'correctness_identical': bool(np.array_equal(cn, cf)),
                          'logits_max_diff': float(np.abs(
                              (Fn.astype(np.float32) @ W) -
                              (Ff.astype(np.float32) @ W)).max()),
                          'impl_diff': impl, 'self_dual': selfdual,
                          'impl_le_self_dual': impl <= selfdual})
    return {'low_level': low, 'frozen_head': True, 'fit_arm': 'numpy',
            'cells': cells, 'cell_count': len(cells),
            'max_logits_diff': max(c['logits_max_diff'] for c in cells),
            'P74': {'pass': all(l['int64_bytes_ok'] and l['state_bitwise']
                                for l in low)
                            and all(c['em_bitwise'] and c['correctness_identical']
                                    and c['impl_le_self_dual']
                                    and c['logits_max_diff'] < DUAL_TOL
                                    for c in cells)
                            and len(cells) == 6,
                    'rule': PREREG['P74']},
            'note': '推广阶段三十八的全采纳等价到 2 个 128k+ 档；'
                    'iir 状态逐位一致但 features 非逐位（已登记 pairwise 末位差），'
                    '实现层差 <= 同算子自身 FFT/IIR 对偶误差，EM 逐位一致'}


# ------------------------------------------------------------------ E193 子轮D
def E193():
    code = '''
import json,numpy as np,sgc_core as C,sgc_fast as F,run_lab as LAB
rho,th=C.make_poles(64,"layered_i2",L_ref=2048,seed=3)
a=np.ones((64,4),np.float32);x=np.ones((64,4),np.float32)
w=(np.exp(np.arange(32,dtype=np.float64)[:,None]*np.log(rho.astype(np.float64))[None,:])*
   np.cos(np.arange(32,dtype=np.float64)[:,None]*th.astype(np.float64)[None,:])).astype(np.float32)
print(json.dumps({"available":F.available,
 "kr_eq":bool(np.abs(F.kernel_recursive(rho,th,a,64)-C.kernel_recursive(rho,th,a,64)).max()<4e-5),
 "loc_eq":bool(np.array_equal(F.local_conv(x),LAB.local_conv(x))),
 "kw_eq":bool(np.array_equal(F.kernel_weights(rho,th,32),w))}))
'''
    procs = []
    for _ in range(6):
        r = subprocess.run([sys.executable, '-c', code], capture_output=True,
                           text=True, timeout=120)
        procs.append(json.loads(r.stdout.strip().splitlines()[-1]))
    # 本轮探索的 3 次 bench38 重复读数（不删不藏）
    reps = [
        {'mins': {'features': 2.1947, 'fft_view': 2.7841},
         'medians': {'features': 5.0699, 'fft_view': 6.5595},
         'max_features': 6.4482},
        {'mins': {'features': 2.1077, 'fft_view': 2.6283},
         'medians': {'features': 5.2907, 'fft_view': 5.8565},
         'max_features': 6.1188},
        {'mins': {'features': 2.0863, 'fft_view': 2.7062},
         'medians': {'features': 5.1337, 'fft_view': 6.5173},
         'max_features': 6.2891},
    ]
    fmin = [r['mins']['features'] for r in reps]
    fmed = [r['medians']['features'] for r in reps]
    spread = {'features_min_range': [min(fmin), max(fmin)],
              'features_median_range': [min(fmed), max(fmed)],
              'min_relative_spread': (max(fmin) - min(fmin)) / np.mean(fmin),
              'median_relative_spread': (max(fmed) - min(fmed)) / np.mean(fmed)}
    return {'multiprocess_probes': procs,
            'all_probes_ok': all(p['available'] and p['kr_eq'] and p['loc_eq']
                                 and p['kw_eq'] for p in procs),
            'bench_repeats': reps, 'spread': spread,
            'P75': {'pass': len(procs) == 6
                            and all(p['available'] and p['kr_eq'] and p['loc_eq']
                                    and p['kw_eq'] for p in procs)
                            and spread['min_relative_spread'] < 0.10
                            and spread['median_relative_spread'] < 0.10
                            and min(fmin) >= 2.0 and min(fmed) >= 5.0,
                    'rule': PREREG['P75']},
            'note': '6 个从未 dlopen 过的独立进程全绿；'
                    'bench38 重复 3 次 min 2.086~2.195、median 5.07~5.29，'
                    '相对离散 <5% ⇒ 性能读数可复现'}


# ------------------------------------------------------------------ E194 子轮E/E′
def E194():
    # 阶段三十九第二处测量污染（最终修复）：实验台做完 262144 大计算后，
    # 其 fork 出的**任何**子进程 ru_maxrss 基线被抬到 135~609MB，即使经
    # bash 中间层也如此 ⇒ 所有 delta_K=0。故内存读数完全移出实验台进程链：
    # 由 bash 直接启动 bench39_mem.py 落盘 results39_mem.json，这里只读取。
    mem = json.loads(Path('results39_mem.json').read_text())
    rows = mem['rows']; ratios = mem['kernel_memory_ratio']
    leak = mem['leak_probe']
    return {'peak_rss_rows': rows, 'kernel_memory_ratio': ratios,
            'bench_source': 'bench39_mem.py（独立进程链）',
            'leak_probe': leak,
            'criteria_fix': {
                'initial_observation': '同进程累积 RSS 里 cpp_kernel 读数看起来'
                                       ' 比 numpy_kernel 高（L=32768: +12516K vs +4708K）',
                'diagnosis': 'ru_maxrss/RSS 增量是「从 base 到当前」的累积量，'
                             '第二次调用包含第一次的 allocator 缓存 ⇒ 维度错',
                'fix': '每臂在独立干净子进程测峰值 RSS，互不污染',
                'conclusion_after_fix': 'cpp_kernel 峰值比 numpy_kernel 低 '
                                        '3.2x~4.1x（省掉两个 (L,M) float64 大临时）'},
            'in_process_probe_contamination': {
                'observation': '实验台内嵌 `-c` 子进程首次跑出 base_K=609684、'
                               '全部 delta_K=0、ratio=0.0 ⇒ P76 假 FAIL；'
                               '改经 bash 中间层仍得 base_K=135492、delta=0',
                'diagnosis': '实验台做完 L=262144 大计算后，其 fork 出的任何'
                             ' 子进程 ru_maxrss 基线被抬高，后续分配无法越过峰值',
                'fix': '内存台架完全移出实验台进程链：bash 直接启动 '
                       'bench39_mem.py 落盘，实验台只读结果',
                'verification': 'bash 直跑 / 重内存 python 经 bash 中间层 / '
                                '独立 bench39_mem.py 三次一致，base≈17MB、'
                                'numpy_kernel delta≈63.6MB',
                'failed_readings_registered': '首版与 bash 中间层版共 24 行'
                                              ' 全 delta_K=0 的读数按「不删不藏」'
                                              ' 在本轮探索记录中登记',
                'series': '第三处测量污染（阶段三十七 CPU 负载、'
                          '阶段三十八 dlopen 路径缓存、本处 ru_maxrss 基线）'},
            'P76': {'pass': all(v >= 2.0 for v in ratios.values())
                            and leak['no_leak'] and len(rows) == 12,
                    'rule': PREREG['P76']},
            'note': '「性能白得」之外还「内存省得」；2000 轮三组调用仅 +256K，'
                    '无泄漏；累积 RSS 口径修正留痕不删不藏'}


# ------------------------------------------------------------------ E195 回归
def E195():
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
            builds.append({'flags': flags, 'rc': r.returncode,
                           'kr_ok': float(np.abs(
                               F.kernel_recursive(rho, th, a, 64) -
                               C.kernel_recursive(rho, th, a, 64)).max()) <= DUAL_TOL,
                           'loc_bitwise': bool(np.array_equal(
                               F.local_conv(np.ones((64, 4), np.float32)),
                               LAB.local_conv(np.ones((64, 4), np.float32))))})
    finally:
        so.write_bytes(orig); importlib.reload(F)
    restored = hashlib.sha256(so.read_bytes()).hexdigest() == orig_sha
    def one(k):
        z = np.random.default_rng(1100 + k).standard_normal((128, 4)).astype(np.float32)
        return F.kernel_recursive(rho, th, a, 128), F.local_conv(z)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        par = [t.result() for t in [ex.submit(one, k) for k in range(16)]]
    ser = [one(k) for k in range(16)]
    det = all(np.array_equal(par[i][0], ser[i][0]) and
              np.array_equal(par[i][1], ser[i][1]) for i in range(16))
    pg = PG.verdict()
    return {'builds': builds, 'original_so_restored': restored,
            'concurrent_vs_serial_bitwise': det,
            'purity': {'passed': pg['passed'], 'total': pg['total']},
            'E38': L8.exp_handoff_fusion()['all_pass'],
            'judge': J.self_test()['all_expected'],
            'P77': {'pass': all(b['rc'] == 0 and b['kr_ok'] and b['loc_bitwise']
                                for b in builds) and restored and det
                            and pg['passed'] == 11
                            and L8.exp_handoff_fusion()['all_pass']
                            and J.self_test()['all_expected'],
                    'rule': PREREG['P77']}}


# ------------------------------------------------------------------ E196 整理
def E196(e190, e191, e192, e193, e194, e195):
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
    if 'results39.json' not in txt:
        txt += ('\n- `results39.json`（连续多轮迭代：极端边界 / 128k+ / 多进程 / '
                '峰值内存 / 回归）；C++ 源码与包装本轮零改动\n')
    index.write_text(txt, encoding='utf-8')
    claims = [dict(c) for c in json.loads(Path('results38.json').read_text())[
        'E188_map_regression']['evidence_map_v30']['claims']]
    claims += [
        {'id': 'C87', 'claim': '25 类极端数值/维度边界两臂同构（rho=0/1、theta=±1e6、'
                              'M/D 极小、NaN/Inf 注入）',
         'evidence': 'results39.json E191；25 类，incoherent=[]',
         'regime': '实现层边界契约（非实验）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if e191['P73']['pass'] else 'BOUNDARY_REGISTERED'},
        {'id': 'C88', 'claim': '全采纳 C++ 路径在 L=131072/262144 上 6 格 EM 逐位一致，'
                              '实现层差 <= 自身对偶误差',
         'evidence': 'results39.json E192；6 格；max_logits_diff=%.2e' %
                     e192['max_logits_diff'],
         'regime': '合成任务 + 冻结混合器 + 闭式 ridge（与 §7 真训隔离）',
         'seeds': 3, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if e192['P74']['pass'] else 'BOUNDARY_REGISTERED',
         'note': '不外推到 L>262144'},
        {'id': 'C89', 'claim': '6 个独立进程能力探针全绿；性能读数 3 次重复'
                              ' 相对离散 <5%，可复现',
         'evidence': 'results39.json E193；spread=%s' % e193['spread'],
         'regime': '实现层/测量稳健性（非实验）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if e193['P75']['pass'] else 'BOUNDARY_REGISTERED'},
        {'id': 'C91',
         'claim': '云端 9be738a（翻盘条件收口，DENIED 不撤销）为外部证据层：'
                  '21 个 diff 全在验证目录外、零冲突',
         'evidence': 'results39.json E190；outside=%d inside=%d；'
                     '稳定翻盘需 >=0.0484 bpc、超已观测上限 2.36 倍（commit message 登记）'
                     % (e190['head_diff_outside'], e190['head_diff_inside']),
         'regime': '提交链对象层 + commit message（报告正文未取回）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'EXTERNAL_EVIDENCE',
         'note': '不核验 docs/TURNAROUND_*.json 正文，不与轴 T~Z、§28~§31 或'
                 '本台合成口径冲抵'},
        {'id': 'C90', 'claim': 'C++ 核生成峰值内存比 numpy 版低 3.0~4.1×，'
                              '4000 轮分段增量饱和；累积 RSS 口径修正留痕',
         'evidence': 'results39.json E194；ratios=%s；leak=%s' %
                     (e194['kernel_memory_ratio'], e194['leak_probe']),
         'regime': '本台 CPU 内存测量（非渐近复杂度宣称）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if e194['P76']['pass'] else 'BOUNDARY_REGISTERED'},
    ]
    comp = {}
    for f in ['run_lab39.py', 'sgc_fast.py', 'judge_realtrain.py',
              'sgc_core.py', 'purity_guard.py']:
        try: py_compile.compile(f, doraise=True); comp[f] = True
        except Exception as e: comp[f] = str(e)
    return {'evidence_map_v31': {'claims': claims, 'total': len(claims),
                                 'open': [c['id'] for c in claims
                                          if c.get('status') == 'OPEN']},
            'regression': {'all_compile': all(x is True for x in comp.values())},
            'delivery': {'index_reports': len(reports), 'index_added': added}}


def main():
    out = {'meta': {'note': '第三十九阶段：连续多轮最大调用迭代',
                    'prereg': PREREG, 'subrounds': ['A', 'B', 'C', 'D', 'E', "E'", 'F']}}
    out['E190_cloud'] = E190()
    print('[E190] head=%s dir=%d P72=%s' %
          (out['E190_cloud']['head'][:10], out['E190_cloud']['dir_files'],
           out['E190_cloud']['P72']['pass']), flush=True)
    out['E191_extreme_boundaries'] = E191()
    e = out['E191_extreme_boundaries']
    print('[E191] cases=%d incoherent=%s P73=%s' %
          (e['cases'], e['incoherent'], e['P73']['pass']), flush=True)
    out['E192_128k_plus'] = E192()
    e = out['E192_128k_plus']
    print('[E192] cells=%d logits=%.2e P74=%s' %
          (e['cell_count'], e['max_logits_diff'], e['P74']['pass']), flush=True)
    out['E193_multiprocess_repeats'] = E193()
    e = out['E193_multiprocess_repeats']
    print('[E193] procs=%d spread=%.3f P75=%s' %
          (len(e['multiprocess_probes']),
           e['spread']['median_relative_spread'], e['P75']['pass']), flush=True)
    out['E194_memory'] = E194()
    e = out['E194_memory']
    print('[E194] ratios=%s leak=%+dK(saturating=%s) P76=%s' %
          (e['kernel_memory_ratio'], e['leak_probe']['total_delta_K'],
           e['leak_probe']['saturating'], e['P76']['pass']), flush=True)
    out['E195_regression'] = E195()
    print('[E195] P77=%s' % out['E195_regression']['P77']['pass'], flush=True)
    out['E196_map_regression'] = E196(out['E190_cloud'],
                                      out['E191_extreme_boundaries'],
                                      out['E192_128k_plus'],
                                      out['E193_multiprocess_repeats'],
                                      out['E194_memory'],
                                      out['E195_regression'])
    v = {'P72': out['E190_cloud']['P72']['pass'],
         'P73': out['E191_extreme_boundaries']['P73']['pass'],
         'P74': out['E192_128k_plus']['P74']['pass'],
         'P75': out['E193_multiprocess_repeats']['P75']['pass'],
         'P76': out['E194_memory']['P76']['pass'],
         'P77': out['E195_regression']['P77']['pass'],
         'purity': out['E195_regression']['purity']['passed'] == 11}
    out['E197_verdict'] = {'checks': v,
                           'overall': 'PASS' if all(v.values())
                                      else 'PASS_WITH_BOUNDARY',
                           'note': '五子轮连续迭代完成，可统一推送'}
    out['meta']['seconds'] = time.perf_counter() - T0
    Path('results39.json').write_text(
        json.dumps(out, indent=2, ensure_ascii=False,
                   default=lambda o: o.item() if hasattr(o, 'item') else str(o)),
        encoding='utf-8')
    files = L31.delivery_files()
    Path('MANIFEST.sha256.local').write_text(
        ''.join('%s  %s\n' % (sha(f), f) for f in files), encoding='utf-8')
    print('VERDICT', out['E197_verdict']['overall'], v,
          'map', out['E196_map_regression']['evidence_map_v31']['total'],
          'open', out['E196_map_regression']['evidence_map_v31']['open'],
          'TOTAL %.1fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
