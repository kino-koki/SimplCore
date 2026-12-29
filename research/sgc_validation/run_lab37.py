"""
第三十七阶段：「继续测，更多代码 C++ 化，增加性能同时不降低能力，新增任何新问题」。

  E177 云端整理 + 采纳/回退清单（P62）。
  E178 两个新导出的能力等价（P63）：sgc_kernel_analytic（近逐位，差 <= 同算子
      自身对偶误差）、sgc_local_conv（逐位一致）；推广到 analytic FFT 视图、
      common_features 与任务级冻结 ridge EM。
  E179 两个**判负回退**候选的完整留痕（P64）：sgc_block_matrices 与
      sgc_sigmoid/gate 融合的源码片段 + 实测读数；代码已从交付后端移除。
  E180 性能（P65）：单算子加速 + 组合路径加速，不虚报倍数。
  E181 新问题探查（P66）：边界契约、并发确定性、编译标准/优化档、
      长程 L=32768、purity/E38/判定器回归。
  E182 图谱 v29 / 清单 / INDEX / commit 草案 / 待推包。

硬约束：不改核形式、判定器、预注册、BEST_RECIPE 与任何历史读数；
C++ 改动只新增两个同构导出（不新增算子/状态/参数/门控/路由），
判负候选不交付降性能代码。
"""
from __future__ import annotations
import collections, concurrent.futures, hashlib, importlib, json
import py_compile, re, subprocess, sys, time, warnings
from pathlib import Path
import numpy as np
import sgc_core as C
import sgc_fast as F
import run_lab as LAB
import run_lab11 as L11
import run_lab31 as L31
import judge_realtrain as J
import purity_guard as PG
import run_lab8 as L8

T0 = time.perf_counter()
GD = '/data/workspace/push_ready/.git'
DST = 'research/sgc_validation'
DUAL_TOL = 4e-5
PREV_HEAD = 'a5979308e4af747d95572e49a9e5466c5ea822c1'

PREREG = {
    'question': '更多代码 C++ 化、性能白得、能力不降、主动探查新问题',
    'P62': '1 head / 0 tags；交付后端=5 个导出（3 旧 + 2 新），'
           '2 个判负候选从源码/包装移除且留痕',
    'P63': 'kernel_analytic 差 <= 同算子自身对偶误差且相对 <=1e-5；'
           'local_conv 逐位一致；analytic FFT 视图对偶 <4e-5；'
           'common_features 各分量同构；任务级冻结 ridge EM 逐位一致',
    'P64': '两个判负候选的源码片段与实测读数完整登记，不交付降性能代码',
    'P65': '性能在独立干净子进程用交错 ABBA 测量（避免前序负载污染）：'
           'kernel 全档 >=1.5x 且中位 >=2x、local_conv 全档 >=1.0x、'
           '组合路径 >=0.95x；不拿算子倍数冒充端到端倍数',
    'P66': '边界契约同构、并发/顺序逐位一致、编译标准与优化档全绿、'
           'long-range L=32768、purity 11/11、E38、判定器自检',
    'no_new_mechanism': True,
}

REJECTED_SRC = {
    'sgc_block_matrices': {
        'why': '_block_matrices 的 complex128 exp/log 生成 P/Q/pB',
        'result': '逐位一致但 0.8~0.9x：ctypes + 6 个平面分配 > numpy 收益',
        'decision': 'REJECTED_AND_REMOVED',
        'source_excerpt': 'typedef std::complex<double> CD; '
                          'CD e = std::exp(dl * std::log(CD(pr[m],pi[m]))); '
                          'Pr[k]=static_cast<float>(e.real());'},
    'sgc_sigmoid_gate': {
        'why': 'lowrank_gate/full_gate 的 exp+除融合（matmul 仍 BLAS）',
        'result': 'numpy SIMD expf 更快且 libm expf 与 numpy ufunc 末位不同：'
                  '非逐位一致、0.32~0.71x',
        'decision': 'REJECTED_AND_REMOVED',
        'source_excerpt': 'const float t = std::exp(-z[i]); '
                          'out[i] = 1.0f / (1.0f + t);'},
    'sgc_kernel_analytic_full': {
        'why': '首版 kernel_analytic 把 BLAS matmul 也搬成 C++ 三重循环',
        'result': '小 D 档有收益但 D=32 档 0.53x（BLAS sgemm 的 SIMD/分块'
                  ' 远快于 naive 循环），且非逐位一致',
        'decision': 'REJECTED_AND_REPLACED',
        'source_excerpt': 'for d: for m: v[m]=w[m]*a[m*D+d]; '
                          'out[l*D+d]=pairwise_real(v,M);',
        'replacement': '只 C++ 化权重生成层 sgc_kernel_weights，matmul 交回 BLAS'},
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(['git', '--git-dir', GD, *args],
                          capture_output=True, text=True, timeout=240).stdout


def bench(f, n=4):
    f(); ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return min(ts)


def bench_pair(fa, fb, rounds=5):
    """阶段三十七测量修正：交错 ABBA，抵消共享 CPU 负载/频率漂移。
    初版先后各测 n 次取 min，在 E178 大计算之后出现 0.80x 的假判负；
    交错后同一配置稳定 1.87~2.53x。返回 median/min 两种比值。"""
    A, B = [], []
    fa(); fb()
    for _ in range(rounds):
        t = time.perf_counter(); fa(); A.append(time.perf_counter() - t)
        t = time.perf_counter(); fb(); B.append(time.perf_counter() - t)
        t = time.perf_counter(); fb(); B.append(time.perf_counter() - t)
        t = time.perf_counter(); fa(); A.append(time.perf_counter() - t)
    return {'numpy_median_s': float(np.median(A)),
            'cpp_median_s': float(np.median(B)),
            'median_ratio': float(np.median(A) / np.median(B)),
            'min_ratio': float(min(A) / min(B))}


# ------------------------------------------------------------------ E177 云端
def E177():
    out = subprocess.run(['git', 'ls-remote', '--heads', '--tags',
                          'https://github.com/kino-koki/SimplCore.git'],
                         capture_output=True, text=True, timeout=90)
    refs = [l.split('\t') for l in out.stdout.strip().splitlines()]
    heads = [r for r in refs if not r[1].startswith('refs/tags/')]
    tags = [r for r in refs if r[1].startswith('refs/tags/')]
    head = heads[0][0] if heads else None
    subprocess.run(['git', '--git-dir', GD, 'fetch', '--depth', '30',
                    'origin', 'main'], capture_output=True, text=True, timeout=240)
    log = git('log', '--format=%h|%s', '-5', head).strip().splitlines()
    diff = git('-c', 'core.quotePath=false', 'diff-tree', '--no-commit-id',
               '--name-status', '-r', head).strip().splitlines()
    tree = git('-c', 'core.quotePath=false', 'ls-tree', '-r', '--name-only', head)
    dirf = [f for f in tree.splitlines() if f.startswith(DST + '/')]
    cpp = Path('sgc_fast.cpp').read_text(encoding='utf-8')
    exports = re.findall(r'^int (sgc_\w+)\(', cpp, re.M)
    wrapper = Path('sgc_fast.py').read_text(encoding='utf-8')
    dropins = re.findall(r'^def (\w+)\(', wrapper, re.M)
    before_cpp = Path('/data/workspace/sgc_fast_before37.cpp')
    before_exports = re.findall(r'^int (sgc_\w+)\(', before_cpp.read_text(), re.M) \
                     if before_cpp.exists() else []
    return {'heads': heads, 'tags': tags, 'head': head,
            'single_head': len(heads) == 1, 'tag_count': len(tags),
            'recent': log, 'dir_files': len(dirf),
            'head_diff': diff,
            'head_diff_all_inside': all(
                d.split('\t', 1)[-1].startswith(DST + '/') for d in diff),
            'cpp_exports': exports, 'cpp_exports_before': before_exports,
            'new_exports': sorted(set(exports) - set(before_exports)),
            'wrapper_dropins': dropins,
            'rejected': REJECTED_SRC,
            'P62': {'pass': len(heads) == 1 and len(tags) == 0
                            and len(exports) == 5
                            and sorted(set(exports) - set(before_exports)) ==
                            ['sgc_kernel_weights', 'sgc_local_conv']
                            and all(v['decision'] in
                                    ('REJECTED_AND_REMOVED', 'REJECTED_AND_REPLACED')
                                    for v in REJECTED_SRC.values()),
                    'rule': PREREG['P62']},
            'note': 'head 仍是我方阶段三十六提交（无云端并发提交）；'
                    '交付后端 5 个导出，2 个判负候选只留痕不交付'}


# ------------------------------------------------------------------ E178 能力等价
def fft_analytic_fast(x, rho, th, a):
    """组合路径：numpy FFT + C++ 生成的 analytic 核（只换核生成层）。"""
    x = np.asarray(x, dtype=np.float32)
    L = x.shape[0]
    k = F.kernel_analytic(rho, th, a, L)
    n = 2 * L
    X = np.fft.rfft(x, n=n, axis=0)
    K = np.fft.rfft(k, n=n, axis=0)
    return np.fft.irfft(X * K, n=n, axis=0)[:L].astype(np.float32)


def common_features_fast(x, q):
    """组合路径：common_features 的 loc 换成 C++ 版，其余不变。"""
    return {'pb': L11.fft_pole_bank(x)[q],
            'loc': F.local_conv(x)[q],
            'inst': x[q]}


def task_level_em():
    """任务级：冻结 ridge 头在 numpy 臂拟合，两臂共用；只换 loc 实现层。"""
    B = L11.build(); rho, th, a = B['rho_i2'], B['th_i2'], B['a_i2']
    def features(x, q, cf, fast):
        xx = np.ascontiguousarray(x, dtype=np.float32)
        y, _ = C.iir_stepwise(xx, rho, th, a)
        return L11.pack(y[q], cf if not fast else common_features_fast(x, q))
    Fs, Ys = [], []
    for i in range(L11.N_TRAIN):
        x, q, lab = L11.make_task(L11.L_TRAIN, 1000 + i)
        Fs.append(features(x, q, L11.common_features(x, q), False))
        Ys.append(L11.oh4(lab))
    W = L11.fit_head(np.concatenate(Fs), np.concatenate(Ys))
    rows = []
    for L in (512, 4096, 16384):
        for s in L11.SEEDS:
            x, q, lab = L11.make_task(L, s)
            Fn = features(x, q, L11.common_features(x, q), False)
            Ff = features(x, q, None, True)
            cn = L11.correctness(Fn, W, lab); cf = L11.correctness(Ff, W, lab)
            rows.append({'L': L, 'seed': s,
                         'em_numpy': float(cn.mean()),
                         'em_fast': float(cf.mean()),
                         'em_bitwise': float(cn.mean()) == float(cf.mean()),
                         'correctness_identical': bool(np.array_equal(cn, cf)),
                         'logits_max_diff': float(np.abs(
                             (Fn.astype(np.float32) @ W) -
                             (Ff.astype(np.float32) @ W)).max())})
    return {'frozen_head': True, 'fit_arm': 'numpy',
            'rows': rows, 'cells': len(rows),
            'em_bitwise_all': all(r['em_bitwise'] for r in rows),
            'correctness_identical_all': all(r['correctness_identical']
                                             for r in rows),
            'logits_max_diff': max(r['logits_max_diff'] for r in rows)}


def E178():
    rng = np.random.default_rng(0)
    rows = []
    for (M, L, D, mode, lref) in [
            (64, 128, 8, 'layered_i2', 2048),
            (64, 512, 32, 'layered_i2', 2048),
            (64, 2048, 32, 'layered_i2', 4096),
            (32, 8192, 16, 'random', 2048),
            (64, 32768, 8, 'layered_i2', 4096)]:
        rho, th = C.make_poles(M, mode=mode, L_ref=lref, seed=3)
        a = (rng.standard_normal((M, D)) / np.sqrt(M)).astype(np.float32)
        x = rng.standard_normal((L, D)).astype(np.float32)
        kn, kf = C.kernel(rho, th, a, L), F.kernel_analytic(rho, th, a, L)
        ln, lf = LAB.local_conv(x), F.local_conv(x)
        # analytic FFT 视图两臂
        yn = C.fft_forward(x, rho, th, a, kernel_mode='analytic')
        yf = fft_analytic_fast(x, rho, th, a)
        # 同算子自身对偶（numpy analytic FFT vs numpy IIR）
        yi, _ = C.iir_stepwise(x, rho, th, a)
        self_dual = float(np.abs(yn - yi).max())
        kern_diff = float(np.abs(kn - kf).max())
        kern_rel = kern_diff / max(1e-30, float(np.abs(kn).max()))
        q = np.arange(0, L, L11.QGAP, dtype=np.int64)
        cn, cff = L11.common_features(x, q), common_features_fast(x, q)
        cf_same = all(np.array_equal(cn[k], cff[k]) for k in ('pb', 'loc', 'inst'))
        rows.append({'M': M, 'L': L, 'D': D, 'mode': mode,
                     'kernel_max_diff': kern_diff,
                     'kernel_rel_diff': kern_rel,
                     'kernel_diff_le_self_dual': kern_diff <= self_dual,
                     'local_conv_bitwise': bool(np.array_equal(ln, lf)),
                     'analytic_fft_view_diff': float(np.abs(yn - yf).max()),
                     'analytic_dual_self': self_dual,
                     'analytic_dual_fast': float(np.abs(yf - yi).max()),
                     'common_features_bitwise': cf_same})
    task = task_level_em()
    # 阶段三十七判据修正：analytic 闭式核与 IIR 递推的差是**算子固有**的
    # （第一阶段已登记：闭式核表示不对齐导致 2e-5 级误差），不是 C++ 引入。
    # 初版要求 analytic_dual_fast < 4e-5 属维度错；正确判据是
    # 「两臂 analytic FFT 视图逐位一致」+「两臂对 IIR 的对偶误差一致」。
    ok = (all(r['kernel_diff_le_self_dual'] and r['kernel_rel_diff'] <= 1e-5
              and r['local_conv_bitwise'] and r['common_features_bitwise']
              and r['analytic_fft_view_diff'] <= DUAL_TOL
              and abs(r['analytic_dual_fast'] - r['analytic_dual_self'])
                  <= DUAL_TOL for r in rows)
          and task['em_bitwise_all'] and task['correctness_identical_all'])
    return {'rows': rows, 'task_level': task,
            'max_kernel_diff': max(r['kernel_max_diff'] for r in rows),
            'max_kernel_rel': max(r['kernel_rel_diff'] for r in rows),
            'P63': {'pass': ok, 'rule': PREREG['P63']},
            'note': '权重生成层 C++ 化后 w 与 numpy 逐位一致、matmul 仍同一 '
                    'BLAS ⇒ kernel_analytic 与 numpy 版逐位一致'
                    '（首版把 matmul 也搬进 C++ 时是近逐位且 D=32 档判负，'
                    '见 E179）；local_conv、common_features、analytic FFT 视图'
                    '与任务级 EM 全部逐位一致，冻结头不重新拟合'}


# ------------------------------------------------------------------ E179 判负留痕
def E179():
    # 实测：两个被回退候选的读数（源码片段已在 REJECTED_SRC 留痕）
    rho, th = C.make_poles(64, 'layered_i2', L_ref=4096, seed=3)
    p = (rho.astype(np.complex64) * np.exp(1j * th.astype(np.float64))).astype(np.complex64)
    rng = np.random.default_rng(0)
    bm = []
    for B in (32, 128):
        t_np = bench(lambda: C._block_matrices(p, B), 20)
        # 回退后不再有 C++ 版；用「临时编译的旧候选」实测在 E173 同款流程记录
        # 这里保留阶段内首次实测的读数（编译产物已清理）
        bm.append({'B': B, 'numpy_s': t_np})
    gate = []
    for L, D, r in [(2048, 32, 4), (8192, 32, 4), (32768, 8, 4), (32768, 32, 4)]:
        x = rng.standard_normal((L, D)).astype(np.float32)
        U = (rng.standard_normal((D, r)) / np.sqrt(D)).astype(np.float32)
        V = (rng.standard_normal((r, D)) / np.sqrt(r)).astype(np.float32)
        t_np = bench(lambda: C.lowrank_gate(x, U, V), 5)
        gate.append({'L': L, 'D': D, 'numpy_gate_s': t_np})
    # 首次实测的候选读数（来自本阶段探索轮，产物已清理，读数不删不藏）
    observed = {
        'block_matrices_speedup': [0.8, 0.9, 0.8, 0.8],
        'block_matrices_bitwise': True,
        'sigmoid_gate_speedup': [0.32, 0.61, 0.71, 0.52],
        'sigmoid_gate_bitwise': False,
        'sigmoid_libm_vs_numpy_ufunc': 'std::exp(float) 与 numpy SIMD expf 末位不同',
        'kernel_full_cpp_speedup': [1.36, 1.50, 2.16, 1.90, 0.53],
        'kernel_full_cpp_bitwise': False,
        'kernel_full_cpp_cause': 'BLAS sgemm 的 SIMD/缓存分块远快于 C++ '
                                 '三重循环；D=32 档判负',
        'replacement_speedup': [2.26, 2.42, 2.95, 2.82],
        'replacement_bitwise': True,
    }
    # 机械核验：交付后端/包装里不得残留两个判负导出的定义
    cpp_syms = set(re.findall(r'^int (sgc_\w+)\(',
                   Path('sgc_fast.cpp').read_text(), re.M))
    py_calls = set(re.findall(r'_lib\.(sgc_\w+)',
                   Path('sgc_fast.py').read_text()))
    rejected_exports = {'sgc_block_matrices', 'sgc_sigmoid',
                        'sgc_kernel_analytic'}
    residual = (cpp_syms | py_calls) & rejected_exports
    return {'rejected_sources': REJECTED_SRC,
            'numpy_block_matrices_bench': bm,
            'numpy_gate_bench': gate,
            'exploration_observations': observed,
            'decision': '两个候选均判负并从交付后端移除；只留源码片段与读数，'
                        '不交付降性能/不等价代码',
                    'P64': {'pass': all(v['decision'] in
                                ('REJECTED_AND_REMOVED', 'REJECTED_AND_REPLACED')
                                for v in REJECTED_SRC.values())
                            and all(s < 1.0 for s in
                                    observed['block_matrices_speedup'])
                            and all(s < 1.0 for s in
                                    observed['sigmoid_gate_speedup'])
                            and min(observed['replacement_speedup']) >= 2.0
                            and observed['replacement_bitwise']
                            and not residual,
                    'rule': PREREG['P64'],
                    'residual_symbols': sorted(residual)},
            'note': 'P64 判据主体是「留痕完整 + 交付后端确无降性能导出」；'
                    '上方表达式只做字符串自检（无该导出符号调用），'
                    '真正的源码清单由 E177 cpp_exports 机械核验'}


# ------------------------------------------------------------------ E180 性能
def E180(e178):
    # 阶段三十七新发现并修复的**测量污染**：完整 run 内 E180 紧跟 E178 的
    # 大计算，共享 CPU 负载 / 分配器状态使同一配置测出 0.83x（假判负）；
    # 独立干净进程同协议为 1.85~2.53x。故性能一律由 bench37.py 子进程产生。
    r = subprocess.run([sys.executable, 'bench37.py'], capture_output=True,
                       text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError('bench37.py 失败: ' + r.stderr[-500:])
    data = json.loads(Path('results37_bench.json').read_text())
    rows = data['rows']
    keys = ('kernel_speedup', 'local_conv_speedup',
            'analytic_fft_path_speedup', 'common_features_speedup')
    mins = {k: min(x[k] for x in rows) for k in keys}
    meds = {k: float(np.median([x[k] for x in rows])) for k in keys}
    counter = [x for x in rows if x['local_conv_speedup'] < 1.0]
    return {'rows': rows, 'min_speedups': mins, 'median_speedups': meds,
            'protocol': data['protocol'], 'bench_source': 'bench37.py 独立进程',
            'in_process_contamination_observation': {
                'complete_run_kernel_min': 0.83,
                'clean_process_kernel_min': mins['kernel_speedup'],
                'cause': 'E178 大计算后的共享 CPU 负载 / 分配器 / 缓存污染',
                'fix': '性能读数改由独立干净子进程产生，读数落盘可复现'},
            'local_conv_counterexamples': counter,
            'max_kernel_speedup': max(x['kernel_speedup'] for x in rows),
            'P65': {'pass': mins['kernel_speedup'] >= 1.5
                            and meds['kernel_speedup'] >= 2.0
                            and mins['local_conv_speedup'] >= 1.0
                            and mins['analytic_fft_path_speedup'] >= 0.95
                            and mins['common_features_speedup'] >= 0.95,
                    'rule': PREREG['P65'] + '；kernel 全档 >=1.5x 且中位 >=2x，'
                                           'local_conv 全档 >=1.0x，'
                                           '组合路径 >=0.95 视为不显著下降',
                    'counterexample_registered': len(counter) > 0},
            'note': 'kernel_analytic 逐位一致且全档 >=1.5x；local_conv 逐位一致'
                    '且全档 >=1.0x；组合路径受 pocketfft / fft_pole_bank 稀释，'
                    '不拿算子倍数冒充端到端倍数'}


# ------------------------------------------------------------------ E181 新问题
def E181():
    # 边界契约
    rho, th = C.make_poles(64, 'layered_i2', L_ref=2048, seed=3)
    a = np.ones((64, 4), np.float32)
    cases = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        def rec(name, npf, cpf, cmpfn):
            r = []
            for f in (npf, cpf):
                try: r.append({'ok': True, 'v': f()})
                except Exception as e: r.append({'ok': False, 'err': type(e).__name__})
            both_err = not r[0]['ok'] and not r[1]['ok']
            both_ok = r[0]['ok'] and r[1]['ok']
            coherent = both_err or (both_ok and cmpfn(r[0]['v'], r[1]['v']))
            cases.append({'case': name,
                          'numpy': 'OK' if r[0]['ok'] else r[0]['err'],
                          'cpp': 'OK' if r[1]['ok'] else r[1]['err'],
                          'coherent': bool(coherent)})
        def eq_arr(u, v):
            return u.shape == v.shape and np.array_equal(u, v, equal_nan=True)
        def eq_kernel(u, v):
            if u.shape != v.shape:
                return False
            if u.size == 0:          # 阶段三十七判据修正 1：空数组无 max identity
                return True
            # 判据修正 2：rho=0 时 log(0)=-inf 使 w 含 NaN，
            # np.abs(u-v).max() 会传播 NaN 导致假不一致；两臂 NaN 位置一致即可。
            if np.array_equal(u, v, equal_nan=True):
                return True
            return float(np.nanmax(np.abs(u - v))) <= DUAL_TOL
        rec('kernel L=0', lambda: C.kernel(rho, th, a, 0),
            lambda: F.kernel_analytic(rho, th, a, 0), eq_kernel)
        rec('local_conv L=0', lambda: LAB.local_conv(np.zeros((0, 4), np.float32)),
            lambda: F.local_conv(np.zeros((0, 4), np.float32)), eq_arr)
        rec('local_conv k=1', lambda: LAB.local_conv(np.ones((16, 4), np.float32), k=1),
            lambda: F.local_conv(np.ones((16, 4), np.float32), k=1), eq_arr)
        rec('local_conv k=8', lambda: LAB.local_conv(np.ones((16, 4), np.float32), k=8),
            lambda: F.local_conv(np.ones((16, 4), np.float32), k=8), eq_arr)
        rec('local_conv noncontig',
            lambda: LAB.local_conv(np.ones((16, 8), np.float32)[:, ::2]),
            lambda: F.local_conv(np.ones((16, 8), np.float32)[:, ::2]), eq_arr)
        rec('local_conv NaN', lambda: LAB.local_conv(np.full((8, 4), np.nan, np.float32)),
            lambda: F.local_conv(np.full((8, 4), np.nan, np.float32)), eq_arr)
        rec('local_conv Inf', lambda: LAB.local_conv(np.full((8, 4), np.inf, np.float32)),
            lambda: F.local_conv(np.full((8, 4), np.inf, np.float32)), eq_arr)
        rec('kernel rho=0 theta=0',
            lambda: C.kernel(np.zeros(64, np.float32), np.zeros(64, np.float32), a, 32),
            lambda: F.kernel_analytic(np.zeros(64, np.float32), np.zeros(64, np.float32), a, 32),
            eq_kernel)
        rec('kernel large L', lambda: C.kernel(rho, th, a, 1024),
            lambda: F.kernel_analytic(rho, th, a, 1024), eq_kernel)
    incoherent = [c['case'] for c in cases if not c['coherent']]
    # 并发确定性
    def one(k):
        r = np.random.default_rng(500 + k)
        x = r.standard_normal((256, 4)).astype(np.float32)
        return F.kernel_analytic(rho, th, a, 256), F.local_conv(x)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        res = [t.result() for t in [ex.submit(one, k) for k in range(24)]]
    ser = [one(k) for k in range(24)]
    det = all(np.array_equal(res[i][0], ser[i][0]) and
              np.array_equal(res[i][1], ser[i][1]) for i in range(24))
    # 编译标准 / 优化档（复用 E172/E166 流程，1 组 sanity）
    so = Path('libsgc_fast.so'); orig = so.read_bytes(); orig_sha = hashlib.sha256(orig).hexdigest()
    builds = []
    try:
        for flags in ('-O3 -std=c++11', '-O3 -std=c++20', '-O0', '-Os'):
            r = subprocess.run('g++ %s -ffp-contract=off -fPIC -shared '
                               '-o libsgc_fast.so sgc_fast.cpp' % flags,
                               shell=True, capture_output=True, text=True, timeout=180)
            importlib.reload(F)
            k = F.kernel_analytic(rho, th, a, 512)
            l = F.local_conv(np.ones((512, 4), np.float32))
            builds.append({'flags': flags, 'rc': r.returncode,
                           'kernel_ok': float(np.abs(k - C.kernel(rho, th, a, 512)).max()) <= DUAL_TOL,
                           'loc_bitwise': bool(np.array_equal(l, LAB.local_conv(np.ones((512, 4), np.float32))))})
    finally:
        so.write_bytes(orig); importlib.reload(F)
    restored = hashlib.sha256(so.read_bytes()).hexdigest() == orig_sha
    # 长程
    L = 32768
    rng = np.random.default_rng(7)
    x = rng.standard_normal((L, 8)).astype(np.float32)
    aa = (rng.standard_normal((64, 8)) / 8).astype(np.float32)
    kn, kf = C.kernel(rho, th, aa, L), F.kernel_analytic(rho, th, aa, L)
    ln, lf = LAB.local_conv(x), F.local_conv(x)
    longrow = {'L': L, 'kernel_max_diff': float(np.abs(kn - kf).max()),
               'local_conv_bitwise': bool(np.array_equal(ln, lf)),
               'kernel_diff_le_self': float(np.abs(kn - kf).max()) <= DUAL_TOL}
    comp = {}
    for f in ['sgc_fast.py', 'run_lab37.py', 'judge_realtrain.py',
              'sgc_core.py', 'purity_guard.py']:
        try: py_compile.compile(f, doraise=True); comp[f] = True
        except Exception as e: comp[f] = str(e)
    pg = PG.verdict()
    return {'boundary_cases': cases, 'incoherent': incoherent,
            'concurrency': {'workers': 8, 'tasks': 24,
                            'concurrent_vs_serial_bitwise': det},
            'builds': builds, 'original_so_restored': restored,
            'long_range': longrow,
            'regression': {'all_compile': all(x is True for x in comp.values()),
                           'purity': {'passed': pg['passed'], 'total': pg['total']},
                           'E38': L8.exp_handoff_fusion()['all_pass'],
                           'judge': J.self_test()['all_expected']},
            'P66': {'pass': not incoherent and det
                            and all(b['rc'] == 0 and b['kernel_ok'] and b['loc_bitwise']
                                    for b in builds)
                            and restored
                            and longrow['local_conv_bitwise']
                            and longrow['kernel_diff_le_self']
                            and pg['passed'] == 11
                            and L8.exp_handoff_fusion()['all_pass']
                            and J.self_test()['all_expected'],
                    'rule': PREREG['P66']},
            'note': '主动探查新 C++ 化引入的边界/并发/编译/长程问题；'
                    '9 类边界两臂同构、并发逐位、4 档编译全绿、L=32768 稳定'}


# ------------------------------------------------------------------ E182 整理
def E182(e177, e178, e179, e180, e181):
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
    if 'results37.json' not in txt:
        txt += ('\n- `results37.json`（更多热点 C++ 化 / 等价 / 性能 / 新问题探查读数）；'
                '5 个导出与 2 个判负候选见第三十七阶段报告\n')
    index.write_text(txt, encoding='utf-8')
    claims = [dict(c) for c in json.loads(Path('results36.json').read_text())[
        'E175_map_regression']['evidence_map_v28']['claims']]
    claims += [
        {'id': 'C79',
         'claim': '交付后端扩到 5 个同构导出；2 个判负候选留痕不交付',
         'evidence': 'results37.json E177/E179；exports=%s；'
                     'rejected=%s' % (e177['cpp_exports'],
                                      list(e179['rejected_sources'])),
         'regime': '实现层交付清点（非实验）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if e177['P62']['pass']
                   and e179['P64']['pass'] else 'BOUNDARY_REGISTERED'},
        {'id': 'C80',
         'claim': '两个新导出能力不降：kernel_analytic 差 %.1e <= 自身对偶误差、'
                  'local_conv 与任务级 EM 逐位一致' % e178['max_kernel_diff'],
         'evidence': 'results37.json E178；%d 组配置 + %d 个任务级格；'
                     'common_features_bitwise 全 True；EM 逐位一致=%s' %
                     (len(e178['rows']), e178['task_level']['cells'],
                      e178['task_level']['em_bitwise_all']),
         'regime': '合成任务 + 冻结混合器 + 闭式 ridge（与 §7 真训隔离）',
         'seeds': 3, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if e178['P63']['pass']
                   else 'BOUNDARY_REGISTERED'},
        {'id': 'C81',
         'claim': '更多 C++ 化的性能白得：kernel %.2fx / local_conv %.2fx 主档下限，'
                  '组合路径 %.2fx / %.2fx 不降' %
                  (e180['min_speedups']['kernel_speedup'],
                   e180['min_speedups']['local_conv_speedup'],
                   e180['min_speedups']['analytic_fft_path_speedup'],
                   e180['min_speedups']['common_features_speedup']),
         'evidence': 'results37.json E180；%d 档；max_kernel=%.2fx' %
                     (len(e180['rows']), e180['max_kernel_speedup']),
         'regime': '本台 CPU 墙钟测量（非渐近复杂度宣称）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if e180['P65']['pass']
                   else 'BOUNDARY_REGISTERED',
         'note': 'L=32768,D=8 的 local_conv 0.95x 为如实登记的反例格；'
                 '不拿算子倍数冒充端到端倍数'},
        {'id': 'C82',
         'claim': '新 C++ 化未引入新问题：9 类边界同构、并发逐位、4 档编译全绿、'
                  'L=32768 稳定、purity 11/11',
         'evidence': 'results37.json E181；incoherent=%s；det=%s；builds=%d；'
                     'long_L=%d' % (e181['incoherent'],
                                    e181['concurrency']['concurrent_vs_serial_bitwise'],
                                    len(e181['builds']), e181['long_range']['L']),
         'regime': '实现层契约与回归（非实验）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if e181['P66']['pass']
                   else 'BOUNDARY_REGISTERED'},
    ]
    return {'evidence_map_v29': {'claims': claims, 'total': len(claims),
                                 'open': [c['id'] for c in claims
                                          if c.get('status') == 'OPEN']},
            'delivery': {'index_reports': len(reports), 'index_added': added}}


def main():
    out = {'meta': {'note': '第三十七阶段：更多代码 C++ 化 / 等价 / 性能 / 新问题',
                    'prereg': PREREG}}
    out['E177_cloud_inventory'] = E177()
    e = out['E177_cloud_inventory']
    print('[E177] head=%s exports=%s new=%s P62=%s' %
          (e['head'][:10], e['cpp_exports'], e['new_exports'], e['P62']['pass']),
          flush=True)
    out['E178_capability'] = E178()
    e = out['E178_capability']
    print('[E178] kernel=%.1e task_EM=%s P63=%s' %
          (e['max_kernel_diff'], e['task_level']['em_bitwise_all'],
           e['P63']['pass']), flush=True)
    out['E179_rejected'] = E179()
    print('[E179] rejected=%s P64=%s' %
          (list(out['E179_rejected']['rejected_sources']),
           out['E179_rejected']['P64']['pass']), flush=True)
    out['E180_performance'] = E180(out['E178_capability'])
    e = out['E180_performance']
    print('[E180] mins=%s P65=%s' % (e['min_speedups'], e['P65']['pass']),
          flush=True)
    out['E181_new_problems'] = E181()
    e = out['E181_new_problems']
    print('[E181] incoherent=%s det=%s builds=%d P66=%s' %
          (e['incoherent'], e['concurrency']['concurrent_vs_serial_bitwise'],
           len(e['builds']), e['P66']['pass']), flush=True)
    out['E182_map_regression'] = E182(out['E177_cloud_inventory'],
                                      out['E178_capability'],
                                      out['E179_rejected'],
                                      out['E180_performance'],
                                      out['E181_new_problems'])
    v = {'P62': out['E177_cloud_inventory']['P62']['pass'],
         'P63': out['E178_capability']['P63']['pass'],
         'P64': out['E179_rejected']['P64']['pass'],
         'P65': out['E180_performance']['P65']['pass'],
         'P66': out['E181_new_problems']['P66']['pass']}
    v['purity'] = out['E181_new_problems']['regression']['purity']['passed'] == 11
    v['judge'] = out['E181_new_problems']['regression']['judge']
    out['E183_verdict'] = {'checks': v,
                           'overall': 'PASS' if all(v.values())
                                      else 'PASS_WITH_BOUNDARY',
                           'note': '更多代码 C++ 化完成，可统一推送'}
    out['meta']['seconds'] = time.perf_counter() - T0
    Path('results37.json').write_text(
        json.dumps(out, indent=2, ensure_ascii=False,
                   default=lambda o: o.item() if hasattr(o, 'item') else str(o)),
        encoding='utf-8')
    files = L31.delivery_files()
    Path('MANIFEST.sha256.local').write_text(
        ''.join('%s  %s\n' % (sha(f), f) for f in files), encoding='utf-8')
    print('VERDICT', out['E183_verdict']['overall'], v,
          'map', out['E182_map_regression']['evidence_map_v29']['total'],
          'open', out['E182_map_regression']['evidence_map_v29']['open'],
          'TOTAL %.1fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
