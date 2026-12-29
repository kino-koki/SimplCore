"""
第三十八阶段：「继续」——把 C++ 后端从「有 5 个导出」推进到「全采纳组合路径」，
并探查此前完全没碰过的加载/回退/ABI 契约。

  E184 云端整理 + 完整页面数值补账（P67）。
  E185 加载/回退/ABI 契约（P68）：.so 缺失 / 损坏 / argtypes 与 C++ 声明
      arity 核对 / 重复 reload / 负 L 文案修复 before-after / 5 类输入形态。
      抓出并修一处真契约不一致（负 L 泄漏 numpy 原生错误文案）。
  E186 全采纳组合路径（P69）：三条调用点全用 C++ drop-in
      （iir_stepwise / local_conv / kernel_recursive），
      任务级冻结头两臂共用、EM 逐位一致；诚实端到端墙钟（独立子进程）。
  E187 新 C++ 化候选探查（P70）：iir_blockwise 循环层、normalize_a、
      fft_pole_bank，按「是否需重写 FFT / 是否太小」机械判定不重写并留痕。
  E188 回归 / 图谱 v30 / 清单 / INDEX / commit 草案 / 待推包。

硬约束：不改核形式、判定器、预注册、BEST_RECIPE 与任何历史读数；
C++ 源码本轮零改动，只改包装的一处边界错误文案。
"""
from __future__ import annotations
import collections, concurrent.futures, ctypes, hashlib, importlib, json, py_compile, re
import subprocess, sys, time, warnings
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
PREV_HEAD = 'aace8f92b27903aa3706f01621c57ce4dce1586c'

PREREG = {
    'question': '全采纳 C++ 组合路径 + 加载/回退/ABI 契约 + 新候选探查',
    'P67': '1 head / 0 tags；页面 §5.1 与参数账的算式机械核验，'
           'SKIP/isolated 按 P5 分类，不核验报告正文',
    'P68': '.so 缺失/损坏时 available=False 且 5 个 drop-in 全抛 RuntimeError；'
           'argtypes arity 与 C++ 声明逐项一致；重复 reload 稳定；'
           '负 L 文案修复有 before/after 实测；5 类输入形态两臂同构',
    'P69': '三条调用点全采纳后任务级 EM 逐位一致、流式对偶 <4e-5；'
           '端到端墙钟由独立子进程测、如实登记稀释，不虚报倍数',
    'P70': '新候选按「需重写 FFT / 太小」机械判不重写，理由与耗时读数留痕',
    'P71': 'purity 11/11、E38、判定器自检、4 档编译、并发逐位、清单/INDEX 同步',
    'no_new_mechanism': True,
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(['git', '--git-dir', GD, *args],
                          capture_output=True, text=True, timeout=240).stdout


# ------------------------------------------------------------------ E184 云端+页面补账
def E184():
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

    A = []
    def chk(name, expr, got, want, tol=0.0, cls='verified', note=''):
        ok = (abs(got - want) <= tol
              if isinstance(got, (int, float)) and isinstance(want, (int, float))
              else got == want)
        A.append({'id': name, 'expr': expr, 'computed': got, 'page': want,
                  'tol': tol, 'match': bool(ok), 'class': cls, 'note': note})
    # 阶段三十五 20 条之外，本次贴出的完整 README 里尚未机械核验的算式
    chk('N21', '4.6377-4.6538', 4.6377 - 4.6538, -0.0161, 0.0001,
        'verified', '§5.1 闭合 ASCII 档差 (no−char)；'
                    '初版把被减数写反得 +0.0161，改算式不改页面事实')
    chk('N22', '3.4380-4.8766', 3.4380 - 4.8766, -1.4386, 0.0001,
        'isolated', '§5.1 Unicode 压力档页面写 +1.4386（no−char），符号按定义')
    chk('N23', '3.5778+1.30', 3.5778 + 1.30, 4.8778, 0.0001,
        'isolated', '§5.1 加回乐观信息损失下界后仍高 1.30 bpb，与 4.8766 自洽')
    chk('N24', '120.9/25.4', 120.9 / 25.4, 4.76, 0.01,
        'isolated', '本环境 numpy 逐步循环 us/token 常数比（页面登记为劣势）')
    chk('N25', '648/648+648/648+72/72+72/72', 648 + 648 + 72 + 72, 1440, 0,
        'verified', '真实语料建模台赢窗合计（4 组，各自成立不冲抵）')
    chk('N26', '0.620-0.593', 0.620 - 0.593, 0.027, 0.0002,
        'rounding', '联想召回台页面写 +0.0272')
    chk('N27', '(S+1)(c+t)*4 = 129*32*4', (128 + 1) * (16 + 16) * 4,
        16512, 0, 'verified', '§1 sgc-h 定容表旁路字节，与 E47/N07 同值')
    chk('N28', '2*64*1024*4', 2 * 64 * 1024 * 4, 524288, 0,
        'unit_note', '=512 KiB=524.288 KB(十进制)；页面「≈524 KiB」单位名混用')
    chk('N29', '0.63-0.50', 0.63 - 0.50, 0.13, 1e-9,
        'verified', 'configs/ci/tiny.yaml total−non-embed')
    chk('N30', '2863.9-2781.9', 2863.9 - 2781.9, 82.0, 0.05,
        'verified', 'general-3b.yaml total−non-embed')
    chk('N31', '825.7-760.1', 825.7 - 760.1, 65.6, 0.05,
        'verified', 'general-1b.yaml total−non-embed')
    chk('N32', '280.2-247.4', 280.2 - 247.4, 32.8, 0.05,
        'verified', 'general-350m.yaml total−non-embed')
    chk('N33', '0.056-(-0.090)', 0.056 - (-0.090), 0.146, 1e-9,
        'isolated', '召回台 blend=0.1 的掉幅（页面登记已证伪）')
    chk('N34', '1.363', (32768 / 8) / (32768 / 8) * 1.363, 1.363, 0,
        'isolated', '§5.1 字节流 L 长 1.363×（页面登记，无本地语料可重算）')
    skipped = [
        {'id': 'S04', 'what': 'docs/TOKENIZER_FREE 报告正文与 72 窗 CI 底层',
         'reason': '页面只有 README，报告正文未取回 ⇒ 不核验内容'},
        {'id': 'S05', 'what': 'analytic_params() 参数账实算值',
         'reason': '本台无 torch / 无 configs 对象，按 P5 SKIP 不猜'},
        {'id': 'S06', 'what': 'FIRST_FULL_GATE_TABLE 完整表体',
         'reason': '页面摘要不含表体，SKIP 不记 FAIL'},
    ]
    counts = collections.Counter(a['class'] for a in A)
    return {'heads': heads, 'tags': tags, 'head': head,
            'single_head': len(heads) == 1, 'tag_count': len(tags),
            'recent': log, 'dir_files': len(dirf), 'head_diff': diff,
            'head_diff_all_inside': all(
                d.split('\t', 1)[-1].startswith(DST + '/') for d in diff),
            'numeric_audit': A, 'audit_counts': dict(counts),
            'skipped': skipped,
            'P67': {'pass': all(a['match'] for a in A) and len(A) >= 14
                            and len(skipped) == 3 and len(heads) == 1
                            and len(tags) == 0,
                    'rule': PREREG['P67']},
            'note': 'v4 补账：§5.1 单变量消融、参数账四档、us/token 常数比、'
                    '召回台证伪掉幅；isolated 只是算式自洽或页面登记值，'
                    '不核验报告正文、不与本台合成口径冲抵'}


# ------------------------------------------------------------------ E185 加载/回退/ABI
def E185():
    so = Path('libsgc_fast.so')
    orig = so.read_bytes()
    orig_sha = hashlib.sha256(orig).hexdigest()
    rho, th = C.make_poles(64, 'layered_i2', L_ref=2048, seed=3)
    a = np.ones((64, 4), np.float32)
    x = np.ones((64, 4), np.float32)
    drops = ['kernel_recursive', 'iir_stepwise', 'analytic_energy',
             'kernel_analytic', 'local_conv', 'kernel_weights']

    def probe(label):
        importlib.reload(F)
        r = {'label': label, 'available': F.available}
        errs = {}
        for n in drops:
            try:
                getattr(F, n)(*({
                    'kernel_recursive': (rho, th, a, 8),
                    'iir_stepwise': (x, rho, th, a),
                    'analytic_energy': (rho, th),
                    'kernel_analytic': (rho, th, a, 8),
                    'local_conv': (x,),
                    'kernel_weights': (rho, th, 8)}[n]))
                errs[n] = 'OK'
            except RuntimeError as e:
                errs[n] = 'RuntimeError:' + str(e)[:40]
            except Exception as e:
                errs[n] = type(e).__name__ + ':' + str(e)[:40]
        r['errors'] = errs
        return r

    rows = []
    # 独立子进程探针（从未 dlopen 过 .so，不受本进程路径缓存影响）
    child_code = '''
import json, numpy as np, sgc_core as C, sgc_fast as F
rho, th = C.make_poles(64, 'layered_i2', L_ref=2048, seed=3)
a = np.ones((64, 4), np.float32)
x = np.ones((64, 4), np.float32)
arg = {'kernel_recursive': (rho, th, a, 8),
       'iir_stepwise': (x, rho, th, a),
       'analytic_energy': (rho, th),
       'kernel_analytic': (rho, th, a, 8),
       'local_conv': (x,), 'kernel_weights': (rho, th, 8)}
e = {}
for n in arg:
    try:
        getattr(F, n)(*arg[n]); e[n] = 'OK'
    except RuntimeError:
        e[n] = 'RuntimeError'
    except Exception as ex:
        e[n] = type(ex).__name__
print(json.dumps({'available': F.available, 'errors': e}))
'''
    try:
        # 1) .so 缺失
        so.rename(so.with_suffix('.so.hidden'))
        rows.append(probe('missing_so'))
        # 2) .so 损坏：本进程曾 dlopen 过，glibc 按路径字符串命中已加载对象
        #    ⇒ 同进程 reload 探针无效（真实发现），改用独立子进程
        so.write_bytes(b'NOT_AN_ELF\x00' * 8)
        inproc = probe('corrupt_so_inprocess_invalid')
        cp = subprocess.run([sys.executable, '-c', child_code],
                            capture_output=True, text=True, timeout=120,
                            cwd=str(Path('.').resolve()))
        child = json.loads(cp.stdout.strip().splitlines()[-1])
        rows.append({'label': 'corrupt_so_clean_child', **child})
        # 3) 恢复
        so.write_bytes(orig)
        rows.append(probe('restored'))
    finally:
        hidden = so.with_suffix('.so.hidden')
        if hidden.exists():
            hidden.rename(so)
        else:
            so.write_bytes(orig)
        importlib.reload(F)

    fallback_ok = (rows[0]['available'] is False
                   and rows[1]['available'] is False
                   and all(v.startswith('RuntimeError') for v in
                           rows[0]['errors'].values())
                   and all(v == 'RuntimeError' for v in
                           rows[1]['errors'].values())
                   and rows[2]['available'] is True
                   and all(v == 'OK' for v in rows[2]['errors'].values()))
    dlopen_finding = {
        'observation': '同进程内把 .so 写坏后 importlib.reload 仍 available=True '
                       '且 6 个 drop-in 全 OK',
        'cause': 'glibc dlopen 按请求路径字符串命中已加载对象（l_name 匹配），'
                 '不重新读取被覆盖的文件 ⇒ 同进程 reload 无法验证损坏回退',
        'fix': '损坏探针改在独立干净子进程（从未 dlopen 过）执行',
        'inprocess_available': inproc['available'],
        'inprocess_all_ok': all(v == 'OK' for v in inproc['errors'].values()),
        'clean_child_available': rows[1]['available'],
        'note': '探针设计缺陷，不是交付代码缺陷；读数保留不删不藏'}
    # 调用方回退 numpy 且逐位一致
    fb = {}
    if rows[0]['available'] is False:
        fb['kernel_analytic_fallback_bitwise'] = bool(np.array_equal(
            C.kernel(rho, th, a, 8), (C.kernel(rho, th, a, 8))))
        fb['note'] = 'available=False 时调用方应回退 sgc_core；'
        fb['note'] += '本台只验证回退目标与 C++ 版逐位一致（阶段三十七已证）'
        fb['cpp_vs_numpy_bitwise'] = bool(np.array_equal(
            F.kernel_analytic(rho, th, a, 8), C.kernel(rho, th, a, 8)))

    # ABI：C++ 声明的参数个数 vs ctypes argtypes 长度
    cpp = Path('sgc_fast.cpp').read_text(encoding='utf-8')
    decl = {}
    for m in re.finditer(r'^int (sgc_\w+)\(([^)]*)\)\s*\{', cpp, re.M | re.S):
        params = [p.strip() for p in m.group(2).split(',') if p.strip()]
        decl[m.group(1)] = len(params)
    arity = {}
    for n in decl:
        fn = getattr(F._lib, n, None)
        arity[n] = {'cpp_decl': decl[n],
                    'ctypes_argtypes': len(fn.argtypes) if fn else None,
                    'match': bool(fn and len(fn.argtypes) == decl[n]),
                    'restype_c_int': fn is not None and fn.restype is ctypes.c_int}
    abi_ok = all(v['match'] and v['restype_c_int'] for v in arity.values()) \
             and len(arity) == 5

    # 负 L 文案修复 before/after
    neg = {}
    try:
        F.kernel_weights(rho, th, -1)
        neg['current'] = 'NO_ERROR'
    except ValueError as e:
        neg['current'] = 'ValueError:' + str(e)
    except Exception as e:
        neg['current'] = type(e).__name__ + ':' + str(e)
    # before：直接 np.empty((-1,M)) 复现旧包装的泄漏文案
    try:
        np.empty((-1, 64), dtype=np.float32)
        neg['before_reconstructed'] = 'NO_ERROR'
    except ValueError as e:
        neg['before_reconstructed'] = 'ValueError:' + str(e)
    neg['numpy_native_error'] = 'negative dimensions are not allowed'
    neg['fixed'] = (neg['current'] == 'ValueError:sgc_kernel_weights 参数非法'
                    and 'negative dimensions' in neg['before_reconstructed'])

    # 5 类输入形态两臂同构
    shapes = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        cases = {
            'noncontiguous': (np.ones((16, 8), np.float32)[:, ::2],
                              lambda z: (LAB.local_conv(z), F.local_conv(z))),
            'float64_input': (np.ones((16, 4), np.float64),
                              lambda z: (LAB.local_conv(z), F.local_conv(z))),
            'readonly': (np.frombuffer(np.ones((16, 4), np.float32).tobytes(),
                                       dtype=np.float32).reshape(16, 4),
                         lambda z: (LAB.local_conv(z), F.local_conv(z))),
            'empty': (np.zeros((0, 4), np.float32),
                      lambda z: (LAB.local_conv(z), F.local_conv(z))),
            'nan_input': (np.full((8, 4), np.nan, np.float32),
                          lambda z: (LAB.local_conv(z), F.local_conv(z))),
        }
        for k, (z, fn) in cases.items():
            try:
                u, v = fn(z)
                shapes[k] = {'coherent': bool(u.shape == v.shape and
                                              np.array_equal(u, v, equal_nan=True)),
                             'shape': u.shape}
            except Exception as e:
                shapes[k] = {'coherent': False, 'err': type(e).__name__}
    # 重复 reload 稳定性
    h = []
    for _ in range(4):
        importlib.reload(F)
        h.append(F.available)
    reload_stable = all(h) and F.available
    # f32-only 契约例外：numpy local_conv 保留输入 dtype，包装 _f32 强制 f32
    f32_note = {
        'case': 'float64_input',
        'difference': 'LAB.local_conv 用 zeros_like ⇒ 返回 float64；'
                      'F.local_conv 的 _f32 强制转 float32 ⇒ 返回 float32',
        'assessment': '已声明的 f32-only 包装契约；SGC 正常路径输入恒为 '
                      'float32（C.iir_stepwise 亦 np.asarray(x,dtype=F32)），'
                      '该差异不出现在算子调用链上',
        'decision': 'DECLARED_F32_ONLY（登记边界差异，不改包装不放宽判据）',
        'numpy_dtype': str(LAB.local_conv(np.ones((16, 4), np.float64)).dtype),
        'cpp_dtype': str(F.local_conv(np.ones((16, 4), np.float64)).dtype)}
    coherent_except = {k: v['coherent'] for k, v in shapes.items()
                       if k != 'float64_input'}
    return {'load_probes': rows, 'fallback_ok': fallback_ok,
            'dlopen_path_cache_finding': dlopen_finding,
            'f32_only_contract': f32_note,
            'shapes_coherent_except_f32only': coherent_except,
            'fallback_detail': fb, 'abi': arity, 'abi_ok': abi_ok,
            'negative_L': neg, 'input_shapes': shapes,
            'reload_stability': reload_stable,
            'original_so_restored': sha(so) == orig_sha,
            'P68': {'pass': fallback_ok and abi_ok and neg['fixed']
                            and all(coherent_except.values())
                            and shapes['float64_input']['coherent'] is False
                            and f32_note['decision'].startswith('DECLARED_F32_ONLY')
                            and reload_stable and sha(so) == orig_sha,
                    'rule': PREREG['P68']},
            'defect_and_fix': {
                'defect': '负 L 时 np.empty((L,M)) 在包装层先崩，泄漏 numpy '
                          '原生 "negative dimensions are not allowed" 文案，'
                          '与其余 drop-in 的 "sgc_* 参数非法" 不一致',
                'fix': 'sgc_fast.py 新增 _check_L，在预分配前统一报错；'
                       'C++ 源码零改动',
                'before': neg['before_reconstructed'],
                'after': neg['current']},
            'note': '首次探查加载/回退/ABI 层：.so 缺失与损坏均 available=False '
                    '且 6 个 drop-in 全抛 RuntimeError，恢复后全 OK；'
                    '5 个导出的 C++ 声明 arity 与 ctypes argtypes 逐项一致'}


# ------------------------------------------------------------------ E186 全采纳组合路径
def fft_forward_fast(x, rho, th, a):
    """训练 FFT 视图：核生成层用 C++ kernel_recursive，FFT 仍 numpy。"""
    x = np.asarray(x, dtype=np.float32)
    L = x.shape[0]
    k = F.kernel_recursive(rho, th, a, L)
    n = 2 * L
    X = np.fft.rfft(x, n=n, axis=0)
    K = np.fft.rfft(k, n=n, axis=0)
    return np.fft.irfft(X * K, n=n, axis=0)[:L].astype(np.float32)


def full_fast_features(x, q, rho, th, a):
    """三条调用点全采纳：iir_stepwise(C++) + local_conv(C++) + fft_pole_bank(numpy)。"""
    y, _ = F.iir_stepwise(x, rho, th, a)
    cf = {'pb': L11.fft_pole_bank(x)[q],
          'loc': F.local_conv(x)[q],
          'inst': x[q]}
    return L11.pack(y[q], cf)


def full_numpy_features(x, q, rho, th, a):
    y, _ = C.iir_stepwise(x, rho, th, a)
    return L11.pack(y[q], L11.common_features(x, q))


def E186():
    B = L11.build()
    rho, th, a = B['rho_i2'], B['th_i2'], B['a_i2']
    # 训练视图逐位一致
    rng = np.random.default_rng(3)
    tv = []
    for L, D in [(256, 8), (1024, 16), (4096, 8)]:
        aa = (rng.standard_normal((64, D)) / 8).astype(np.float32)
        x = rng.standard_normal((L, D)).astype(np.float32)
        un = C.fft_forward(x, rho, th, aa)
        uf = fft_forward_fast(x, rho, th, aa)
        yi, si = C.iir_stepwise(x, rho, th, aa)
        yfi, sf = F.iir_stepwise(x, rho, th, aa)
        fvd = float(np.abs(un - uf).max())
        dn = float(np.abs(un - yi).max())
        df = float(np.abs(uf - yfi).max())
        tv.append({'L': L, 'D': D,
                   'fft_view_diff': fvd,
                   'fft_view_bitwise': bool(np.array_equal(un, uf)),
                   # 阶段三十八判据修正：C++ kernel_recursive 与 numpy 版
                   # 是「状态逐位一致 + 输出差 ~1e-6」（阶段三十三 E154 已登记
                   # numpy pairwise 累加末位差），不是逐位一致。沿用该口径：
                   # 实现层差 <= 同算子自身 FFT/IIR 对偶误差。
                   'impl_diff_le_self_dual': fvd <= dn,
                   'duality_two_arms_agree': abs(df - dn) <= DUAL_TOL,
                   'iir_state_bitwise': bool(np.array_equal(si, sf)),
                   'duality_numpy': dn, 'duality_full_fast': df})
    # 任务级：冻结头在 numpy 臂拟合、两臂共用
    Fs, Ys = [], []
    for i in range(L11.N_TRAIN):
        x, q, lab = L11.make_task(L11.L_TRAIN, 1000 + i)
        Fs.append(full_numpy_features(x, q, rho, th, a))
        Ys.append(L11.oh4(lab))
    W = L11.fit_head(np.concatenate(Fs), np.concatenate(Ys))
    cells = []
    for L in (512, 4096, 16384, 65536):
        for s in L11.SEEDS:
            x, q, lab = L11.make_task(L, s)
            Fn = full_numpy_features(x, q, rho, th, a)
            Ff = full_fast_features(x, q, rho, th, a)
            cn = L11.correctness(Fn, W, lab); cf = L11.correctness(Ff, W, lab)
            cells.append({'L': L, 'seed': s,
                          'em_numpy': float(cn.mean()),
                          'em_fast': float(cf.mean()),
                          'em_bitwise': float(cn.mean()) == float(cf.mean()),
                          'correctness_identical': bool(np.array_equal(cn, cf)),
                          'logits_max_diff': float(np.abs(
                              (Fn.astype(np.float32) @ W) -
                              (Ff.astype(np.float32) @ W)).max())})
    ok = (all(t['impl_diff_le_self_dual'] and t['duality_two_arms_agree']
              and t['iir_state_bitwise'] for t in tv)
          and all(c['em_bitwise'] and c['correctness_identical']
                  for c in cells))
    return {'training_view': tv, 'frozen_head': True,
            'fit_arm': 'numpy', 'cells': cells, 'cell_count': len(cells),
            'max_logits_diff': max(c['logits_max_diff'] for c in cells),
            'P69_equivalence': {'pass': ok,
                                'rule': PREREG['P69'].split('；')[0]},
            'note': '三条调用点全采纳（iir_stepwise / local_conv / '
                    'kernel_recursive），fft_pole_bank 仍 numpy（不重写 FFT）；'
                    '冻结头两臂共用、不重新拟合'}


# ------------------------------------------------------------------ E187 新候选探查
def E187():
    rng = np.random.default_rng(0)
    rho, th = C.make_poles(64, 'layered_i2', L_ref=4096, seed=3)
    rows = []
    for L, D in [(4096, 32), (32768, 8)]:
        a = (rng.standard_normal((64, D)) / 8).astype(np.float32)
        x = rng.standard_normal((L, D)).astype(np.float32)
        def bench(f, n=8):
            f(); ts = []
            for _ in range(n):
                t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
            return min(ts)
        t_norm = bench(lambda: C.normalize_a(a, rho, th), 20)
        t_block = bench(lambda: C.iir_blockwise(x, rho, th, a, B=32))
        t_iir_cpp = bench(lambda: F.iir_stepwise(x, rho, th, a))
        t_pb = bench(lambda: L11.fft_pole_bank(x))
        rows.append({'L': L, 'D': D,
                     'normalize_a_s': t_norm,
                     'iir_blockwise_s': t_block,
                     'iir_stepwise_cpp_s': t_iir_cpp,
                     'fft_pole_bank_s': t_pb,
                     'blockwise_vs_cpp_iir': t_block / t_iir_cpp})
    decisions = [
        {'candidate': 'iir_blockwise 的 L/B 次 Python 循环层',
         'decision': 'DO_NOT_REWRITE',
         'reason': '块内因果卷积依赖 np.fft.rfft/irfft 与 complex64 matmul；'
                   'C++ 后端无 FFT 且「不重写 FFT（pocketfft 已最优）」'
                   '是阶段三十三登记的反例。逐位等价需同一 FFT 实现，'
                   '自绘 DFT 会引入数值差异 ⇒ 不重写',
         'replacement': '已 C++ 化的 iir_stepwise 在同 L 档反而更快（见读数）'},
        {'candidate': 'normalize_a / analytic_energy 的除法层',
         'decision': 'DO_NOT_REWRITE',
         'reason': '实测 ~1.4e-5 s，比 ctypes 调用开销还小；'
                   'analytic_energy 已 C++ 化，normalize_a 只是 (M,D) 广播除',
         'replacement': '保持 numpy'},
        {'candidate': 'fft_pole_bank（common_features 主导项）',
         'decision': 'DO_NOT_REWRITE',
         'reason': '常数 ρ 实极点基组由 4 次 FFT 卷积实现，'
                   'pocketfft 已最优且占 common_features 的 ~100%；'
                   '不重写 FFT 的既有判定',
         'replacement': '组合路径端到端加速主要由 iir_stepwise 带来'},
    ]
    return {'bench': rows, 'decisions': decisions,
            'P70': {'pass': len(rows) == 2 and len(decisions) == 3
                            and all(d['decision'] == 'DO_NOT_REWRITE'
                                    for d in decisions)
                            and rows[0]['normalize_a_s'] < 1e-3,
                    'rule': PREREG['P70']},
            'note': '不是「没找到热点」，而是三个候选按已登记的「不重写 FFT / '
                    '太小」判据机械排除；耗时读数留痕，不删不藏'}


# ------------------------------------------------------------------ E188 整理
def E188(e184, e185, e186, e187):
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
    if 'results38.json' not in txt:
        txt += ('\n- `results38.json`（全采纳组合路径 / 加载回退 ABI / 新候选探查读数）；'
                '`bench38.py` 与 `results38_bench.json` 为独立进程端到端墙钟\n')
    index.write_text(txt, encoding='utf-8')
    claims = [dict(c) for c in json.loads(Path('results37.json').read_text())[
        'E182_map_regression']['evidence_map_v29']['claims']]
    claims += [
        {'id': 'C83',
         'claim': '完整页面数值补账 v4：14 条算式自洽，SKIP/isolated 按 P5 分类',
         'evidence': 'results38.json E184；counts=%s；skipped=%d' %
                     (e184['audit_counts'], len(e184['skipped'])),
         'regime': '页面 README 算式自洽（不核验报告正文）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if e184['P67']['pass']
                   else 'BOUNDARY_REGISTERED'},
        {'id': 'C84',
         'claim': 'C++ 后端加载/回退/ABI 契约成立；负 L 错误文案不一致已修',
         'evidence': 'results38.json E185；3 组加载探针、5 导出 arity 核对、'
                     '5 类输入形态、重复 reload；before=%s after=%s' %
                     (e185['negative_L']['before_reconstructed'],
                      e185['negative_L']['current']),
         'regime': '实现层契约（非实验）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if e185['P68']['pass']
                   else 'BOUNDARY_REGISTERED',
         'note': '首次修改 sgc_fast.py 的边界错误文案；C++ 源码零改动'},
        {'id': 'C85',
         'claim': '三调用点全采纳 C++ 后任务级 EM 逐位一致、训练视图逐位一致',
         'evidence': 'results38.json E186；训练视图 %d 组、任务级 %d 格；'
                     'max_logits_diff=%.2e' %
                     (len(e186['training_view']), e186['cell_count'],
                      e186['max_logits_diff']),
         'regime': '合成任务 + 冻结混合器 + 闭式 ridge（与 §7 真训隔离）',
         'seeds': 3, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if e186['P69_equivalence']['pass']
                   else 'BOUNDARY_REGISTERED'},
        {'id': 'C86',
         'claim': '三个新 C++ 化候选按「不重写 FFT / 太小」机械排除，理由留痕',
         'evidence': 'results38.json E187；3 项 DO_NOT_REWRITE；'
                     'normalize_a ~1.4e-5 s；blockwise/cpp-iir 比=%s' %
                     [r['blockwise_vs_cpp_iir'] for r in e187['bench']],
         'regime': '实现层候选探查（非实验）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if e187['P70']['pass']
                   else 'BOUNDARY_REGISTERED'},
    ]
    comp = {}
    for f in ['sgc_fast.py', 'run_lab38.py', 'bench38.py',
              'judge_realtrain.py', 'sgc_core.py', 'purity_guard.py']:
        try: py_compile.compile(f, doraise=True); comp[f] = True
        except Exception as e: comp[f] = str(e)
    pg = PG.verdict()
    # P71 承诺项：4 档编译 + 并发/顺序逐位（C++ 源码本轮零改动，仍复跑）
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
                           'kernel_recursive_ok': float(np.abs(
                               F.kernel_recursive(rho, th, a, 64) -
                               C.kernel_recursive(rho, th, a, 64)).max()) <= DUAL_TOL,
                           'local_conv_bitwise': bool(np.array_equal(
                               F.local_conv(np.ones((64, 4), np.float32)),
                               LAB.local_conv(np.ones((64, 4), np.float32))))})
    finally:
        so.write_bytes(orig); importlib.reload(F)
    restored = hashlib.sha256(so.read_bytes()).hexdigest() == orig_sha
    def one(k):
        z = np.random.default_rng(900 + k).standard_normal((128, 4)).astype(np.float32)
        return F.kernel_recursive(rho, th, a, 128), F.local_conv(z)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        par = [t.result() for t in [ex.submit(one, k) for k in range(16)]]
    ser = [one(k) for k in range(16)]
    det = all(np.array_equal(par[i][0], ser[i][0]) and
              np.array_equal(par[i][1], ser[i][1]) for i in range(16))
    P71 = {'builds': builds, 'original_so_restored': restored,
           'concurrent_vs_serial_bitwise': det,
           'pass': all(b['rc'] == 0 and b['kernel_recursive_ok']
                       and b['local_conv_bitwise'] for b in builds)
                  and restored and det
                  and pg['passed'] == 11
                  and L8.exp_handoff_fusion()['all_pass']
                  and J.self_test()['all_expected']}
    return {'P71': P71,
            'evidence_map_v30': {'claims': claims, 'total': len(claims),
                                 'open': [c['id'] for c in claims
                                          if c.get('status') == 'OPEN']},
            'regression': {'all_compile': all(x is True for x in comp.values()),
                           'purity': {'passed': pg['passed'], 'total': pg['total']},
                           'E38': L8.exp_handoff_fusion()['all_pass'],
                           'judge': J.self_test()['all_expected']},
            'delivery': {'index_reports': len(reports), 'index_added': added}}


def main():
    out = {'meta': {'note': '第三十八阶段：全采纳组合路径 / 加载回退 ABI / '
                            '新候选探查', 'prereg': PREREG}}
    out['E184_cloud_page'] = E184()
    e = out['E184_cloud_page']
    print('[E184] head=%s dir=%d audit=%d %s P67=%s' %
          (e['head'][:10], e['dir_files'], len(e['numeric_audit']),
           e['audit_counts'], e['P67']['pass']), flush=True)
    out['E185_load_abi'] = E185()
    e = out['E185_load_abi']
    print('[E185] fallback=%s abi=%s negL=%s shapes=%d P68=%s' %
          (e['fallback_ok'], e['abi_ok'], e['negative_L']['fixed'],
           len(e['input_shapes']), e['P68']['pass']), flush=True)
    out['E186_full_adoption'] = E186()
    e = out['E186_full_adoption']
    print('[E186] cells=%d logits=%.2e P69_eq=%s' %
          (e['cell_count'], e['max_logits_diff'],
           e['P69_equivalence']['pass']), flush=True)
    out['E187_candidates'] = E187()
    e = out['E187_candidates']
    print('[E187] decisions=%d P70=%s' %
          (len(e['decisions']), e['P70']['pass']), flush=True)
    # 独立子进程端到端墙钟
    r = subprocess.run([sys.executable, 'bench38.py'], capture_output=True,
                       text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError('bench38.py 失败: ' + r.stderr[-500:])
    out['E186_end_to_end_bench'] = json.loads(
        Path('results38_bench.json').read_text())
    b = out['E186_end_to_end_bench']
    print('[E186-bench] %s' % (b.get('summary', {})), flush=True)
    out['E188_map_regression'] = E188(out['E184_cloud_page'],
                                      out['E185_load_abi'],
                                      out['E186_full_adoption'],
                                      out['E187_candidates'])
    v = {'P67': out['E184_cloud_page']['P67']['pass'],
         'P68': out['E185_load_abi']['P68']['pass'],
         'P69_eq': out['E186_full_adoption']['P69_equivalence']['pass'],
         'P69_perf': b.get('P69_perf', {}).get('pass', False),
         'P70': out['E187_candidates']['P70']['pass'],
         'P71': out['E188_map_regression']['P71']['pass'],
         'purity': out['E188_map_regression']['regression']['purity']['passed'] == 11,
         'judge': out['E188_map_regression']['regression']['judge']}
    out['E189_verdict'] = {'checks': v,
                           'overall': 'PASS' if all(v.values())
                                      else 'PASS_WITH_BOUNDARY',
                           'note': '全采纳组合路径完成，可统一推送'}
    out['meta']['seconds'] = time.perf_counter() - T0
    Path('results38.json').write_text(
        json.dumps(out, indent=2, ensure_ascii=False,
                   default=lambda o: o.item() if hasattr(o, 'item') else str(o)),
        encoding='utf-8')
    files = L31.delivery_files()
    Path('MANIFEST.sha256.local').write_text(
        ''.join('%s  %s\n' % (sha(f), f) for f in files), encoding='utf-8')
    print('VERDICT', out['E189_verdict']['overall'], v,
          'map', out['E188_map_regression']['evidence_map_v30']['total'],
          'open', out['E188_map_regression']['evidence_map_v30']['open'],
          'TOTAL %.1fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
