"""
selective_scan_bench.py —— 第四十二轮两模块的独立干净进程墙钟台架。

沿用既有协议：性能读数一律在独立进程 + 交错 ABBA 下产生，避免前序大计算
的负载/分配器/缓存污染。对照：

  A = run_lab11.sgc_kernels        (Lmax 次 Python 循环)
  B = sgc_fast.kernel_cache        (C++ 一次生成三组同构累乘核)

  A = run_lab11.selective_forward  (numba njit fastmath)
  B = sgc_fast.selective_scan      (C++ 同构 LTV 递推)

输出 results_kernel_and_selective.json；不改任何算子，只测墙钟与对偶差。
判负档如实登记，不隐藏。
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import run_lab11 as L11
import sgc_fast as F


def bench_pair(fa, fb, rounds=5):
    A, B = [], []
    fa(); fb()
    for _ in range(rounds):
        t = time.perf_counter(); fa(); A.append(time.perf_counter() - t)
        t = time.perf_counter(); fb(); B.append(time.perf_counter() - t)
        t = time.perf_counter(); fb(); B.append(time.perf_counter() - t)
        t = time.perf_counter(); fa(); A.append(time.perf_counter() - t)
    return {'numpy_median_s': float(np.median(A)),
            'cpp_median_s': float(np.median(B)),
            'median_speedup': float(np.median(A) / np.median(B)),
            'min_speedup': float(min(A) / min(B)),
            'worst_case_ratio': float(min(A) / max(B))}


def main():
    B = L11.build()
    rng = np.random.default_rng(0)
    kc_rows, ss_rows = [], []

    for L in (4096, 65536, L11.L_MAX):
        args = (B['rho_i2'], B['th_i2'], B['a_i2'], B['fast_i2'])
        fa = lambda: L11.sgc_kernels(*args, Lmax=L)
        fb = lambda: F.kernel_cache(*args, L)
        r = bench_pair(fa, fb)
        a, b = fa(), fb()
        d = max(float(np.abs(a[k].astype(np.float64) -
                            b[k].astype(np.float64)).max()) for k in a)
        kc_rows.append({'L': L, 'D': 32, 'M': 64, **r,
                        'duality_diff': d, 'duality_ok': d < 4e-5,
                        'groups_bitwise_vs_single': bool(np.array_equal(
                            b['all'], F.kernel_recursive(
                                B['rho_i2'], B['th_i2'], B['a_i2'], L)))})

    for L in (512, 4096, 16384, 65536):
        x = rng.standard_normal((L, 32)).astype(np.float32)
        fa = lambda: L11.selective_forward(x, B['Cmat'], B['Wdelta'], B['bias'])
        fb = lambda: F.selective_scan(x, B['Cmat'], B['Wdelta'], B['bias'])
        r = bench_pair(fa, fb)
        a, b = fa(), fb()
        d = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())
        ss_rows.append({'L': L, 'D': 32, 'M': 64, **r,
                        'duality_diff': d, 'duality_ok': d < 4e-5})

    ksp = [r['median_speedup'] for r in kc_rows]
    ssp = [r['median_speedup'] for r in ss_rows]
    allsp = ksp + ssp
    out = {
        'meta': '独立干净进程 + 交错 ABBA x5；wall clock，不改变任何算子',
        'protocol': 'ABBA x5，median ratio 主读数，min ratio 与 worst_case '
                    '(min A / max B) 辅助；判负档如实登记',
        'kernel_cache': kc_rows,
        'selective_scan': ss_rows,
        'summary': {
            'kernel_cache_min': min(ksp), 'kernel_cache_median': float(np.median(ksp)),
            'selective_scan_min': min(ssp), 'selective_scan_median': float(np.median(ssp)),
            'all_min': min(allsp), 'all_median': float(np.median(allsp)),
            'kernel_cache_duality_max': max(r['duality_diff'] for r in kc_rows),
            'selective_scan_duality_max': max(r['duality_diff'] for r in ss_rows),
            'negative_cells': [r for r in kc_rows + ss_rows
                               if r['median_speedup'] < 1.0]},
        'P_equiv': {'pass': all(r['duality_ok'] for r in kc_rows + ss_rows)
                            and all(r['groups_bitwise_vs_single'] for r in kc_rows),
                    'rule': '全部档对偶差 <4e-5；三组缓存与单组导出逐位一致'},
        'P_speed': {'pass': min(ksp) >= 2.0 and min(ssp) >= 1.0
                            and float(np.median(ksp)) >= 3.0,
                    'rule': 'kernel_cache 全档 >=2x 且中位 >=3x；'
                            'selective_scan 全档 >=1x（对照臂保守判据）'},
        'note': 'kernel_cache 加速来自消除 Lmax 次 Python 循环与每次的 '
                'complex64 小数组分配；selective_scan 是 numba 同构对照，'
                '加速较薄如实登记，不拿单档倍数冒充端到端倍数。'
                '渐近复杂度不变，只降常数与内存。'}
    Path('results_kernel_and_selective.json').write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    for tag, rows in (('kernel_cache', kc_rows), ('selective_scan', ss_rows)):
        for r in rows:
            print('%-15s L=%-7d %.2fx (min %.2fx, worst %.2fx) duality %.2e' %
                  (tag, r['L'], r['median_speedup'], r['min_speedup'],
                   r['worst_case_ratio'], r['duality_diff']))
    print('summary', out['summary'], 'P_equiv', out['P_equiv']['pass'],
          'P_speed', out['P_speed']['pass'])


if __name__ == '__main__':
    main()
