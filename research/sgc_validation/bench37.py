"""
bench37.py —— 阶段三十七性能测量的独立干净进程台架。

背景（新发现的问题）：完整 run_lab37.py 里 E180 紧跟 E178 的大量计算，
共享 CPU 负载 / 分配器状态 / 缓存污染使同一配置测出 0.83x；
单独在干净进程里测则是 1.85~2.53x。为避免「测量被前序负载污染」，
性能读数一律由本脚本在独立进程、交错 ABBA 协议下产生。

输出：results37_bench.json（由 run_lab37.py:E180 读取）
不改任何算子，只测墙钟。
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import sgc_core as C
import sgc_fast as F
import run_lab as LAB
import run_lab11 as L11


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
            'median_ratio': float(np.median(A) / np.median(B)),
            'min_ratio': float(min(A) / min(B))}


def fft_analytic_fast(x, rho, th, a):
    x = np.asarray(x, dtype=np.float32)
    L = x.shape[0]
    k = F.kernel_analytic(rho, th, a, L)
    n = 2 * L
    X = np.fft.rfft(x, n=n, axis=0)
    K = np.fft.rfft(k, n=n, axis=0)
    return np.fft.irfft(X * K, n=n, axis=0)[:L].astype(np.float32)


def common_features_fast(x, q):
    return {'pb': L11.fft_pole_bank(x)[q],
            'loc': F.local_conv(x)[q],
            'inst': x[q]}


def main():
    rng = np.random.default_rng(0)
    rows = []
    for L, D in [(2048, 32), (8192, 32), (32768, 8), (32768, 32)]:
        rho, th = C.make_poles(64, 'layered_i2', L_ref=4096, seed=3)
        a = (rng.standard_normal((64, D)) / np.sqrt(64)).astype(np.float32)
        x = rng.standard_normal((L, D)).astype(np.float32)
        q = np.arange(0, L, L11.QGAP, dtype=np.int64)
        pk = bench_pair(lambda: C.kernel(rho, th, a, L),
                        lambda: F.kernel_analytic(rho, th, a, L))
        pl = bench_pair(lambda: LAB.local_conv(x), lambda: F.local_conv(x))
        pf = bench_pair(lambda: C.fft_forward(x, rho, th, a,
                                              kernel_mode='analytic'),
                        lambda: fft_analytic_fast(x, rho, th, a))
        pc = bench_pair(lambda: L11.common_features(x, q),
                        lambda: common_features_fast(x, q))
        rows.append({'L': L, 'D': D,
                     'kernel_speedup': pk['median_ratio'],
                     'local_conv_speedup': pl['median_ratio'],
                     'analytic_fft_path_speedup': pf['median_ratio'],
                     'common_features_speedup': pc['median_ratio'],
                     'min_ratio_checks': {'kernel': pk['min_ratio'],
                                          'local_conv': pl['min_ratio'],
                                          'analytic_fft': pf['min_ratio'],
                                          'common_features': pc['min_ratio']},
                     'absolute_s': {'kernel_numpy': pk['numpy_median_s'],
                                    'kernel_cpp': pk['cpp_median_s'],
                                    'loc_numpy': pl['numpy_median_s'],
                                    'loc_cpp': pl['cpp_median_s']}})
    out = {'meta': '独立干净进程 + 交错 ABBA；wall clock，不改变任何算子',
           'protocol': 'ABBA x5 rounds，median ratio 为主读数，min ratio 辅助',
           'rows': rows}
    Path('results37_bench.json').write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    for r in rows:
        print('L=%-6d D=%-3d kernel %.2fx loc %.2fx fft %.2fx cf %.2fx' %
              (r['L'], r['D'], r['kernel_speedup'], r['local_conv_speedup'],
               r['analytic_fft_path_speedup'], r['common_features_speedup']))


if __name__ == '__main__':
    main()
