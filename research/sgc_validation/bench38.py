"""
bench38.py —— 阶段三十八全采纳组合路径的独立干净进程墙钟台架。

延续阶段三十七的教训：性能读数一律在独立进程、交错 ABBA 下产生，
避免前序大计算造成的负载/分配器/缓存污染。

对照：
  numpy 臂  = C.iir_stepwise + LAB.local_conv + L11.fft_pole_bank
  全采纳臂  = F.iir_stepwise + F.local_conv   + L11.fft_pole_bank(不变)
  FFT 视图  = C.fft_forward vs F.kernel_recursive + numpy FFT

输出 results38_bench.json；不改任何算子，只测墙钟。
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import sgc_core as C
import sgc_fast as F
import run_lab as LAB
import run_lab11 as L11
import run_lab38 as R


def bench_pair(fa, fb, rounds=5):
    A, B = [], []
    fa(); fb()
    for _ in range(rounds):
        t = time.perf_counter(); fa(); A.append(time.perf_counter() - t)
        t = time.perf_counter(); fb(); B.append(time.perf_counter() - t)
        t = time.perf_counter(); fb(); B.append(time.perf_counter() - t)
        t = time.perf_counter(); fa(); A.append(time.perf_counter() - t)
    return {'numpy_median_s': float(np.median(A)),
            'full_fast_median_s': float(np.median(B)),
            'median_ratio': float(np.median(A) / np.median(B)),
            'min_ratio': float(min(A) / min(B))}


def main():
    rng = np.random.default_rng(0)
    rows = []
    for L, D in [(512, 8), (2048, 8), (4096, 32), (16384, 8), (65536, 8)]:
        rho, th = C.make_poles(64, 'layered_i2', L_ref=4096, seed=3)
        a = (rng.standard_normal((64, D)) / 8).astype(np.float32)
        x = rng.standard_normal((L, D)).astype(np.float32)
        q = np.arange(0, L, L11.QGAP, dtype=np.int64)
        feat = bench_pair(
            lambda: R.full_numpy_features(x, q, rho, th, a),
            lambda: R.full_fast_features(x, q, rho, th, a))
        fftv = bench_pair(
            lambda: C.fft_forward(x, rho, th, a),
            lambda: R.fft_forward_fast(x, rho, th, a))
        rows.append({'L': L, 'D': D,
                     'features_speedup': feat['median_ratio'],
                     'features_min_ratio': feat['min_ratio'],
                     'features_numpy_s': feat['numpy_median_s'],
                     'features_fast_s': feat['full_fast_median_s'],
                     'fft_view_speedup': fftv['median_ratio'],
                     'fft_view_min_ratio': fftv['min_ratio']})
    mins = {'features': min(r['features_speedup'] for r in rows),
            'fft_view': min(r['fft_view_speedup'] for r in rows)}
    meds = {'features': float(np.median([r['features_speedup'] for r in rows])),
            'fft_view': float(np.median([r['fft_view_speedup'] for r in rows]))}
    # 判据：全采纳不降（>=1.0x），至少部分档真有收益；不虚报倍数
    out = {'meta': '独立干净进程 + 交错 ABBA x5；wall clock，不改变任何算子',
           'protocol': 'ABBA x5，median ratio 主读数，min ratio 辅助',
           'rows': rows, 'mins': mins, 'medians': meds,
           'summary': {'mins': mins, 'medians': meds,
                       'max_features_speedup': max(r['features_speedup'] for r in rows)},
           'P69_perf': {'pass': mins['features'] >= 1.0
                               and meds['features'] >= 1.0
                               and meds['fft_view'] >= 1.0
                               and mins['fft_view'] >= 0.95,
                        'rule': '全采纳组合路径不降（>=1.0x），'
                                'FFT 视图 >=0.95x；如实登记稀释，不虚报',
                        'note': 'common_features 的 fft_pole_bank 主导项未 C++ 化，'
                                '端到端加速必然被稀释；这是能力的代价，不是缺陷'}}
    Path('results38_bench.json').write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    for r in rows:
        print('L=%-6d D=%-3d features %.2fx  fft_view %.2fx' %
              (r['L'], r['D'], r['features_speedup'], r['fft_view_speedup']))
    print('summary', out['summary'])


if __name__ == '__main__':
    main()
