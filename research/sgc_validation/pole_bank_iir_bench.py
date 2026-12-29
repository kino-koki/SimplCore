"""
pole_bank_iir_bench.py —— POLE_BANK IIR 视图的独立干净进程墙钟台架。

沿用阶段三十七/三十八/三十九的协议：性能读数一律在独立进程、
交错 ABBA 下产生，避免前序大计算的负载/分配器/缓存污染。

对照：fft_pole_bank (4x rfft/irfft) vs pole_bank_iir (O(1) IIR 递推)
输出 results_pole_bank_iir.json；不改任何算子，只测墙钟与对偶差。
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import run_lab as LAB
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
    return {'fft_median_s': float(np.median(A)),
            'iir_median_s': float(np.median(B)),
            'median_speedup': float(np.median(A) / np.median(B)),
            'min_speedup': float(min(A) / min(B))}


def main():
    rng = np.random.default_rng(0)
    rows = []
    for L, D in [(512, 8), (4096, 32), (16384, 8), (65536, 8),
                 (131072, 8), (262144, 8)]:
        x = rng.standard_normal((L, D)).astype(np.float32)
        b = bench_pair(lambda: L11.fft_pole_bank(x),
                       lambda: F.pole_bank_iir(x, LAB.PB))
        f = L11.fft_pole_bank(x); i = F.pole_bank_iir(x, LAB.PB)
        d = float(np.abs(f.astype(np.float64) - i.astype(np.float64)).max())
        rows.append({'L': L, 'D': D, **b,
                     'duality_diff': d, 'duality_ok': d < 4e-5})
    sp = [r['median_speedup'] for r in rows]
    out = {'meta': '独立干净进程 + 交错 ABBA x5；wall clock，不改变任何算子',
           'protocol': 'ABBA x5，median ratio 主读数，min ratio 辅助',
           'rows': rows,
           'summary': {'min_speedup': min(sp), 'median_speedup': float(np.median(sp)),
                       'max_speedup': max(sp),
                       'duality_max': max(r['duality_diff'] for r in rows)},
           'P87': {'pass': min(sp) >= 2.0 and float(np.median(sp)) >= 10.0
                           and all(r['duality_ok'] for r in rows)
                           and len(rows) == 6,
                   'rule': '全档 >=2x，中位 >=10x，对偶差 <4e-5；'
                           '如实登记稀释与反例'},
           'note': '加速来自省掉 4 次 rfft + 4 次 irfft 与 (2L,D) complex128 '
                   '大临时；渐近复杂度 O(L·P·D) 不变，只降常数与内存。'
                   'D=32 档加速较低如实登记；不拿单档倍数冒充端到端倍数'}
    Path('results_pole_bank_iir.json').write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    for r in rows:
        print('L=%-7d D=%-3d %.2fx (min %.2fx) duality %.2e' %
              (r['L'], r['D'], r['median_speedup'], r['min_speedup'],
               r['duality_diff']))
    print('summary', out['summary'], 'P87', out['P87']['pass'])


if __name__ == '__main__':
    main()
