# -*- coding: utf-8 -*-
"""极长长度外推与效率渐近补测（只读复用真实语料台，不改主结果口径）。

跑 256→8192 的独立补测档；主结果 `real_corpus_results.json` 与
`docs/REAL_CORPUS_LONGCONTEXT_REPORT.md` 的 648 窗口径不因此改写。
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import real_corpus_sgc_bench as R

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/LONGCONTEXT_EXTRAP_PROBE.json')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--train-L', type=int, default=256)
    ap.add_argument('--eval-L', type=int, default=8192)
    ap.add_argument('--blend', type=float, default=0.1)
    ap.add_argument('--local-k', type=int, default=4)
    ap.add_argument('--local-gain', type=float, default=4.0)
    ap.add_argument('--pole-gain', type=float, default=24.0)
    a = ap.parse_args()
    R.BLEND, R.LOCAL_K, R.LOCAL_GAIN, R.POLE_GAIN = a.blend, a.local_k, a.local_gain, a.pole_gain
    corpus = R.Corpus('corpus.txt', 96)
    lam, n_train, n_eval = 1e-2, 36, 24
    out = {'meta': {'protocol': '独立补测，不改写主结果口径', 'train_L': a.train_L,
                    'eval_L': a.eval_L, 'seeds': a.seeds, 'n_train': n_train,
                    'n_eval': n_eval, 'blend': a.blend, 'local_k': a.local_k,
                    'local_gain': a.local_gain, 'pole_gain': a.pole_gain,
                    'corpus_sha': corpus.sha}, 'res': {}}
    for arm in R.ARMS:
        cells = []
        for sd in range(a.seeds):
            c = R.B.Codec(3000 + sd)
            c.E = R.B.unitvec(np.random.default_rng(9000 + sd), corpus.V, R.B.D)
            attn = R.RopeAttn(R.B.D, R.B.M)
            cells.append(R.run_cell(c, arm, attn, corpus, a.train_L,
                                    n_train, n_eval, sd, lam, L_eval=a.eval_L))
        pw = [x for cc in cells for x in cc['per_window']]
        out['res'][arm] = {
            'bpc': round(float(np.mean([cc['bpc'] for cc in cells])), 4),
            'bpc_seeds': [cc['bpc'] for cc in cells],
            'us_per_token': round(float(np.mean([cc['us_per_token'] for cc in cells])), 2),
            'state_bytes': cells[0]['state_bytes'],
            'per_window': pw}
        print(f'{arm:12s} bpc={out["res"][arm]["bpc"]:.4f} '
              f'us/tok={out["res"][arm]["us_per_token"]:.1f} '
              f'state={out["res"][arm]["state_bytes"]}', flush=True)
    ref = np.array(out['res']['rope-attn']['per_window'])
    mb = np.array(out['res']['mamba']['per_window'])
    for arm in R.ARMS[1:]:
        d = np.array(out['res'][arm]['per_window']) - ref
        dm = np.array(out['res'][arm]['per_window']) - mb
        lo, hi = R.boot_ci(list(d))
        lo2, hi2 = R.boot_ci(list(dm))
        out['res'][arm].update({'diff_vs_attn': round(float(d.mean()), 4),
                                'ci95_vs_attn': [float(round(lo, 4)), float(round(hi, 4))],
                                'win_windows': int((d < 0).sum()),
                                'diff_vs_mamba': round(float(dm.mean()), 4),
                                'ci95_vs_mamba': [float(round(lo2, 4)), float(round(hi2, 4))],
                                'win_vs_mamba': int((dm < 0).sum()),
                                'n_windows': int(len(d))})
    k = 'sgc-h-long'
    print(f'=== {k}: vs attn {out["res"][k]["diff_vs_attn"]:+.4f} '
          f'[{out["res"][k]["ci95_vs_attn"]}] win {out["res"][k]["win_windows"]}/{out["res"][k]["n_windows"]}; '
          f'vs mamba {out["res"][k]["diff_vs_mamba"]:+.4f} '
          f'[{out["res"][k]["ci95_vs_mamba"]}] win {out["res"][k]["win_vs_mamba"]}/{out["res"][k]["n_windows"]}', flush=True)
    with open(a.out, 'w') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print('written', a.out)

if __name__ == '__main__':
    main()
