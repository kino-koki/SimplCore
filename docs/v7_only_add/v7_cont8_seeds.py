# -*- coding: utf-8 -*-
"""V7 继续·8 B 部分：3-seed 训练复核（6000 步复核档，明确不冲抵 24000 正式档）。

只复核 L / M 两档的增益学习方向，seeds=(11,12,13)。
契约除 steps 与 seed 外逐项一致；评估 seed 固定 11（不混入评估噪声）。
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
import numpy as np

sys.path[:0] = ['/data/workspace', '/data/workspace/SimplCore-main']
import run_sandbox as RS
from v7_cont7 import V7Decoupled, V7TripleGain
from bpe_corpus import BPECorpus, encode
import bpe_e2e as BE
from v7_add_run import build_style_corpus

ROOT = '/data/workspace'
STEPS, B, L = 6000, 4, 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=['L', 'M'], required=True)
    ap.add_argument('--seed', type=int, choices=[11, 12, 13], required=True)
    a = ap.parse_args()
    c = BPECorpus(BE.CORPUS, 1024)
    va = c.val
    merged, cstat = build_style_corpus(c)
    assert cstat['sha'] == '21ad1ad6d6ebdf46', cstat['sha']
    tr = encode(merged, c.merges, c.tok2id)
    kw = dict(V=c.V, d=48, R=2, K=3, n_layers=2, rho=0.90, seed=a.seed)
    m = V7Decoupled(**kw) if a.arm == 'L' else V7TripleGain(**kw)

    out = dict(protocol='V7 继续8 B：3-seed 训练复核（6000 步复核档，不冲抵正式档）',
               arm=a.arm, train_seed=a.seed, steps=STEPS, B=B, L=L,
               corpus=cstat['sha'], V=int(c.V), d=48, R=2, K=3,
               n_layers=2, rho=0.90, lr=3e-3,
               token_budget=STEPS*B*L,
               note='模型初始化 seed = 训练 seed；训练 rng = seed+991；'
                    '评估 RS.bpc(m,va,B,L,11) 固定 seed=11。'
                    '6000 步为统计复核档位，任何质量数字不得替换 24000 步正式档。',
               curve=[], gains={})
    rng = np.random.default_rng(a.seed + 991)
    state = m.new_optimizer()
    def batches(arr, r):
        ix = r.integers(0, len(arr)-L-1, size=B)
        X = np.stack([arr[i:i+L+1] for i in ix])
        return X[:, :-1], X[:, 1:]
    p0 = RS.bpc(m, va, B, L, 11)
    t0 = time.perf_counter()
    for step in range(1, STEPS+1):
        x, y = batches(tr, rng)
        loss, gg = m.loss_and_grad(x, y)
        m.adam_step(gg, state, step, lr=3e-3)
        if step % 3000 == 0 or step == 1:
            vb = RS.bpc(m, va, B, L, 11)
            out['curve'].append(dict(step=step,
                train_bpt=float(loss/math.log(2)), val_bpt=float(vb)))
            print(f'  [{a.arm}/{a.seed}] step {step:5d} '
                  f'train {out["curve"][-1]["train_bpt"]:.4f} '
                  f'val {vb:.4f} t={time.perf_counter()-t0:.0f}s', flush=True)
    p1 = RS.bpc(m, va, B, L, 11)
    gains = {k: float(m.P[k]) for k in m.P
             if k.endswith(('h_g', 'h_c', 'h_p'))}
    out['gains'] = gains
    out['val_bpt_start'] = float(p0)
    out['val_bpt_6000'] = float(p1)
    fn = f'{ROOT}/v7_cont8_seed_{a.arm}_{a.seed}.json'
    json.dump(out, open(fn, 'w'), ensure_ascii=False, indent=2)
    np.savez_compressed(f'{ROOT}/v7_cont8_seed_{a.arm}_{a.seed}.npz', **m.P)
    print(f'[{a.arm}/{a.seed}] bpt {p0:.4f}->{p1:.4f} gains {gains}', flush=True)
    print('written', fn, flush=True)


if __name__ == '__main__':
    main()
