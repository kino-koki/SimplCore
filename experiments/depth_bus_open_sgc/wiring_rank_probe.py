#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P0 诊断：Loom 式布线秩探针（纯 numpy 纯测量，不改算子）。

复刻 `simplcore/core/arch/sgc.py:801-810` 的 gate_cache 门语义
（`gate = sigmoid(gate_proj(h))`，(...,M) 逐基 sigmoid 门），在纯 numpy
对照台逐层逐 token 收集调制矩阵 G_l ∈ R^{T×M}，做 SVD 看有效秩；
再加「跨 token port 余弦距离」「非平凡门控占比」两条。
测量口径产物前固定在 `WIRING_RANK_PREREG.md`，由 `wiring_rank_check.py` 复算。

    python3 wiring_rank_probe.py --out WIRING_RANK_RESULTS.json
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_s = importlib.util.spec_from_file_location(
    'pb', str(HERE.parent / 'purity_budget' / 'purity_budget_bench.py'))
PB = importlib.util.module_from_spec(_s)
_s.loader.exec_module(PB)
B = PB.B

D, M, NL = PB.D, PB.M, PB.NL       # 32 / 8 / 4
LS = [128, 256, 512]
SEEDS = [1, 2, 3]
RNG_GATE = PB.RNG_SEED + 2
GATE_DEV = 0.1                     # 非平凡门控阈值 |g-0.5| > 0.1
THR = 0.01                        # thr_rank 的 σ_i/σ_1 阈值
ENERGY = 0.9                      # r90 的能量阈值


def gate_projections():
    """每层一组冻结正交行组，替代 gate_proj 权重（与 codec.Wgate 同族）。"""
    rng = np.random.default_rng(RNG_GATE)
    return [B.ortho(rng, M, D) for _ in range(NL)]


def measure(G):
    """对一个调制矩阵 G ∈ R^{T×M} 做三条测量，全部返回原生 float。"""
    s = np.linalg.svd(G, compute_uv=False)
    p = s ** 2 / max(float((s ** 2).sum()), 1e-30)
    c = np.cumsum(p)
    r90 = int(np.searchsorted(c, ENERGY) + 1)
    ent = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    entropy_rank = float(np.exp(ent))
    thr_rank = int((s / max(s[0], 1e-30) > THR).sum())
    # 跨 token port 余弦距离（上三角均值，排除自身）
    Gn = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-12)
    cos = Gn @ Gn.T
    iu = np.triu_indices(len(G), k=1)
    port_dist = float((1.0 - cos[iu]).mean())
    # 非平凡门控占比 + 伯努利熵 / ln2
    nontrivial = float((np.abs(G - 0.5) > GATE_DEV).mean())
    g = np.clip(G, 1e-6, 1 - 1e-6)
    be = float((-(g * np.log(g) + (1 - g) * np.log(1 - g))).mean())
    return dict(r90=r90, entropy_rank=round(entropy_rank, 4),
                thr_rank=thr_rank, port_cosine_distance=round(port_dist, 6),
                nontrivial_gate_fraction=round(nontrivial, 6),
                bernoulli_entropy_over_ln2=round(be / math.log(2.0), 6),
                singular_values=[round(float(x), 6) for x in s],
                normalized_energy=[round(float(x), 6) for x in p])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(HERE / 'WIRING_RANK_RESULTS.json'))
    a = ap.parse_args()
    ids = PB.corpus_ids()
    W = gate_projections()
    samples = []
    for L in LS:
        for sd in SEEDS:
            rng = np.random.default_rng(sd * 104729 + 777)
            pool = ids[rng.integers(0, len(ids) - L - 1, size=L + 1)]
            w = pool[:L]
            codec = B.Codec(1000 + sd)
            X = np.stack([codec.E[int(t)] for t in w])      # (T, D)
            for l in range(NL):
                # 主口径：逐层冻结 gate_proj 同族投影（gate_cache 门语义）
                G = 1.0 / (1.0 + np.exp(-(X @ W[l].T)))      # (T, M)
                m = measure(G)
                samples.append(dict(source='gate_proj_family', L=L, seed=sd,
                                   layer=l, T=int(L), M=int(M), **m))
                # 稳健性对照列：codec.Wgate（MambaArm / selective 同一投影）
                G2 = 1.0 / (1.0 + np.exp(-(X @ codec.Wgate.T)))
                m2 = measure(G2)
                samples.append(dict(source='codec_Wgate_control', L=L, seed=sd,
                                   layer='shared', T=int(L), M=int(M), **m2))
            print(f'L={L} seed={sd} r90=' +
                  ','.join(str(samples[-2 * NL + 2 * l]['r90']) for l in range(NL)),
                  flush=True)

    main_samples = [s for s in samples if s['source'] == 'gate_proj_family']
    ctrl = [s for s in samples if s['source'] == 'codec_Wgate_control']
    def mean(key, arr):
        return round(float(np.mean([s[key] for s in arr])), 6)
    summary = dict(
        n_main_samples=len(main_samples), n_control_samples=len(ctrl),
        mean_r90_main=mean('r90', main_samples),
        mean_entropy_rank_main=mean('entropy_rank', main_samples),
        mean_thr_rank_main=mean('thr_rank', main_samples),
        mean_port_cosine_distance_main=mean('port_cosine_distance', main_samples),
        mean_nontrivial_gate_fraction_main=mean('nontrivial_gate_fraction', main_samples),
        mean_bernoulli_entropy_over_ln2_main=mean('bernoulli_entropy_over_ln2', main_samples),
        mean_r90_control=mean('r90', ctrl),
        mean_port_cosine_distance_control=mean('port_cosine_distance', ctrl),
        mean_nontrivial_gate_fraction_control=mean('nontrivial_gate_fraction', ctrl),
        trigger_condition='mean_r90_main < 2',
        trigger_fired=bool(np.mean([s['r90'] for s in main_samples]) < 2))
    out = dict(
        generated_by='experiments/depth_bus_open_sgc/wiring_rank_probe.py',
        created=time.strftime('%Y-%m-%d %H:%M:%S'),
        prereg='WIRING_RANK_PREREG.md',
        prereg_sha256=hashlib.sha256(
            (HERE / 'WIRING_RANK_PREREG.md').read_bytes()).hexdigest(),
        meta=dict(D=D, M=M, NL=NL, Ls=LS, seeds=SEEDS,
                  gate_threshold=GATE_DEV, thr_rank_ratio=THR,
                  r90_energy=ENERGY, rng_gate=RNG_GATE,
                  corpus=PB.CORPUS.name,
                  note='gate_cache 门语义的 numpy 逐位同构复刻；纯测量，非梯度真训'),
        summary=summary, samples=samples,
        boundaries=['纯测量，不改算子/判据/主干/EXPECTED_GATES/.gitignore',
                    '无 torch：GateCache 类未实例化，按 sgc.py 门公式逐位同构复刻',
                    'G_l 有效秩是门向量张成空间维数的可测代理，不等价 Loom 定理 2.4',
                    '2 vCPU 无 GPU；与既有各台并列登记、不冲抵；§9 不撤销'])
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                           encoding='utf-8')
    print('=== SUMMARY ===', json.dumps(summary, ensure_ascii=False), flush=True)
    print('written', a.out, flush=True)


if __name__ == '__main__':
    main()
