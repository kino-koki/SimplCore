#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""收口后诊断：量化「判别输入不同族 ⇒ 类间误放行增多」（纯测量、零风险）。

不是第五轮架构迭代：不开新臂、不改算子/判据，只读复用 `longctx_sgc_bench`
与 `final_port_probe` 的实现。口径产物前固定在 `GAP_DIAGNOSIS_PREREG.md`，
由 `gap_diagnosis_check.py` 复算判定。

    python3 gap_diagnosis.py --out GAP_DIAGNOSIS_RESULTS.json
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


B = _load('longctx_bench', ROOT / 'scripts' / 'longctx_sgc_bench.py')
FP = _load('final_port_probe', str(HERE / 'final_port_probe.py'))

SEEDS = [1, 2, 3]
N = 32            # 产物前修订：合成任务可达不同 token 数实测 42（见 PREREG 代次说明）
BOUND = 0.5


def unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def token_pool(sd):
    """与召回台同源：3 条 make_task(L=256, pairs=4) 的不同 token id，前 N 个。"""
    rng = np.random.default_rng(9000 + sd)
    seqs = [B.make_task(rng, 256, 4)[0] for _ in range(3)]
    return sorted({int(t) for s in seqs for t in s})[:N]


def measure(sd):
    codec = B.Codec(1000 + sd)
    arm = FP.make_longctx('occupied', 'cosine')
    ids = token_pool(sd)
    if len(ids) < N:
        raise RuntimeError(f'seed {sd}: token pool {len(ids)} < {N}')
    X = np.stack([codec.E[i] for i in ids])
    tags, dirs, ports = [], [], []
    static_shares, cos_dir_tag, cos_port_tag = [], [], []
    for x in X:
        tag = codec.codes(x)[1].astype(np.float64)
        direction = FP.gelu(x @ arm.W1) @ arm.W2
        direction = unit(direction).astype(np.float64)
        gv = 1.0 / (1.0 + np.exp(-((x @ arm.Wg1) @ arm.Wg2)))
        gv = gv.astype(np.float64)
        qbar = arm.qbar.astype(np.float64)
        static = qbar * gv
        raw = direction * gv + static
        port = unit(raw)
        tags.append(unit(tag))
        dirs.append(direction)
        ports.append(port)
        static_shares.append(float(np.linalg.norm(static) /
                                   max(np.linalg.norm(raw), 1e-9)))
        cos_dir_tag.append(float(direction @ unit(tag)))
        cos_port_tag.append(float(port @ unit(tag)))
    T, P = np.stack(tags), np.stack(ports)
    iu = np.triu_indices(N, k=1)
    ct, cp = (T @ T.T)[iu], (P @ P.T)[iu]
    return dict(seed=sd, n_tokens=N, n_pairs=int(len(ct)),
                fa_tag=round(float((ct > BOUND).mean()), 6),
                fa_port=round(float((cp > BOUND).mean()), 6),
                gap_tag=round(float(1.0 - np.quantile(ct, 0.9)), 6),
                gap_port=round(float(1.0 - np.quantile(cp, 0.9)), 6),
                cos_dir_tag=round(float(np.mean(cos_dir_tag)), 6),
                cos_port_tag=round(float(np.mean(cos_port_tag)), 6),
                static_share=round(float(np.mean(static_shares)), 6),
                mean_cos_tag=round(float(ct.mean()), 6),
                mean_cos_port=round(float(cp.mean()), 6),
                q90_cos_tag=round(float(np.quantile(ct, 0.9)), 6),
                q90_cos_port=round(float(np.quantile(cp, 0.9)), 6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(HERE / 'GAP_DIAGNOSIS_RESULTS.json'))
    a = ap.parse_args()
    rows = []
    for sd in SEEDS:
        r = measure(sd)
        rows.append(r)
        print(f"seed={sd} fa_tag={r['fa_tag']:.4f} fa_port={r['fa_port']:.4f} "
              f"gap={r['gap_tag']:.4f}/{r['gap_port']:.4f} "
              f"cos_dir_tag={r['cos_dir_tag']:+.4f} "
              f"static={r['static_share']:.4f}", flush=True)
    keys = ('fa_tag', 'fa_port', 'gap_tag', 'gap_port', 'cos_dir_tag',
            'cos_port_tag', 'static_share', 'mean_cos_tag', 'mean_cos_port',
            'q90_cos_tag', 'q90_cos_port')
    summary = {k: round(float(np.mean([r[k] for r in rows])), 6) for k in keys}
    out = dict(
        generated_by='experiments/depth_bus_open_sgc/gap_diagnosis.py',
        created=time.strftime('%Y-%m-%d %H:%M:%S'),
        prereg='GAP_DIAGNOSIS_PREREG.md',
        prereg_sha256=hashlib.sha256(
            (HERE / 'GAP_DIAGNOSIS_PREREG.md').read_bytes()).hexdigest(),
        meta=dict(seeds=SEEDS, n_tokens=N, n_pairs_per_seed=N * (N - 1) // 2,
                  bound=BOUND, kappa=FP.KAPPA, rng_tokens='9000+seed',
                  codec='B.Codec(1000+seed)', token_source='B.make_task(256, 4) x3',
                  arm='FinalPortArm(occupied, cosine)，只读复用',
                  note='纯测量；类内 cos 恒 1（tag/port 均为 x 的确定性函数）'),
        summary=summary, per_seed=rows,
        boundaries=['不是第五轮架构迭代：不开新臂、不改判据/算子/CLAIMS.md',
                    '纯测量、只读复用 longctx_sgc_bench 与 final_port_probe',
                    '无 torch；冻结混合器 + 闭式 ridge 机制对照口径',
                    '2 vCPU 无 GPU；合成召回任务 token 池，不外推真实语料/规模化真训',
                    '与四轮迭代及既有各台并列登记、不冲抵；§9 不撤销；main 不动'])
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                           encoding='utf-8')
    print('=== SUMMARY ===', json.dumps(summary, ensure_ascii=False), flush=True)
    print('written', a.out, flush=True)


if __name__ == '__main__':
    main()
