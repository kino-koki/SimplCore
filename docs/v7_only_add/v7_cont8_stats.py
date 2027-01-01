# -*- coding: utf-8 -*-
"""V7 继续·8 A 部分：生成 seed 扩展 + 配对 bootstrap CI（零训练）。

载入十四档已落盘的最终 step24000 权重，把生成 seeds 从 4 扩到 12，
重算 quality 并给出单档 CI 与关键对配对 CI。不改任何模型/判据/采样参数。
"""
from __future__ import annotations
import json, re, sys
import numpy as np

sys.path[:0] = ['/data/workspace', '/data/workspace/SimplCore-main']
import run_sandbox as RS
from v7_fix import FixedV7
from v7_add import V7Add
from v7_hash import V7Hash
from v7_cont4 import V7Combo, V7HashFreq
from v7_cont5 import V7LSH, V7NativeGate
from v7_cont6 import V7LocalRead, V7KnobTable
from v7_cont7 import V7Decoupled, V7TripleGain
from bpe_corpus import BPECorpus
import bpe_e2e as BE

ROOT = '/data/workspace'
SEEDS = (7, 11, 23, 41, 43, 47, 53, 59, 61, 67, 71, 73)
OLD_SEEDS = (7, 11, 23, 41)
NBOOT, BOOTSEED = 2000, 20261226
METRICS = ('corpus_3gram_overlap', 'corpus_bigram_overlap',
           'real_word_ratio', 'rep3', 'distinct1')
PAIRS = [('E', 'L'), ('E', 'K'), ('L', 'K'), ('G', 'H'),
         ('M', 'K'), ('M', 'H'), ('L', 'M')]

ARMS = [
    ('v7_style', 'v7_style.json', 'v7_style.npz'),
    ('A', 'v7_add_A.json', 'v7_add_A.npz'),
    ('B', 'v7_add_B.json', 'v7_add_B.npz'),
    ('C', 'v7_add_C.json', 'v7_add_C.npz'),
    ('D', 'v7_cont3_D.json', 'v7_cont3_D.npz'),
    ('E', 'v7_cont3_E.json', 'v7_cont3_E.npz'),
    ('F', 'v7_cont4_F.json', 'v7_cont4_F.npz'),
    ('G', 'v7_cont4_G.json', 'v7_cont4_G.npz'),
    ('H', 'v7_cont5_H.json', 'v7_cont5_H.npz'),
    ('I', 'v7_cont5_I.json', 'v7_cont5_I.npz'),
    ('J', 'v7_cont6_J.json', 'v7_cont6_J.npz'),
    ('K', 'v7_cont6_K.json', 'v7_cont6_K.npz'),
    ('L', 'v7_cont7_L.json', 'v7_cont7_L.npz'),
    ('M', 'v7_cont7_M.json', 'v7_cont7_M.npz'),
]


def make_model(arm, c):
    kw = dict(V=c.V, d=48, R=2, K=3, n_layers=2, rho=0.90, seed=11)
    if arm == 'v7_style': return FixedV7(**kw)
    if arm in 'ABC':
        cfg = json.load(open(f'{ROOT}/v7_add_{arm}.json'))['meta']['arm_config']
        return V7Add(**kw, **cfg)
    if arm == 'D': return V7Hash(**kw)
    if arm == 'E': return V7Add(**kw, add_poles=True, extra_K=4, pole_inject='x2')
    if arm == 'F': return V7Combo(**kw)
    if arm == 'G': return V7HashFreq(**kw)
    if arm == 'H': return V7LSH(**kw)
    if arm == 'I': return V7NativeGate(**kw)
    if arm == 'J': return V7LocalRead(**kw)
    if arm == 'K': return V7KnobTable(**kw)
    if arm == 'L': return V7Decoupled(**kw)
    if arm == 'M': return V7TripleGain(**kw)
    raise ValueError(arm)


def ci(vals, rng):
    a = np.asarray(vals, float)
    idx = rng.integers(0, len(a), size=(NBOOT, len(a)))
    means = a[idx].mean(axis=1)
    return dict(mean=float(a.mean()),
                ci95=[float(np.percentile(means, 2.5)),
                      float(np.percentile(means, 97.5))])


def paired_ci(x, y, rng):
    a, b = np.asarray(x, float), np.asarray(y, float)
    assert len(a) == len(b)
    idx = rng.integers(0, len(a), size=(NBOOT, len(a)))
    d = (a[idx] - b[idx]).mean(axis=1)
    return dict(delta=float(a.mean() - b.mean()),
                ci95=[float(np.percentile(d, 2.5)),
                      float(np.percentile(d, 97.5))],
                excludes_zero=bool(np.percentile(d, 2.5) > 0
                                   or np.percentile(d, 97.5) < 0))


def main():
    c = BPECorpus(BE.CORPUS, 1024)
    va = c.val
    text = open(BE.CORPUS, encoding='utf-8').read()[:240000]
    ws = re.findall(r"[A-Za-z']+", text.lower())
    cw = set(ws)
    bg = set(tuple(ws[i:i+2]) for i in range(len(ws)-1))
    tg = set(tuple(ws[i:i+3]) for i in range(len(ws)-2))
    prompt = va[:12].tolist()
    rng = np.random.default_rng(BOOTSEED)
    out = dict(protocol='V7 继续8 A：生成 seed 扩展 + 配对 bootstrap CI（零训练）',
               gen_seeds=list(SEEDS), n_boot=NBOOT, boot_seed=BOOTSEED,
               quality_order='RS.quality(text,cw,tg,bg)',
               prompt='val[:12]', n_new=160, temperature=0.9,
               top_k=12, rep_penalty=1.15,
               note='载入已落盘最终 step24000 权重；不改任何模型/判据/采样参数。'
                    '前 4 个 seed 读数须与既有 json 逐位一致（S3）。',
               arms={}, pairs={}, checks={})
    vals = {}
    for arm, jf, wf in ARMS:
        d = json.load(open(f'{ROOT}/{jf}'))
        m = make_model(arm, c)
        z = np.load(f'{ROOT}/{wf}')
        missing = [k for k in m.P if k not in z.files]
        assert not missing, (arm, missing)
        for k in m.P:
            m.P[k] = z[k].copy()
        # 与既有 4-seed 读数逐位一致性（S3）
        old = {g['seed']: (g.get('quality') or g.get('structure'))
               for g in d['generation']}
        s3 = True
        per = {}
        sd_txt = {}
        for sd in SEEDS:
            ids = m.generate(prompt, n_new=160, temperature=0.9, top_k=12,
                             rep_penalty=1.15, seed=sd)
            txt = c.decode(ids)
            q = RS.quality(txt, cw, tg, bg)
            per[str(sd)] = q
            if sd <= 73 and len(sd_txt) < 12:
                sd_txt[str(sd)] = txt[:200]
            if sd in OLD_SEEDS:
                o = old[sd]
                for k in METRICS:
                    if abs(float(q[k]) - float(o[k])) > 1e-9:
                        s3 = False
        vals[arm] = {k: [per[str(s)][k] for s in SEEDS] for k in METRICS}
        cis = {k: ci(vals[arm][k], rng) for k in METRICS}
        # 既有 4-seed 均值（E5_quality / S3_structure）
        old4 = {k: float(np.mean([per[str(s)][k] for s in OLD_SEEDS]))
                for k in METRICS}
        out['arms'][arm] = dict(source_json=jf, weights=wf,
                                s3_bitwise_old4=s3,
                                old4_mean=old4, ci=cis,
                                by_seed=per, text_head=sd_txt)
        print(f"{arm:<9} 3g={cis['corpus_3gram_overlap']['mean']:.4f} "
              f"CI={[round(x,4) for x in cis['corpus_3gram_overlap']['ci95']]} "
              f"big={cis['corpus_bigram_overlap']['mean']:.4f} "
              f"wr={cis['real_word_ratio']['mean']:.4f} S3={s3}", flush=True)
    for a, b in PAIRS:
        r = {}
        for k in ('corpus_3gram_overlap', 'corpus_bigram_overlap',
                  'real_word_ratio'):
            r[k] = paired_ci(vals[a][k], vals[b][k], rng)
        out['pairs'][f'{a}-{b}'] = r
        p = r['corpus_3gram_overlap']
        print(f"pair {a}-{b}: 3g Δ={p['delta']:+.4f} "
              f"CI={[round(x,4) for x in p['ci95']]} "
              f"可分={p['excludes_zero']}", flush=True)
    out['checks'] = dict(
        S3_all_bitwise=bool(all(v['s3_bitwise_old4'] for v in out['arms'].values())),
        n_arms=len(out['arms']), n_pairs=len(out['pairs']))
    json.dump(out, open(f'{ROOT}/v7_cont8_stats.json', 'w'),
              ensure_ascii=False, indent=2)
    print('written', f'{ROOT}/v7_cont8_stats.json', flush=True)


if __name__ == '__main__':
    main()
