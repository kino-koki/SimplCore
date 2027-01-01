# -*- coding: utf-8 -*-
"""汇总云端主干真训日志/落盘产物，给 3-seed 配对 bootstrap CI。"""
from __future__ import annotations
import glob, json, os, re
import numpy as np

ROOT = '/data/workspace'
REPO = '/data/workspace/push_repo'
SEEDS = (1337, 1234, 1235)
NBOOT, BOOTSEED = 2000, 20261226


def logfile(tag):
    return {'cloud_demo': 'cloud_train_base.log',
            'cloud_main': 'cloud_train_main.log',
            'cloud_base_s1234': 'cloud_base_s1234.log',
            'cloud_main_s1234': 'cloud_main_s1234.log',
            'cloud_base_s1235': 'cloud_base_s1235.log',
            'cloud_main_s1235': 'cloud_main_s1235.log',
            'cloud_main_full': 'cloud_main_full.log'}[tag]


def parse(tag):
    p = f'{ROOT}/{logfile(tag)}'
    if not os.path.exists(p): return None
    txt = open(p, encoding='utf-8', errors='replace').read()
    done = re.findall(r'\[train\] DONE (\{.*\})', txt)
    if not done: return None
    d = json.loads(done[-1])
    ev = [json.loads(x) for x in re.findall(r'\[eval\] (\{.*\})', txt)]
    steps = [json.loads(x) for x in re.findall(r'\[train\] (\{"step".*\})', txt)]
    cfg = re.search(r'\[train\] params=(\d+)  config=(\{.*\})', txt)
    return dict(tag=tag, best_val_loss=float(d['best_val_loss']),
                val_ppl=float(np.exp(float(d['best_val_loss']))),
                wall_s=float(d['wall_s']), params=int(d['params']),
                tokens=int(d['tokens']), steps=int(d['steps']),
                final_train_loss=float(steps[-1]['loss']),
                first_val_loss=float(ev[0]['val_loss']) if ev else None,
                last_val_loss=float(ev[-1]['val_loss']) if ev else None,
                tokens_per_s=float(d['tokens']/d['wall_s']),
                n_eval=len(ev),
                config_snapshot=cfg.group(2) if cfg else None)


def paired_ci(x, y, rng):
    a, b = np.asarray(x, float), np.asarray(y, float)
    idx = rng.integers(0, len(a), size=(NBOOT, len(a)))
    ds = (a[idx]-b[idx]).mean(axis=1)
    return dict(delta=float(a.mean()-b.mean()),
                ci95=[float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))],
                excludes_zero=bool(np.percentile(ds, 2.5) > 0
                                   or np.percentile(ds, 97.5) < 0),
                per_seed_delta=[round(float(v), 6) for v in (a-b)])


def main():
    rng = np.random.default_rng(BOOTSEED)
    tags = ['cloud_demo', 'cloud_main', 'cloud_base_s1234', 'cloud_main_s1234',
            'cloud_base_s1235', 'cloud_main_s1235', 'cloud_main_full']
    runs = {t: parse(t) for t in tags}
    base = [runs['cloud_demo'], runs['cloud_base_s1234'], runs['cloud_base_s1235']]
    main_ = [runs['cloud_main'], runs['cloud_main_s1234'], runs['cloud_main_s1235']]
    out = dict(protocol='云端最新主干版本（HEAD 6f30157）真训：3-seed 配对复核',
               head='6f30157', config='configs/ci/tiny.yaml（测试夹具，禁止质量宣称）',
               torch='2.9.1+cu128 / cuda_available=False',
               seeds=list(SEEDS), n_boot=NBOOT, boot_seed=BOOTSEED,
               runs={k: v for k, v in runs.items() if v},
               paired={}, verdict={})
    if all(base) and all(main_):
        for m in ('best_val_loss', 'val_ppl', 'final_train_loss', 'wall_s', 'tokens_per_s'):
            out['paired'][m] = paired_ci([x[m] for x in main_],
                                         [x[m] for x in base], rng)
        out['verdict'] = dict(
            switch_effective=bool(runs['cloud_main']['params'] > runs['cloud_demo']['params']),
            wall_ratio=float(np.mean([x['wall_s'] for x in main_])
                             / np.mean([x['wall_s'] for x in base])),
            tokpers_ratio=float(np.mean([x['tokens_per_s'] for x in base])
                                / np.mean([x['tokens_per_s'] for x in main_])),
            val_loss_ci_excludes_zero=out['paired']['best_val_loss']['excludes_zero'],
            all_seeds_done=True)
    json.dump(out, open(f'{ROOT}/cloud_train_results.json', 'w'),
              ensure_ascii=False, indent=2)
    for t, v in out['runs'].items():
        print(f"{t:<20} val={v['best_val_loss']:.4f} ppl={v['val_ppl']:.2f} "
              f"train={v['final_train_loss']:.4f} wall={v['wall_s']:.1f}s "
              f"tok/s={v['tokens_per_s']:.0f} params={v['params']}")
    print('paired', json.dumps(out['paired'], ensure_ascii=False))
    print('verdict', json.dumps(out['verdict'], ensure_ascii=False))


if __name__ == '__main__':
    main()
