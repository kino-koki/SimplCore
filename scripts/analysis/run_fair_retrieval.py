#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""公平重测启动器：调用仓库已有协议 + 产出配对 CI。需要 torch（本机/GPU 跑）。

用法（在仓库根目录）：
  python -m simplcore.core.eval.axis_probe --task mqar_g4 --seeds 0,1,2,3,4 \
      --arms sgc,sgc-bind,ts --steps 3000 --batch 8 --n_eval 512 --out mqar_fair.json
  python scripts/run_fair_retrieval.py mqar_fair.json
"""
import json, sys, random

def paired_ci(a, b, n=4000, seed=20261206):
    assert len(a)==len(b) and len(a)>0
    r=random.Random(seed); ds=[]
    for _ in range(n):
        idx=[r.randrange(len(a)) for _ in range(len(a))]
        ds.append(sum(a[i]-b[i] for i in idx)/len(idx))
    ds.sort()
    return {'delta':sum(a[i]-b[i] for i in range(len(a)))/len(a),
            'ci95':[ds[int(.025*n)],ds[int(.975*n)]],
            'p_le_0':sum(1 for x in ds if x<=0)/n}

def main(path):
    d=json.load(open(path))
    # 期望结构：{seed: {"sgc-bind":acc, "ts":acc, "sgc":acc, "params":{...}}}
    seeds=sorted(d.keys(), key=lambda x:int(x))
    out={}
    for arm in ['sgc-bind','sgc']:
        a=[d[s][arm] for s in seeds]; b=[d[s]['ts'] for s in seeds]
        out[f'{arm}_vs_ts']=paired_ci(a,b)
    print(json.dumps(out,indent=1))
    print('\n判定纪律：CI 下界 > 0 才写「显著优于」；'
          '跨 0 写「噪声内」；禁止用单 seed 或 50 条 needle 下结论。')

if __name__=='__main__':
    main(sys.argv[1] if len(sys.argv)>1 else 'mqar_fair.json')
