# -*- coding: utf-8 -*-
"""v9c: 纯净线(alpha=0, 无位置偏置) 网格; 1 seed 快筛 -> TOP 进 3-seed 严格验证。"""
import importlib.util, json, numpy as np, os, time, itertools
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sp=importlib.util.spec_from_file_location('m','complete_beyond_v9.py')
m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
tr,te,V,_=m.load_corpus()
cfg=dict(D=32,V=V,L=48,Vc=64,M=64,n_eval=140,n_eval_ood=90,
         ood_L=(96,192,384),train=tr,test=te)

def one(o,sd,steps,attn_scale=1.0):
    a,b=m.build_pair(cfg,o,sd)
    m.train_arm(a,tr,48,steps,1000+sd,o['lr'],o['curriculum'])
    m.train_arm(b,tr,48,int(steps*attn_scale),2000+sd,o['lr'],o['curriculum'])
    r=m.measure(cfg,a,b,sd,cfg['n_eval'],cfg['n_eval_ood'],cfg['ood_L'])
    return dict(**r,axes=m.axes_ok(r))

print('=== grid (1 seed, 1600 steps, alpha=0, curriculum both arms) ===',flush=True)
grid=[]
for layers,lr,beta,Hmult in itertools.product((4,6),(2e-3,3e-3),(1.0,0.5),(2,4)):
    o=dict(layers=layers,M=64,alpha=0.0,beta=beta,Hmult=Hmult,lr=lr,
           curriculum=(48,96,192),name=f'L{layers}_lr{lr}_b{beta}_H{Hmult}')
    r=one(o,11,1600)
    grid.append(dict(**o,**r))
    print(f"  {o['name']:28s} A1 {r['A1']:+.4f} A2min {r['A2min']:+.4f} A3 {r['A3']:+.4f} 3轴={r['axes']}",flush=True)
# 排序: 先三轴全过, 再 A2min 最小(裕度最大), 再 A1
grid.sort(key=lambda r:(not r['axes'], r['A2min'], r['A1']))
print('  TOP3:',[(r['name'],r['A1'],r['A2min'],r['A3']) for r in grid[:3]],flush=True)

top=grid[:2]
print('=== TOP2 x 3 seeds x 3000 steps (per-seed strict) ===',flush=True)
strict=[]
for o in top:
    rs=[one(o,sd,3000) for sd in (11,22,33)]
    ok=all(r['axes'] for r in rs)
    strict.append(dict(opt=o,per_seed=rs,per_seed_all=ok))
    print(f"  {o['name']}: "+" ".join(f"s{sd}:{r['A1']:+.2f}/{r['A2min']:+.2f}/{r['A3']:+.2f}={r['axes']}"
                                     for sd,r in zip((11,22,33),rs))+f"  ALL={ok}",flush=True)

best=next((x for x in strict if x['per_seed_all']), strict[0])
o=best['opt']
print('=== 2x opponent on best (3 seeds, 3000 steps) ===',flush=True)
fair=[one(o,sd,3000,attn_scale=2.0) for sd in (11,22,33)]
print('  '+" ".join(f"s{sd}:{r['A1']:+.2f}/{r['A2min']:+.2f}/{r['A3']:+.2f}={r['axes']}"
                   for sd,r in zip((11,22,33),fair)),flush=True)
print('  2x ALL=',all(r['axes'] for r in fair),flush=True)

json.dump(dict(grid=grid,strict=strict,best_opt=o,fair=fair,
               best_per_seed_all=best['per_seed_all'],
               fair_all=all(r['axes'] for r in fair)),
          open('v9c_grid_results.json','w'),ensure_ascii=False,indent=2,default=str)
print('DONE',flush=True)
