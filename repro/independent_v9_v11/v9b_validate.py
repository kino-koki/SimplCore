# -*- coding: utf-8 -*-
"""v9b: 对 v9 抓到的 alpha=0.75 公平版做严格证伪/确证(不挑 seed, 不挑步数)。"""
import importlib.util, json, math, numpy as np, os, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sp=importlib.util.spec_from_file_location('m','complete_beyond_v9.py')
m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
tr,te,V,_=m.load_corpus()
cfg=dict(D=32,V=V,L=48,Vc=64,M=64,n_eval=140,n_eval_ood=90,
         ood_L=(96,192,384),train=tr,test=te)

def run(name,al,mode,sd,steps,attn_scale=1.0):
    o=dict(layers=4,M=64,alpha=al,lr=3e-3,curriculum=(48,96,192),name=name)
    a,b=m.build_pair(cfg,o,sd)
    if mode=='attn_only':
        for bl in a.blocks: bl.alpha=0.0
    elif mode=='sgc_only':
        for bl in b.blocks: bl.alpha=0.0
    m.train_arm(a,tr,48,steps,1000+sd,o['lr'],o['curriculum'])
    m.train_arm(b,tr,48,int(steps*attn_scale),2000+sd,o['lr'],o['curriculum'])
    r=m.measure(cfg,a,b,sd,cfg['n_eval'],cfg['n_eval_ood'],cfg['ood_L'])
    return dict(name=name,seed=sd,steps=steps,mode=mode,alpha=al,
                attn_scale=attn_scale,**r,axes=m.axes_ok(r))

print('=== 3 seeds x 2500 steps (shared alpha=0.75) ===',flush=True)
res=[run('shared_a0.75',0.75,'shared',sd,2500) for sd in (11,22,33)]
for r in res:
    print(f"  s{r['seed']}: A1 {r['A1']:+.4f} A2min {r['A2min']:+.4f} A3 {r['A3']:+.4f} 3轴={r['axes']}",flush=True)
print('  per-seed all:',all(r['axes'] for r in res),flush=True)

print('=== reverse controls (1 seed, 1800 steps) ===',flush=True)
rev=[run('attn_only',0.75,'attn_only',11,1800),
     run('sgc_only',0.75,'sgc_only',11,1800),
     run('shared_0',0.0,'shared',11,1800)]
for r in rev:
    print(f"  {r['name']:12s}: A1 {r['A1']:+.4f} A2min {r['A2min']:+.4f} A3 {r['A3']:+.4f} 3轴={r['axes']}",flush=True)

print('=== 2x opponent (3 seeds, 2500 steps) ===',flush=True)
fair=[run('shared_a0.75_2x',0.75,'shared',sd,2500,attn_scale=2.0) for sd in (11,22,33)]
for r in fair:
    print(f"  s{r['seed']}: A1 {r['A1']:+.4f} A2min {r['A2min']:+.4f} A3 {r['A3']:+.4f} 3轴={r['axes']}",flush=True)
print('  per-seed all:',all(r['axes'] for r in fair),flush=True)

out=dict(res=res,reverse=rev,fair=fair,
         summary=dict(three_seed_all=all(r['axes'] for r in res),
                      three_seed_2x_all=all(r['axes'] for r in fair)))
json.dump(out,open('v9b_validate_results.json','w'),ensure_ascii=False,indent=2,default=str)
print('DONE',out['summary'],flush=True)
