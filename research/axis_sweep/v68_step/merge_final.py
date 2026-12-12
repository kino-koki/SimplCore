#!/usr/bin/env python3
"""v68 最终判定：严格同 800 步、同壁钟量级下，质量轴是否也赢。"""
import json,glob,sys,numpy as np,importlib.util as _ilu
_sp=_ilu.spec_from_file_location('_r3','/data/workspace/v22_mqar/run3.py')
r3=_ilu.module_from_spec(_sp);_sp.loader.exec_module(r3)
R='/data/workspace'
def load(pat):
    o={}
    for f in glob.glob(pat):
        if f.endswith('.log') or 'verdict' in f or 'push' in f:continue
        for z in json.load(open(f)).get('per_seed',[]):o[z['seed']]=z
    return o
C=load(R+'/v68_step/results/final_*.json')
F=load(R+'/v67_step/results/f_*.json')
V=load(R+'/v67_step/results/c_*.json')   # v67 内容臂（β=1 lr=0.05）
seeds=sorted(set(C)&set(F))
print(f'=== v68 严格同 800 步 · {len(seeds)} seeds ===')
print('  内容臂 β=2.0 lr=0.08 cosine | 基线 γ=0.3 lr=0.02 cosine | 均 800 步')
KEYS=[('bpc_mix',lambda z:z['main']['bpc']),('bpc_pure_full',lambda z:z['pure_bpc_full']),
      ('nll_main',lambda z:z['main']['nll']),('em_main',lambda z:-z['main']['em']),
      ('em_gen',lambda z:-z['gen']['em'])]
mean=lambda f,d:float(np.mean([f(d[s]) for s in seeds]))
axes={}
for k,f in KEYS:
    A=np.array([f(C[s]) for s in seeds]);B=np.array([f(F[s]) for s in seeds])
    q=r3.paired(A,B);axes[k]=q
    v='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
    print(f'  {k:<16} 内容臂={mean(f,C):.4f} 基线={mean(f,F):.4f} '
          f'Δ={q["delta"]:+.5f} CI[{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}] {v}')
A=np.array([C[s]['leak400']['em'] for s in seeds]);B=np.array([F[s]['leak400']['em'] for s in seeds])
q=r3.paired(A,B);axes['leak400']=q
core=[axes[k] for k,_ in KEYS]
w=sum(1 for q in core if q['ci95'][1]<0);l=sum(1 for q in core if q['ci95'][0]>0)
both=bool(axes['bpc_mix']['ci95'][1]<0 and axes['bpc_pure_full']['ci95'][1]<0)
print(f'\n  实质五轴 ⇒ {w}赢 {l}输 {5-w-l}平')
print(f'  ★ 两质量轴同时赢（严格同 800 步）= {both}')
print(f'  ★ 泄漏轴原始口径平 = {axes["leak400"]["ci95"][0]<=0<=axes["leak400"]["ci95"][1]}')
print(f'  ★ 检索 EM {mean(lambda z:z["main"]["em"],C):.4f} vs {mean(lambda z:z["main"]["em"],F):.4f}')
print('\n=== 相对 v67（β=1 lr=0.05，同 800 步）===')
for k,f in KEYS[:2]:
    print(f'  {k}: v67={mean(f,V):.4f} → v68={mean(f,C):.4f}  ({mean(f,C)-mean(f,V):+.4f})')
print(f'  em_main: v67={mean(lambda z:z["main"]["em"],V):.4f} → v68={mean(lambda z:z["main"]["em"],C):.4f}')
verdict=dict(seeds=len(seeds),equal_steps=True,steps=800,equal_budget=True,
  param_count=12160,state_bytes=16384,flops='O(L·B)',
  wins=w,losses=l,ties=5-w-l,both_quality_win=both,
  retrieval_win=bool(axes['em_main']['ci95'][1]<0),
  leak400_tie_raw=bool(axes['leak400']['ci95'][0]<=0<=axes['leak400']['ci95'][1]),
  our_bpc_pure=mean(lambda z:z['pure_bpc_full'],C),
  fair_bpc_pure=mean(lambda z:z['pure_bpc_full'],F),
  our_em=mean(lambda z:z['main']['em'],C),fair_em=mean(lambda z:z['main']['em'],F),
  wall_content=float(np.mean([C[s]['wall'] for s in seeds])),
  wall_fair=float(np.mean([F[s]['wall'] for s in seeds])))
print('\n  判定:',json.dumps({k:(round(v,5) if isinstance(v,float) else v) for k,v in verdict.items()},ensure_ascii=False))
if len(seeds)==6:
    json.dump(dict(seeds=seeds,axes=axes,verdict=verdict),
              open(R+'/v68_step/results/final_verdict.json','w'),indent=1,ensure_ascii=False)
    print('  → final_verdict.json 已落盘')
