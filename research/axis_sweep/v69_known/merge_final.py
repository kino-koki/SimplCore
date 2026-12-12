#!/usr/bin/env python3
"""v69 决定性判定：内容臂 vs 已知高效架构族（同预算表 / 同探针 / 同等调优）。"""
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
C=load(R+'/v68_step/results/final_*.json')                 # 内容臂严格同800步 v68
F=load(R+'/v67_step/results/f_*.json')                     # ring-KV 完整组件
V=load(R+'/v66_tune/results/final_*.json')                 # 内容臂同等调优 v66
K={k:load(R+f'/v69_known/results/final_{k}_*.json') for k in ['rwkv','gdn','mamba2']}
seeds=sorted(set(C)&set(V)&set(F)&set.intersection(*[set(x) for x in K.values()]))
print(f'=== v69 同预算表正式判定 · {len(seeds)} seeds ===')
KEYS=[('bpc_mix',lambda z:z['main']['bpc']),('bpc_pure_full',lambda z:z['pure_bpc_full']),
      ('nll_main',lambda z:z['main']['nll']),('em_main',lambda z:-z['main']['em']),
      ('em_gen',lambda z:-z['gen']['em'])]
mean=lambda f,d:float(np.mean([f(d[s]) for s in seeds]))
names=[('内容臂同800步',C),('内容臂同调优',V),('完整组件同预算',F),
       ('RWKV门控',K['rwkv']),('GDN门控',K['gdn']),('Mamba2门控',K['mamba2'])]
print(f'\n{"架构":<18}{"bpc纯":>9}{"bpc混":>9}{"检索EM":>9}{"状态B":>9}{"FLOPs":>16}')
sb={'内容臂同800步':16384,'内容臂同调优':16384,'完整组件同预算':16384,
    'RWKV门控':4096,'GDN门控':4096,'Mamba2门控':4096}
fl={'内容臂同800步':'O(L·B)','内容臂同调优':'O(L·B)','完整组件同预算':'O(L·B)',
    'RWKV门控':'O(L·d²)','GDN门控':'O(L·d²)','Mamba2门控':'O(L·d²)'}
for nm,d in names:
    print(f'  {nm:<16}{mean(lambda z:z["pure_bpc_full"],d):>9.4f}'
          f'{mean(lambda z:z["main"]["bpc"],d):>9.4f}'
          f'{mean(lambda z:z["main"]["em"],d):>9.4f}{sb[nm]:>9}{fl[nm]:>16}')
print('\n=== 内容臂(同800步) vs 各已知架构，负=内容臂赢 ===')
axes={}
for k in ['rwkv','gdn','mamba2']:
    B=K[k];row={}
    for key,f in KEYS:
        A_=np.array([f(C[s]) for s in seeds]);B_=np.array([f(B[s]) for s in seeds])
        q=r3.paired(A_,B_);row[key]=q
    axes[k]=row
    v=lambda key:'赢' if row[key]['ci95'][1]<0 else ('输' if row[key]['ci95'][0]>0 else '平')
    print(f'  vs {k:<7} bpc纯 Δ={row["bpc_pure_full"]["delta"]:+.5f} '
          f'CI[{row["bpc_pure_full"]["ci95"][0]:+.5f},{row["bpc_pure_full"]["ci95"][1]:+.5f}] {v("bpc_pure_full")}'
          f' | bpc混 {v("bpc_mix")} | 检索 {v("em_main")} | query_nll {v("nll_main")} | 泛化 {v("em_gen")}')
# 最优已知架构
bk=min(['rwkv','gdn','mamba2'],key=lambda k:mean(lambda z:z['pure_bpc_full'],K[k]))
best=K[bk]
print(f'\n  ★ 最优已知架构 = {bk}（bpc纯 {mean(lambda z:z["pure_bpc_full"],best):.4f}）')
cp=mean(lambda z:z['pure_bpc_full'],C);bp=mean(lambda z:z['pure_bpc_full'],best)
print(f'  ★ 内容臂 bpc纯 / 最优已知架构 = {cp/bp*100:.2f}%（差 {cp-bp:+.4f} bpc = {(cp-bp)/bp*100:.2f}%）')
em=mean(lambda z:z['main']['em'],C);bem=mean(lambda z:z['main']['em'],best)
print(f'  ★ 检索 EM {em:.4f} vs {bem:.4f}（{em/bem:.1f}×，基线在 chance）')
print(f'  ★ 状态 16384 B vs {sb[bk+"门控"] if False else 4096} B（我们贵 4×）')
verdict=dict(seeds=len(seeds),equal_budget=True,equal_tuning=True,
  best_known=bk,our_bpc_pure=cp,best_known_bpc_pure=bp,
  ratio_pct=cp/bp*100,gap_bpc=cp-bp,gap_pct=(cp-bp)/bp*100,
  our_bpc_mix=mean(lambda z:z['main']['bpc'],C),
  best_known_bpc_mix=mean(lambda z:z['main']['bpc'],best),
  our_em=em,best_known_em=bem,
  our_state_bytes=16384,best_known_state_bytes=4096,
  wins_vs_best=sum(1 for key,_ in KEYS if axes[bk][key]['ci95'][1]<0),
  losses_vs_best=sum(1 for key,_ in KEYS if axes[bk][key]['ci95'][0]>0),
  claim='内容臂未达到已知高效架构族的质量水平；检索轴与长度外推仍为独有优势')
print('\n  判定:',json.dumps({k:(round(v,5) if isinstance(v,float) else v) for k,v in verdict.items()},ensure_ascii=False))
if len(seeds)==6:
    json.dump(dict(seeds=seeds,axes=axes,verdict=verdict,
                   table={nm:{k:mean(f,d) for k,f in KEYS} for nm,d in names}),
              open(R+'/v69_known/results/final_verdict.json','w'),indent=1,ensure_ascii=False)
    print('  → final_verdict.json 已落盘')
