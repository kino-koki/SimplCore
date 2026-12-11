#!/usr/bin/env python3
"""v65 决定性判定：完全对等预算下，内容臂 vs 完整组件 Transformer。"""
import json,glob,sys,numpy as np,importlib.util as _ilu
_sp=_ilu.spec_from_file_location('_r3','/data/workspace/v22_mqar/run3.py')
r3=_ilu.module_from_spec(_sp);_sp.loader.exec_module(r3)
R='/data/workspace'
def load(pat):
    o={}
    for f in glob.glob(pat):
        if f.endswith('.log'):continue
        d=json.load(open(f))
        for z in d.get('per_seed',[]):o[z['seed']]=z
    return o
W=load(R+'/v59_beta/results/final_*.json')       # 我们最优 6 seeds
F=load(R+'/v65_fair/results/final_*.json')        # 对等预算完整组件 6 seeds
TB=load(R+'/v49_tf/results/final_tf_best_*.json') # 不对等预算（参考）
seeds=sorted(set(W)&set(F))
print(f'=== 对等预算正式判定 · {len(seeds)} seeds ===')
print('  双方: 参数 12,160 | 状态 16,384 B | FLOPs O(L·B) | plain Adam 800步 | 同探针')
KEYS=[('bpc_mix',lambda z:z['main']['bpc']),('bpc_pure_full',lambda z:z['pure_bpc_full']),
      ('nll_main',lambda z:z['main']['nll']),('em_main',lambda z:-z['main']['em']),
      ('em_gen',lambda z:-z['gen']['em']),('em_leak',lambda z:z['leak']['em'])]
mean=lambda f,d:float(np.mean([f(d[s]) for s in seeds]))
print(f'\n{"指标":<17}{"内容臂":>10}{"完整组件同预算":>14}{"完整组件不限预算":>16}')
for k,f in KEYS:
    ref=mean(f,TB) if all(s in TB for s in seeds) else float('nan')
    print(f'  {k:<15}{mean(f,W):>10.4f}{mean(f,F):>14.4f}{ref:>16.4f}')
axes={};print('\n=== 内容臂 vs 完整组件（同预算）逐轴配对，负=内容臂赢 ===')
for k,f in KEYS:
    A=np.array([f(W[s]) for s in seeds]);B=np.array([f(F[s]) for s in seeds])
    q=r3.paired(A,B);axes[k]=q
    v='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
    print(f'  {k:<16} Δ={q["delta"]:+.5f} CI[{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}] {v}')
w=sum(1 for q in axes.values() if q['ci95'][1]<0)
l=sum(1 for q in axes.values() if q['ci95'][0]>0)
print(f'\n  ⇒ {w}赢 {l}输 {6-w-l}平')
both=bool(axes['bpc_mix']['ci95'][1]<0 and axes['bpc_pure_full']['ci95'][1]<0)
print(f'  ★ 两通用 LM 质量轴同时赢完整组件 = {both}')
print(f'  ★ 检索轴赢 = {axes["em_main"]["ci95"][1]<0}')
verdict=dict(seeds=len(seeds),equal_budget=True,
  param_count=12160,state_bytes=16384,flops='O(L·B)',
  wins=w,losses=l,ties=6-w-l,
  both_quality_win=both,retrieval_win=bool(axes['em_main']['ci95'][1]<0),
  our_bpc_pure=mean(lambda z:z['pure_bpc_full'],W),
  fair_tf_bpc_pure=mean(lambda z:z['pure_bpc_full'],F),
  unfair_tf_bpc_pure=mean(lambda z:z['pure_bpc_full'],TB),
  our_em=mean(lambda z:z['main']['em'],W),
  fair_tf_em=mean(lambda z:z['main']['em'],F))
print('\n  判定:',json.dumps(verdict,ensure_ascii=False))
if len(seeds)==6:
    json.dump(dict(seeds=seeds,axes=axes,verdict=verdict),
              open(R+'/v65_fair/results/final_verdict.json','w'),indent=1,ensure_ascii=False)
    print('  → final_verdict.json 已落盘')
