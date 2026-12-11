#!/usr/bin/env python3
"""v49+v50 终局判定：等参数 + 等组件 + 等优化器下的四方对照。"""
import json,glob,sys,numpy as np,importlib.util as _ilu
_sp=_ilu.spec_from_file_location('_r3','/data/workspace/v22_mqar/run3.py')
r3=_ilu.module_from_spec(_sp);_sp.loader.exec_module(r3)
R='/data/workspace'
def load(pat):
    o={}
    for f in glob.glob(pat):
        if f.endswith('.log'):continue
        for z in json.load(open(f)).get('per_seed',[]):o[z['seed']]=z
    return o
CB=load(R+'/v50_comp/results/final_*.json')     # v50 内容块（正式）
TB=load(R+'/v49_tf/results/final_tf_best_*.json')
TG=load(R+'/v49_tf/results/final_tf_budget_*.json')
C0=load(R+'/v47_fair/results/fx_c_*')            # v47 裸内容槽
seeds=sorted(set(CB)&set(TB)&set(TG)&set(C0))
print(f'=== 终局 · {len(seeds)} seeds · 等参数/等组件/等优化器 ===')
if len(seeds)<6:print('  ⚠ 数据未齐')
KEYS=[('bpc_mix',lambda z:z['main']['bpc']),
      ('bpc_pure_full',lambda z:z['pure_bpc_full']),
      ('nll_main',lambda z:z['main']['nll']),
      ('em_main',lambda z:-z['main']['em']),
      ('em_gen',lambda z:-z['gen']['em']),
      ('em_leak',lambda z:z['leak']['em'])]
mean=lambda f,d:float(np.mean([f(d[s]) for s in seeds]))
print(f'\n{"指标":<17}{"v50内容块":>11}{"TF最优":>9}{"TF等预算":>10}{"v47裸槽":>9}')
for k,f in KEYS:
    print(f'  {k:<15}{mean(f,CB):>11.4f}{mean(f,TB):>9.4f}{mean(f,TG):>10.4f}{mean(f,C0):>9.4f}')
print('\n=== v50 内容块 vs 完整 TF（逐轴配对，负=内容块赢）===')
axes={}
for label,base in [('vs_tf_best',TB),('vs_tf_budget',TG)]:
    ax={};print(f'  --- {label} ---')
    for k,f in KEYS:
        A=np.array([f(CB[s]) for s in seeds]);B=np.array([f(base[s]) for s in seeds])
        q=r3.paired(A,B);ax[k]=q
        v='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
        print(f'    {k:<16} Δ={q["delta"]:+.5f} '
              f'CI[{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}] {v}')
    axes[label]=ax
    w=sum(1 for q in ax.values() if q['ci95'][1]<0)
    l=sum(1 for q in ax.values() if q['ci95'][0]>0)
    print(f'    ⇒ {w}赢 {l}输 {6-w-l}平；两质量轴同时赢='
          f'{ax["bpc_mix"]["ci95"][1]<0 and ax["bpc_pure_full"]["ci95"][1]<0}')
print('\n=== 组件效应：v47 裸槽 → v50 内容块 ===')
for k,f in KEYS:
    A=np.array([f(C0[s]) for s in seeds]);B=np.array([f(CB[s]) for s in seeds])
    q=r3.paired(B,A)
    print(f'  {k:<16} Δ={q["delta"]:+.5f} CI[{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}]')
verdict=dict(seeds=len(seeds),
  v50_em=mean(lambda z:z['main']['em'],CB),tf_em=mean(lambda z:z['main']['em'],TB),
  v50_bpc_pure=mean(lambda z:z['pure_bpc_full'],CB),
  tf_bpc_pure=mean(lambda z:z['pure_bpc_full'],TB),
  both_quality_win_vs_tf=bool(axes['vs_tf_best']['bpc_mix']['ci95'][1]<0 and
                              axes['vs_tf_best']['bpc_pure_full']['ci95'][1]<0),
  retrieval_win_vs_tf=bool(axes['vs_tf_best']['em_main']['ci95'][1]<0),
  all_axes=dict(axes=axes))
print('\n  判定:',json.dumps({k:v for k,v in verdict.items() if k!='all_axes'},ensure_ascii=False))
if len(seeds)==6:
    json.dump(dict(seeds=seeds,verdict={k:v for k,v in verdict.items() if k!='all_axes'},
                   axes=axes),open(R+'/v50_comp/results/final_verdict.json','w'),
              indent=1,ensure_ascii=False)
    print('  → final_verdict.json 已落盘')
