#!/usr/bin/env python3
"""v51 正式判定：最优配置 6 seeds vs 完整 TF（等参数/等组件/等优化器）。"""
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
W=load(R+'/v51_win/results/final_*.json')
TB=load(R+'/v49_tf/results/final_tf_best_*.json')
TG=load(R+'/v49_tf/results/final_tf_budget_*.json')
CB=load(R+'/v50_comp/results/final_*.json')
seeds=sorted(set(W)&set(TB)&set(TG)&set(CB))
print(f'=== v51 正式 · {len(seeds)} seeds ===')
if len(seeds)<6:print('  ⚠ 数据未齐')
KEYS=[('bpc_mix',lambda z:z['main']['bpc']),('bpc_pure_full',lambda z:z['pure_bpc_full']),
      ('nll_main',lambda z:z['main']['nll']),('em_main',lambda z:-z['main']['em']),
      ('em_gen',lambda z:-z['gen']['em']),('em_leak',lambda z:z['leak']['em'])]
mean=lambda f,d:float(np.mean([f(d[s]) for s in seeds]))
print(f'\n{"指标":<17}{"v51":>9}{"TF最优":>9}{"TF等预算":>10}{"v50块":>9}')
for k,f in KEYS:
    print(f'  {k:<15}{mean(f,W):>9.4f}{mean(f,TB):>9.4f}{mean(f,TG):>10.4f}{mean(f,CB):>9.4f}')
axes={}
for label,base in [('vs_tf_best',TB),('vs_tf_budget',TG),('vs_v50',CB)]:
    ax={};print(f'\n  --- {label} ---')
    for k,f in KEYS:
        A=np.array([f(W[s]) for s in seeds]);B=np.array([f(base[s]) for s in seeds])
        q=r3.paired(A,B);ax[k]=q
        v='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
        print(f'    {k:<16} Δ={q["delta"]:+.5f} CI[{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}] {v}')
    axes[label]=ax
    w=sum(1 for q in ax.values() if q['ci95'][1]<0);l=sum(1 for q in ax.values() if q['ci95'][0]>0)
    print(f'    ⇒ {w}赢 {l}输 {6-w-l}平')
both=bool(axes['vs_tf_best']['bpc_mix']['ci95'][1]<0 and axes['vs_tf_best']['bpc_pure_full']['ci95'][1]<0)
print(f'\n  ★ 两质量轴同时赢完整 TF = {both}')
verdict=dict(seeds=len(seeds),both_quality_win_vs_full_tf=both,
  v51_bpc_pure=mean(lambda z:z['pure_bpc_full'],W),tf_bpc_pure=mean(lambda z:z['pure_bpc_full'],TB),
  v51_em=mean(lambda z:z['main']['em'],W),tf_em=mean(lambda z:z['main']['em'],TB),
  retrieval_win=bool(axes['vs_tf_best']['em_main']['ci95'][1]<0))
print('  判定:',json.dumps(verdict,ensure_ascii=False))
if len(seeds)==6:
    json.dump(dict(seeds=seeds,axes=axes,verdict=verdict),
              open(R+'/v51_win/results/final_verdict.json','w'),indent=1,ensure_ascii=False)
    print('  → final_verdict.json 已落盘')
