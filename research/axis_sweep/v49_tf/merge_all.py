#!/usr/bin/env python3
"""v49 完整判定：内容槽 vs 完整 TF（最优/等预算）vs 同骨架 attn vs ring。"""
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
C=load(R+'/v47_fair/results/fx_c_*')
TB=load(R+'/v49_tf/results/final_tf_best_*.json')
TG=load(R+'/v49_tf/results/final_tf_budget_*.json')
AT=load(R+'/v48_attn/results/best_*.json')
RG=load(R+'/v47_fair/results/rb_full*.json')
seeds=sorted(set(C)&set(TB)&set(TG)&set(AT))
print(f'=== v49 四方 · {len(seeds)} seeds · 同等 plain Adam / 同探针 ===')
KEYS=[('bpc_mix',lambda z:z['main']['bpc']),
      ('bpc_pure_full',lambda z:z['pure_bpc_full']),
      ('nll_main',lambda z:z['main']['nll']),
      ('em_main',lambda z:-z['main']['em']),
      ('em_gen',lambda z:-z['gen']['em']),
      ('em_leak',lambda z:z['leak']['em'])]
mean=lambda f,d:float(np.mean([f(d[s]) for s in seeds]))
print(f'\n{"指标":<17}{"内容槽":>9}{"TF最优":>9}{"TF等预算":>10}{"attn":>9}{"ring":>9}')
for k,f in KEYS:
    print(f'  {k:<15}{mean(f,C):>9.4f}{mean(f,TB):>9.4f}{mean(f,TG):>10.4f}'
          f'{mean(f,AT):>9.4f}{mean(f,RG):>9.4f}')
print('\n=== 内容槽 vs 完整 TF 逐轴配对（负=内容槽赢）===')
axes={}
for label,base in [('vs_tf_best',TB),('vs_tf_budget',TG)]:
    ax={}
    print(f'  --- {label} ---')
    for k,f in KEYS:
        A=np.array([f(C[s]) for s in seeds]);B=np.array([f(base[s]) for s in seeds])
        q=r3.paired(A,B);ax[k]=q
        v='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
        print(f'    {k:<16} Δ={q["delta"]:+.5f} '
              f'CI[{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}] {v}')
    axes[label]=ax
    w=sum(1 for q in ax.values() if q['ci95'][1]<0)
    l=sum(1 for q in ax.values() if q['ci95'][0]>0)
    print(f'    ⇒ {w}赢 {l}输 {6-w-l}平；两质量轴同时赢='
          f'{ax["bpc_mix"]["ci95"][1]<0 and ax["bpc_pure_full"]["ci95"][1]<0}')
print('\n=== 结论 ===')
verdict=dict(seeds=len(seeds),
  quality_claim_vs_full_tf=bool(axes['vs_tf_budget']['bpc_pure_full']['ci95'][0]>0),
  retrieval_claim_vs_full_tf=bool(axes['vs_tf_budget']['em_main']['ci95'][1]<0),
  equal_param_budget=dict(content=10112,tf_budget=10112,tf_best=12160),
  tf_budget_bpc_pure=mean(lambda z:z['pure_bpc_full'],TG),
  content_bpc_pure=mean(lambda z:z['pure_bpc_full'],C),
  tf_budget_em=mean(lambda z:z['main']['em'],TG),
  content_em=mean(lambda z:z['main']['em'],C),
  note='完整 Transformer 含 FFN/残差/RMSNorm/多头/位置编码；同等优化器与探针')
print(' ',json.dumps(verdict,ensure_ascii=False,indent=2))
json.dump(dict(seeds=seeds,axes=axes,verdict=verdict),
          open(R+'/v49_tf/results/final_verdict.json','w'),indent=1,ensure_ascii=False)
print('  → final_verdict.json 已落盘')
