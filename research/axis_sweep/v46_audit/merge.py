#!/usr/bin/env python3
"""v46 决定性判定：v43 内容臂 6-seeds vs ring(cosine) 6-seeds 逐 seed 配对。
另列 ring(朴素) 作三方对照，量化「优化器不对等」造成的虚假优势。
"""
import json,numpy as np,importlib.util as _ilu,glob,sys
_sp=_ilu.spec_from_file_location('_r3','/data/workspace/v22_mqar/run3.py')
r3=_ilu.module_from_spec(_sp);_sp.loader.exec_module(r3)
R='/data/workspace'
def load(pat):
    o={}
    for f in glob.glob(pat):
        if f.endswith('.log'):continue
        for z in json.load(open(f)).get('per_seed',[]):o[z['seed']]=z
    return o
C=load(R+'/v43_hygiene/results/f4*')
RT=load(R+'/v46_audit/results/f_cos_*')
RP=load(R+'/v31_long/results/ring800*')
# v31_long 只有 pure_bpc（reps=10）；全量口径从 v42_eval 合并进来
F=load(R+'/v42_eval/results/r*.json')
for s,z in F.items():
    if s in RP and 'pure_bpc_full' in z:RP[s]['pure_bpc_full']=z['pure_bpc_full']
# v31_long 只有 pure_bpc（reps=10）；全量口径从 v42_eval 合并进来
F=load(R+'/v42_eval/results/r*.json')
for s,z in F.items():
    if s in RP and 'pure_bpc_full' in z:RP[s]['pure_bpc_full']=z['pure_bpc_full']
seeds=sorted(set(C)&set(RT)&set(RP))
print('=== v46 决定性判定 · seeds=%d ==='%len(seeds))
print('  内容臂 v43(6)  ring朴素(6)  ring_cosine(%d)'%len(RT))
if len(RT)<6:print('  ⚠ ring_cosine 未齐，先输出已有')
def mean(fn,d):return float(np.mean([fn(d[s]) for s in seeds]))
print(f'\n{"指标":<18}{"内容臂":>9}{"ring朴素":>10}{"ring_cos":>10}{"Δ(cos)":>10}')
for name,fn in [('bpc_mix',lambda z:z['main']['bpc']),
                ('bpc_pure_full',lambda z:z['pure_bpc_full']),
                ('nll_main',lambda z:z['main']['nll']),
                ('em_main',lambda z:z['main']['em']),
                ('em_gen',lambda z:z['gen']['em'])]:
    a=mean(fn,C);b=mean(fn,RP);c=mean(fn,RT)
    print(f'  {name:<16}{a:>9.4f}{b:>10.4f}{c:>10.4f}{c-a:>+10.4f}')
print('\n=== 逐轴配对 Δ=内容−基线（负=内容臂赢）===')
out={}
for label,base in [('vs_ring_朴素',RP),('vs_ring_cosine',RT)]:
    ax={}
    print(f'  --- {label} ---')
    for k,fn in [('bpc_mix',lambda z:z['main']['bpc']),
                 ('bpc_pure_full',lambda z:z['pure_bpc_full']),
                 ('nll_main',lambda z:z['main']['nll']),
                 ('em_main',lambda z:-z['main']['em']),
                 ('em_gen',lambda z:-z['gen']['em']),
                 ('em_leak',lambda z:z['leak']['em'])]:
        A=np.array([fn(C[s]) for s in seeds]);B=np.array([fn(base[s]) for s in seeds])
        q=r3.paired(A,B);ax[k]=q
        v='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
        print(f'    {k:<16} Δ={q["delta"]:+.5f} '
              f'CI[{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}] {v}')
    wins=sum(1 for q in ax.values() if q['ci95'][1]<0)
    losses=sum(1 for q in ax.values() if q['ci95'][0]>0)
    out[label]=dict(axes=ax,wins=wins,losses=losses,
        both_quality_axes_win=bool(ax['bpc_mix']['ci95'][1]<0 and
                                   ax['bpc_pure_full']['ci95'][1]<0),
        all_axes_beat_or_tie=bool(losses==0))
    print(f'    ⇒ {wins}赢 {losses}输  both_quality={out[label]["both_quality_axes_win"]} '
          f'all_beat_or_tie={out[label]["all_axes_beat_or_tie"]}')
print('\n=== 结论 ===')
a=out['vs_ring_朴素'];b=out['vs_ring_cosine']
verdict=dict(
  claim_under_naive_ring=a['both_quality_axes_win'],
  claim_under_tuned_ring=b['both_quality_axes_win'],
  quality_claim_is_optimizer_artifact=bool(a['both_quality_axes_win'] and not b['both_quality_axes_win']),
  retrieval_axis_still_wins=bool(b['axes']['em_main']['ci95'][1]<0),
  bpc_pure_flips=bool(a['axes']['bpc_pure_full']['ci95'][1]<0 and
                      b['axes']['bpc_pure_full']['ci95'][0]>0))
print(' ',json.dumps(verdict,indent=2))
if len(RT)==6:
    json.dump(dict(seeds=seeds,comparisons=out,verdict=verdict),
              open(R+'/v46_audit/results/final_verdict.json','w'),indent=1,ensure_ascii=False)
    print('  → final_verdict.json 已落盘')
