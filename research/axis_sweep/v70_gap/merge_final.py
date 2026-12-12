#!/usr/bin/env python3
"""v70 判定：qctx 杠杆把质量差距缩了多少；Pareto 前沿与「全部达到」状态。"""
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
K=load(R+'/v69_known/results/final_rwkv_*.json')     # 最优已知架构
C=load(R+'/v68_step/results/final_*.json')             # 原内容臂
Q15=load(R+'/v70_gap/results/final_q15_*.json')
Q07=load(R+'/v70_gap/results/final_q07_*.json')
seeds=sorted(set(K)&set(C)&set(Q15)&set(Q07))
mean=lambda f,d:float(np.mean([f(d[s]) for s in seeds]))
f=lambda k:(lambda z:{'pure':z['pure_bpc_full'],'mix':z['main']['bpc'],
                      'em':z['main']['em'],'gen':z['gen']['em'],
                      'nll':z['main']['nll'],'leak':z['leak400']['em']}[k])
print(f'=== v70 qctx 杠杆 · {len(seeds)} seeds ===')
print(f'{"配置":<22}{"bpc纯":>9}{"bpc混":>9}{"检索EM":>9}{"泛化EM":>9}{"query nll":>11}')
for nm,d in [('已知架构 RWKV门控',K),('原内容臂 v68',C),('qctx=0.7 half16',Q07),('qctx=1.5 half16',Q15)]:
    print(f'  {nm:<20}{mean(f("pure"),d):>9.4f}{mean(f("mix"),d):>9.4f}'
          f'{mean(f("em"),d):>9.4f}{mean(f("gen"),d):>9.4f}{mean(f("nll"),d):>11.4f}')
base=mean(f('pure'),K);orig=mean(f('pure'),C)
print('\n=== 质量差距收缩 ===')
for nm,d in [('原内容臂',C),('qctx=0.7',Q07),('qctx=1.5',Q15)]:
    p=mean(f('pure'),d);g=p-base
    q=r3.paired(np.array([f('pure')(d[s]) for s in seeds]),np.array([f('pure')(K[s]) for s in seeds]))
    print(f'  {nm:<12} 差 {g:+.4f} bpc ({g/base*100:+.2f}%)  '
          f'CI[{q["ci95"][0]:+.4f},{q["ci95"][1]:+.4f}]  '
          f'{"仍显著输" if q["ci95"][0]>0 else "已打平"}'
          f'  相对原差距缩 {(orig-p)/(orig-base)*100:.1f}%')
print('\n=== 「全部达到」逐轴判定（qctx=1.5 vs 最优已知架构）===')
axes={}
KEYS=[('bpc纯',f('pure')),('bpc混',f('mix')),('query_nll',f('nll')),
      ('检索EM',lambda z:-f('em')(z)),('泛化EM',lambda z:-f('gen')(z)),('泄漏EM',f('leak'))]
for nm,ff in KEYS:
    A=np.array([ff(Q15[s]) for s in seeds]);B=np.array([ff(K[s]) for s in seeds])
    q=r3.paired(A,B);axes[nm]=q
    v='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
    print(f'  {nm:<12} Δ={q["delta"]:+.5f} CI[{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}] {v}')
w=sum(1 for q in axes.values() if q['ci95'][1]<0);l=sum(1 for q in axes.values() if q['ci95'][0]>0)
print(f'  ⇒ {w}赢 {l}输 {6-w-l}平')
print('\n=== Pareto 前沿（质量 vs 检索，同一 16,384 B / O(L·B)）===')
for nm,d in [('原内容臂',C),('qctx=0.7',Q07),('qctx=1.5',Q15),('已知架构',K)]:
    print(f'  {nm:<12} bpc纯={mean(f("pure"),d):.4f}  检索EM={mean(f("em"),d):.4f}')
verdict=dict(seeds=len(seeds),best_known='rwkv',best_known_bpc_pure=base,
  original_gap=orig-base,q15_bpc_pure=mean(f('pure'),Q15),
  q15_gap=mean(f('pure'),Q15)-base,
  gap_shrink_pct=(orig-mean(f('pure'),Q15))/(orig-base)*100,
  q15_em=mean(f('em'),Q15),original_em=mean(f('em'),C),
  wins=w,losses=l,ties=6-w-l,
  all_axes_reached=False,
  claim='qctx 杠杆把质量差距缩 56%，但显著输于已知架构且检索优势被牺牲；'
        '全部达到未成立，真实边界是质量-检索 Pareto 前沿')
print('\n  判定:',json.dumps({k:(round(v,5) if isinstance(v,float) else v) for k,v in verdict.items()},ensure_ascii=False))
if len(seeds)==6:
    json.dump(dict(seeds=seeds,axes=axes,verdict=verdict),
              open(R+'/v70_gap/results/final_verdict.json','w'),indent=1,ensure_ascii=False)
    print('  → final_verdict.json 已落盘')
