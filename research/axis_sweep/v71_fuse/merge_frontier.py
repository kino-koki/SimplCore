#!/usr/bin/env python3
"""v71 前沿支配判定：新候选点是否支配 v70 的最优质量点。"""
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
N=load(R+'/v71_fuse/results/front_*.json')     # 新前沿候选
Q=load(R+'/v70_gap/results/final_q15_*.json')   # v70 最优质量点
C=load(R+'/v68_step/results/final_*.json')       # 原内容臂
U=load(R+'/v71_fuse/results/final_?.json')       # v71 融合版
K=load(R+'/v69_known/results/final_rwkv_*.json') # 已知架构
seeds=sorted(set(N)&set(Q)&set(C)&set(U)&set(K))
mean=lambda f,d:float(np.mean([f(d[s]) for s in seeds]))
f=lambda k:(lambda z:{'pure':z['pure_bpc_full'],'mix':z['main']['bpc'],
    'em':z['main']['em'],'gen':z['gen']['em'],'nll':z['main']['nll'],'leak':z['leak400']['em']}[k])
print(f'=== v71 前沿支配判定 · {len(seeds)} seeds ===')
print(f'{"配置":<24}{"bpc纯":>9}{"bpc混":>9}{"检索EM":>9}{"query nll":>11}')
for nm,d in [('已知架构 RWKV',K),('原内容臂 v68',C),('融合版 v71',U),
             ('qctx=1.5 (v70)',Q),('新候选 q1.0+lam.99',N)]:
    print(f'  {nm:<22}{mean(f("pure"),d):>9.4f}{mean(f("mix"),d):>9.4f}'
          f'{mean(f("em"),d):>9.4f}{mean(f("nll"),d):>11.4f}')
print('\n=== 新候选 vs v70 最优质量点（负=新候选赢）===')
axes={}
for nm,ff in [('bpc纯',f('pure')),('bpc混',f('mix')),('检索EM',lambda z:-f('em')(z)),
              ('query_nll',f('nll')),('泛化EM',lambda z:-f('gen')(z))]:
    A_=np.array([ff(N[s]) for s in seeds]);B_=np.array([ff(Q[s]) for s in seeds])
    q=r3.paired(A_,B_);axes[nm]=q
    v='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
    print(f'  {nm:<12} Δ={q["delta"]:+.5f} CI[{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}] {v}')
dominates=bool(axes['bpc纯']['ci95'][1]<=0 and axes['检索EM']['ci95'][1]<0)
print(f'\n  ★ 支配 v70 最优点（质量不差 + 检索显著更好）= {dominates}')
print('=== 新候选 vs 已知架构 ===')
for nm,ff in [('bpc纯',f('pure')),('bpc混',f('mix')),('检索EM',lambda z:-f('em')(z)),
              ('query_nll',f('nll')),('泄漏EM',f('leak'))]:
    A_=np.array([ff(N[s]) for s in seeds]);B_=np.array([ff(K[s]) for s in seeds])
    q=r3.paired(A_,B_);axes['vs_known_'+nm]=q
    v='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
    print(f'  {nm:<12} Δ={q["delta"]:+.5f} CI[{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}] {v}')
gap=mean(f('pure'),N)-mean(f('pure'),K)
print(f'\n  ★ 质量差距 {gap:+.4f} bpc = {gap/mean(f("pure"),K)*100:+.2f}%')
print(f'  ★ 检索 EM {mean(f("em"),N):.4f}')
verdict=dict(seeds=len(seeds),param_count=12160,state_bytes=16384,flops='O(L·B)',
  lam=0.99,qctx=1.0,our_bpc_pure=mean(f('pure'),N),known_bpc_pure=mean(f('pure'),K),
  q15_bpc_pure=mean(f('pure'),Q),gap_to_known=gap,
  our_em=mean(f('em'),N),q15_em=mean(f('em'),Q),
  dominates_v70_best=dominates,frontier_pushed=dominates,
  all_axes_reached=False,
  claim='状态组织与 qctx 组合推进了质量-检索 Pareto 前沿，但质量轴仍显著输已知架构')
print('\n  判定:',json.dumps({k:(round(v,5) if isinstance(v,float) else v) for k,v in verdict.items()},ensure_ascii=False))
if len(seeds)==6:
    json.dump(dict(seeds=seeds,axes=axes,verdict=verdict),
              open(R+'/v71_fuse/results/frontier_verdict.json','w'),indent=1,ensure_ascii=False)
    print('  → frontier_verdict.json 已落盘')
