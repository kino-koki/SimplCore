#!/usr/bin/env python3
"""v72 判定：零状态 fast-weight 读出杠杆是否攻破 Pareto 前沿。"""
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
N=load(R+'/v72_fast/results/final_?.json')      # AG10 正式
C=load(R+'/v68_step/results/final_*.json')        # 原内容臂
K=load(R+'/v69_known/results/final_rwkv_*.json')  # 最优已知架构
Q=load(R+'/v70_gap/results/final_q15_*.json')     # v70 最优质量点
F=load(R+'/v71_fuse/results/front_?.json')        # v71 前沿候选
seeds=sorted(set(N)&set(C)&set(K)&set(Q)&set(F))
mean=lambda f,d:float(np.mean([f(d[s]) for s in seeds]))
f=lambda k:(lambda z:{'pure':z['pure_bpc_full'],'mix':z['main']['bpc'],
    'em':z['main']['em'],'gen':z['gen']['em'],'nll':z['main']['nll'],'leak':z['leak400']['em']}[k])
print(f'=== v72 读出端杠杆判定 · {len(seeds)} seeds ===')
print(f'{"配置":<24}{"bpc纯":>9}{"bpc混":>9}{"检索EM":>9}{"query nll":>11}')
for nm,d in [('已知架构 RWKV',K),('原内容臂 v68',C),('v70 qctx1.5',Q),
             ('v71 前沿候选',F),('v72 AG10',N)]:
    print(f'  {nm:<22}{mean(f("pure"),d):>9.4f}{mean(f("mix"),d):>9.4f}'
          f'{mean(f("em"),d):>9.4f}{mean(f("nll"),d):>11.4f}')
KEYS=[('bpc纯',f('pure')),('bpc混',f('mix')),('query_nll',f('nll')),
      ('检索EM',lambda z:-f('em')(z)),('泛化EM',lambda z:-f('gen')(z)),('泄漏EM',f('leak'))]
axes={}
print('\n=== AG10 vs 原内容臂（负=AG10赢）===')
for nm,ff in KEYS:
    A_=np.array([ff(N[s]) for s in seeds]);B_=np.array([ff(C[s]) for s in seeds])
    q=r3.paired(A_,B_);axes['vs_orig_'+nm]=q
    v='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
    print(f'  {nm:<12} Δ={q["delta"]:+.5f} CI[{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}] {v}')
print('\n=== AG10 vs 最优已知架构 ===')
for nm,ff in KEYS:
    A_=np.array([ff(N[s]) for s in seeds]);B_=np.array([ff(K[s]) for s in seeds])
    q=r3.paired(A_,B_);axes['vs_known_'+nm]=q
    v='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
    print(f'  {nm:<12} Δ={q["delta"]:+.5f} CI[{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}] {v}')
gap=mean(f('pure'),N)-mean(f('pure'),K)
print(f'\n  ★ 质量差距 {gap:+.4f} bpc = {gap/mean(f("pure"),K)*100:+.2f}%')
print(f'  ★ 检索 EM {mean(f("em"),N):.4f}（高位，但未显著优于原内容臂）')
print('\n=== 12 配置定向：是否有点同时优于原内容臂 ===')
rows=[]
for fn in sorted(glob.glob(R+'/v72_fast/results/s_*.json')):
    try:
        d=json.load(open(fn));m=d['meta'];z=d['per_seed'][0]
        rows.append((m['tag'],m['alpha'],m.get('fmode','full'),z['pure_bpc_full'],z['main']['em']))
    except:pass
for t,a,fm,pu,em in sorted(rows,key=lambda r:r[3]):
    flag='★同时优' if pu<3.6366 and em>0.9083 else ''
    print(f'  {t:<6} α={a:<5}{fm:<6} 纯={pu:.4f} EM={em:.3f} {flag}')
better=[r for r in rows if r[3]<3.6366 and r[4]>0.9083]
print(f'  ⇒ 同时优于原内容臂定向锚点的配置数 = {len(better)}')
print('\n=== Pareto 前沿硬度 ===')
front=[('已知架构',K),('v70q15',Q),('v71候选',F),('原内容臂',C),('v72AG10',N)]
for nm,d in front:print(f'  {nm:<12} ({mean(f("pure"),d):.4f}, EM {mean(f("em"),d):.4f})')
dom=all(not(mean(f('pure'),d)<3.30 and mean(f('em'),d)>0.8) for _,d in front)
print(f'  ★ 无配置同时「bpc纯<3.30 且 EM>0.8」= {dom}')
verdict=dict(seeds=len(seeds),param_count=12160,state_bytes=16384,flops='O(L·B·D)',
  alpha=1.0,fmode='Agate',our_bpc_pure=mean(f('pure'),N),known_bpc_pure=mean(f('pure'),K),
  orig_bpc_pure=mean(f('pure'),C),gap_to_known=gap,our_em=mean(f('em'),N),
  orig_em=mean(f('em'),C),n_directional=len(rows),n_better_than_orig=len(better),
  frontier_unbroken=dom,frontier_pushed=False,all_axes_reached=False,
  claim='读出端 fast-weight 分支被 A通道截断/锐度门调度后仍落在同一 Pareto 前沿；'
        '质量与检索在同一预算内互斥，读出端杠杆收敛')
print('\n  判定:',json.dumps({k:(round(v,5) if isinstance(v,float) else v) for k,v in verdict.items()},ensure_ascii=False))
if len(seeds)==6:
    json.dump(dict(seeds=seeds,axes=axes,verdict=verdict,directional=rows),
              open(R+'/v72_fast/results/final_verdict.json','w'),indent=1,ensure_ascii=False)
    print('  → final_verdict.json 已落盘')
