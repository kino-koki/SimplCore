#!/usr/bin/env python3
"""v71 判定：零成本状态组织融合是否攻破 v70 的 Pareto 前沿。"""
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
U=load(R+'/v71_fuse/results/final_*.json')       # 融合版
C=load(R+'/v68_step/results/final_*.json')         # 原内容臂
K=load(R+'/v69_known/results/final_rwkv_*.json')   # 最优已知架构
Q=load(R+'/v70_gap/results/final_q15_*.json')      # v70 最优质量点
seeds=sorted(set(U)&set(C)&set(K)&set(Q))
mean=lambda f,d:float(np.mean([f(d[s]) for s in seeds]))
f=lambda k:(lambda z:{'pure':z['pure_bpc_full'],'mix':z['main']['bpc'],
                      'em':z['main']['em'],'gen':z['gen']['em'],
                      'nll':z['main']['nll'],'leak':z['leak400']['em']}[k])
print(f'=== v71 零成本融合判定 · {len(seeds)} seeds ===')
print(f'{"配置":<22}{"bpc纯":>9}{"bpc混":>9}{"检索EM":>9}{"泛化EM":>9}{"query nll":>11}')
for nm,d in [('已知架构 RWKV',K),('原内容臂 v68',C),('qctx=1.5 (v70)',Q),('融合版 v71',U)]:
    print(f'  {nm:<20}{mean(f("pure"),d):>9.4f}{mean(f("mix"),d):>9.4f}'
          f'{mean(f("em"),d):>9.4f}{mean(f("gen"),d):>9.4f}{mean(f("nll"),d):>11.4f}')
print('\n=== 融合版 vs 原内容臂（零成本改动应无差异）===')
axes={}
KEYS=[('bpc纯',f('pure')),('bpc混',f('mix')),('query_nll',f('nll')),
      ('检索EM',lambda z:-f('em')(z)),('泛化EM',lambda z:-f('gen')(z)),('泄漏EM',f('leak'))]
for nm,ff in KEYS:
    A_=np.array([ff(U[s]) for s in seeds]);B_=np.array([ff(C[s]) for s in seeds])
    q=r3.paired(A_,B_);axes['vs_orig_'+nm]=q
    v='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
    print(f'  {nm:<12} Δ={q["delta"]:+.5f} CI[{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}] {v}')
print('\n=== 融合版 vs 最优已知架构 ===')
for nm,ff in KEYS:
    A_=np.array([ff(U[s]) for s in seeds]);B_=np.array([ff(K[s]) for s in seeds])
    q=r3.paired(A_,B_);axes['vs_known_'+nm]=q
    v='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
    print(f'  {nm:<12} Δ={q["delta"]:+.5f} CI[{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}] {v}')
gap=mean(f('pure'),U)-mean(f('pure'),K)
print(f'\n  ★ 质量差距 {gap:+.4f} bpc ({gap/mean(f("pure"),K)*100:+.2f}%)')
print(f'  ★ 检索 EM {mean(f("em"),U):.4f} vs 已知 {mean(f("em"),K):.4f}')
# 前沿支配：是否有配置同时 纯≤3.30 且 EM≥0.8
print('\n=== Pareto 前沿硬度 ===')
front=[('已知架构',K),('原内容臂',C),('qctx=1.5',Q),('融合版',U)]
for nm,d in front:
    print(f'  {nm:<12} ({mean(f("pure"),d):.4f}, EM {mean(f("em"),d):.4f})')
dom=all(not(mean(f('pure'),d)<3.30 and mean(f('em'),d)>0.8) for _,d in front)
print(f'  ★ 无任何配置同时满足「bpc纯<3.30 且 EM>0.8」= {dom}')
verdict=dict(seeds=len(seeds),param_count=12160,state_bytes=16384,flops='O(L·B)',
  lam=0.9,qctx=0.0,our_bpc_pure=mean(f('pure'),U),orig_bpc_pure=mean(f('pure'),C),
  known_bpc_pure=mean(f('pure'),K),q15_bpc_pure=mean(f('pure'),Q),
  gap_to_known=gap,our_em=mean(f('em'),U),orig_em=mean(f('em'),C),
  fusion_gain=mean(f('pure'),C)-mean(f('pure'),U),
  frontier_unbroken=dom,all_axes_reached=False,
  claim='A通道换累积 fast-weight 组织零增益；同一预算表内 Pareto 前沿未被攻破')
print('\n  判定:',json.dumps({k:(round(v,5) if isinstance(v,float) else v) for k,v in verdict.items()},ensure_ascii=False))
if len(seeds)==6:
    json.dump(dict(seeds=seeds,axes=axes,verdict=verdict),
              open(R+'/v71_fuse/results/final_verdict.json','w'),indent=1,ensure_ascii=False)
    print('  → final_verdict.json 已落盘')
