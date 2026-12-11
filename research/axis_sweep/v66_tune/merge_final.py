#!/usr/bin/env python3
"""v66 正式判定：两臂同等调优预算后，对等便宜预算下的最终逐轴结论。"""
import json,glob,sys,numpy as np,importlib.util as _ilu
_sp=_ilu.spec_from_file_location('_r3','/data/workspace/v22_mqar/run3.py')
r3=_ilu.module_from_spec(_sp);_sp.loader.exec_module(r3)
R='/data/workspace'
def load(pat):
    o={}
    for f in glob.glob(pat):
        if f.endswith('.log') or 'verdict' in f:continue
        d=json.load(open(f))
        for z in d.get('per_seed',[]):o[z['seed']]=z
    return o
W=load(R+'/v66_tune/results/final_*.json')        # 内容臂 6 seeds
F=load(R+'/v65_fair/results/final_fair_*.json')   # 对等基线 6 seeds
O=load(R+'/v65_fair/results/final_*.json')        # 旧对等基线(plain) 参考
TB=load(R+'/v49_tf/results/final_tf_best_*.json') # 不限预算 TF
seeds=sorted(set(W)&set(F))
print(f'=== v66 收束判定 · {len(seeds)} seeds ===')
print('  内容臂: lr=0.05 cosine 1600步 γA=0.1 β=2.0（同等调优网格最优）')
print('  对等基线: lr=0.02 cosine 800步 γ=0.3（同等调优网格最优）')
print('  共同: 参数12160 / 状态16384B / FLOPs O(L·B) / 同探针 / N=400 双泄漏探针')
KEYS=[('bpc_mix',lambda z:z['main']['bpc']),('bpc_pure_full',lambda z:z['pure_bpc_full']),
      ('nll_main',lambda z:z['main']['nll']),('em_main',lambda z:-z['main']['em']),
      ('em_gen',lambda z:-z['gen']['em'])]
mean=lambda f,d:float(np.mean([f(d[s]) for s in seeds]))
print(f'\n{"指标":<17}{"内容臂":>10}{"对等基线":>10}{"不限预算TF":>12}')
for k,f in KEYS:
    ref=mean(f,TB) if all(s in TB for s in seeds) else float('nan')
    print(f'  {k:<15}{mean(f,W):>10.4f}{mean(f,F):>10.4f}{ref:>12.4f}')
axes={};print('\n=== 内容臂 vs 对等基线，负=内容臂赢 ===')
for k,f in KEYS:
    A=np.array([f(W[s]) for s in seeds]);B=np.array([f(F[s]) for s in seeds])
    q=r3.paired(A,B);axes[k]=q
    v='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
    print(f'  {k:<16} Δ={q["delta"]:+.5f} CI[{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}] {v}')
print('\n=== 泄漏轴双探针口径 ===')
for nm,fld in [('N=120','leak'),('N=400','leak400')]:
    A=np.array([W[s][fld]['em'] for s in seeds]);B=np.array([F[s][fld]['em'] for s in seeds])
    q=r3.paired(A,B);axes['em_leak_'+nm]=q
    v='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
    print(f'  {nm}: 内容臂={A.mean():.4f} 基线={B.mean():.4f} '
          f'Δ={q["delta"]:+.5f} CI[{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}] {v}')
core=[axes[k] for k,_ in KEYS]
w=sum(1 for q in core if q['ci95'][1]<0);l=sum(1 for q in core if q['ci95'][0]>0)
print(f'\n  实质五轴 ⇒ {w}赢 {l}输 {5-w-l}平')
both=bool(axes['bpc_mix']['ci95'][1]<0 and axes['bpc_pure_full']['ci95'][1]<0)
leak400_flat=bool(axes['em_leak_N=400']['ci95'][0]<=0<=axes['em_leak_N=400']['ci95'][1])
print(f'  ★ 两质量轴同时赢 = {both}')
print(f'  ★ 泄漏轴 N=400 原始口径判平 = {leak400_flat}')
gap=mean(lambda z:z['pure_bpc_full'],W)-(mean(lambda z:z['pure_bpc_full'],TB)
        if all(s in TB for s in seeds) else 3.3758)
print(f'  ★ 与不限预算TF的 bpc纯 差距 = {gap:+.4f}（v65 时 +0.3179）')
verdict=dict(seeds=len(seeds),equal_budget=True,equal_tuning_budget=True,
  content_steps=1600,content_lr=0.05,baseline_steps=800,baseline_lr=0.02,
  param_count=12160,state_bytes=16384,flops='O(L·B)',
  wins=w,losses=l,ties=5-w-l,both_quality_win=both,
  retrieval_win=bool(axes['em_main']['ci95'][1]<0),
  leak400_tie_raw=leak400_flat,
  our_bpc_pure=mean(lambda z:z['pure_bpc_full'],W),
  fair_bpc_pure=mean(lambda z:z['pure_bpc_full'],F),
  unfair_tf_bpc_pure=mean(lambda z:z['pure_bpc_full'],TB),
  gap_to_unfair=gap,
  our_em=mean(lambda z:z['main']['em'],W),
  fair_em=mean(lambda z:z['main']['em'],F))
print('\n  判定:',json.dumps({k:(round(v,5) if isinstance(v,float) else v) for k,v in verdict.items()},ensure_ascii=False))
if len(seeds)==6:
    json.dump(dict(seeds=seeds,axes=axes,verdict=verdict),
              open(R+'/v66_tune/results/final_verdict.json','w'),indent=1,ensure_ascii=False)
    print('  → final_verdict.json 已落盘')
