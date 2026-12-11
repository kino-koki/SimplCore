#!/usr/bin/env python3
"""v49 正式判定：内容槽 vs 完整 Transformer（同等 plain Adam / 同探针 / 6 seeds）。"""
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
TF=load(R+'/v49_tf/results/final_*.json')
AT=load(R+'/v48_attn/results/best_*.json')
RG=load(R+'/v47_fair/results/rb_full*.json')
seeds=sorted(set(C)&set(TF))
print(f'=== v49 正式 · {len(seeds)} seeds ===')
if len(seeds)<6:print('  ⚠ 数据未齐')
KEYS=[('bpc_mix',lambda z:z['main']['bpc']),
      ('bpc_pure_full',lambda z:z['pure_bpc_full']),
      ('nll_main',lambda z:z['main']['nll']),
      ('em_main',lambda z:-z['main']['em']),
      ('em_gen',lambda z:-z['gen']['em']),
      ('em_leak',lambda z:z['leak']['em'])]
mean=lambda f,d:float(np.mean([f(d[s]) for s in seeds]))
print(f'\n{"指标":<17}{"内容槽":>9}{"完整TF":>9}{"attn":>9}{"ring":>9}{"Δ vs TF":>11}  CI95 / 判定')
axes={}
for k,f in KEYS:
    A=np.array([f(C[s]) for s in seeds]);B=np.array([f(TF[s]) for s in seeds])
    q=r3.paired(A,B);axes[k]=q
    v='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
    av=mean(f,AT) if all(s in AT for s in seeds) else float('nan')
    rv=mean(f,RG) if all(s in RG for s in seeds) else float('nan')
    print(f'  {k:<15}{mean(f,C):>9.4f}{mean(f,B):>9.4f}{av:>9.4f}{rv:>9.4f}'
          f'{q["delta"]:>+11.5f}  [{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}] {v}')
wins=sum(1 for q in axes.values() if q['ci95'][1]<0)
losses=sum(1 for q in axes.values() if q['ci95'][0]>0)
print(f'\n  ⇒ 内容槽 vs 完整 Transformer：{wins}赢 {losses}输 {6-wins-losses}平')
print(f'  崩塌: 内容 {sum(z.get("collapsed",False) for z in C.values())}/6, '
      f'完整TF {sum(z.get("collapsed",False) for z in TF.values())}/{len(TF)}')
verdict=dict(seeds=len(seeds),wins=wins,losses=losses,ties=6-wins-losses,
  tf_em=mean(lambda z:z['main']['em'],TF),
  tf_bpc_pure=mean(lambda z:z['pure_bpc_full'],TF),
  content_em=mean(lambda z:z['main']['em'],C),
  content_bpc_pure=mean(lambda z:z['pure_bpc_full'],C),
  retrieval_ci=axes['em_main']['ci95'],bpc_pure_ci=axes['bpc_pure_full']['ci95'],
  both_quality_win=bool(axes['bpc_mix']['ci95'][1]<0 and axes['bpc_pure_full']['ci95'][1]<0))
print('\n  判定:',json.dumps(verdict,ensure_ascii=False))
if len(seeds)==6:
    json.dump(dict(seeds=seeds,axes=axes,verdict=verdict),
              open(R+'/v49_tf/results/final_verdict.json','w'),indent=1,ensure_ascii=False)
    print('  → final_verdict.json 已落盘')
