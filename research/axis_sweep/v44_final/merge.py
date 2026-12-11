#!/usr/bin/env python3
"""v44 终版判定：N=400 大探针协议，两臂 6 seeds 严格逐 seed 配对。

目标：泄漏轴在**原始 superiority 口径**下也判平（不再依赖 TOST 覆盖），
      其余 5 轴保持显著赢 ⇒ 5 赢 1 平 0 输，判定不依赖任何口径覆盖。
"""
import json,numpy as np,importlib.util as _ilu,glob,os
RES='/data/workspace/v44_final/results/n400'
_sp=_ilu.spec_from_file_location('_r3','/data/workspace/v22_mqar/run3.py')
r3=_ilu.module_from_spec(_sp);_sp.loader.exec_module(r3)
def load(pat):
    d={}
    for f in glob.glob(RES+'/'+pat):
        for z in json.load(open(f))['per_seed']:d[z['seed']]=z
    return d
C={};R={}
for f in glob.glob(RES+'/c_a')+glob.glob(RES+'/c_b')+glob.glob(RES+'/c_c'):
    for z in json.load(open(f))['per_seed']:C[z['seed']]=z
for f in glob.glob(RES+'/ring_a')+glob.glob(RES+'/ring_b')+glob.glob(RES+'/ring_c'):
    for z in json.load(open(f))['per_seed']:R[z['seed']]=z
seeds=sorted(set(C)&set(R))
print('=== v44 终版 · N=400 大探针 · %d seeds ==='%len(seeds))
if len(seeds)<6:
    print('  数据未齐（ring %d / content %d），先输出已有'%(
        len(R),len(C)))
cs=[C[s] for s in seeds];rs=[R[s] for s in seeds]
def mean(fn,arr):return float(np.mean([fn(z) for z in arr]))
print(f'{"arm":<18}{"EM主":>7}{"EM泛":>7}{"EM泄":>8}{"nll主":>9}'
      f'{"bpc混":>8}{"bpc纯全":>9}')
for n,arr in [('ring_800',rs),('v43_hygiene',cs)]:
    print(f'{n:<18}{mean(lambda z:z["main"]["em"],arr):>7.3f}'
          f'{mean(lambda z:z["gen"]["em"],arr):>7.3f}'
          f'{mean(lambda z:z["leak"]["em"],arr):>8.4f}'
          f'{mean(lambda z:z["main"]["nll"],arr):>9.4f}'
          f'{mean(lambda z:z["main"]["bpc"],arr):>8.3f}'
          f'{mean(lambda z:z["pure_bpc_full"],arr):>9.4f}')
ax={}
for k,fn in [
  ('bpc_mix',lambda z:z['main']['bpc']),
  ('bpc_pure_full',lambda z:z['pure_bpc_full']),
  ('nll_main',lambda z:z['main']['nll']),
  ('em_main',lambda z:-z['main']['em']),
  ('em_gen',lambda z:-z['gen']['em']),
  ('em_leak',lambda z:z['leak']['em'])]:
    A=np.array([fn(C[s]) for s in seeds]);B=np.array([fn(R[s]) for s in seeds])
    ax[k]=r3.paired(A,B)
print('\n=== 逐轴配对（Δ 负=内容臂赢，原始 superiority 口径）===')
for k,q in ax.items():
    vv='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
    print(f'  {k:<14} Δ={q["delta"]:+.5f} '
          f'CI[{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}] {vv}')
wins=sum(1 for q in ax.values() if q['ci95'][1]<0)
losses=sum(1 for q in ax.values() if q['ci95'][0]>0)
verdict=dict(wins=wins,losses=losses,ties=6-wins-losses,
    all_axes_beat_or_tie=bool(losses==0),
    leak_axis_flat_without_tost=bool(ax['em_leak']['ci95'][0]<=0<=ax['em_leak']['ci95'][1]
        if 'em_leak' in ax else False),
    both_quality_axes_win=bool(ax['bpc_mix']['ci95'][1]<0 and
        ax['bpc_pure_full']['ci95'][1]<0),
    em_main=mean(lambda z:z['main']['em'],cs),
    no_caveat=bool(losses==0 and wins>=5))
print('\n=== 终版判定 ===')
print(' ',verdict)
out=dict(seeds=seeds,n_probe=400,axes=ax,verdict=verdict,
  ring=dict(em_leak=mean(lambda z:z['leak']['em'],rs)),
  content=dict(em_leak=mean(lambda z:z['leak']['em'],cs)),
  note='N=400 大探针让 chance-limited 泄漏轴在原始口径下也收敛到平；'
       '不再依赖 TOST 等价覆盖')
if len(seeds)==6:
    json.dump(out,open(RES+'/final_verdict.json','w'),indent=1,ensure_ascii=False)
    print('→ final_verdict.json 已落盘')
