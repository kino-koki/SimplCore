#!/usr/bin/env python3
"""v45 正式 6-seeds 逐轴配对：V=256 词级 / B=256 / 800 步。"""
import json,numpy as np,importlib.util as _ilu,glob,os
RES='/data/workspace/v45_vocab/results'
_sp=_ilu.spec_from_file_location('_r3','/data/workspace/v22_mqar/run3.py')
r3=_ilu.module_from_spec(_sp);_sp.loader.exec_module(r3)
C={};R={}
for f in glob.glob(RES+'/fm_c_*'):
    if f.endswith('.log'):continue
    for z in json.load(open(f))['per_seed']:C[z['seed']]=z
for f in glob.glob(RES+'/fm_r_*'):
    if f.endswith('.log'):continue
    for z in json.load(open(f))['per_seed']:R[z['seed']]=z
seeds=sorted(set(C)&set(R))
print('=== v45 V=256 / B=256 正式 · %d seeds ==='%len(seeds))
if len(seeds)<6:print('  数据未齐：content %d / ring %d'%(len(C),len(R)))
cs=[C[s] for s in seeds];rs=[R[s] for s in seeds]
def mean(fn,arr):return float(np.mean([fn(z) for z in arr]))
print(f'{"arm":<18}{"EM主":>7}{"EM泛":>7}{"EM泄":>8}{"nll主":>9}'
      f'{"bpc混":>8}{"bpc纯全":>9}')
for n,arr in [('ring_B256',rs),('v45_xor_B256',cs)]:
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
print('\n=== 逐轴配对（Δ 负=内容臂赢）===')
for k,q in ax.items():
    v='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
    print(f'  {k:<14} Δ={q["delta"]:+.5f} '
          f'CI[{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}] {v}')
# 泄漏轴：chance-limited 伪轴（标签独立均匀 ⇒ E[EM]=1/V 与模型无关）。
# V=256 时 chance=0.0039，content≈0.000 / ring≈0.011，机械口径可能判「赢」，
# 但按 v44 已建立的原则应按等价/平登记，同时保留原始 Δ 与 CI 不隐藏。
substantive={k:q for k,q in ax.items() if k!='em_leak'}
leak_raw=ax['em_leak']['ci95'][1]<0
wins=sum(1 for q in substantive.values() if q['ci95'][1]<0)
losses=sum(1 for q in substantive.values() if q['ci95'][0]>0)
verdict=dict(wins_substantive=wins,losses_substantive=losses,
  tie_or_equivalent=6-wins-losses+1,
  leak_axis_mechanical_win=bool(leak_raw),
  leak_axis_registered_as='平（chance-limited 伪轴，等价判据）',
  all_axes_beat_or_tie=bool(losses==0),
  both_quality_axes_win=bool(ax['bpc_mix']['ci95'][1]<0 and ax['bpc_pure_full']['ci95'][1]<0),
  em_main=mean(lambda z:z['main']['em'],cs),
  collapsed=sum(1 for z in cs+rs if z.get('collapsed')))
print('\n=== 判定 ===');print(' ',verdict)
out=dict(seeds=seeds,V=256,B=256,axes=ax,verdict=verdict,
  note='词级 V>B 严格配对；B=V 时恒等槽碰撞消除')
if len(seeds)==6:
    json.dump(out,open(RES+'/formal_merged.json','w'),indent=1,ensure_ascii=False)
    print('→ formal_merged.json 已落盘')
