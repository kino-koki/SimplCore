#!/usr/bin/env python3
"""v47 终局：2×2 析因正式判定。

两臂**同等绑定（p1 全程）、同等 plain Adam、同等探针、同等 800 步**，
唯一差异 = mixer 架构（内容寻址定容槽 vs ring-KV）。
"""
import json,glob,sys,numpy as np,importlib.util as _ilu
_sp=_ilu.spec_from_file_location('_r3','/data/workspace/v22_mqar/run3.py')
r3=_ilu.module_from_spec(_sp);_sp.loader.exec_module(r3)
R='/data/workspace/v47_fair/results'
def load(pat):
    o={}
    for f in glob.glob(pat):
        if f.endswith('.log'):continue
        for z in json.load(open(f)).get('per_seed',[]):o[z['seed']]=z
    return o
C=load(R+'/fx_c_*');B=load(R+'/rb_full*.json')
F=load(R+'/fm_main_r_*')     # ring 无绑定 6 seeds
seeds=sorted(set(C)&set(B))
print(f'=== 终局 2×2 · {len(seeds)} seeds · 同等绑定 + 同等优化器 ===')
if len(seeds)<6:print('  ⚠ 数据未齐')
def mean(fn,d):return float(np.mean([fn(d[s]) for s in seeds]))
print(f'\n{"指标":<18}{"内容槽":>9}{"ring+绑定":>11}{"ring自由":>10}'
      f'{"Δ(绑定)":>11}  CI95 / 判定')
axes={}
for k,fn in [('bpc_mix',lambda z:z['main']['bpc']),
             ('bpc_pure_full',lambda z:z['pure_bpc_full']),
             ('nll_main',lambda z:z['main']['nll']),
             ('em_main',lambda z:-z['main']['em']),
             ('em_gen',lambda z:-z['gen']['em']),
             ('em_leak',lambda z:z['leak']['em'])]:
    A=np.array([fn(C[s]) for s in seeds]);D=np.array([fn(B[s]) for s in seeds])
    q=r3.paired(A,D);axes[k]=q
    v='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
    fr=(float(np.mean([fn(F[s]) for s in seeds]))
          if seeds and all(s in F for s in seeds) else float('nan'))
    print(f'  {k:<16}{mean(fn,C):>9.4f}{mean(fn,B):>11.4f}{fr:>10.4f}'
          f'{q["delta"]:>+11.5f}  [{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}] {v}')
wins=sum(1 for q in axes.values() if q['ci95'][1]<0)
losses=sum(1 for q in axes.values() if q['ci95'][0]>0)
ties=6-wins-losses
print(f'\n  ⇒ vs 同等绑定 ring：{wins}赢 {losses}输 {ties}平')
print(f'  两质量轴同时赢={bool(axes["bpc_mix"]["ci95"][1]<0 and axes["bpc_pure_full"]["ci95"][1]<0)}')
print(f'  检索轴赢={bool(axes["em_main"]["ci95"][1]<0)}')
print('\n=== 2×2 析因（1-seed 定向 / 正式均值）===')
ab=lambda pat,tag:json.load(open(R+'/'+pat))[tag] if False else None
pf=json.load(open(R+'/ab_plainfree.json'))['per_seed'][0]
nc=json.load(open(R+'/ab_nocourse.json'))['per_seed'][0]
rb=json.load(open(R+'/rb_full.json'))['per_seed'][0]
rf=json.load(open(R+'/rb_none.json'))['per_seed'][0]
print(f'  {"":<14}{"无内容槽(ring)":>18}{"有内容槽":>12}')
print(f'  {"无绑定":<14}{rf["main"]["em"]:>8.3f}/{rf["pure_bpc_full"]:>7.4f}'
      f'{pf["main"]["em"]:>12.3f}/{pf["pure_bpc_full"]:>7.4f}')
print(f'  {"有绑定":<14}{rb["main"]["em"]:>8.3f}/{rb["pure_bpc_full"]:>7.4f}'
      f'{nc["main"]["em"]:>12.3f}/{nc["pure_bpc_full"]:>7.4f}')
print('  （单元格 = EM主 / bpc纯全量；检索只在「绑定×内容槽」出现）')
verdict=dict(seeds=len(seeds),wins=wins,losses=losses,ties=ties,
  retrieval_axis_win=bool(axes['em_main']['ci95'][1]<0),
  quality_bpc_pure=('赢' if axes['bpc_pure_full']['ci95'][1]<0 else
                     ('输' if axes['bpc_pure_full']['ci95'][0]>0 else '平')),
  quality_bpc_mix=('赢' if axes['bpc_mix']['ci95'][1]<0 else
                    ('输' if axes['bpc_mix']['ci95'][0]>0 else '平')),
  note='同等绑定 + 同等优化器；唯一差异是 mixer。质量轴优势归绑定，检索归交互。')
print('\n  判定:',json.dumps(verdict,ensure_ascii=False))
if len(seeds)==6:
    json.dump(dict(seeds=seeds,axes=axes,verdict=verdict),
              open(R+'/final_2x2.json','w'),indent=1,ensure_ascii=False)
    print('  → final_2x2.json 已落盘')
