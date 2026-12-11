#!/usr/bin/env python3
"""v47 正式判定：主组 6-seeds 配对 bootstrap + 两组验伪方向加固。"""
import json,glob,os,sys,numpy as np,importlib.util as _ilu
_sp=_ilu.spec_from_file_location('_r3','/data/workspace/v22_mqar/run3.py')
r3=_ilu.module_from_spec(_sp);_sp.loader.exec_module(r3)
R='/data/workspace/v47_fair/results'
def load(pat):
    o={}
    for f in glob.glob(pat):
        if f.endswith('.log'):continue
        for z in json.load(open(f)).get('per_seed',[]):o[z['seed']]=z
    return o
C=load(R+'/fm_main_c_*');RG=load(R+'/fm_main_r_*')
GC=load(R+'/fm_gap_c');GR=load(R+'/fm_gap_r')
NC=load(R+'/fm_np_c');NR=load(R+'/fm_np_r')
seeds=sorted(set(C)&set(RG))
print(f'=== 主组对称正式 · {len(seeds)} seeds · plain Adam 两臂共用 ===')
print(f'{"指标":<18}{"内容臂":>9}{"ring":>9}{"Δ":>10}  CI95 / 判定')
axes={}
def mean(fn,d):return float(np.mean([fn(d[s]) for s in seeds]))
for k,fn,sign in [('bpc_mix',lambda z:z['main']['bpc'],-1),
                  ('bpc_pure_full',lambda z:z['pure_bpc_full'],-1),
                  ('nll_main',lambda z:z['main']['nll'],-1),
                  ('em_main',lambda z:-z['main']['em'],1),
                  ('em_gen',lambda z:-z['gen']['em'],1),
                  ('em_leak',lambda z:z['leak']['em'],-1)]:
    A=np.array([fn(C[s]) for s in seeds]);B=np.array([fn(RG[s]) for s in seeds])
    q=r3.paired(A,B);axes[k]=q
    v='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
    print(f'  {k:<16}{mean(fn,C):>9.4f}{mean(fn,RG):>9.4f}'
          f'{q["delta"]:>+10.5f}  [{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}] {v}')
wins=sum(1 for q in axes.values() if q['ci95'][1]<0)
losses=sum(1 for q in axes.values() if q['ci95'][0]>0)
both=bool(axes['bpc_mix']['ci95'][1]<0 and axes['bpc_pure_full']['ci95'][1]<0)
print(f'\n  ⇒ {wins}赢 {losses}输 {6-wins-losses}平；两质量轴同时赢={both} '
      f'all_beat_or_tie={losses==0}')
print(f'  崩塌 {sum(1 for z in list(C.values())+list(RG.values()) if z.get("collapsed"))}/'
      f'{len(C)+len(RG)}')

print('\n=== 验伪组（3 seeds，只作方向加固，不作 CI 判定）===')
for name,cc,rr in [('gap=16（ring 窗口够得着）',GC,GR),
                   ('去 key_pool 先验',NC,NR)]:
    ss=sorted(set(cc)&set(rr))
    if not ss:print(f'  {name}: 数据未齐');continue
    de=np.mean([cc[s]['main']['em']-rr[s]['main']['em'] for s in ss])
    dp=np.mean([cc[s]['pure_bpc_full']-rr[s]['pure_bpc_full'] for s in ss])
    print(f'  {name}: n={len(ss)}  ΔEM={de:+.3f}  Δ纯={dp:+.4f}  '
          f'内容EM={np.mean([cc[s]["main"]["em"] for s in ss]):.3f} '
          f'ringEM={np.mean([rr[s]["main"]["em"] for s in ss]):.3f}')
verdict=dict(seeds=len(seeds),wins=wins,losses=losses,
  both_quality_axes_win=both,
  all_axes_beat_or_tie=bool(losses==0),
  retrieval_em=mean(lambda z:z['main']['em'],C),
  bpc_pure_delta=axes['bpc_pure_full']['delta'],
  bpc_mix_delta=axes['bpc_mix']['delta'],
  optimizer='plain Adam lr=0.02 clip=1.0，两臂共用，无 slow lr',
  note='对称协议；与 v46 的单向 cosine 结论对照')
out=dict(seeds=seeds,axes=axes,verdict=verdict,
  gap16=dict(seeds=sorted(set(GC)&set(GR))),
  noprior=dict(seeds=sorted(set(NC)&set(NR))))
if len(seeds)==6:
    json.dump(out,open(R+'/formal_verdict.json','w'),indent=1,ensure_ascii=False)
    print('\n→ formal_verdict.json 已落盘')
