#!/usr/bin/env python3
"""v67 判定：严格同 800 步 + 长度外推轴。"""
import json,glob,sys,numpy as np,importlib.util as _ilu
_sp=_ilu.spec_from_file_location('_r3','/data/workspace/v22_mqar/run3.py')
r3=_ilu.module_from_spec(_sp);_sp.loader.exec_module(r3)
R='/data/workspace/v67_step/results'
def load(pat):
    o={}
    for f in glob.glob(pat):
        if f.endswith('.log') or 'verdict' in f:continue
        for z in json.load(open(f)).get('per_seed',[]):o[z['seed']]=z
    return o
C=load(R+'/c_*.json');F=load(R+'/f_*.json')
seeds=sorted(set(C)&set(F));EXT=[128,256,512,1024]
print(f'=== v67 严格同 800 步 · {len(seeds)} seeds ===')
print('  两臂: cosine 800步 / 参数12160 / 状态16384B / FLOPs O(L·B) / 同探针')
KEYS=[('bpc_mix',lambda z:z['main']['bpc']),('bpc_pure_full',lambda z:z['pure_bpc_full']),
      ('nll_main',lambda z:z['main']['nll']),('em_main',lambda z:-z['main']['em']),
      ('em_gen',lambda z:-z['gen']['em'])]
mean=lambda f,d:float(np.mean([f(d[s]) for s in seeds]))
axes={};print('\n=== 内容臂 vs 对等基线（严格同 800 步），负=内容臂赢 ===')
for k,f in KEYS:
    A=np.array([f(C[s]) for s in seeds]);B=np.array([f(F[s]) for s in seeds])
    q=r3.paired(A,B);axes[k]=q
    v='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
    print(f'  {k:<16} 内容臂={mean(f,C):.4f} 基线={mean(f,F):.4f} '
          f'Δ={q["delta"]:+.5f} CI[{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}] {v}')
A=np.array([C[s]['leak400']['em'] for s in seeds]);B=np.array([F[s]['leak400']['em'] for s in seeds])
q=r3.paired(A,B);axes['leak400']=q
print(f'  {"leak400":<16} 内容臂={A.mean():.4f} 基线={B.mean():.4f} '
      f'Δ={q["delta"]:+.5f} CI[{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}] '
      f'{"赢" if q["ci95"][1]<0 else ("输" if q["ci95"][0]>0 else "平")}')
core=[axes[k] for k,_ in KEYS]
w=sum(1 for q in core if q['ci95'][1]<0);l=sum(1 for q in core if q['ci95'][0]>0)
print(f'\n  实质五轴 ⇒ {w}赢 {l}输 {5-w-l}平')
both=bool(axes['bpc_mix']['ci95'][1]<0 and axes['bpc_pure_full']['ci95'][1]<0)
print(f'  ★ 两质量轴同时赢 = {both}')
print(f'  ★ 泄漏轴原始口径平 = {q["ci95"][0]<=0<=q["ci95"][1]}')
print('\n=== 长度外推轴（训练仅 L=128）===')
ext={}
for L in EXT:
    k=str(L)
    ae=np.array([C[s]['ext'][k]['em'] for s in seeds]);be=np.array([F[s]['ext'][k]['em'] for s in seeds])
    an=np.array([C[s]['ext'][k]['nll'] for s in seeds]);bn=np.array([F[s]['ext'][k]['nll'] for s in seeds])
    qe=r3.paired(-ae,-be);qn=r3.paired(an,bn);ext[k]=dict(em=qe,nll=qn,
        c_em=float(ae.mean()),f_em=float(be.mean()),c_nll=float(an.mean()),f_nll=float(bn.mean()))
    ve='赢' if qe['ci95'][1]<0 else ('输' if qe['ci95'][0]>0 else '平')
    vn='赢' if qn['ci95'][1]<0 else ('输' if qn['ci95'][0]>0 else '平')
    print(f'  L={L:<5} EM {ae.mean():.3f} vs {be.mean():.3f} Δ={qe["delta"]:+.4f} {ve} | '
          f'nll {an.mean():.3f} vs {bn.mean():.3f} Δ={qn["delta"]:+.4f} {vn}')
decay=lambda d,k:[d[s]['ext'][k]['em'] for s in seeds]
c0=np.array([C[s]['ext']['128']['em'] for s in seeds]);c3=np.array([C[s]['ext']['1024']['em'] for s in seeds])
f0=np.array([F[s]['ext']['128']['em'] for s in seeds]);f3=np.array([F[s]['ext']['1024']['em'] for s in seeds])
print(f'  128→1024 衰减: 内容臂 {c0.mean()-c3.mean():+.4f} | 基线 {f0.mean()-f3.mean():+.4f}')
verdict=dict(seeds=len(seeds),equal_steps=True,steps=800,
  equal_budget=True,param_count=12160,state_bytes=16384,flops='O(L·B)',
  wins=w,losses=l,ties=5-w-l,both_quality_win=both,
  retrieval_win=bool(axes['em_main']['ci95'][1]<0),
  leak400_tie_raw=bool(axes['leak400']['ci95'][0]<=0<=axes['leak400']['ci95'][1]),
  our_bpc_pure=mean(lambda z:z['pure_bpc_full'],C),
  fair_bpc_pure=mean(lambda z:z['pure_bpc_full'],F),
  our_em=mean(lambda z:z['main']['em'],C),fair_em=mean(lambda z:z['main']['em'],F),
  ext_em_win=sum(1 for k in ext if ext[k]['em']['ci95'][1]<0),
  ext_decay_content=float(c0.mean()-c3.mean()),ext_decay_fair=float(f0.mean()-f3.mean()),
  wall_content=float(np.mean([C[s]['wall'] for s in seeds])),
  wall_fair=float(np.mean([F[s]['wall'] for s in seeds])))
print('\n  判定:',json.dumps({k:(round(v,5) if isinstance(v,float) else v) for k,v in verdict.items()},ensure_ascii=False))
if len(seeds)==6:
    json.dump(dict(seeds=seeds,axes=axes,ext=ext,verdict=verdict),
              open(R+'/final_verdict.json','w'),indent=1,ensure_ascii=False)
    print('  → final_verdict.json 已落盘')
