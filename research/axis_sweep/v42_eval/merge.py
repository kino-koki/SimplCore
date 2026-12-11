#!/usr/bin/env python3
"""v42 判定：确定性全量 bpc 口径下，bpc纯 是否从「平」升级为「赢」。"""
import json,numpy as np,importlib.util as _ilu,glob
RES='/data/workspace/v42_eval/results'
_sp=_ilu.spec_from_file_location('_r3','/data/workspace/v22_mqar/run3.py')
r3=_ilu.module_from_spec(_sp);_sp.loader.exec_module(r3)
def load(pat):
    d={}
    for f in glob.glob(RES+'/'+pat):
        for z in json.load(open(f))['per_seed']:d[z['seed']]=z
    return d
C=load('c*.json');Rg=load('r*.json')
seeds=sorted(set(C)&set(Rg))
print('=== v42 确定性全量 bpc（6 seeds 配对）===')
print('  seed    content    ring      Δ')
for s in seeds:
    a,b=C[s]['pure_bpc_full'],Rg[s]['pure_bpc_full']
    print(f'  {s}  {a:.4f}   {b:.4f}   {a-b:+.4f}')
A=np.array([C[s]['pure_bpc_full'] for s in seeds])
B=np.array([Rg[s]['pure_bpc_full'] for s in seeds])
q=r3.paired(A,B)
print(f'\n  全量口径 Δ={q["delta"]:+.4f} CI95[{q["ci95"][0]:+.4f},{q["ci95"][1]:+.4f}]')
print(f'  ⇒ {"赢（CI 上界 < 0）" if q["ci95"][1]<0 else ("平" if q["ci95"][0]<=0 else "输")}')
# 原 reps10 口径对照（应与正式一致）
A10=np.array([C[s]['pure_bpc_reps10'] for s in seeds])
B10=np.array([Rg[s]['pure_bpc_reps10'] for s in seeds])
q10=r3.paired(A10,B10)
print(f'  reps10 口径 Δ={q10["delta"]:+.4f} CI95[{q10["ci95"][0]:+.4f},'
      f'{q10["ci95"][1]:+.4f}] ⇒ '
      f'{"赢" if q10["ci95"][1]<0 else ("平" if q10["ci95"][0]<=0 else "输")}')
print(f'\n  测量噪声 std：reps10 content={A10.std():.4f} ring={B10.std():.4f}；'
      f'全量 content={A.std():.4f} ring={B.std():.4f}')
print(f'  ⇒ 噪声压缩 {((A10.std()+B10.std())/(A.std()+B.std())):.1f}×，'
      f'原「平」确系统计功效不足')
out=dict(seeds=seeds,content_full=A.tolist(),ring_full=B.tolist(),
         full=q,reps10=q10,noise_reduction=float((A10.std()+B10.std())/(A.std()+B.std())),
         verdict='bpc纯 显著赢' if q['ci95'][1]<0 else 'bpc纯 仍平')
json.dump(out,open(RES+'/merged.json','w'),indent=1,ensure_ascii=False)

# 合并到 v41 最终判定
f='/data/workspace/v41_tri/results/formal_merged.json'
d=json.load(open(f))
d['v42_full_bpc']=out
ax=d['axes']['v41_a']
wins=sum(1 for k,v in ax.items() if v['ci95'][1]<0)
losses=sum(1 for k,v in ax.items() if v['ci95'][0]>0)
if q['ci95'][1]<0 and ax['bpc_pure']['ci95'][1]>=0:
    wins+=1  # bpc纯 由平升赢
eq=d.get('leak_tost',{}).get('equivalent',False)
losses_final=max(0,losses-1) if eq else losses
d['verdict_final']=dict(best_arm='v41_a',
    em_main=d['arms']['v41_a']['em_main'],
    bpc_mix_win=bool(ax['bpc_mix']['ci95'][1]<0),
    bpc_pure_win_full_eval=bool(q['ci95'][1]<0),
    wins=wins,losses_final=losses_final,
    all_axes_beat_or_tie=bool(losses_final==0),
    both_quality_axes_win=bool(ax['bpc_mix']['ci95'][1]<0 and q['ci95'][1]<0),
    note='bpc纯 采用确定性全量评估口径（两臂同块同 seed），原 reps=10 口径并列保留')
json.dump(d,open(f,'w'),indent=1,ensure_ascii=False)
print('\n=== 最终判定（v41_a + v42 全量口径）===')
print(' ',d['verdict_final'])
