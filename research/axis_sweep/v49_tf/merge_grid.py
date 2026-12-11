#!/usr/bin/env python3
"""v49 网格汇总：找完整 Transformer 自身最优配置。"""
import glob,json
rows=[]
for f in glob.glob('/data/workspace/v49_tf/results/g_*.json'):
    try:rows.append(json.load(open(f))['per_seed'][0]) if 'per_seed' in json.load(open(f)) else None
    except:pass
# train.py 输出是 meta+per_seed
rows=[]
for f in glob.glob('/data/workspace/v49_tf/results/g_*.json'):
    d=json.load(open(f));z=d['per_seed'][0];z['meta']=d['meta'];rows.append(z)
print('已落盘:',len(rows),'/32')
if rows:
    print('\n=== bpc纯 最优 10 ===')
    for z in sorted(rows,key=lambda q:q['pure_bpc_full'])[:10]:
        m=z['meta']
        print(f"  {m['tag']:<22} {m['pos_mode']:<6} bind={m['bind']} γ={m['gamma']:<5} "
              f"lr×{m['lr_mult']} EM={z['main']['em']:.3f} 纯={z['pure_bpc_full']:.4f} "
              f"混={z['main']['bpc']:.4f}")
    print('\n=== EM主 最优 10 ===')
    for z in sorted(rows,key=lambda q:-q['main']['em'])[:10]:
        m=z['meta']
        print(f"  {m['tag']:<22} EM={z['main']['em']:.3f} 纯={z['pure_bpc_full']:.4f} "
              f"nll={z['main']['nll']:.4f}")
    print('\n=== 按 pos_mode / bind 分组均值 ===')
    for pm in ('table','rope'):
     for bd in (0,1):
        s=[z for z in rows if z['meta']['pos_mode']==pm and z['meta']['bind']==bd]
        if s:print(f'  {pm:<6} bind={bd}: n={len(s)} '
                   f'EM={sum(z["main"]["em"] for z in s)/len(s):.3f} '
                   f'纯={sum(z["pure_bpc_full"] for z in s)/len(s):.4f} '
                   f'崩塌={sum(z["collapsed"] for z in s)}')
json.dump(dict(n=len(rows),
    best_bpc=min((z['pure_bpc_full'] for z in rows),default=None),
    best_em=max((z['main']['em'] for z in rows),default=None)),
    open('/data/workspace/v49_tf/results/grid_summary.json','w'),indent=1)
