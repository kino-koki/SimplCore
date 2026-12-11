#!/usr/bin/env python3
import glob,json
rows=[]
for f in glob.glob('/data/workspace/v52_alloc/results/g_*.json'):
    d=json.load(open(f));z=d['per_seed'][0];z['meta']=d['meta'];rows.append(z)
print('已落盘:',len(rows),'/16')
if rows:
    print('\n=== bpc纯 最优 12（对照 TF最优 3.3758 / v50块 3.6774）===')
    for z in sorted(rows,key=lambda q:q['pure_bpc_full'])[:12]:
        m=z['meta']
        print(f"  {m['tag']:<20} bind={m['bind']:<5} H={m['half']:<3} q={m['qctx']:<4} "
              f"EM={z['main']['em']:.3f} 纯={z['pure_bpc_full']:.4f} 混={z['main']['bpc']:.4f}")
    print('\n=== 按 bind / HALF 分组均值 ===')
    for key in ('bind','half'):
        for val in sorted(set(z['meta'][key] for z in rows),key=str):
            s=[z for z in rows if z['meta'][key]==val]
            print(f'  {key}={str(val):<6} n={len(s)} '
                  f'纯={sum(z["pure_bpc_full"] for z in s)/len(s):.4f} '
                  f'EM={sum(z["main"]["em"] for z in s)/len(s):.3f}')
