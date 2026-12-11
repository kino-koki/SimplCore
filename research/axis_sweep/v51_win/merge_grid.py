#!/usr/bin/env python3
import glob,json
rows=[]
for f in glob.glob('/data/workspace/v51_win/results/g_*.json'):
    d=json.load(open(f));z=d['per_seed'][0];z['meta']=d['meta'];rows.append(z)
print('已落盘:',len(rows),'/16')
if rows:
    print('\n=== bpc纯 最优 10（对照 TF最优 3.3758 / 内容块 3.6774）===')
    for z in sorted(rows,key=lambda q:q['pure_bpc_full'])[:10]:
        m=z['meta']
        print(f"  {m['tag']:<18} stride={m['stride']:<5} bind={m['bind']:<5} "
              f"EM={z['main']['em']:.3f} 纯={z['pure_bpc_full']:.4f} 混={z['main']['bpc']:.4f}")
    print('\n=== EM主 最优 6 ===')
    for z in sorted(rows,key=lambda q:-q['main']['em'])[:6]:
        m=z['meta'];print(f"  {m['tag']:<18} EM={z['main']['em']:.3f} 纯={z['pure_bpc_full']:.4f}")
    print('\n=== 按 stride 分组 ===')
    for sk in ('dense','2','3','4'):
        s=[z for z in rows if z['meta']['stride']==sk]
        if s:print(f'  stride={sk:<5} n={len(s)} 纯={sum(z["pure_bpc_full"] for z in s)/len(s):.4f} '
                   f'EM={sum(z["main"]["em"] for z in s)/len(s):.3f}')
    print('\n=== 按 bind 分组 ===')
    for bd in ('full','noO','noQ','noV'):
        s=[z for z in rows if z['meta']['bind']==bd]
        if s:print(f'  bind={bd:<5} n={len(s)} 纯={sum(z["pure_bpc_full"] for z in s)/len(s):.4f} '
                   f'EM={sum(z["main"]["em"] for z in s)/len(s):.3f}')
