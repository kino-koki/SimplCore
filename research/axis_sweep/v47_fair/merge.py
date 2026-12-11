#!/usr/bin/env python3
"""v47 合并：9×2 对称优化器网格 + gap 扫描 + 去先验。"""
import json,glob,os,sys,numpy as np
R='/data/workspace'
OUT='/data/workspace/v47_fair/results'
def load(pat):
    d={}
    for f in glob.glob(pat):
        if f.endswith('.log'):continue
        z=json.load(open(f));d[z['tag']]=z
    return d
RC=load(R+'/v47_fair/results/c_*.json')       # 内容臂 9 配置
RR=load(R+'/v46_audit/results/r_*.json')      # ring 9 配置（v46 已落盘）
T=load(R+'/v47_fair/results/t_*.json')        # gap / 去先验

print('=== 1. 9×2 对称优化器网格（1-seed 定向，只看方向）===')
print(f'{"config":<20}{"内容EM":>8}{"ringEM":>8}{"ΔEM":>8}'
      f'{"内容纯":>9}{"ring纯":>9}{"Δ纯":>9}{"判定":>10}')
grid=[]
keys=['plain_base','cosine_base','warmup_base','threestage_base',
      'lr05','lr20','lr30','clip05','clip20']
for k in keys:
    c=RC.get(k);r=RR.get(k)
    if not c or not r:
        print(f'  {k:<20} 缺数据 c={bool(c)} r={bool(r)}');continue
    de=c['main']['em']-r['main']['em']
    dp=c['pure_bpc_full']-r['pure_bpc_full']
    verdict=('检索赢/质量赢' if de>0.3 and dp<0 else
             '检索赢/质量输' if de>0.3 else '检索优势消失')
    print(f'  {k:<20}{c["main"]["em"]:>8.3f}{r["main"]["em"]:>8.3f}{de:>+8.3f}'
          f'{c["pure_bpc_full"]:>9.4f}{r["pure_bpc_full"]:>9.4f}{dp:>+9.4f}{verdict:>14}')
    grid.append(dict(config=k,d_em=de,d_bpc_pure=dp,
                     c_em=c['main']['em'],r_em=r['main']['em'],
                     c_bpc=c['pure_bpc_full'],r_bpc=r['pure_bpc_full']))
if grid:
    em_w=sum(1 for g in grid if g['d_em']>0.3)
    q_w=sum(1 for g in grid if g['d_bpc_pure']<0)
    print(f'\n  ⇒ {len(grid)} 个同等配置：检索 EM 赢 {em_w}/{len(grid)}，'
          f'bpc纯 赢 {q_w}/{len(grid)}')
    print(f'    ΔEM 范围 [{min(g["d_em"] for g in grid):+.3f}, '
          f'{max(g["d_em"] for g in grid):+.3f}]；'
          f'Δ纯 范围 [{min(g["d_bpc_pure"] for g in grid):+.4f}, '
          f'{max(g["d_bpc_pure"] for g in grid):+.4f}]')

print('\n=== 2. gap 扫描（任务设计验伪）===')
print(f'{"gap":>6}{"内容EM":>9}{"ringEM":>9}{"ΔEM":>9}{"内容纯":>10}{"ring纯":>10}')
gaps=[16,32,48,64,96]
gap_rows=[]
for g in gaps:
    c=T.get(f'gap{g}_content');r=T.get(f'gap{g}_ring')
    if g==96:
        c=RC.get('plain_base') or c;r=RR.get('plain_base') or r
    if not c or not r:
        print(f'  {g:>6} 缺数据');continue
    de=c['main']['em']-r['main']['em']
    print(f'  {g:>6}{c["main"]["em"]:>9.3f}{r["main"]["em"]:>9.3f}{de:>+9.3f}'
          f'{c["pure_bpc_full"]:>10.4f}{r["pure_bpc_full"]:>10.4f}')
    gap_rows.append(dict(gap=g,d_em=de,c_em=c['main']['em'],r_em=r['main']['em']))

print('\n=== 3. 去 key_pool 先验 ===')
c=T.get('noprior_content');r=T.get('noprior_ring')
if c and r:
    print(f'  内容 EM={c["main"]["em"]:.3f}  ring EM={r["main"]["em"]:.3f}  '
          f'Δ={c["main"]["em"]-r["main"]["em"]:+.3f}')
    print(f'  内容 纯={c["pure_bpc_full"]:.4f}  ring 纯={r["pure_bpc_full"]:.4f}  '
          f'Δ={c["pure_bpc_full"]-r["pure_bpc_full"]:+.4f}')
    np_=dict(d_em=c['main']['em']-r['main']['em'],
             d_bpc_pure=c['pure_bpc_full']-r['pure_bpc_full'])
else:
    print('  缺数据');np_=None

json.dump(dict(grid=grid,gap=gap_rows,noprior=np_),
          open(OUT+'/merged.json','w'),indent=1,ensure_ascii=False)
print('\n→ merged.json 已落盘')
