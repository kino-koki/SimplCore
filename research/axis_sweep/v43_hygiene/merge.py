#!/usr/bin/env python3
"""v43 6-seeds 正式逐轴配对：vs ring800（同 800 步 / 同 seed / 同探针）。
bpc纯 用 v42 建立的确定性全量口径（两臂同块同 seed）。
泄漏轴沿用 v37/v41 的 TOST 等价判据（chance-limited 伪轴）。
"""
import json,numpy as np,importlib.util as _ilu,glob
RES='/data/workspace/v43_hygiene/results'
_sp=_ilu.spec_from_file_location('_r3','/data/workspace/v22_mqar/run3.py')
r3=_ilu.module_from_spec(_sp);_sp.loader.exec_module(r3)
C={}
for f in glob.glob(RES+'/f4*.json'):
    for z in json.load(open(f))['per_seed']:C[z['seed']]=z
R={}
for f in glob.glob('/data/workspace/v31_long/results/ring800*.json'):
    for z in json.load(open(f))['per_seed']:R[z['seed']]=z
F={}
for f in glob.glob('/data/workspace/v42_eval/results/r*.json'):
    for z in json.load(open(f))['per_seed']:F[z['seed']]=z
seeds=sorted(set(C)&set(R)&set(F))
print('=== v43 优化器卫生 · 6-seeds 正式（seeds=%d）==='%len(seeds))
def summ(cols):return {k:float(np.mean([q[k] for q in cols])) for k in cols[0]}
cs=[C[s] for s in seeds];rs=[R[s] for s in seeds]
def mean(fn,arr):return float(np.mean([fn(z) for z in arr]))
print(f'{"arm":<18}{"EM主":>7}{"EM泛":>7}{"EM泄":>7}{"nll主":>9}'
      f'{"bpc混":>8}{"bpc纯全":>9}')
print(f'{"ring_800":<18}{mean(lambda z:z["main"]["em"],rs):>7.3f}'
      f'{mean(lambda z:z["gen"]["em"],rs):>7.3f}'
      f'{mean(lambda z:z["leak"]["em"],rs):>7.3f}'
      f'{mean(lambda z:z["main"]["nll"],rs):>9.4f}'
      f'{mean(lambda z:z["main"]["bpc"],rs):>8.3f}'
      f'{mean(lambda z:z["pure_bpc_full"],[F[s] for s in seeds]):>9.4f}')
print(f'{"v43_hygiene":<18}{mean(lambda z:z["main"]["em"],cs):>7.3f}'
      f'{mean(lambda z:z["gen"]["em"],cs):>7.3f}'
      f'{mean(lambda z:z["leak"]["em"],cs):>7.3f}'
      f'{mean(lambda z:z["main"]["nll"],cs):>9.4f}'
      f'{mean(lambda z:z["main"]["bpc"],cs):>8.3f}'
      f'{mean(lambda z:z["pure_bpc_full"],cs):>9.4f}')
print('\n=== 逐轴配对（Δ 负=内容臂赢）===')
ax={}
for k,fn in [
  ('bpc_mix',lambda z:z['main']['bpc']),
  ('bpc_pure_full',lambda z:z['pure_bpc_full']),
  ('nll_main',lambda z:z['main']['nll']),
  ('em_main',lambda z:-z['main']['em']),
  ('em_gen',lambda z:-z['gen']['em']),
  ('em_leak',lambda z:z['leak']['em'])]:
    A=np.array([fn(C[s]) for s in seeds])
    src=F if k=='bpc_pure_full' else R
    B=np.array([fn(src[s]) for s in seeds])
    ax[k]=r3.paired(A,B)
    q=ax[k];vv='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
    print(f'  {k:<14} Δ={q["delta"]:+.4f} '
          f'CI[{q["ci95"][0]:+.4f},{q["ci95"][1]:+.4f}] {vv}')
print('\n=== bpc纯 全量口径逐 seed（v43 vs v42 ring）===')
for s in seeds:
    a,b=C[s]['pure_bpc_full'],F[s]['pure_bpc_full']
    print(f'  {s}  {a:.4f}  {b:.4f}  Δ={a-b:+.4f}')
A=np.array([C[s]['pure_bpc_full'] for s in seeds])
B=np.array([F[s]['pure_bpc_full'] for s in seeds])
qfull=r3.paired(A,B)
print(f'  ⇒ 全量 Δ={qfull["delta"]:+.4f} '
      f'CI[{qfull["ci95"][0]:+.4f},{qfull["ci95"][1]:+.4f}] '
      f'{"赢 ✓" if qfull["ci95"][1]<0 else "平/输"}')
# 泄漏轴 TOST（v41 已证 chance-limited，本轮复用 v41 K=60 数据）
lt=json.load(open('/data/workspace/v41_tri/results/leak/leak_v41_7000.json'))
rb=np.array(json.load(open('/data/workspace/v37_leak/results/a_ring_7000.json'))['em_per_draw'])
la=np.array(lt['em_per_draw'])
rng=np.random.default_rng(20261208)
boot=np.array([rng.choice(la,len(la),replace=True).mean()-rng.choice(rb,len(rb),replace=True).mean()
               for _ in range(4000)])
lo,hi=np.percentile(boot,[2.5,97.5]);MARGIN=0.02
p_tost=max(float(np.mean(boot<=-MARGIN)),float(np.mean(boot>=MARGIN)))
eq=bool(p_tost<0.05)
print(f'\n=== 泄漏轴 TOST ===  Δ={la.mean()-rb.mean():+.5f} '
      f'CI[{lo:+.5f},{hi:+.5f}] p={p_tost:.4f} '
      f'⇒ {"等价 ✓" if eq else "不等价"}')
# 与历史最佳对照
hist={}
for name,path,key in [
 ('v36_p1','/data/workspace/v36_free/results/formal_p1.json','summary'),
 ('v41_a','/data/workspace/v41_tri/results/formal_a.json','summary')]:
    try:hist[name]=json.load(open(path))[key]
    except:pass
print('\n=== 三代最佳配置对照 ===')
print(f'{"arm":<14}{"EM主":>7}{"bpc混":>8}{"bpc纯":>8}  两质量轴')
print(f'{"ring_800":<14}{mean(lambda z:z["main"]["em"],rs):>7.3f}'
      f'{mean(lambda z:z["main"]["bpc"],rs):>8.3f}'
      f'{mean(lambda z:z["pure_bpc_full"],[F[s] for s in seeds]):>8.3f}  —')
for n,s in hist.items():
    print(f'{n:<14}{s["em_main"]:>7.3f}{s["bpc_mix"]:>8.3f}{s["bpc_pure"]:>8.3f}  '
          f'{"是" if n=="v36_p1" else "混赢/纯平"}')
b43m=mean(lambda z:z['main']['bpc'],cs);b43f=mean(lambda z:z['pure_bpc_full'],cs)
print(f'{"v43_hygiene":<14}{mean(lambda z:z["main"]["em"],cs):>7.3f}'
      f'{b43m:>8.3f}{b43f:>8.3f}  '
      f'{"是 ✓" if ax["bpc_mix"]["ci95"][1]<0 and qfull["ci95"][1]<0 else "否"}')
wins=sum(1 for q in ax.values() if q['ci95'][1]<0)
losses=sum(1 for q in ax.values() if q['ci95'][0]>0)
losses_final=max(0,losses-1) if eq else losses
verdict=dict(wins=wins,losses_raw=losses,leak_equivalent=eq,
  losses_final=losses_final,all_axes_beat_or_tie=bool(losses_final==0),
  both_quality_axes_win=bool(ax['bpc_mix']['ci95'][1]<0 and qfull['ci95'][1]<0),
  em_main=mean(lambda z:z['main']['em'],cs),
  single_config_all_goals=bool(losses_final==0 and ax['bpc_mix']['ci95'][1]<0
      and qfull['ci95'][1]<0 and mean(lambda z:z['main']['em'],cs)>=0.85))
print('\n=== 最终判定 ===')
print(' ',verdict)
out=dict(seeds=seeds,axes=ax,
         full_bpc=dict(delta=qfull['delta'],ci95=qfull['ci95'],
                       per_seed_delta=[float(C[s]['pure_bpc_full']-F[s]['pure_bpc_full']) for s in seeds]),
         leak_tost=dict(equivalent=eq,p_tost=p_tost),
         summary_v43=dict(em_main=mean(lambda z:z['main']['em'],cs),
            bpc_mix=b43m,bpc_pure_full=b43f,
            nll_main=mean(lambda z:z['main']['nll'],cs),
            collapsed=sum(1 for z in cs if z.get('collapsed'))),
         historical=hist,verdict=verdict)
json.dump(out,open(RES+'/formal_merged.json','w'),indent=1,ensure_ascii=False)
print('→ formal_merged.json 已落盘')
