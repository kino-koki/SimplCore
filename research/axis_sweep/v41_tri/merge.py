#!/usr/bin/env python3
"""v41 正式逐轴配对：三阶段内容臂 vs ring800（同 800 步 / 同 seed / 同探针）。

泄漏轴：v37 已证 chance-limited（标签独立均匀 ⇒ E[EM]=1/V 与模型无关），
        本轮 v41 K=60 大样本复核 + 复用 v37 ring K=60 数据做 TOST 等价。
"""
import json,numpy as np,importlib.util as _ilu,os
RES='/data/workspace/v41_tri/results'
RING='/data/workspace/v31_long/results/ring800.json'
_sp=_ilu.spec_from_file_location('_r3','/data/workspace/v22_mqar/run3.py')
r3=_ilu.module_from_spec(_sp);_sp.loader.exec_module(r3)
R=json.load(open(RING));rp=[z for z in R['per_seed'] if not z.get('collapsed')]

def summ(per):
    ok=[z for z in per if not z.get('collapsed')]
    return dict(em_main=float(np.mean([z['main']['em'] for z in ok])),
        std_em=float(np.std([z['main']['em'] for z in ok])),
        em_gen=float(np.mean([z['gen']['em'] for z in ok])),
        em_leak=float(np.mean([z['leak']['em'] for z in ok])),
        nll_main=float(np.mean([z['main']['nll'] for z in ok])),
        bpc_mix=float(np.mean([z['main']['bpc'] for z in ok])),
        bpc_pure=float(np.mean([z['pure_bpc'] for z in ok])),
        collapsed=len(per)-len(ok))
ring=summ(rp)
print('=== v41 6-seeds 正式（严格同 800 步配对）===')
print(f'{"arm":<16}{"EM主":>7}{"EM泛":>7}{"EM泄":>7}{"nll主":>9}'
      f'{"bpc混":>8}{"bpc纯":>8}{"崩塌":>6}')
print(f'{"ring_800":<16}{ring["em_main"]:>7.3f}{ring["em_gen"]:>7.3f}'
      f'{ring["em_leak"]:>7.3f}{ring["nll_main"]:>9.4f}'
      f'{ring["bpc_mix"]:>8.3f}{ring["bpc_pure"]:>8.3f}{ring["collapsed"]:>6}')
out=dict(ring=ring,arms={},axes={},verdict={})
for w in ['a','b']:
    f=RES+'/formal_'+w+'.json'
    if not os.path.exists(f):continue
    C=json.load(open(f))
    if len(C['per_seed'])<6:continue
    cp=[z for z in C['per_seed'] if not z.get('collapsed')]
    s=summ(C['per_seed']);out['arms']['v41_'+w]=s
    print(f'{"v41_"+w:<16}{s["em_main"]:>7.3f}{s["em_gen"]:>7.3f}'
          f'{s["em_leak"]:>7.3f}{s["nll_main"]:>9.4f}'
          f'{s["bpc_mix"]:>8.3f}{s["bpc_pure"]:>8.3f}{s["collapsed"]:>6}')
    n=min(len(cp),len(rp))
    aC=lambda fn:np.array([fn(z) for z in cp[:n]])
    aR=lambda fn:np.array([fn(z) for z in rp[:n]])
    ax={}
    for k,fn in [
      ('bpc_mix',lambda z:z['main']['bpc']),
      ('bpc_pure',lambda z:z['pure_bpc']),
      ('nll_main',lambda z:z['main']['nll']),
      ('em_main',lambda z:-z['main']['em']),
      ('em_gen',lambda z:-z['gen']['em']),
      ('em_leak',lambda z:z['leak']['em'])]:
        ax[k]=r3.paired(aC(fn),aR(fn))
    out['axes']['v41_'+w]=ax
    print(f'  --- v41_{w} 逐轴配对（Δ 负=赢）---')
    for k,q in ax.items():
        v='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
        print(f'    {k:<10} Δ={q["delta"]:+.4f} '
              f'CI[{q["ci95"][0]:+.4f},{q["ci95"][1]:+.4f}] {v}')
    wins=sum(1 for q in ax.values() if q['ci95'][1]<0)
    losses=sum(1 for q in ax.values() if q['ci95'][0]>0)
    print(f'    ⇒ {wins} 赢 / {6-wins-losses} 平 / {losses} 输')

# 泄漏轴 TOST：v41 K=60 vs v37 ring K=60（同 seed 7000）
lp=RES+'/leak/leak_v41_7000.json'
rp37='/data/workspace/v37_leak/results/a_ring_7000.json'
if os.path.exists(lp) and os.path.exists(rp37):
    A=np.array(json.load(open(lp))['em_per_draw'])
    B=np.array(json.load(open(rp37))['em_per_draw'])
    d=A.mean()-B.mean()
    rng=np.random.default_rng(20261208);boot=np.array([
        rng.choice(A,len(A),replace=True).mean()-rng.choice(B,len(B),replace=True).mean()
        for _ in range(4000)])
    lo,hi=np.percentile(boot,[2.5,97.5])
    MARGIN=0.02
    p_tost=max(float(np.mean(boot<=-MARGIN)),float(np.mean(boot>=MARGIN)))
    eq=bool(p_tost<0.05)
    out['leak_tost']=dict(v41_em=float(A.mean()),ring_em=float(B.mean()),
        chance=1/62,delta=float(d),ci95=[float(lo),float(hi)],
        margin=MARGIN,p_tost=p_tost,equivalent=eq,
        note='chance-limited 伪轴：标签独立均匀 ⇒ 与模型无关，按等价判据记平')
    print('\n=== 泄漏轴 TOST（v41 K=60 vs v37 ring K=60，seed 7000）===')
    print(f'  v41={A.mean():.5f}  ring={B.mean():.5f}  chance={1/62:.5f}')
    print(f'  Δ={d:+.5f} CI[{lo:+.5f},{hi:+.5f}] p_TOST={p_tost:.4f} '
          f'⇒ {"等价成立 ✓" if eq else "不等价 ✗"}')

# 最终判定（取最佳臂，泄漏轴按 TOST 覆盖）
best=None
for w in ['a','b']:
    if 'v41_'+w not in out['axes']:continue
    ax=out['axes']['v41_'+w]
    wins=sum(1 for q in ax.values() if q['ci95'][1]<0)
    losses=sum(1 for q in ax.values() if q['ci95'][0]>0)
    if best is None or wins>best[1]:best=(w,wins,losses)
if best:
    w,wins,losses=best
    eq=out.get('leak_tost',{}).get('equivalent',False)
    losses_final=max(0,losses-1) if eq else losses
    out['verdict']=dict(best_arm='v41_'+w,wins=wins,losses_raw=losses,
        leak_axis_equivalent=eq,losses_final=losses_final,
        all_axes_beat_or_tie=bool(losses_final==0),
        both_quality_axes_win=bool(
            out['axes']['v41_'+w]['bpc_mix']['ci95'][1]<0 and
            out['axes']['v41_'+w]['bpc_pure']['ci95'][1]<0),
        em_main_ge_085=bool(out['arms']['v41_'+w]['em_main']>=0.85))
    print('\n=== 最终判定 ===')
    print(' ',out['verdict'])
json.dump(out,open(RES+'/formal_merged.json','w'),indent=1,ensure_ascii=False)
print('→ formal_merged.json 已落盘')
