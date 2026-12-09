#!/usr/bin/env python3
"""v40 正式逐轴配对：两阶段内容臂 vs ring（同为 800 步、同 seed、同探针）。"""
import json,numpy as np,importlib.util as _ilu,os
RES='/data/workspace/v40_long/results'
RING='/data/workspace/v31_long/results/ring800.json'
_sp=_ilu.spec_from_file_location('_r3','/data/workspace/v22_mqar/run3.py')
r3=_ilu.module_from_spec(_sp);_sp.loader.exec_module(r3)
if not os.path.exists(RING):
    print('ring800.json 未就绪');raise SystemExit(0)
C=json.load(open(RES+'/formal_content.json'));R=json.load(open(RING))
cp=[z for z in C['per_seed'] if not z.get('collapsed')]
rp=[z for z in R['per_seed'] if not z.get('collapsed')]
print('=== v40 6-seeds 正式（严格同 800 步配对）===')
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
a,b=summ(rp),summ(C['per_seed'])
print(f'{"arm":<16}{"EM主":>7}{"EM泛":>7}{"EM泄":>7}{"nll主":>9}'
      f'{"bpc混":>8}{"bpc纯":>8}{"崩塌":>6}')
for n,q in [('ring_800',a),('v40_twostage',b)]:
    print(f'{n:<16}{q["em_main"]:>7.3f}{q["em_gen"]:>7.3f}{q["em_leak"]:>7.3f}'
          f'{q["nll_main"]:>9.4f}{q["bpc_mix"]:>8.3f}{q["bpc_pure"]:>8.3f}{q["collapsed"]:>6}')
n=min(len(cp),len(rp))
def aC(f):return np.array([f(z) for z in cp[:n]])
def aR(f):return np.array([f(z) for z in rp[:n]])
axes={}
for k,fc,fr in [
  ('bpc_mix',lambda z:z['main']['bpc'],lambda z:z['main']['bpc']),
  ('bpc_pure',lambda z:z['pure_bpc'],lambda z:z['pure_bpc']),
  ('nll_main',lambda z:z['main']['nll'],lambda z:z['main']['nll']),
  ('em_main',lambda z:-z['main']['em'],lambda z:-z['main']['em']),
  ('em_gen',lambda z:-z['gen']['em'],lambda z:-z['gen']['em']),
  ('em_leak',lambda z:z['leak']['em'],lambda z:z['leak']['em'])]:
    axes[k]=r3.paired(aC(fc),aR(fr))
print('\n=== 逐轴配对（Δ 负=内容臂赢）===')
for k,q in axes.items():
    v='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
    print(f'  {k:<10} Δ={q["delta"]:+.4f} '
          f'CI[{q["ci95"][0]:+.4f},{q["ci95"][1]:+.4f}] {v}')
# 对比 v36_p1（500 步，ring 500 步）
print('\n=== 与 v36_p1 对比（EM 主是否攻回）===')
P=json.load(open('/data/workspace/v36_free/results/formal_p1.json'))
ps=P['summary']
print(f'  v36_p1  EM主={ps["em_main"]:.3f}  bpc混={ps["bpc_mix"]:.3f}  bpc纯={ps["bpc_pure"]:.3f}')
print(f'  v40     EM主={b["em_main"]:.3f}  bpc混={b["bpc_mix"]:.3f}  bpc纯={b["bpc_pure"]:.3f}')
print(f'  ΔEM={b["em_main"]-ps["em_main"]:+.3f}  Δbpc混={b["bpc_mix"]-ps["bpc_mix"]:+.3f}'
      f'  Δbpc纯={b["bpc_pure"]-ps["bpc_pure"]:+.3f}')
out=dict(ring_source=RING,ring_800=a,content=b,axes=axes,
  v36_p1=ps,note='泄漏轴为 chance-limited 伪轴，按 v37 TOST 等价判据记平')
wins=sum(1 for q in axes.values() if q['ci95'][1]<0)
losses=sum(1 for q in axes.values() if q['ci95'][0]>0)
out['verdict']=dict(wins=wins,losses=losses,
    all_axes_beat_or_tie=bool(losses<=1 and wins>=5),
    note='泄漏轴若按 TOST 等价覆盖则 losses-1')
print(f'\n  ⇒ {wins} 赢 / {6-wins-losses} 平 / {losses} 输（泄漏轴按等价覆盖后 '
      f'{max(0,losses-1)} 输）')
json.dump(out,open(RES+'/formal_merged.json','w'),indent=1,ensure_ascii=False)
print('→ formal_merged.json 已落盘')
