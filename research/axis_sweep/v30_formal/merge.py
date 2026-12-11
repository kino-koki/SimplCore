#!/usr/bin/env python3
"""v30 正式配对：tiedfix 内容臂 vs ring（v22 同协议 6 seeds），并对照 v23。"""
import json,numpy as np,importlib.util as _ilu,sys
RES='/data/workspace/v30_formal/results'
_sp=_ilu.spec_from_file_location('_r3','/data/workspace/v22_mqar/run3.py')
r3=_ilu.module_from_spec(_sp);_sp.loader.exec_module(r3)
C=json.load(open(RES+'/formal_content.json'))
R=json.load(open('/data/workspace/v22_mqar/results/f_ring.json'))
V=json.load(open('/data/workspace/push_repo/research/cheap_content_addressing/results/v23_formal_merged.json'))
cp=C['per_seed'];rp=R['per_seed']
out=dict(meta=C['meta'],ring_source='v22_mqar/results/f_ring.json（同协议复用）',
         v23_source='v23_formal_merged.json',arms={},paired={})
print('=== v30 6-seeds 汇总 ===')
print(f'{"arm":<14}{"EM主":>7}{"std":>7}{"EM泛":>7}{"EM泄":>7}{"nll主":>9}'
      f'{"bpc混":>8}{"bpc纯":>8}{"崩塌":>6}')
for name,per in [('ring_kv',rp),('v23_strict',V['arms']['v23_strict']),
                 ('v25_tiedfix',cp)]:
    if name=='v23_strict':
        a=dict(em_main=V['arms'][name]['em_main'],std_em=V['arms'][name]['std_em'],
               em_gen=V['arms'][name]['em_gen'],em_leak=V['arms'][name]['em_leak'],
               nll_main=V['arms'][name]['nll_main'],bpc_mix=V['arms'][name]['bpc_mix'],
               bpc_pure=V['arms'][name]['bpc_pure'],collapsed=V['arms'][name]['collapsed'])
    else:
        ok=[z for z in per if not z.get('collapsed')]
        a=dict(em_main=float(np.mean([z['main']['em'] for z in ok])),
               std_em=float(np.std([z['main']['em'] for z in ok])),
               em_gen=float(np.mean([z['gen']['em'] for z in ok])),
               em_leak=float(np.mean([z['leak']['em'] for z in ok])),
               nll_main=float(np.mean([z['main']['nll'] for z in ok])),
               bpc_mix=float(np.mean([z['main']['bpc'] for z in ok])),
               bpc_pure=float(np.mean([z['pure_bpc'] for z in ok])),
               collapsed=len(per)-len(ok))
    out['arms'][name]=a
    print(f'{name:<14}{a["em_main"]:>7.3f}{a["std_em"]:>7.3f}{a["em_gen"]:>7.3f}'
          f'{a["em_leak"]:>7.3f}{a["nll_main"]:>9.4f}{a["bpc_mix"]:>8.3f}'
          f'{a["bpc_pure"]:>8.3f}{a["collapsed"]:>6}')
Rn=np.array([z['main']['nll_per'] for z in rp if not z.get('collapsed')]).mean(0)
Rs=np.array([z['main']['nll'] for z in rp if not z.get('collapsed')])
Rb=np.array([z['main']['bpc'] for z in rp if not z.get('collapsed')])
Rp=np.array([z['pure_bpc'] for z in rp if not z.get('collapsed')])
Cn=np.array([z['main']['nll_per'] for z in cp if not z.get('collapsed')]).mean(0)
Cs=np.array([z['main']['nll'] for z in cp if not z.get('collapsed')])
Cb=np.array([z['main']['bpc'] for z in cp if not z.get('collapsed')])
Cp=np.array([z['pure_bpc'] for z in cp if not z.get('collapsed')])
n=min(len(Cs),len(Rs))
out['paired']=dict(
  nll_probe=r3.paired(Cn,Rn),nll_seed=r3.paired(Cs[:n],Rs[:n]),
  bpc_mix_seed=r3.paired(Cb[:n],Rb[:n]),bpc_pure_seed=r3.paired(Cp[:n],Rp[:n]))
print('\n=== 配对 vs ring_kv（Δ 负 = 内容臂赢）===')
for k,q in out['paired'].items():
    print(f'  {k:<14} Δ={q["delta"]:+.4f} CI[{q["ci95"][0]:+.4f},'
          f'{q["ci95"][1]:+.4f}] p={q["p_neg"]:.5f}')
a=out['arms']['v25_tiedfix'];v=out['arms']['v23_strict']
out['improvement_vs_v23']=dict(
  bpc_mix=float(a['bpc_mix']-v['bpc_mix']),
  bpc_pure=float(a['bpc_pure']-v['bpc_pure']),
  em_main=float(a['em_main']-v['em_main']),
  note='负值=改善；零成本且检索轴不退化才算有效')
out['verdict']=dict(
  strict_state_16384=True,
  retrieval_axis_beat=bool(out['paired']['nll_seed']['ci95'][1]<0 and a['em_main']>0.8),
  no_leak=bool(a['em_leak']<0.08),generalization=bool(a['em_gen']>3/62),
  zero_collapse=bool(a['collapsed']==0),
  general_lm_axis_beat=bool(out['paired']['bpc_mix_seed']['ci95'][1]<0),
  bpc_gap_vs_ring=float(a['bpc_mix']-out['arms']['ring_kv']['bpc_mix']),
  both_axes_beat=False)
print('\n=== 判定 ===')
for k,q in out['verdict'].items():print(f'  {k}: {q}')
print(f'  质量轴差距: v23 {v["bpc_mix"]-out["arms"]["ring_kv"]["bpc_mix"]:+.3f} → '
      f'v25 {out["verdict"]["bpc_gap_vs_ring"]:+.3f}')
json.dump(out,open(RES+'/formal_merged.json','w'),indent=1,ensure_ascii=False)
print('→ formal_merged.json 已落盘')
