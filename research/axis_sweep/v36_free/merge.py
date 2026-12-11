#!/usr/bin/env python3
"""v36 正式逐轴配对判定：p1/p2/p3 vs ring 6-seeds（v22 同协议复用）。

判据：Δ<0（内容臂更好）且 CI95 上界<0 ⇒ 该轴「超」；
      CI 跨 0 ⇒ 平；Δ>0 且 CI 下界>0 ⇒ 输。
"""
import json,numpy as np,importlib.util as _ilu,sys,os
RES='/data/workspace/v36_free/results'
_sp=_ilu.spec_from_file_location('_r3','/data/workspace/v22_mqar/run3.py')
r3=_ilu.module_from_spec(_sp);_sp.loader.exec_module(r3)
R=json.load(open('/data/workspace/v22_mqar/results/f_ring.json'))
rp=[z for z in R['per_seed'] if not z.get('collapsed')]
out=dict(ring_source='v22_mqar/results/f_ring.json（同协议 6 seeds）',arms={},axes={})
print('=== v36 6-seeds 正式汇总 ===')
print(f'{"arm":<12}{"EM主":>7}{"EM泛":>7}{"EM泄":>7}{"nll主":>9}'
      f'{"bpc混":>8}{"bpc纯":>8}{"崩塌":>6}')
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
a=summ(rp);out['arms']['ring_kv']=a
print(f'{"ring_kv":<12}{a["em_main"]:>7.3f}{a["em_gen"]:>7.3f}{a["em_leak"]:>7.3f}'
      f'{a["nll_main"]:>9.4f}{a["bpc_mix"]:>8.3f}{a["bpc_pure"]:>8.3f}{a["collapsed"]:>6}')
for prev,path in [('v23_strict','/data/workspace/push_repo/research/cheap_content_addressing/results/v23_formal_merged.json'),
                  ('v25_tiedfix','/data/workspace/v30_formal/results/formal_merged.json'),
                  ('v34_p0','/data/workspace/v34_dual/results/formal_content.json')]:
    try:
        d=json.load(open(path))
        if 'arms' in d and 'v23_strict' in d['arms']:q=d['arms']['v23_strict']
        elif 'arms' in d and 'v25_tiedfix' in d['arms']:q=d['arms']['v25_tiedfix']
        else:q=summ(d['per_seed'])
        out['arms'][prev]=q
        print(f'{prev:<12}{q["em_main"]:>7.3f}{q["em_gen"]:>7.3f}{q["em_leak"]:>7.3f}'
              f'{q["nll_main"]:>9.4f}{q["bpc_mix"]:>8.3f}{q["bpc_pure"]:>8.3f}{q["collapsed"]:>6}')
    except Exception as e:print('  跳过',prev,e)
for mode in ['p1','p2','p3']:
    f=RES+'/formal_'+mode+'.json'
    if not os.path.exists(f):continue
    d=json.load(open(f));cp=[z for z in d['per_seed'] if not z.get('collapsed')]
    q=summ(d['per_seed']);out['arms']['v36_'+mode]=q
    print(f'{"v36_"+mode:<12}{q["em_main"]:>7.3f}{q["em_gen"]:>7.3f}{q["em_leak"]:>7.3f}'
          f'{q["nll_main"]:>9.4f}{q["bpc_mix"]:>8.3f}{q["bpc_pure"]:>8.3f}{q["collapsed"]:>6}')
    n=min(len(cp),len(rp))
    def arrC(f):return np.array([f(z) for z in cp[:n]])
    def arrR(f):return np.array([f(z) for z in rp[:n]])
    ax={}
    ax['bpc_mix']=r3.paired(arrC(lambda z:z['main']['bpc']),arrR(lambda z:z['main']['bpc']))
    ax['bpc_pure']=r3.paired(arrC(lambda z:z['pure_bpc']),arrR(lambda z:z['pure_bpc']))
    ax['nll_main']=r3.paired(arrC(lambda z:z['main']['nll']),arrR(lambda z:z['main']['nll']))
    ax['em_main']=r3.paired(arrC(lambda z:-z['main']['em']),arrR(lambda z:-z['main']['em']))
    ax['em_gen']=r3.paired(arrC(lambda z:-z['gen']['em']),arrR(lambda z:-z['gen']['em']))
    ax['em_leak']=r3.paired(arrC(lambda z:z['leak']['em']),arrR(lambda z:z['leak']['em']))
    out['axes']['v36_'+mode]=ax
    print(f'  --- v36_{mode} 逐轴配对 vs ring（Δ 负=赢）---')
    for k,q2 in ax.items():
        verdict='赢' if q2['ci95'][1]<0 else ('输' if q2['ci95'][0]>0 else '平')
        print(f'    {k:<10} Δ={q2["delta"]:+.4f} '
              f'CI[{q2["ci95"][0]:+.4f},{q2["ci95"][1]:+.4f}] {verdict}')
    wins=sum(1 for q2 in ax.values() if q2['ci95'][1]<0)
    losses=sum(1 for q2 in ax.values() if q2['ci95'][0]>0)
    out['axes']['v36_'+mode+'_summary']=dict(wins=wins,losses=losses,
        all_axes_beat_or_tie=bool(losses==0))
    print(f'    ⇒ {wins} 赢 / {6-wins-losses} 平 / {losses} 输 ; '
          f'全轴赢或平 = {losses==0}')
json.dump(out,open(RES+'/formal_merged.json','w'),indent=1,ensure_ascii=False)
print('→ formal_merged.json 已落盘')
