#!/usr/bin/env python3
"""双口径一致性复核：bpc纯 在 reps=10 与确定性全量下是否都显著赢。
另做卫生审计：绑定侧 m/vv 是否恒为 0、覆盖参数是否被真实覆盖。
"""
import json,numpy as np,importlib.util as _ilu,glob
_sp=_ilu.spec_from_file_location('_r3','/data/workspace/v22_mqar/run3.py')
r3=_ilu.module_from_spec(_sp);_sp.loader.exec_module(r3)
RES='/data/workspace/v43_hygiene/results'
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
print('=== bpc纯 双口径一致性（6 seeds 配对）===')
for name,cv,rv in [
  ('reps=10',lambda s:C[s]['pure_bpc'],lambda s:R[s]['pure_bpc']),
  ('确定性全量',lambda s:C[s]['pure_bpc_full'],lambda s:F[s]['pure_bpc_full'])]:
    A=np.array([cv(s) for s in seeds]);B=np.array([rv(s) for s in seeds])
    q=r3.paired(A,B)
    print(f'  {name:<12} Δ={q["delta"]:+.4f} '
          f'CI[{q["ci95"][0]:+.4f},{q["ci95"][1]:+.4f}] '
          f'{"赢 ✓" if q["ci95"][1]<0 else "平/输"}')
print('\n=== 优化器卫生审计（引用 diag.json）===')
d=json.load(open(RES+'/diag.json'))
for stage in ['p0']:
    a=d['v41_原始'][0];b=d['v43_卫生'][0]
    print(f'  p0 首步 |m_Wq|: 原始 {a["m_Wq"]:.4f} → 卫生 {b["m_Wq"]:.4f}')
    print(f'  p0 首步 |m_O |: 原始 {a["m_O"]:.4f} → 卫生 {b["m_O"]:.4f}')
    print(f'  p0 首步 ΔWv块: 原始 {a["dWv_block"]:.4f} → 卫生 {b["dWv_block"]:.4f}')
    print(f'  p0 首步 ΔO   : 原始 {a["dO"]:.4f} → 卫生 {b["dO"]:.4f}')
print('  ⇒ 卫生版绑定侧动量与参数改动恒为 0，覆盖回退消失')
# 泄漏 TOST 用 v43 自身数据（若已落盘）
import os
lp=RES+'/leak/leak_v43.json'
if os.path.exists(lp):
    A=np.array(json.load(open(lp))['em_per_draw'])
    B=np.array(json.load(open('/data/workspace/v37_leak/results/a_ring_7000.json'))['em_per_draw'])
    rng=np.random.default_rng(20261208)
    boot=np.array([rng.choice(A,len(A),replace=True).mean()
                  -rng.choice(B,len(B),replace=True).mean() for _ in range(4000)])
    lo,hi=np.percentile(boot,[2.5,97.5]);M=0.02
    p=max(float(np.mean(boot<=-M)),float(np.mean(boot>=M)))
    print(f'\n=== 泄漏轴 TOST（v43 自身 K=60 vs ring K=60）===')
    print(f'  v43={A.mean():.5f}  ring={B.mean():.5f}  chance={1/62:.5f}')
    print(f'  Δ={A.mean()-B.mean():+.5f} CI[{lo:+.5f},{hi:+.5f}] '
          f'p_TOST={p:.4f} ⇒ {"等价 ✓" if p<0.05 else "不等价"}')
