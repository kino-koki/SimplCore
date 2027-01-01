#!/usr/bin/env python3
"""训练式结果的配对 bootstrap（纯标准库）+ 全链证据汇总。"""
import json, random, statistics as st, os
_HERE=os.path.dirname(os.path.abspath(__file__))

d=json.load(open(os.path.join(_HERE,'trained_mqar_results.json')))
S=d['config']['seeds']; R=d['results']

def paired(a,b,n=4000,seed=20261206):
    assert len(a)==len(b)
    r=random.Random(seed); ds=[]
    for _ in range(n):
        idx=[r.randrange(len(a)) for _ in range(len(a))]
        ds.append(sum(a[i]-b[i] for i in idx)/len(idx))
    ds.sort()
    return {'mean_delta':sum(a[i]-b[i] for i in range(len(a)))/len(a),
            'ci95':[ds[int(.025*n)],ds[int(.975*n)]],
            'p_le_0':sum(1 for x in ds if x<=0)/n}

def col(arm,key): return [R[arm][f'seed{s}'][key] for s in S]

out={'config':d['config'],'per_seed':{k:{s:R[k][f'seed{s}']['in_dist'] for s in S} for k in R},
     'means':{k:{key:st.mean(col(k,key)) for key in ['in_dist','L256','L1024','L4096']} for k in R},
     'sd_L64':{k:st.pstdev(col(k,'in_dist')) for k in R},
     'paired':{}}
for key in ['in_dist','L256','L1024','L4096']:
    out['paired'][key]={
      'slots_vs_static':paired(col('slots',key),col('static',key)),
      'slots_vs_attn_budget':paired(col('slots',key),col('attn_budget',key)),
      'slots_vs_attn_full':paired(col('slots',key),col('attn_full',key))}
# 长度衰减
out['length_decay']={k:{'L64_to_L4096':st.mean(col(k,'L4096'))-st.mean(col(k,'in_dist'))} for k in R}
# 消融
out['ablation']=d['ablation']

json.dump(out,open(os.path.join(_HERE,'trained_bootstrap_results.json'),'w'),indent=1,ensure_ascii=False)
print('========== 训练式结果 · 配对 bootstrap 4000 次 ==========')
print(f'8 seeds | 参数预算 {d["config"]["param_budget"]} | chance {d["config"]["chance"]}')
for key in ['in_dist','L4096']:
    print(f'\n[{key}]')
    for cmp,v in out['paired'][key].items():
        print(f'  {cmp:<26} Δ={v["mean_delta"]:+.3f} '
              f'CI95=[{v["ci95"][0]:+.3f},{v["ci95"][1]:+.3f}] p={v["p_le_0"]:.4f}')
print('\n长度衰减 L64→L4096:')
for k,v in out['length_decay'].items(): print(f'  {k:<12} {v["L64_to_L4096"]:+.3f}')
print('\n消融 vs slots 基线 0.449:')
for k,v in out['ablation'].items(): print(f'  {k:<12} {v["mean"]:.3f} ({v["mean"]-0.449:+.3f})')
