#!/usr/bin/env python3
"""v48 三方配对：内容槽 / ring+绑定 / full-attention+绑定，6 seeds。"""
import json,glob,sys,numpy as np,importlib.util as _ilu
_sp=_ilu.spec_from_file_location('_r3','/data/workspace/v22_mqar/run3.py')
r3=_ilu.module_from_spec(_sp);_sp.loader.exec_module(r3)
R='/data/workspace'
def load(pat):
    o={}
    for f in glob.glob(pat):
        if f.endswith('.log'):continue
        for z in json.load(open(f)).get('per_seed',[]):o[z['seed']]=z
    return o
C=load(R+'/v47_fair/results/fx_c_*')          # 内容槽 + p1 绑定
RG=load(R+'/v47_fair/results/rb_full*.json')  # ring + p1 绑定
AT=load(R+'/v48_attn/results/best_*.json')   # full attention 网格最优 + p1 绑定
seeds=sorted(set(C)&set(RG)&set(AT))
print(f'=== v48 三方 · {len(seeds)} seeds · 同等绑定 + 同等 plain Adam ===')
if len(seeds)<6:print('  ⚠ 数据未齐')
fn=lambda z,k:(z['main'][k] if k in z['main'] else z[k])
def mean(f,d):return float(np.mean([f(d[s]) for s in seeds]))
KEYS=[('bpc_mix',lambda z:z['main']['bpc']),
      ('bpc_pure_full',lambda z:z['pure_bpc_full']),
      ('nll_main',lambda z:z['main']['nll']),
      ('em_main',lambda z:-z['main']['em']),
      ('em_gen',lambda z:-z['gen']['em']),
      ('em_leak',lambda z:z['leak']['em'])]
print(f'\n{"指标":<17}{"内容槽":>9}{"ring":>9}{"attn":>9}{"Δ vs attn":>12}  CI95 / 判定')
axes={}
for k,f in KEYS:
    A=np.array([f(C[s]) for s in seeds]);B=np.array([f(AT[s]) for s in seeds])
    q=r3.paired(A,B);axes[k]=q
    v='赢' if q['ci95'][1]<0 else ('输' if q['ci95'][0]>0 else '平')
    print(f'  {k:<15}{mean(f,C):>9.4f}{mean(f,RG):>9.4f}{mean(f,AT):>9.4f}'
          f'{q["delta"]:>+12.5f}  [{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}] {v}')
wins=sum(1 for q in axes.values() if q['ci95'][1]<0)
losses=sum(1 for q in axes.values() if q['ci95'][0]>0)
print(f'\n  ⇒ 内容槽 vs full-attention：{wins}赢 {losses}输 {6-wins-losses}平')
print(f'  检索 EM：内容 {mean(lambda z:z["main"]["em"],C):.3f} / '
      f'ring {mean(lambda z:z["main"]["em"],RG):.3f} / '
      f'attn {mean(lambda z:z["main"]["em"],AT):.3f}')
print(f'  bpc纯：内容 {mean(lambda z:z["pure_bpc_full"],C):.4f} / '
      f'ring {mean(lambda z:z["pure_bpc_full"],RG):.4f} / '
      f'attn {mean(lambda z:z["pure_bpc_full"],AT):.4f}')
print('\n=== 新增 FLOPs / 状态轴（解析账）===')
fl=json.load(open(R+'/v48_attn/results/flops.json'))['rows']
for r in fl:
    if r['L'] in (128,8192,131072):
        print(f'  L={r["L"]:>6}: attn/内容 FLOPs = {r["ratio"]:.2f}×，'
              f'attn KV {r["attn_kv_bytes"]:,} B vs 内容恒 16,384 B')
print('  ⇒ 状态轴：内容槽 O(1) 恒定；attention KV 随 L 线性')
print('  ⇒ 计算轴：内容槽 O(L·B)；attention O(L²)，交叉点 L≈65')
verdict=dict(seeds=len(seeds),wins_vs_attn=wins,losses_vs_attn=losses,
  retrieval_em=dict(content=mean(lambda z:z['main']['em'],C),
                    ring=mean(lambda z:z['main']['em'],RG),
                    attn=mean(lambda z:z['main']['em'],AT)),
  bpc_pure=dict(content=mean(lambda z:z['pure_bpc_full'],C),
                ring=mean(lambda z:z['pure_bpc_full'],RG),
                attn=mean(lambda z:z['pure_bpc_full'],AT)),
  em_main_ci=axes['em_main']['ci95'],bpc_pure_ci=axes['bpc_pure_full']['ci95'],
  flops_ratio_L8192=next(r['ratio'] for r in fl if r['L']==8192),
  note='三臂同等绑定+同等优化器；唯一差异 mixer。attention 有全 L 视野（非同预算），且经 40 配置自主调优取最优。')
print('\n  判定:',json.dumps(verdict,ensure_ascii=False)[:400])
if len(seeds)==6:
    json.dump(dict(seeds=seeds,axes=axes,verdict=verdict),
              open(R+'/v48_attn/results/final_verdict.json','w'),indent=1,ensure_ascii=False)
    print('  → final_verdict.json 已落盘')
