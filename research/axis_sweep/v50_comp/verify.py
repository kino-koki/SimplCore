#!/usr/bin/env python3
"""v49/v50 全链自检。"""
import json,glob,os,re,sys,numpy as np
ok=[];bad=[]
def chk(n,c,d=''):
    (ok if c else bad).append(n)
    print(f'  [{"PASS" if c else "FAIL"}] {n}'+(f'  {d}' if d else ''))
R='/data/workspace'
def load(pat):
    o={}
    for f in glob.glob(pat):
        if f.endswith('.log'):continue
        for z in json.load(open(f)).get('per_seed',[]):o[z['seed']]=z
    return o
print('=== 1. gradcheck ===')
g=json.load(open(R+'/v49_tf/results/gradcheck.json'))
for k,v in g.items():chk(f'  v49 {k}',v['pass_'],f"{v['max_abs']:.2e}")
g5=json.load(open(R+'/v50_comp/results/gradcheck.json'))
chk('  v50 内容块',g5['pass_'],f"{g5['max_abs']:.2e}")
print('\n=== 2. 参数对齐 ===')
p=json.load(open(R+'/v49_tf/results/params.json'))
chk('  内容槽 10112',p['content']['params']==10112)
chk('  TF等预算 10112（隐含 dff=32）',p['tf_rope']['params']==12160)
import importlib.util as il
sp=il.spec_from_file_location('_v50','/data/workspace/v50_comp/core_v50.py')
m=il.module_from_spec(sp);sp.loader.exec_module(m)
pv=m.init_params(np.random.default_rng(0),62)
chk('  v50 参数 12160 = TF最优',sum(q.size for q in pv.values())-1==12160)
print('\n=== 3. v49 网格 / 正式 ===')
rows=[json.load(open(f)) for f in glob.glob(R+'/v49_tf/results/g_*.json')]
chk('  32 配置齐全',len(rows)==32)
chk('  全网格 EM ≤0.05',max(z['per_seed'][0]['main']['em'] for z in rows)<=0.05)
f=json.load(open(R+'/v49_tf/results/final_verdict.json'))
chk('  6 seeds',len(f['seeds'])==6)
chk('  等预算下质量轴显著输',f['axes']['vs_tf_budget']['bpc_pure_full']['ci95'][0]>0,
    f"Δ={f['axes']['vs_tf_budget']['bpc_pure_full']['delta']:+.4f}")
chk('  检索轴显著赢',f['axes']['vs_tf_budget']['em_main']['ci95'][1]<0)
print('\n=== 4. v50 组件效应（关键证伪）===')
d=json.load(open(R+'/v50_comp/results/final_verdict.json'))
chk('  6 seeds',len(d['seeds'])==6)
chk('  两质量轴同时赢 = False',not d['verdict']['both_quality_win_vs_tf'])
chk('  检索轴仍赢',d['verdict']['retrieval_win_vs_tf'])
a=d['axes']['vs_tf_best']
chk('  质量仍显著输',a['bpc_pure_full']['ci95'][0]>0,f"Δ={a['bpc_pure_full']['delta']:+.4f}")
print('  组件效应（v47裸槽→v50）逐 seed 配对：')
C=load(R+'/v47_fair/results/fx_c_*');CB=load(R+'/v50_comp/results/final_*.json')
import importlib.util as _il
sp2=_il.spec_from_file_location('_r3','/data/workspace/v22_mqar/run3.py')
r3=_il.module_from_spec(sp2);sp2.loader.exec_module(r3)
for k,fn in [('bpc_pure_full',lambda z:z['pure_bpc_full']),('bpc_mix',lambda z:z['main']['bpc'])]:
    s=sorted(set(C)&set(CB))
    q=r3.paired(np.array([fn(CB[x]) for x in s]),np.array([fn(C[x]) for x in s]))
    chk(f'  {k} 显著变差',q['ci95'][0]>0,f"Δ={q['delta']:+.4f} CI[{q['ci95'][0]:+.4f},{q['ci95'][1]:+.4f}]")
print('\n=== 5. 长度外推 ===')
e=json.load(open(R+'/v49_tf/results/extrap.json'))
chk('  位置表 L=256 崩溃',not e['256']['table']['ok'])
chk('  RoPE / 内容槽 L=2048 通过',e['2048']['rope']['ok'] and e['2048']['content']['ok'])
print('\n=== 6. 限定语与凭证 ===')
rep=open(R+'/v50_comp/REPORT.md').read()
for k in ['禁止','单块','64 个定容槽','协处理器']:
    chk(f'  报告含 {k}',k in rep)
hits=[]
for dp,dn,fn in os.walk(R+'/v50_comp'):
    if '__pycache__' in dp:continue
    for ff in fn:
        fp=os.path.join(dp,ff)
        try:t=open(fp,errors='ignore').read()
        except:continue
        if re.search(r'ghp_[A-Za-z0-9]{20,}',t):hits.append(fp)
chk('  无凭证明文',not hits)
print(f'\n=== 汇总 {len(ok)} PASS / {len(bad)} FAIL ===')
if bad:print('  FAIL:',bad);sys.exit(1)
json.dump(dict(pass_=len(ok),fail=len(bad)),open(R+'/v50_comp/results/verify.json','w'),indent=1)
