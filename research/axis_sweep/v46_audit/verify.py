#!/usr/bin/env python3
"""v46 审计自检：口径漂移、成本账、决定性判定、凭证。"""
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
print('=== 1. 权重逐位一致（v43 与 v44 是同一份权重）===')
c120=load(R+'/v43_hygiene/results/f4*');c400=load(R+'/v44_final/results/n400/c_*')
r42=load(R+'/v42_eval/results/r*.json');r400=load(R+'/v44_final/results/n400/ring_*')
seeds=sorted(set(c120)&set(c400)&set(r42)&set(r400))
A=np.array([c120[s]['pure_bpc_full'] for s in seeds])
B=np.array([c400[s]['pure_bpc_full'] for s in seeds])
C=np.array([r42[s]['pure_bpc_full'] for s in seeds])
D=np.array([r400[s]['pure_bpc_full'] for s in seeds])
chk('  bpc纯 全量 内容臂 N120=N400',np.max(np.abs(A-B))==0,f'max|Δ|={np.max(np.abs(A-B)):.6f}')
chk('  bpc纯 全量 ring v42=v44',np.max(np.abs(C-D))==0,f'max|Δ|={np.max(np.abs(C-D)):.6f}')
mix1=np.array([c120[s]['main']['bpc'] for s in seeds]);mix2=np.array([c400[s]['main']['bpc'] for s in seeds])
chk('  bpc混 跨 N 漂移 >0.04（不可跨 N 比）',abs(mix2.mean()-mix1.mean())>0.04,
    f'漂移={mix2.mean()-mix1.mean():+.4f}')
print('\n=== 2. 成本账 ===')
p=np.random.default_rng(0) if False else None
import importlib.util as il
sp=il.spec_from_file_location('_c','/data/workspace/v45_vocab/core_v45.py')
m=il.module_from_spec(sp);sp.loader.exec_module(m)
pp=m.init_params(np.random.default_rng(0),62,gamma=5.0)
tot=sum(q.size for q in pp.values());free=pp['E'].size+pp['Wk'].size+(pp['Wv'].size-32*32)+pp['O'].size
chk('  存储参数两臂同 10,113',tot==10113,str(tot))
chk('  内容臂自由度 7,040 < ring 10,113',free==7040 and free<tot,str(free))
w=lambda d:np.mean([z['wall'] for z in d.values() if 'wall' in z])
rt=load(R+'/v46_audit/results/f_cos_*')
chk('  壁钟 内容臂 < ring_cosine',w(c120)<w(rt),f'{w(c120):.1f}s vs {w(rt):.1f}s')
v45=json.load(open(R+'/v45_vocab/results/verify.json'))
chk('  v45 状态 65,536 B（4×）',v45['state_bytes']==65536)
print('\n=== 3. 决定性判定 ===')
d=json.load(open(R+'/v46_audit/results/final_verdict.json'))
v=d['verdict']
chk('  6 seeds 齐全',len(d['seeds'])==6)
chk('  朴素基线 两质量轴赢',v['claim_under_naive_ring'])
chk('  调优基线 两质量轴不赢',not v['claim_under_tuned_ring'])
chk('  质量宣称是优化器假象',v['quality_claim_is_optimizer_artifact'])
chk('  bpc纯 翻转',v['bpc_pure_flips'])
chk('  检索轴仍赢',v['retrieval_axis_still_wins'])
a=d['comparisons']['vs_ring_cosine']['axes']
chk('  bpc纯 显著输',a['bpc_pure_full']['ci95'][0]>0,
    f'CI[{a["bpc_pure_full"]["ci95"][0]:+.4f},{a["bpc_pure_full"]["ci95"][1]:+.4f}]')
chk('  检索 EM 显著赢',a['em_main']['ci95'][1]<0,
    f'Δ={a["em_main"]["delta"]:+.4f}')
print('\n=== 4. 全部「平」有登记 ===')
rep=open(R+'/v46_audit/REPORT.md').read()
for k in ['TOST','v42','no_caveat','自由度','bpc 混','chance-limited']:
    chk(f'  报告含 {k}',k in rep)
print('\n=== 5. 凭证 ===')
hits=[]
for dp,dn,fn in os.walk(R+'/v46_audit'):
    if '__pycache__' in dp:continue
    for f in fn:
        fp=os.path.join(dp,f)
        try:t=open(fp,errors='ignore').read()
        except:continue
        if re.search(r'ghp_[A-Za-z0-9]{20,}',t):hits.append(fp)
chk('  无凭证明文',not hits)
print(f'\n=== 汇总 {len(ok)} PASS / {len(bad)} FAIL ===')
if bad:print('  FAIL:',bad);sys.exit(1)
json.dump(dict(pass_=len(ok),fail=len(bad)),open(R+'/v46_audit/results/verify.json','w'),indent=1)
