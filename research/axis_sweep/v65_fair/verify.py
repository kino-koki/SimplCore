#!/usr/bin/env python3
"""v61–v65 全链自检：gradcheck / 参数状态对齐 / 决定性判定 / 限定语 / 凭证。"""
import json,glob,os,re,sys,numpy as np
ok=[];bad=[]
def chk(n,c,d=''):
    (ok if c else bad).append(n)
    print(f'  [{"PASS" if c else "FAIL"}] {n}'+(f'  {d}' if d else ''))
R='/data/workspace'
print('=== 1. gradcheck（各轮正式态）===')
for name,path in [('v61','v61_split'),('v62','v62_dot'),('v63','v63_wo'),
                  ('v64','v64_gate'),('v65','v65_fair')]:
    g=json.load(open(f'{R}/{path}/results/gradcheck.json'))
    ps=[z for z in g.values() if z['pass_']]
    chk(f'  {name} 正式态 gradcheck',len(ps)>=3,f"{len(ps)}/{len(g)} 配置 PASS")
# v65 full 绑定态 FAIL 必须如实登记
g=json.load(open(R+'/v65_fair/results/gradcheck.json'))
chk('  v65 full态FAIL已登记',not g['g0.1_full']['pass_'])
print('\n=== 2. 预算逐项对齐 ===')
import importlib.util as il
def params(path,mod,fn='init_params'):
    sp=il.spec_from_file_location('_'+mod,f'{R}/{path}/{mod}.py')
    m=il.module_from_spec(sp);sp.loader.exec_module(m)
    return m,m.init_params(np.random.default_rng(0),62)
for nm,path,mod in [('我们(v59)','v59_beta','core_v59'),('完整组件同预算(v65)','v65_fair','core_v65'),
                    ('完整组件不限预算(v49)','v49_tf','core_tf')]:
    m,p=params(path,mod)
    if nm.startswith('完整组件不限预算'):
        p=m.init_params(np.random.default_rng(0),62,L=128,pos_mode='rope')
    n=sum(q.size for q in p.values())-1
    chk(f'  {nm} 参数=12160',n==12160,str(n))
m65,_=params('v65_fair','core_v65')
chk('  v65 状态=16384',m65.FairTF().state_bytes==16384)
m59,_=params('v59_beta','core_v59')
chk('  我们状态=16384',m59.TempBlock().state_bytes==16384)
print('\n=== 3. 五轮证伪留档 ===')
for nm,pat in [('v61','v61_split/results/s_*.json'),('v62','v62_dot/results/s_*.json'),
               ('v63','v63_wo/results/s_*.json'),('v64','v64_gate/results/s_*.json')]:
    fs=glob.glob(R+'/'+pat);chk(f'  {nm} 定向结果留档',len(fs)>=3,f'{len(fs)} 份')
print('\n=== 4. 决定性判定 ===')
d=json.load(open(R+'/v65_fair/results/final_verdict.json'))
v=d['verdict'];a=d['axes']
chk('  6 seeds',len(d['seeds'])==6)
chk('  equal_budget=True',v['equal_budget'])
chk('  5赢1输',v['wins']==5 and v['losses']==1)
chk('  两质量轴同时赢',v['both_quality_win'])
chk('  bpc纯 CI上界<0',a['bpc_pure_full']['ci95'][1]<0,f"Δ={a['bpc_pure_full']['delta']:+.5f}")
chk('  bpc混 CI上界<0',a['bpc_mix']['ci95'][1]<0,f"Δ={a['bpc_mix']['delta']:+.5f}")
chk('  检索轴赢',v['retrieval_win'])
chk('  泄漏轴如实记输',a['em_leak']['ci95'][0]>0)
chk('  不限预算仍输',v['unfair_tf_bpc_pure']<v['our_bpc_pure'],
    f"3.3758 vs {v['our_bpc_pure']:.4f}")
print('\n=== 5. 限定语与凭证 ===')
rep=open(R+'/v65_fair/REPORT.md').read()
for k in ['同等便宜预算','不限预算','ring-KV 化的完整块','不是 7B','4.914e−03']:
    chk(f'  报告含「{k}」',k in rep)
hits=[]
for dp,dn,fn in os.walk(R+'/v65_fair'):
    if '__pycache__' in dp:continue
    for ff in fn:
        fp=os.path.join(dp,ff)
        try:t=open(fp,errors='ignore').read()
        except:continue
        if re.search(r'ghp_[A-Za-z0-9]{20,}',t):hits.append(fp)
chk('  无凭证明文',not hits)
print(f'\n=== 汇总 {len(ok)} PASS / {len(bad)} FAIL ===')
if bad:print('  FAIL:',bad);sys.exit(1)
json.dump(dict(pass_=len(ok),fail=len(bad)),open(R+'/v65_fair/results/verify.json','w'),indent=1)
