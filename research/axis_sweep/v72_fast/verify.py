#!/usr/bin/env python3
"""v72 全链自检：预算不变 / gradcheck / 因果 / 判定 / 前沿 / 限定语 / 凭证。"""
import json,glob,os,re,sys
ok=[];bad=[]
def chk(n,c,d=''):
    (ok if c else bad).append(n);print(f'  [{"PASS" if c else "FAIL"}] {n}'+(f'  {d}' if d else ''))
R='/data/workspace'
gc=json.load(open(R+'/v72_fast/results/gradcheck.json'))
z=json.load(open(R+'/v72_fast/results/final_verdict.json'))
v=z['verdict'];a=z['axes']
print('=== 1. 预算与正确性 ===')
chk('  gradcheck 6 配置 PASS',sum(1 for k,x in gc.items() if k!='_budget' and x['pass_'])==6)
chk('  参数 12160 (+gamma)',gc['_budget']['param_count']==12161)
chk('  状态 16384 B 不变',gc['_budget']['state_bytes']==16384)
chk('  严格因果 Δ=0',gc['_budget']['causal_delta']==0.0)
chk('  前缀可加 Δ=0',gc['_budget']['prefix_delta']==0.0)
chk('  6 seeds',v['seeds']==6)
print('\n=== 2. 读出端杠杆结果 ===')
chk('  12 配置定向留档',len(glob.glob(R+'/v72_fast/results/s_*.json'))==12)
chk('  正式 6 份',len(glob.glob(R+'/v72_fast/results/final_?.json'))==6)
chk('  无配置同时优于原内容臂',v['n_better_than_orig']==0)
chk('  质量仍显著输已知架构',a['vs_known_bpc纯']['ci95'][0]>0)
chk('  检索仍显著赢已知架构',a['vs_known_检索EM']['ci95'][1]<0)
chk('  frontier_unbroken',v['frontier_unbroken'])
chk('  frontier_pushed=False',not v['frontier_pushed'])
chk('  all_axes_reached=False',not v['all_axes_reached'])
print('\n=== 3. 限定语与凭证 ===')
rep=open(R+'/v72_fast/REPORT.md').read()
for k in ['零状态','读出端','Pareto','不是 7B','340M','多层','16,384','12,160','收敛']:
    chk(f'  报告含「{k}」',k in rep)
cs=open(R+'/v72_fast/CLAIM_STATUS.md').read()
chk('  CLAIM_STATUS 含 v72',('v72' in cs))
hits=[]
for dp,dn,fn in os.walk(R+'/v72_fast'):
    if '__pycache__' in dp:continue
    for ff in fn:
        fp=os.path.join(dp,ff)
        try:t=open(fp,errors='ignore').read()
        except:continue
        if re.search(r'ghp_[A-Za-z0-9]{20,}',t):hits.append(fp)
chk('  无凭证明文',not hits)
print(f'\n=== 汇总 {len(ok)} PASS / {len(bad)} FAIL ===')
if bad:print('  FAIL:',bad);sys.exit(1)
json.dump(dict(pass_=len(ok),fail=len(bad)),open(R+'/v72_fast/results/verify.json','w'),indent=1)
