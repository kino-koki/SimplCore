#!/usr/bin/env python3
"""v71 全链自检：预算不变 / gradcheck / 因果 / 判定 / 前沿 / 限定语 / 凭证。"""
import json,glob,os,re,sys
ok=[];bad=[]
def chk(n,c,d=''):
    (ok if c else bad).append(n);print(f'  [{"PASS" if c else "FAIL"}] {n}'+(f'  {d}' if d else ''))
R='/data/workspace'
gc=json.load(open(R+'/v71_fuse/results/gradcheck.json'))
v=json.load(open(R+'/v71_fuse/results/final_verdict.json'))['verdict']
a=json.load(open(R+'/v71_fuse/results/final_verdict.json'))['axes']
print('=== 1. 预算与正确性 ===')
chk('  gradcheck 4 配置 PASS',sum(1 for k,x in gc.items() if k!='_budget' and x['pass_'])==4)
chk('  参数 12160 (+gamma标量)',gc['_budget']['param_count']==12161)
chk('  状态 16384 B 不变',gc['_budget']['state_bytes']==16384)
chk('  严格因果 Δ=0',gc['_budget']['causal_delta']==0.0)
chk('  前缀可加 Δ=0',gc['_budget']['prefix_delta']==0.0)
chk('  6 seeds',v['seeds']==6)
print('\n=== 2. 融合 = 前沿内微移（推翻初版「零增益」假设）===')
chk('  bpc纯 显著改善但幅度 <0.03',
    a['vs_orig_bpc纯']['ci95'][1]<0 and abs(a['vs_orig_bpc纯']['delta'])<0.03,
    f"Δ={a['vs_orig_bpc纯']['delta']:+.5f}")
chk('  bpc混 显著改善但幅度 <0.03',
    a['vs_orig_bpc混']['ci95'][1]<0 and abs(a['vs_orig_bpc混']['delta'])<0.03)
chk('  检索 EM 显著退但幅度 <0.12',
    a['vs_orig_检索EM']['ci95'][0]>0 and abs(a['vs_orig_检索EM']['delta'])<0.12,
    f"Δ={a['vs_orig_检索EM']['delta']:+.5f}")
chk('  质量差距仅缩 4.1%（非破前沿）',
    0.03<v['fusion_gain']/0.4286<0.06,f"{v['fusion_gain']/0.4286*100:.1f}%")
print('\n=== 3. 前沿未破 ===')
chk('  质量仍显著输已知架构',a['vs_known_bpc纯']['ci95'][0]>0)
chk('  检索仍显著赢已知架构',a['vs_known_检索EM']['ci95'][1]<0)
chk('  frontier_unbroken',v['frontier_unbroken'])
chk('  all_axes_reached=False',not v['all_axes_reached'])
print('\n=== 4. 配置留档 ===')
chk('  lam 定向 6 配置',len([f for f in glob.glob(R+'/v71_fuse/results/s_l*.json')])==6)
chk('  qctx×lam 定向 ≥6 配置',len([f for f in glob.glob(R+'/v71_fuse/results/s_q*.json')])>=6)
chk('  正式 6 份',len(glob.glob(R+'/v71_fuse/results/final_?.json'))==6)
print('\n=== 5. 限定语与凭证 ===')
rep=open(R+'/v71_fuse/REPORT.md').read()
for k in ['递推','零增益','Pareto','不是 7B','340M','多层','16,384','12,160']:
    chk(f'  报告含「{k}」',k in rep)
cs=open(R+'/v71_fuse/CLAIM_STATUS.md').read()
chk('  CLAIM_STATUS 含 v71',('v71' in cs))
hits=[]
for dp,dn,fn in os.walk(R+'/v71_fuse'):
    if '__pycache__' in dp:continue
    for ff in fn:
        fp=os.path.join(dp,ff)
        try:t=open(fp,errors='ignore').read()
        except:continue
        if re.search(r'ghp_[A-Za-z0-9]{20,}',t):hits.append(fp)
chk('  无凭证明文',not hits)
print('\n=== 6. 前沿候选判定 ===')
fv=json.load(open(R+'/v71_fuse/results/frontier_verdict.json'))
fa=fv['axes'];fvv=fv['verdict']
chk('  正式 6 份前沿候选',len(glob.glob(R+'/v71_fuse/results/front_?.json'))==6)
chk('  检索显著赢 v70 最优点',fa['检索EM']['ci95'][1]<0)
chk('  bpc纯 显著差于 v70 最优点',fa['bpc纯']['ci95'][0]>0)
chk('  dominates_v70_best=False',not fvv['dominates_v70_best'])
chk('  frontier_pushed=False',not fvv['frontier_pushed'])
chk('  all_axes_reached=False',not fvv['all_axes_reached'])
chk('  12 配置定向留档',len(glob.glob(R+'/v71_fuse/results/s_*.json'))==12)
print(f'\n=== 汇总 {len(ok)} PASS / {len(bad)} FAIL ===')
if bad:print('  FAIL:',bad);sys.exit(1)
json.dump(dict(pass_=len(ok),fail=len(bad)),open(R+'/v71_fuse/results/verify.json','w'),indent=1)
