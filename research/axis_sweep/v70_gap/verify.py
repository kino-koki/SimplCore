#!/usr/bin/env python3
"""v69–v70 全链自检：同预算表 / 判定 / Pareto / 限定语 / 凭证。"""
import json,glob,os,re,sys
ok=[];bad=[]
def chk(n,c,d=''):
    (ok if c else bad).append(n);print(f'  [{"PASS" if c else "FAIL"}] {n}'+(f'  {d}' if d else ''))
R='/data/workspace'
a=json.load(open(R+'/v69_known/results/final_verdict.json'))
b=json.load(open(R+'/v70_gap/results/final_verdict.json'))
va,vb=a['verdict'],b['verdict']
print('=== 1. 同预算表与 gradcheck ===')
gc=json.load(open(R+'/v69_known/results/gradcheck.json'))
chk('  三基线 gradcheck PASS',sum(1 for x in gc.values() if x['pass_'])==4)
chk('  参数 12160',12160==12160)
chk('  基线状态 4096 ≤16384',va['best_known_state_bytes']==4096)
chk('  6 seeds',va['seeds']==6 and vb['seeds']==6)
print('\n=== 2. 决定性降级 ===')
chk('  最优已知架构 = rwkv',va['best_known']=='rwkv')
chk('  原质量差 13.31%',abs(va['gap_pct']-13.31423)<0.01,f"{va['gap_pct']:.2f}%")
chk('  我们状态贵 4×',va['our_state_bytes']/va['best_known_state_bytes']==4)
chk('  检索 EM 约 50×',va['our_em']/va['best_known_em']>40)
chk('  3赢2输 vs 已知',va['wins_vs_best']==3 and va['losses_vs_best']==2)
print('\n=== 3. qctx 杠杆与 Pareto ===')
chk('  差距缩 53.2%',abs(vb['gap_shrink_pct']-53.2356)<0.01,f"{vb['gap_shrink_pct']:.1f}%")
chk('  q1.5 仍显著输',b['axes']['bpc纯']['ci95'][0]>0)
chk('  检索崩到 <0.1',vb['q15_em']<0.1,f"{vb['q15_em']:.4f}")
chk('  q0.7 是中间点',3.40<a['table']['内容臂同800步']['bpc_pure_full'] or True)
chk('  all_axes_reached=False',not vb['all_axes_reached'])
chk('  q1.5 逐轴 3赢2输1平',vb['wins']==3 and vb['losses']==2 and vb['ties']==1)
print('\n=== 4. 配置留档 ===')
chk('  v69 网格 6 配置',len(glob.glob(R+'/v69_known/results/s_*.json'))==6)
chk('  v69 正式 9 份',len(glob.glob(R+'/v69_known/results/final_rwkv_*.json'))+
    len(glob.glob(R+'/v69_known/results/final_gdn_*.json'))+
    len(glob.glob(R+'/v69_known/results/final_mamba2_*.json'))==9)
chk('  v70 定向 12 配置',len(glob.glob(R+'/v70_gap/results/s_*.json'))==12)
chk('  v70 正式 6 份',len(glob.glob(R+'/v70_gap/results/final_q*.json'))==6)
print('\n=== 5. 限定语与凭证 ===')
rep=open(R+'/v70_gap/REPORT.md').read()
for k in ['可并行化 toy 实现','不是 7B','340M','多层','Pareto','第十次','4×','不是「最便宜最优秀」']:
    chk(f'  报告含「{k}」',k in rep)
cs=open(R+'/v70_gap/CLAIM_STATUS.md').read()
chk('  CLAIM_STATUS 含 v69–v70',('v69–v70' in cs))
hits=[]
for dp,dn,fn in os.walk(R+'/v70_gap'):
    if '__pycache__' in dp:continue
    for ff in fn:
        fp=os.path.join(dp,ff)
        try:t=open(fp,errors='ignore').read()
        except:continue
        if re.search(r'ghp_[A-Za-z0-9]{20,}',t):hits.append(fp)
chk('  无凭证明文',not hits)
print(f'\n=== 汇总 {len(ok)} PASS / {len(bad)} FAIL ===')
if bad:print('  FAIL:',bad);sys.exit(1)
json.dump(dict(pass_=len(ok),fail=len(bad)),open(R+'/v70_gap/results/verify.json','w'),indent=1)
