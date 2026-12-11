#!/usr/bin/env python3
"""v66 全链自检：调优预算对等 / 双探针 / 判定 / 限定语 / 凭证。"""
import json,glob,os,re,sys
ok=[];bad=[]
def chk(n,c,d=''):
    (ok if c else bad).append(n);print(f'  [{"PASS" if c else "FAIL"}] {n}'+(f'  {d}' if d else ''))
R='/data/workspace'
print('=== 1. 同等调优预算网格留档 ===')
w=glob.glob(R+'/v66_tune/results/s_*.json');f=glob.glob(R+'/v65_fair/results/t_*.json')
chk('  内容臂网格 9 配置',len(w)==9,str(len(w)))
chk('  基线网格 3 配置',len(f)==3,str(len(f)))
wm=[json.load(open(x))['meta'] for x in w];fm=[json.load(open(x))['meta'] for x in f]
chk('  两臂均含 cosine 配置',all(m.get('sched')=='cosine' for m in wm+fm))
chk('  两臂均含 1600 步档',any(m.get('steps')==1600 for m in wm) and any(m.get('steps')==1600 for m in fm))
print('\n=== 2. 正式 6 seeds 双探针 ===')
d=json.load(open(R+'/v66_tune/results/final_verdict.json'))
v=d['verdict'];a=d['axes']
chk('  6 seeds',len(d['seeds'])==6)
chk('  equal_budget',v['equal_budget'])
chk('  equal_tuning_budget',v['equal_tuning_budget'])
chk('  参数12160 状态16384',v['param_count']==12160 and v['state_bytes']==16384)
chk('  两质量轴同时赢',v['both_quality_win'])
chk('  bpc纯 CI上界<0',a['bpc_pure_full']['ci95'][1]<0,f"Δ={a['bpc_pure_full']['delta']:+.5f}")
chk('  bpc混 CI上界<0',a['bpc_mix']['ci95'][1]<0,f"Δ={a['bpc_mix']['delta']:+.5f}")
chk('  检索轴赢',v['retrieval_win'])
chk('  N=400 泄漏轴原始口径平',v['leak400_tie_raw'])
chk('  双探针都存在','em_leak_N=120' in a and 'em_leak_N=400' in a)
chk('  不限预算TF仍更优',v['unfair_tf_bpc_pure']<v['our_bpc_pure'])
print('\n=== 3. 限定语 ===')
rep=open(R+'/v66_tune/REPORT.md').read()
for k in ['同等调优预算','ring-KV 化的完整块','不是 7B','N=400','1600']:
    chk(f'  报告含「{k}」',k in rep)
cs=open(R+'/v66_tune/CLAIM_STATUS.md').read()
chk('  CLAIM_STATUS 含 v66',('v66' in cs))
print('\n=== 4. 凭证 ===')
hits=[]
for dp,dn,fn in os.walk(R+'/v66_tune'):
    if '__pycache__' in dp:continue
    for ff in fn:
        fp=os.path.join(dp,ff)
        try:t=open(fp,errors='ignore').read()
        except:continue
        if re.search(r'ghp_[A-Za-z0-9]{20,}',t):hits.append(fp)
chk('  无凭证明文',not hits)
print(f'\n=== 汇总 {len(ok)} PASS / {len(bad)} FAIL ===')
if bad:print('  FAIL:',bad);sys.exit(1)
json.dump(dict(pass_=len(ok),fail=len(bad)),open(R+'/v66_tune/results/verify.json','w'),indent=1)
