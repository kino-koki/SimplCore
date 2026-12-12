#!/usr/bin/env python3
"""v67–v68 全链自检：双口径一致性 / 长度外推 / 壁钟 / 限定语 / 凭证。"""
import json,glob,os,re,sys,numpy as np
ok=[];bad=[]
def chk(n,c,d=''):
    (ok if c else bad).append(n);print(f'  [{"PASS" if c else "FAIL"}] {n}'+(f'  {d}' if d else ''))
R='/data/workspace'
v67=json.load(open(R+'/v67_step/results/final_verdict.json'))
v68=json.load(open(R+'/v68_step/results/final_verdict.json'))
v66=json.load(open(R+'/v66_tune/results/final_verdict.json'))
print('=== 1. 双口径判定一致性 ===')
a,b,c=v67['verdict'],v68['verdict'],v66['verdict']
chk('  v66 同等调优 5赢0输',c['wins']==5 and c['losses']==0)
chk('  v66 两质量轴同时赢',c['both_quality_win'])
chk('  v67 严格同步数 4赢1平0输',a['wins']==4 and a['losses']==0 and a['ties']==1)
chk('  v67 两质量轴同时赢=False',not a['both_quality_win'])
chk('  v68 严格同步数 4赢1平0输',b['wins']==4 and b['losses']==0 and b['ties']==1)
chk('  v68 两质量轴同时赢=False',not b['both_quality_win'])
chk('  v67/v68 bpc纯 都是平不是输',
    v67['axes']['bpc_pure_full']['ci95'][0]<0<v67['axes']['bpc_pure_full']['ci95'][1]
    and v68['axes']['bpc_pure_full']['ci95'][0]<0<v68['axes']['bpc_pure_full']['ci95'][1])
chk('  v66 bpc纯 显著赢',v66['axes']['bpc_pure_full']['ci95'][1]<0)
print('\n=== 2. 检索轴两口径都赢 ===')
for nm,d in [('v66',c),('v67',a),('v68',b)]:
    chk(f'  {nm} retrieval_win',d['retrieval_win'])
print('\n=== 3. 长度外推新轴 ===')
ext=v67['ext']
chk('  4 个长度档',len(ext)==4 and set(ext)=={'128','256','512','1024'})
chk('  4/4 EM 显著赢',v67['verdict']['ext_em_win']==4)
chk('  4/4 nll 显著赢',all(ext[k]['nll']['ci95'][1]<0 for k in ext))
chk('  衰减 ≤0.03',v67['verdict']['ext_decay_content']<=0.03,
    f"{v67['verdict']['ext_decay_content']:+.4f}")
print('\n=== 4. 壁钟方向反转 ===')
chk('  v68 同800步内容臂更快',b['wall_content']<b['wall_fair'],
    f"{b['wall_content']:.1f}s vs {b['wall_fair']:.1f}s")
chk('  v66 同等调优内容臂更慢',v66['verdict']['content_steps']>v66['verdict']['baseline_steps'])
print('\n=== 5. 预算与配置留档 ===')
chk('  v68 定向 6 配置',len(glob.glob(R+'/v68_step/results/s_*.json'))==6)
chk('  v67 权重 12 份',len(glob.glob(R+'/v67_step/results/w_*.npz'))==12)
for nm,d in [('v67',a),('v68',b)]:
    chk(f'  {nm} 参数12160/状态16384',d['param_count']==12160 and d['state_bytes']==16384)
    chk(f'  {nm} equal_steps=True',d['equal_steps'] and d['steps']==800)
print('\n=== 6. 限定语与凭证 ===')
rep=open(R+'/v68_step/REPORT.md').read()
for k in ['同等调优预算','严格同训练步数','平不是输','ring-KV 化的完整块','不是 7B','多层堆叠未验证','1.55×']:
    chk(f'  报告含「{k}」',k in rep)
cs=open(R+'/v68_step/CLAIM_STATUS.md').read()
chk('  CLAIM_STATUS 含 v67–v68',('v67' in cs and 'v68' in cs))
hits=[]
for dp,dn,fn in os.walk(R+'/v68_step'):
    if '__pycache__' in dp:continue
    for ff in fn:
        fp=os.path.join(dp,ff)
        try:t=open(fp,errors='ignore').read()
        except:continue
        if re.search(r'ghp_[A-Za-z0-9]{20,}',t):hits.append(fp)
chk('  无凭证明文',not hits)
print(f'\n=== 汇总 {len(ok)} PASS / {len(bad)} FAIL ===')
if bad:print('  FAIL:',bad);sys.exit(1)
json.dump(dict(pass_=len(ok),fail=len(bad)),open(R+'/v68_step/results/verify.json','w'),indent=1)
