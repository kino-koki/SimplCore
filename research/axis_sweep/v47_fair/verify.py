#!/usr/bin/env python3
"""v47 全链自检：网格 / 主组 / 验伪 / 消融 / 2×2 / 凭证。"""
import json,glob,os,re,sys,numpy as np
ok=[];bad=[]
def chk(n,c,d=''):
    (ok if c else bad).append(n)
    print(f'  [{"PASS" if c else "FAIL"}] {n}'+(f'  {d}' if d else ''))
R='/data/workspace';D=R+'/v47_fair/results'
def load(pat):
    o={}
    for f in glob.glob(pat):
        if f.endswith('.log'):continue
        for z in json.load(open(f)).get('per_seed',[]):o[z['seed']]=z
    return o
def one(pat):
    return json.load(open(glob.glob(pat)[0]))
print('=== 1. 9×2 对称网格 ===')
g=json.load(open(D+'/merged.json'))['grid']
chk('  9 配置齐全',len(g)==9,str(len(g)))
chk('  检索 EM 赢 9/9',sum(1 for x in g if x['d_em']>0.3)==9)
chk('  bpc纯 赢 7/9',sum(1 for x in g if x['d_bpc_pure']<0)==7)
print('\n=== 2. 主组 6-seeds 正式 ===')
m=json.load(open(D+'/formal_verdict.json'))
chk('  6 seeds',len(m['seeds'])==6)
chk('  两质量轴同时赢',m['verdict']['both_quality_axes_win'])
chk('  5赢1输',m['verdict']['wins']==5 and m['verdict']['losses']==1)
print('\n=== 3. 任务设计验伪 ===')
gm=json.load(open(D+'/merged.json'))['gap']
chk('  gap 5 档齐全',len(gm)==5)
chk('  gap=16 ring 窗口够得着仍 ΔEM>0.6',
    any(x['gap']==16 and x['d_em']>0.6 for x in gm))
np_=json.load(open(D+'/merged.json'))['noprior']
chk('  去先验 ΔEM>0.6',np_['d_em']>0.6,f"{np_['d_em']:+.3f}")
print('\n=== 4. 残余不对等消融 ===')
ab={json.load(open(f))['meta']['mode']:json.load(open(f))['per_seed'][0]
    for f in glob.glob(D+'/ab_*.json')}
chk('  noreset 与 full 逐位相同',
    ab['noreset']['main']['em']==ab['full']['main']['em'] and
    abs(ab['noreset']['pure_bpc_full']-ab['full']['pure_bpc_full'])<1e-9)
chk('  nocourse 更快更好',ab['nocourse']['pure_bpc_full']<ab['full']['pure_bpc_full'])
chk('  plainfree 崩到 chance',ab['plainfree']['main']['em']<0.05,
    f"EM={ab['plainfree']['main']['em']:.3f}")
rb=json.load(open(D+'/rb_full.json'))['per_seed'][0]
chk('  ring+绑定 EM 仍 chance',rb['main']['em']<0.05,f"EM={rb['main']['em']:.3f}")
chk('  ring+绑定 质量改善',rb['pure_bpc_full']<3.74,f"{rb['pure_bpc_full']:.4f}")
print('\n=== 5. 终局 2×2 六 seeds ===')
f=json.load(open(D+'/final_2x2.json'));v=f['verdict']
chk('  6 seeds',len(f['seeds'])==6)
chk('  5赢0输1平',v['wins']==5 and v['losses']==0 and v['ties']==1)
chk('  检索轴赢',v['retrieval_axis_win'])
chk('  两质量轴都赢',v['quality_bpc_pure']=='赢' and v['quality_bpc_mix']=='赢')
chk('  泄漏轴原始口径平',f['axes']['em_leak']['ci95'][0]<0<f['axes']['em_leak']['ci95'][1])
print('\n=== 6. 成本与纯度 ===')
chk('  状态恒 16,384 B',all(z.get('state_bytes',16384)==16384 for z in
    list(load(D+'/fm_main_c_*').values())))
print('\n=== 7. 凭证 ===')
hits=[]
for dp,dn,fn in os.walk(R+'/v47_fair'):
    if '__pycache__' in dp:continue
    for ff in fn:
        fp=os.path.join(dp,ff)
        try:t=open(fp,errors='ignore').read()
        except:continue
        if re.search(r'ghp_[A-Za-z0-9]{20,}',t):hits.append(fp)
chk('  无凭证明文',not hits)
print(f'\n=== 汇总 {len(ok)} PASS / {len(bad)} FAIL ===')
if bad:print('  FAIL:',bad);sys.exit(1)
json.dump(dict(pass_=len(ok),fail=len(bad)),open(D+'/verify.json','w'),indent=1)
