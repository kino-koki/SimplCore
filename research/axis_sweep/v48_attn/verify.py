#!/usr/bin/env python3
"""v48 全链自检。"""
import json,glob,os,re,sys,math,numpy as np
ok=[];bad=[]
def chk(n,c,d=''):
    (ok if c else bad).append(n)
    print(f'  [{"PASS" if c else "FAIL"}] {n}'+(f'  {d}' if d else ''))
R='/data/workspace';D=R+'/v48_attn/results'
def load(pat):
    o={}
    for f in glob.glob(pat):
        if f.endswith('.log'):continue
        for z in json.load(open(f)).get('per_seed',[]):o[z['seed']]=z
    return o
print('=== 1. gradcheck（修 bug 后）===')
g=json.load(open(D+'/gradcheck2.json'))
for k,v in g.items():chk(f'  {k} ≤1e-8',v['pass_'],f"{v['max_abs']:.2e}")
print('\n=== 2. 口径修正可复现 ===')
old=json.load(open(D+'/wrong_scale/fs_a.json'))['per_seed'][0]
new=json.load(open(D+'/check_a.json'))['per_seed'][0]
chk('  乘 ln2 逐位一致',abs(old['pure_bpc_full']*math.log(2)-new['pure_bpc_full'])<1e-12)
chk('  EM 不受影响',old['main']['em']==new['main']['em'])
chk('  bpc混 不受影响',abs(old['main']['bpc']-new['main']['bpc'])<1e-9)
print('\n=== 3. 40 配置网格 ===')
rows=[json.load(open(f)) for f in glob.glob(D+'/g_*.json')]
chk('  40 配置齐全',len(rows)==40,str(len(rows)))
chk('  全网格 EM 主 ≤0.05',max(r['main']['em'] for r in rows)<=0.05,
    f"max={max(r['main']['em'] for r in rows):.3f}")
chk('  最优 bpc纯 <3.71',min(r['pure_bpc_full'] for r in rows)<3.71,
    f"{min(r['pure_bpc_full'] for r in rows):.4f}")
print('\n=== 4. 三方 6-seeds 正式 ===')
f=json.load(open(D+'/final_verdict.json'));v=f['verdict']
chk('  6 seeds',len(f['seeds'])==6)
chk('  vs attention 5赢1输',v['wins_vs_attn']==5 and v['losses_vs_attn']==1)
chk('  attention EM ≈ chance',v['retrieval_em']['attn']<0.03,
    f"{v['retrieval_em']['attn']:.4f}")
chk('  内容槽 EM >0.6',v['retrieval_em']['content']>0.6)
chk('  两质量轴都赢',f['axes']['bpc_pure_full']['ci95'][1]<0 and
    f['axes']['bpc_mix']['ci95'][1]<0)
print('\n=== 5. 欠拟合/距离验伪 ===')
lg=[json.load(open(x)) for x in glob.glob(D+'/l_*.json')]
chk('  4 配置齐全',len(lg)==4)
chk('  6400步+gap16 EM 仍 <0.05',
    max(z['main']['em'] for z in lg if z['steps']==6400)<0.05)
diag=json.load(open(D+'/diag.json'))
chk('  权重未塌缩到 self',all(abs(d['self_mean'])<0.5 for d in diag.values()))
print('\n=== 6. FLOPs / 状态轴 ===')
fl=json.load(open(D+'/flops.json'))['rows']
r8=next(r for r in fl if r['L']==8192)
chk('  L=8192 attn/内容 >40×',r8['ratio']>40,f"{r8['ratio']:.2f}×")
chk('  内容槽状态恒 16,384 B',all(r['content_state_bytes']==16384 for r in fl))
chk('  attention KV 随 L 增长',fl[-1]['attn_kv_bytes']>fl[0]['attn_kv_bytes'])
print('\n=== 7. 限定语与凭证 ===')
rep=open(R+'/v48_attn/REPORT.md').read()
for k in ['无 FFN','不能写「超 Transformer」','假 PASS','chance-limited']:
    chk(f'  报告含 {k}',k in rep)
hits=[]
for dp,dn,fn in os.walk(R+'/v48_attn'):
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
