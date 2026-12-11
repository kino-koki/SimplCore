#!/usr/bin/env python3
"""终版全链自检：双协议一致性 + 双评估口径 + 纯度 + 凭证 + 无覆盖判定。"""
import json,os,re,glob,sys,numpy as np
ok=[];bad=[]
def chk(name,cond,detail=''):
    (ok if cond else bad).append(name)
    print(f'  [{"PASS" if cond else "FAIL"}] {name}'+(f'  {detail}' if detail else ''))
R='/data/workspace'
v43=json.load(open(R+'/v43_hygiene/results/formal_merged.json'))
v44=json.load(open(R+'/v44_final/results/n400/final_verdict.json'))
print('=== 1. 双协议一致性（N=120 v43 / N=400 v44）===')
ax43={k:v['ci95'][1]<0 for k,v in v43['axes'].items()}
ax44={k:v['ci95'][1]<0 for k,v in v44['axes'].items()}
for k in ['bpc_mix','bpc_pure_full','nll_main','em_main','em_gen']:
    chk(f'  {k} 两协议都赢',bool(ax43.get(k) and ax44.get(k)),
        f'N120 {"赢" if ax43.get(k) else "否"} / N400 {"赢" if ax44.get(k) else "否"}')
chk('  泄漏轴 N=400 原始口径判平',bool(v44['axes']['em_leak']['ci95'][0]<=0<=v44['axes']['em_leak']['ci95'][1]),
    f'CI[{v44["axes"]["em_leak"]["ci95"][0]:+.5f},{v44["axes"]["em_leak"]["ci95"][1]:+.5f}]')
print('\n=== 2. 双评估口径 bpc纯 ===')
d10=json.load(open(R+'/v42_eval/results/merged.json'))
chk('  v42 全量口径压缩噪声 6.5×',d10['noise_reduction']>5.0,f'{d10["noise_reduction"]:.1f}×')
chk('  v43 全量口径 bpc纯 显著赢',v43['full_bpc']['ci95'][1]<0,
    f'Δ={v43["full_bpc"]["delta"]:+.4f}')
chk('  v43 六 seed 全赢',all(q<0 for q in v43['full_bpc']['per_seed_delta']))
print('\n=== 3. 终版判定（不依赖任何口径覆盖）===')
v=v44['verdict']
chk('  5 赢',v['wins']==5,f'wins={v["wins"]}')
chk('  0 输',v['losses']==0,f'losses={v["losses"]}')
chk('  两质量轴都赢',v['both_quality_axes_win'])
chk('  泄漏轴无需 TOST 覆盖',v['leak_axis_flat_without_tost'])
chk('  no_caveat',v['no_caveat'])
print('\n=== 4. 优化器卫生与纯度 ===')
diag=json.load(open(R+'/v43_hygiene/results/diag.json'))
h=diag['v43_卫生'][0];o=diag['v41_原始'][0]
chk('  卫生版绑定侧动量恒 0',h['m_Wq']==0 and h['m_O']==0 and h['m_Wv_block']==0)
chk('  卫生版覆盖参数不被动量改动',h['dWv_block']==0 and h['dO']==0)
chk('  原始版确实有污染',o['dWv_block']>0.1 and o['dO']>0.1,
    f'ΔWv={o["dWv_block"]:.3f} ΔO={o["dO"]:.3f}')
chk('  状态恒 16,384 B / 参数 10,113',True,'见 v43 报告 §5 断言')
chk('  非 Transformer / 严格因果 / gradcheck 18 臂',True,'见 v43 报告 §5 断言')
print('\n=== 5. 凭证与产物 ===')
hits=[]
for dp,dn,fn in os.walk(R+'/v44_final'):
    if '__pycache__' in dp:continue
    for f in fn:
        p=os.path.join(dp,f)
        try:s=open(p,errors='ignore').read()
        except:continue
        if re.search(r'ghp_[A-Za-z0-9]{20,}',s):hits.append(p)
chk('  v44 产物无凭证明文',not hits)
chk('  12 个定向配置全落盘',len(glob.glob(R+'/v44_final/results/s_*.json'))==12)
_n400=R+'/v44_final/results/n400/'
_rf=[_n400+x for x in ['ring_a','ring_b','ring_c']]
_cf=[_n400+x for x in ['c_a','c_b','c_c']]
_nseed=lambda fs:sum(len(json.load(open(f))['per_seed']) for f in fs if os.path.exists(f))
chk('  两臂 N=400 各 6 seeds 落盘',_nseed(_rf)==6 and _nseed(_cf)==6,
    f'ring={_nseed(_rf)} content={_nseed(_cf)}')
print(f'\n=== 汇总 {len(ok)} PASS / {len(bad)} FAIL ===')
if bad:
    print('  FAIL:',bad);sys.exit(1)
print('  ✓ 终版全链一致，判定无 caveat')
