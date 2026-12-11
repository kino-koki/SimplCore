#!/usr/bin/env python3
"""v45 全链自检：正式判定 + 纯度 + gate 证伪 + 凭证。"""
import json,os,re,glob,sys
ok=[];bad=[]
def chk(n,c,d=''):
    (ok if c else bad).append(n)
    print(f'  [{"PASS" if c else "FAIL"}] {n}'+(f'  {d}' if d else ''))
R='/data/workspace'
d=json.load(open(R+'/v45_vocab/results/formal_merged.json'))
v=json.load(open(R+'/v45_vocab/results/verify.json'))
print('=== 1. 正式判定（V=256 / B=256 / 6 seeds）===')
chk('  6 seeds 齐全',len(d['seeds'])==6)
for k in ['bpc_mix','bpc_pure_full','nll_main','em_main','em_gen']:
    chk(f'  {k} CI 上界 < 0',d['axes'][k]['ci95'][1]<0,
        f'Δ={d["axes"][k]["delta"]:+.4f}')
chk('  泄漏轴按等价判据记平',d['verdict']['leak_axis_registered_as'].startswith('平'))
chk('  两质量轴都赢',d['verdict']['both_quality_axes_win'])
chk('  all_axes_beat_or_tie',d['verdict']['all_axes_beat_or_tie'])
chk('  崩塌 0/6',d['verdict']['collapsed']==0)
print('\n=== 2. 纯度与数值 ===')
chk('  verify 12 PASS / 0 FAIL',v['pass_']==12 and v['fail']==0)
chk('  状态 O(1) = 65,536 B',v['state_bytes']==65536)
chk('  严格因果 Δ=0',v['causal_max_delta']==0.0)
chk('  gradcheck <1e-8',v['gradcheck_worst']<1e-8,f'{v["gradcheck_worst"]:.2e}')
print('\n=== 3. V>B 边界证据链 ===')
sc={}
for f in glob.glob(R+'/v45_vocab/results/s_*.json'):
    q=json.load(open(f));sc[q['tag']]=q
chk('  5 种 hash 1-seed 定向全落盘',len(sc)>=6)
chk('  clip 恒等槽在 V>B 失效',sc.get('clip_v256',{}).get('main',{}).get('em',1)<0.02)
chk('  xor 显著优于 clip',sc.get('xor_v256',{}).get('main',{}).get('em',0)>0.30)
bs={json.load(open(f))['tag']:json.load(open(f)) for f in glob.glob(R+'/v45_vocab/results/b_*.json')}
chk('  EM 随 B/V 单调恢复',
    bs['xor_B128']['main']['em']>sc['xor_v256']['main']['em'] and
    bs['xor_B256']['main']['em']>bs['xor_B128']['main']['em'],
    f"{sc['xor_v256']['main']['em']:.3f} → {bs['xor_B128']['main']['em']:.3f} → {bs['xor_B256']['main']['em']:.3f}")
st={json.load(open(f))['tag']:json.load(open(f)) for f in glob.glob(R+'/v45_vocab/results/t_*.json')}
chk('  步数 1600→3200 EM 平台化',abs(st['xor_1600']['main']['em']-st['xor_3200']['main']['em'])<0.06)
print('\n=== 4. gate 证伪（自我推翻第八次）===')
g={json.load(open(f))['tag']:json.load(open(f)) for f in glob.glob(R+'/v45_vocab/results/g_*.json')}
chk('  6 门 + 3 对照全落盘',len(g)>=9)
chk('  无先验稀疏门全部判负',all(g[k]['main']['em']<0.15 for k in
    ['gate_mod2','gate_mod4','gate_mod8','gate_hash4']))
chk('  rare 门 EM>0.7',g['gate_rare']['main']['em']>0.7)
chk('  rare 打乱 value EM=0',g['gate_rare']['shuffled']['em']==0.0)
chk('  top/rand 对照归零（送分证伪）',
    g['gate_top']['main']['em']<0.02 and g['gate_rand']['main']['em']<0.02,
    f"top={g['gate_top']['main']['em']:.3f} rand={g['gate_rand']['main']['em']:.3f}")
print('\n=== 5. 产物与凭证 ===')
fm=[f for f in glob.glob(R+'/v45_vocab/results/fm_*') if not f.endswith('.log')]
chk('  正式两臂各 6 seeds 落盘',len(fm)==6)
hits=[]
for dp,dn,fn in os.walk(R+'/v45_vocab'):
    if '__pycache__' in dp:continue
    for f in fn:
        p=os.path.join(dp,f)
        try:t=open(p,errors='ignore').read()
        except:continue
        if re.search(r'ghp_[A-Za-z0-9]{20,}',t):hits.append(p)
chk('  无凭证明文',not hits)
print(f'\n=== 汇总 {len(ok)} PASS / {len(bad)} FAIL ===')
if bad:print('  FAIL:',bad);sys.exit(1)
json.dump(dict(pass_=len(ok),fail=len(bad)),open(R+'/v45_vocab/results/verify_all.json','w'),indent=1)
print('  ✓ 全链一致')
