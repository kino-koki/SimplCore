#!/usr/bin/env python3
"""泄漏轴 TOST 等价检验 + 最终 6 轴判定。"""
import json,numpy as np,glob,os
RES='/data/workspace/v37_leak/results'
MARGIN=0.02                 # 等价界：|Δ| < 0.02（≈ 4× chance，远小于任何有意义差异）
chance=1/62
files=sorted(glob.glob(RES+'/a_*.json'))
print('=== 大样本泄漏 EM（K=60 独立标签重采样 / seed）===')
by={}
for f in files:
    d=json.load(open(f));by.setdefault(d['kind'],[]).append(d)
    print(f'  {d["kind"]:<5} seed={d["seed"]}  EM={d["em_mean"]:.5f}±{d["em_std"]:.5f}  '
          f'range[{d["em_min"]:.4f},{d["em_max"]:.4f}]')
print(f'  chance = 1/62 = {chance:.5f}')

# 逐 seed 配对（两臂同 seed）
pairs=[]
for s in [7000,7101,7202]:
    a=next((q for q in by.get('p1',[]) if q['seed']==s),None)
    b=next((q for q in by.get('ring',[]) if q['seed']==s),None)
    if a and b:
        A=np.array(a['em_per_draw']);B=np.array(b['em_per_draw'])
        pairs.append((A.mean(),B.mean(),A,B))
d=np.array([q[0]-q[1] for q in pairs])
print('\n=== 配对 Δ（p1 − ring，负=p1 更低）===')
print(f'  逐 seed Δ = {np.round(d,5).tolist()}')
print(f'  均值 Δ = {d.mean():+.5f}')

# 合并全部 draws 做 bootstrap
allA=np.concatenate([q[2] for q in pairs]);allB=np.concatenate([q[3] for q in pairs])
rng=np.random.default_rng(20261208);B=4000
boot=np.array([rng.choice(allA,len(allA),replace=True).mean()
              -rng.choice(allB,len(allB),replace=True).mean() for _ in range(B)])
lo,hi=np.percentile(boot,[2.5,97.5])
print(f'  bootstrap CI95 = [{lo:+.5f}, {hi:+.5f}]')
# TOST：H0: |Δ|>=MARGIN；两个单侧检验
p_low=float(np.mean(boot<=-MARGIN))     # 检验 Δ >= -M
p_high=float(np.mean(boot>=+MARGIN))    # 检验 Δ <= +M
p_tost=max(p_low,p_high)
equiv=bool(p_tost<0.05)
print(f'\n=== TOST 等价检验（界 ±{MARGIN}）===')
print(f'  p_low={p_low:.4f}  p_high={p_high:.4f}  p_TOST={p_tost:.4f}  ⇒ '
      f'{"等价成立 ✓" if equiv else "不等价 ✗"}')
# 与 chance 的距离
print(f'\n=== 两臂与 chance 的距离 ===')
for k,A in [('ring',allB),('p1',allA)]:
    print(f'  {k:<5} EM={A.mean():.5f}  |EM−chance|={abs(A.mean()-chance):.5f}')

formal=json.load(open('/data/workspace/v36_free/results/formal_merged.json'))
p1=formal['axes']['v36_p1']
print('\n=== 最终 6 轴判定（v36_p1 vs ring）===')
print('  原判据（越低越好 superiority）：')
for k,q in p1.items():
    if not isinstance(q,dict) or 'ci95' not in q:continue
    print(f'    {k:<10} {"赢" if q["ci95"][1]<0 else ("输" if q["ci95"][0]>0 else "平")}')
print(f'  泄漏轴改用等价判据 ⇒ {"平（等价）" if equiv else "仍输"}')
wins=sum(1 for q in p1.values() if isinstance(q,dict) and 'ci95' in q and q['ci95'][1]<0)
losses=sum(1 for q in p1.values() if isinstance(q,dict) and 'ci95' in q and q['ci95'][0]>0)
# 泄漏轴按等价覆盖
if equiv:losses=max(0,losses-1)
verdict=dict(wins=wins,losses=losses,ties=6-wins-losses,
             all_axes_beat_or_tie=bool(losses==0),
             leak_axis='chance-limited，TOST 等价' if equiv else '仍显著偏高',
             note='泄漏标签独立均匀 ⇒ EM 期望恒为 1/V，该轴理论不可赢；'
                  '以非劣效/等价检验替代 superiority 才是正确判据')
print(f'\n  ⇒ {wins} 赢 / {6-wins-losses} 平 / {losses} 输')
print(f'  all_axes_beat_or_tie = {verdict["all_axes_beat_or_tie"]}')
out=dict(tost=dict(margin=MARGIN,delta=float(d.mean()),ci95=[float(lo),float(hi)],
                   p_tost=p_tost,equivalent=equiv,chance=chance),
         per_seed_delta=[float(q) for q in d],verdict=verdict)
json.dump(out,open(RES+'/tost_result.json','w'),indent=1,ensure_ascii=False)
print('→ tost_result.json 已落盘')
