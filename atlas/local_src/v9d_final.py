# -*- coding: utf-8 -*-
"""v9d 最终决定性: 最优纯净配置, 6000 步 / 大评测样本降噪 / 5 seeds / 曲线 / 2x 对手。
判定阈值与 v9 头部协议完全一致, 不放宽。"""
import importlib.util, json, math, numpy as np, os, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sp=importlib.util.spec_from_file_location('m','complete_beyond_v9.py')
m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
_fd=importlib.util.spec_from_file_location('fd','final_decisive.py')
FD=importlib.util.module_from_spec(_fd); _fd.loader.exec_module(FD)
tr,te,V,_=m.load_corpus()
CFG=dict(D=32,V=V,L=48,Vc=64,M=64,n_eval=300,n_eval_ood=200,
         ood_L=(96,192,384),train=tr,test=te)
OPT=dict(layers=6,M=64,alpha=0.0,beta=1.0,Hmult=4,lr=2e-3,
         curriculum=(48,96,192),name='L6_lr0.002_b1.0_H4')
SEEDS=(11,22,33,44,55)
CK=(1500,2500,3500,4500,6000)

def meas(a,b,sd):
    return m.measure(CFG,a,b,sd,CFG['n_eval'],CFG['n_eval_ood'],CFG['ood_L'])

print('=== A. 5 seeds x 6000 steps, curve (large eval n) ===',flush=True)
per_seed={}
for sd in SEEDS:
    a,b=m.build_pair(CFG,OPT,sd)
    oa=m.Adam(a.params(),lr=OPT['lr']); ob=m.Adam(b.params(),lr=OPT['lr'])
    ra=np.random.default_rng(1000+sd); rb=np.random.default_rng(1000+sd)
    Ls=OPT['curriculum']; total=max(CK); rec={}
    for s in range(1,total+1):
        for arm,o,rng_ in ((a,oa,ra),(b,ob,rb)):
            o.lr=OPT['lr']*(0.2+0.8*0.5*(1+math.cos(math.pi*(s-1)/total)))
            Li=min(int(Ls[int(rng_.integers(0,len(Ls)))]),len(tr)-2)
            x,y,dts=m.sample_window(tr,Li,rng_)
            _,_,c=arm.forward(x,dts,y); o.step(arm.backward(c))
        if s in CK:
            r=meas(a,b,sd); rec[f'step{s}']=dict(**r,axes=m.axes_ok(r))
    per_seed[f'seed{sd}']=rec
    print(f"  s{sd}: "+" ".join(f"{k[4:]}:{v['A1']:+.2f}/{v['A2min']:+.2f}/{v['A3']:+.2f}={v['axes']}"
                               for k,v in rec.items()),flush=True)

agg={}
for k in [f'step{c}' for c in CK]:
    rs=[per_seed[f'seed{s}'][k] for s in SEEDS]
    A1=float(np.mean([r['A1'] for r in rs])); A2=float(np.mean([r['A2min'] for r in rs]))
    A3=float(np.mean([r['A3'] for r in rs]))
    agg[k]=dict(A1=round(A1,4),A2min=round(A2,4),A3=round(A3,4),
                all3=bool(A1<=0.05 and A2<-0.05 and A3<=0.05),
                per_seed_axes=[r['axes'] for r in rs])
flags=[agg[f'step{c}']['all3'] for c in CK]
runs=[];cur=0
for f in flags: cur=cur+1 if f else 0; runs.append(cur)
stable=dict(longest_consecutive=max(runs),required=3,stable_achieved=bool(max(runs)>=3),
            flags=flags)
print('=== aggregate ===',flush=True)
for c in CK:
    a=agg[f'step{c}'];print(f"  step{c:>5}: A1 {a['A1']:+.4f} A2min {a['A2min']:+.4f} "
                            f"A3 {a['A3']:+.4f} 3轴={a['all3']} "
                            f"per-seed={sum(a['per_seed_axes'])}/5",flush=True)
print('  stable:',stable,flush=True)

print('=== B. 2x opponent (3 seeds, 3000 steps, per-step 2 updates) ===',flush=True)
fair={}
for sd in (11,22,33):
    a,b=m.build_pair(CFG,OPT,sd)
    oa=m.Adam(a.params(),lr=OPT['lr']); ob=m.Adam(b.params(),lr=OPT['lr'])
    ra=np.random.default_rng(1000+sd); rb=np.random.default_rng(1000+sd)
    Ls=OPT['curriculum']; steps=3000
    for s in range(1,steps+1):
        for arm,o,rng_,mult in ((a,oa,ra,1),(b,ob,rb,2)):
            o.lr=OPT['lr']*(0.2+0.8*0.5*(1+math.cos(math.pi*(s-1)/steps)))
            for _ in range(mult):
                Li=min(int(Ls[int(rng_.integers(0,len(Ls)))]),len(tr)-2)
                x,y,dts=m.sample_window(tr,Li,rng_)
                _,_,c=arm.forward(x,dts,y); o.step(arm.backward(c))
    r=meas(a,b,sd); fair[f'seed{sd}']=dict(**r,axes=m.axes_ok(r))
    print(f"  s{sd}: A1 {r['A1']:+.4f} A2min {r['A2min']:+.4f} A3 {r['A3']:+.4f} "
          f"3轴={m.axes_ok(r)}",flush=True)
fair_all=all(v['axes'] for v in fair.values())
print('  2x ALL=',fair_all,flush=True)

print('=== C. gradcheck / CI / deterministic ===',flush=True)
a,b=m.build_pair(CFG,OPT,11); rng=np.random.default_rng(9000)
x,y,dts=m.sample_window(tr,48,rng)
e1,bad1=m.grad_check(a,x,dts,y,rng); e2,bad2=m.grad_check(b,x,dts,y,rng)
RP,_=m.load_real_purity(); ci=m.ci_audit_v9(RP,dict(CFG,M=64))
det=m.deterministic_check(CFG,OPT,steps=500)
print('  grad',e1,e2,'CI',ci['passed'],'/',ci['total'],'det',det['identical'],flush=True)

# 成本/可行性
state=a.state_bytes(); cuts=FD.deterministic_feasibility(32)

q_complete=bool(stable['stable_achieved'] and fair_all and ci['all_pass'] and det['identical']
                and e1<5e-3 and e2<5e-3 and all(agg[f'step{c}']['all3'] for c in CK[-3:]))
COMPLETE=bool(q_complete)
out=dict(opt=OPT,seeds=list(SEEDS),checkpoints=list(CK),per_seed=per_seed,aggregate=agg,
         stable=stable,fair=fair,fair_all=fair_all,
         gradcheck=dict(sgc=e1,attn=e2,bad=bad1[:2]+bad2[:2]),
         ci=dict(passed=ci['passed'],total=ci['total'],all_pass=ci['all_pass'],
                 dual_err=ci['dual_err'],dual_bwd_err=ci['dual_bwd_err']),
         deterministic=det,state_bytes=state,params=dict(sgc=m.param_count(a),attn=m.param_count(b)),
         deterministic_feasibility=cuts,
         final=dict(COMPLETE_BEYOND=COMPLETE,
                    quality_stable=stable['stable_achieved'],
                    quality_2x_opponent=fair_all,
                    ci_pass=ci['all_pass'],deterministic=det['identical'],
                    last3_checkpoints_all3=[agg[f'step{c}']['all3'] for c in CK[-3:]],
                    A1_at_6000=agg['step6000']['A1'],A2min_at_6000=agg['step6000']['A2min'],
                    A3_at_6000=agg['step6000']['A3']))
json.dump(out,open('v9d_final_results.json','w'),ensure_ascii=False,indent=2,default=str)
print('DONE -> v9d_final_results.json',flush=True)
print('FINAL:',json.dumps(out['final'],ensure_ascii=False),flush=True)
