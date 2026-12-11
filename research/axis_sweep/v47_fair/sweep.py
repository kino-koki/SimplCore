#!/usr/bin/env python3
"""v47 · 对称优化器网格（消除 v46 发现的根因）。

两臂用**同一个 Adam 实现、同一组 lr 日程 / lr_mult / clip / 步数**。
内容臂只保留架构必需的 proj 三段绑定 + gradfix + reset_released，
**去掉 r_slow 慢 lr**（ring 没有，内容臂也不该有）⇒ 优化器完全对等。
唯一差异 = 架构本身 + 参数绑定约束。

ring 侧的 9 个同等配置已在 v46_audit 落盘，本脚本只补内容臂 9 个，
组成 9×2 完整网格。逐配置配对，报告「9 个同等配置下赢几次」。

用法: sweep.py <tag> <kind> <schedule> <lr_mult> <clip> <steps> <out> [seed]
schedule: plain | cosine | warmup | threestage
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v18_cheap')
from ring_baseline import RingKVMixer
_sp43=_ilu.spec_from_file_location('_v43s','/data/workspace/v43_hygiene/screen.py')
_v43=_ilu.module_from_spec(_sp43);_sp43.loader.exec_module(_v43)
proj,gradfix,reset_released=_v43.proj,_v43.gradfix,_v43.reset_released
_sp44=_ilu.spec_from_file_location('_v44s','/data/workspace/v44_final/screen.py')
vs=_ilu.module_from_spec(_sp44);_sp44.loader.exec_module(vs)
sp=_ilu.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_ilu.module_from_spec(sp);sp.loader.exec_module(v)
RES='/data/workspace/v47_fair/results'
GAMMA,BETA=5.0,2.0

def adam(p,g,m,vv,t,lr,clip,slow=None,r_slow=1.0):
    b1,b2,eps=0.9,0.999,1e-8
    for k in p:
        gg=np.clip(g[k],-clip,clip)
        m[k]=b1*m[k]+(1-b1)*gg;vv[k]=b2*vv[k]+(1-b2)*gg*gg
        r=r_slow if (slow and k in slow) else 1.0
        p[k]=p[k]-r*lr*(m[k]/(1-b1**t))/(np.sqrt(vv[k]/(1-b2**t))+eps)

def main(tag,kind,sched,lrm,clip,steps,outname,seed=7000):
    cc,tr,va,kp,_=R.load_data();V=cc.V
    P=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,V,size=y.shape),y),m) for x,y,m in Lk]
    rng=np.random.default_rng(seed);t0=time.time()
    base=R.LR*lrm
    first=None;last=None
    if kind=='ring':
        arm=RingKVMixer();p=R.f32(R.init_aligned(rng,V=V))
    else:
        arm=v.DualChannelMixer(gamma=GAMMA,beta=BETA,rec_B=64)
        p=R.f32(v.init_params(rng,V=V,gamma=GAMMA));proj(p,'p0')
    m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
    if kind=='content':
        na,nb,nc=steps//4,steps//2,steps//4;na+=(steps-na-nb-nc)
        phases=[('p0',na,set()),('p2',nb,set()),('p1',nc,{'O'})]
    step=0
    loops=phases if kind=='content' else [(None,steps,set())]
    for pi,(cur,nstep,slow) in enumerate(loops):
        if kind=='content' and pi>0:reset_released(m,vv,phases[pi-1][0],cur)
        for _ in range(nstep):
            step+=1;t=step
            frac=t/steps
            if sched=='cosine':lr=base*0.5*(1+np.cos(np.pi*frac))
            elif sched=='warmup':lr=base*min(1.0,t/200.0)
            elif sched=='threestage':lr=base*(1.0 if frac<0.25 else (0.5 if frac<0.75 else 0.25))
            else:lr=base
            x,y,_=R.build(tr,V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=arm.forward(p,x,y,train=True)
            if first is None:first=o['loss']
            last=o['loss']
            g=gradfix(o['grads'],cur) if kind=='content' else o['grads']
            g['gamma']=np.float64(0.0)
            adam(p,g,m,vv,t,lr,clip,slow,1.0)   # r_slow=1.0 ⇒ 无慢 lr，与 ring 完全对等
            if kind=='content':
                proj(p,cur);p['gamma']=np.float32(GAMMA)
    a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
    fb=vs.full_bpc(arm,p,va)
    out=dict(tag=tag,kind=kind,schedule=sched,lr_mult=lrm,clip=clip,
             steps=steps,seed=seed,param_count=sum(q.size for q in p.values()),
             state_bytes=arm.state_bytes,main=a,gen=gg,leak=lk,
             pure_bpc_full=float(fb),collapsed=bool(last>=first*0.98),
             wall=round(time.time()-t0,1))
    json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print(f'  {tag:<22} EM主={a["em"]:.3f} bpc混={a["bpc"]:.4f} '
          f'纯全={fb:.4f} nll={a["nll"]:.4f} {out["wall"]}s',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],a[2],a[3],float(a[4]),float(a[5]),int(a[6]),a[7],
                    int(a[8]) if len(a)>8 else 7000)
