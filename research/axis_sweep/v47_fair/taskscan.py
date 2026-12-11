#!/usr/bin/env python3
"""v47 · 任务设计验伪：gap 扫描 + 去 key_pool 先验。

两臂用完全相同的 plain Adam（lr=0.02, clip=1.0, 800 步），
唯一变量 = 任务构造。gap<64 时 ring 窗口物理上能覆盖事实段。
用法: taskscan.py <tag> <kind> <gap> <prior> <out> [seed]
prior: on | off
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v18_cheap')
from ring_baseline import RingKVMixer
sys.path.insert(0,'/data/workspace/v47_fair');import data_np
_sp43=_ilu.spec_from_file_location('_v43s','/data/workspace/v43_hygiene/screen.py')
_v43=_ilu.module_from_spec(_sp43);_sp43.loader.exec_module(_v43)
proj,gradfix,reset_released=_v43.proj,_v43.gradfix,_v43.reset_released
_sp44=_ilu.spec_from_file_location('_v44s','/data/workspace/v44_final/screen.py')
vs=_ilu.module_from_spec(_sp44);_sp44.loader.exec_module(vs)
sp=_ilu.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_ilu.module_from_spec(sp);sp.loader.exec_module(v)
RES='/data/workspace/v47_fair/results'
GAMMA,BETA,STEPS=5.0,2.0,800

def adam(p,g,m,vv,t,lr,clip=1.0):
    b1,b2,eps=0.9,0.999,1e-8
    for k in p:
        gg=np.clip(g[k],-clip,clip)
        m[k]=b1*m[k]+(1-b1)*gg;vv[k]=b2*vv[k]+(1-b2)*gg*gg
        p[k]=p[k]-lr*(m[k]/(1-b1**t))/(np.sqrt(vv[k]/(1-b2**t))+eps)

def main(tag,kind,gap,prior,outname,seed=7000):
    cc,tr,va,kp,_=R.load_data();V=cc.V
    B=R.build if prior=='on' else data_np.build
    PS=R.probe_set if prior=='on' else data_np.probe_set
    kw=dict(L=R.L,min_gap=gap)
    P=PS(va,V,kp,n_probe=R.N,seed=20261208,**kw)
    G=PS(va,V,kp,n_probe=R.N,seed=20261209,key_source='all',**kw)
    Lk=PS(va,V,kp,n_probe=R.N,seed=20261210,**kw)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,V,size=y.shape),y),m) for x,y,m in Lk]
    rng=np.random.default_rng(seed);t0=time.time()
    if kind=='ring':
        arm=RingKVMixer();p=R.f32(R.init_aligned(rng,V=V))
    else:
        arm=v.DualChannelMixer(gamma=GAMMA,beta=BETA,rec_B=64)
        p=R.f32(v.init_params(rng,V=V,gamma=GAMMA));proj(p,'p0')
    m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
    if kind=='content':
        na,nb,nc=200,400,200
        phases=[('p0',na,set()),('p2',nb,set()),('p1',nc,{'O'})]
    else:phases=[(None,STEPS,set())]
    step=0;first=None;last=None
    for pi,(cur,nstep,slow) in enumerate(phases):
        if kind=='content' and pi>0:reset_released(m,vv,phases[pi-1][0],cur)
        for _ in range(nstep):
            step+=1
            x,y,_=B(tr,V,kp,rng,bsz=R.BSZ,**kw)
            o=arm.forward(p,x,y,train=True)
            if first is None:first=o['loss']
            last=o['loss']
            g=gradfix(o['grads'],cur) if kind=='content' else o['grads']
            g['gamma']=np.float64(0.0)
            adam(p,g,m,vv,step,R.LR)
            if kind=='content':proj(p,cur);p['gamma']=np.float32(GAMMA)
    a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
    fb=vs.full_bpc(arm,p,va)
    out=dict(tag=tag,kind=kind,gap=gap,prior=prior,steps=STEPS,seed=seed,
             param_count=sum(q.size for q in p.values()),state_bytes=arm.state_bytes,
             main=a,gen=gg,leak=lk,pure_bpc_full=float(fb),
             collapsed=bool(last>=first*0.98),wall=round(time.time()-t0,1))
    json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print(f'  {tag:<24} EM主={a["em"]:.3f} bpc混={a["bpc"]:.4f} '
          f'纯全={fb:.4f} {out["wall"]}s',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],a[2],int(a[3]),a[4],a[5],
                    int(a[6]) if len(a)>6 else 7000)
