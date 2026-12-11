#!/usr/bin/env python3
"""找综合 bpc 交叉点：m 与 steps 网格，两臂同协议。"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v31_density')
from data3 import load_data,build_m,probe_m
from density import metrics2
sys.path.insert(0,'/data/workspace/v18_cheap')
from ring_baseline import RingKVMixer
sp=_ilu.spec_from_file_location('_v20c','/data/workspace/v20_bigram/core.py')
v=_ilu.module_from_spec(sp);sp.loader.exec_module(v)
RES='/data/workspace/v31_density/results'
def main(kind,m,steps,outname,seed=7000,K=32):
    cc,tr,va,kp,_=load_data(K)
    P=probe_m(va,cc.V,kp,n_probe=40,L=512,m=m,min_gap=96,seed=20261208)
    G=probe_m(va,cc.V,kp,n_probe=40,L=512,m=m,min_gap=96,seed=20261209)
    Lk=probe_m(va,cc.V,kp,n_probe=40,L=512,m=m,min_gap=96,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(msk,rl.integers(0,cc.V,size=y.shape),y),msk) for x,y,msk in Lk]
    content=(kind=='content');rng=np.random.default_rng(seed)
    p=R.f32(v.init_tied(rng,V=cc.V));p['gamma']=np.float32(3.0)
    if content:
        arm=v.BigramHashMixer('ovw',lam=1.0,sharp=True,overwrite=True,
                              identity_slots=True,no_N=True);arm.sharp_gamma=0.5
        R.project(p,'p0',0.0)
    else:arm=RingKVMixer()
    mm={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
    first=None;last=None;t0=time.time()
    for step in range(steps):
        x,y,_=build_m(tr,cc.V,kp,rng,L=512,m=m,min_gap=96,bsz=2)
        o=arm.forward(p,x,y,train=True)
        if first is None:first=o['loss']
        last=o['loss'];g=o['grads']
        if content:g['Wk']=g['Wk']+g['Wq'];g['E']=g['E']+g['O'].T
        g['gamma']=np.float64(0.0)
        R.adam_step(p,g,mm,vv,step+1,set())
        if content:R.project(p,'p0',0.0);p['gamma']=np.float32(3.0)
    a=metrics2(arm,p,P);gg=metrics2(arm,p,G);lk=metrics2(arm,p,Lk)
    out=dict(kind=kind,m=m,steps=steps,seed=seed,K=K,content=content,
             state_bytes=16384,main=a,gen=gg,leak=lk,
             converged=bool(last<first*0.98),wall=round(time.time()-t0,1))
    json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print(f'  {kind:<9} m={m:<3} s={steps:<4} EM={a["query_em"]:.3f} '
          f'泛={gg["query_em"]:.3f} 泄={lk["query_em"]:.3f} '
          f'q={a["query_bpc"]:.3f} f={a["filler_bpc"]:.3f} '
          f'ALL={a["overall_bpc"]:.3f} {out["wall"]}s',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],int(a[2]),int(a[3]),a[4],
                    int(a[5]) if len(a)>5 else 7000)
