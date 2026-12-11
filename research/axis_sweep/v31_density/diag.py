#!/usr/bin/env python3
"""v31 诊断：隔离「λ 衰减」与「覆盖写入」两项因素（m=16，无重复 key）。"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free')
import run as R
sys.path.insert(0,'/data/workspace/v31_density')
from data3 import load_data,build_m,probe_m
from density import metrics2
sys.path.insert(0,'/data/workspace/v18_cheap')
from ring_baseline import RingKVMixer
def _ld(p,n):
    sp=_ilu.spec_from_file_location(n,p);m=_ilu.module_from_spec(sp);sp.loader.exec_module(m);return m
v25=_ld('/data/workspace/v25_res/core.py','_v25c')
v20=_ld('/data/workspace/v20_bigram/core.py','_v20c')
RES='/data/workspace/v31_density/results'

def main(tag,steps=200,m=16,seed=7000,K=32):
    cc,tr,va,kp,_=load_data(K)
    P=probe_m(va,cc.V,kp,n_probe=40,L=512,m=m,min_gap=96,seed=20261208)
    G=probe_m(va,cc.V,kp,n_probe=40,L=512,m=m,min_gap=96,seed=20261209)
    Lk=probe_m(va,cc.V,kp,n_probe=40,L=512,m=m,min_gap=96,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(msk,rl.integers(0,cc.V,size=y.shape),y),msk) for x,y,msk in Lk]
    rng=np.random.default_rng(seed);p=R.f32(v25.init_params(rng,V=cc.V,gamma=3.0))
    if tag=='A_strict995':
        arm=v25.DualViewMixer(lam=0.995,beta=0.0,gamma=3.0,write_B=False,
                              c_bigram=0.0,c_trigram=0.0);content=True
    elif tag=='B_strict9999':
        arm=v25.DualViewMixer(lam=0.9999,beta=0.0,gamma=3.0,write_B=False,
                              c_bigram=0.0,c_trigram=0.0);content=True
    elif tag=='C_overwrite':
        arm=v20.BigramHashMixer('ovw',lam=1.0,sharp=True,strict=False,
                                overwrite=True,identity_slots=True)
        arm.sharp_gamma=0.5;content=True
    elif tag=='D_v20strict':
        arm=v20.BigramHashMixer('st',lam=0.995,sharp=True,strict=True,
                                identity_slots=True)
        arm.sharp_gamma=0.5;content=True
    elif tag=='RING':
        arm=RingKVMixer();content=False
    else:raise ValueError(tag)
    if content:R.project(p,'p0',0.0)
    mm={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
    first=None;last=None;t0=time.time()
    for step in range(steps):
        x,y,_=build_m(tr,cc.V,kp,rng,L=512,m=m,min_gap=96,bsz=2)
        o=arm.forward(p,x,y,train=True)
        if first is None:first=o['loss']
        last=o['loss'];g=o['grads']
        if content:
            g['Wk']=g['Wk']+g['Wq'];g['E']=g['E']+g['O'].T
        g['gamma']=np.float64(0.0)
        R.adam_step(p,g,mm,vv,step+1,set())
        if content:
            R.project(p,'p0',0.0);p['gamma']=np.float32(3.0)
    a=metrics2(arm,p,P);gg=metrics2(arm,p,G);lk=metrics2(arm,p,Lk)
    out=dict(tag=tag,m=m,steps=steps,seed=seed,K=K,content=content,
             state_bytes=16384,main=a,gen=gg,leak=lk,
             converged=bool(last<first*0.98),wall=round(time.time()-t0,1))
    json.dump(out,open(RES+'/diag_'+tag+'.json','w'),indent=1,ensure_ascii=False)
    print(f'  {tag:<16} EM={a["query_em"]:.3f} 泛={gg["query_em"]:.3f} '
          f'泄={lk["query_em"]:.3f} q_bpc={a["query_bpc"]:.3f} '
          f'f_bpc={a["filler_bpc"]:.3f} ALL={a["overall_bpc"]:.3f} '
          f'{out["wall"]}s',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],int(a[2]) if len(a)>2 else 200,
                    int(a[3]) if len(a)>3 else 16)
