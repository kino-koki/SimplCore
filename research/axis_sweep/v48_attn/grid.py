#!/usr/bin/env python3
"""v48 · attention 基线**自主调优网格**（按 v46 教训：每方法给同等调优自由度）。

维度：bind∈{on,off} × sharp∈{on,off} × γ∈{1,3,5,10,20} × lr∈{1,2}
共 40 配置，1-seed 定向，只用于找 attention 自身最优，不作正式结论。
最优配置再进 6-seeds 正式配对。
用法: grid.py <tag> <bind> <sharp> <gamma> <lrm> <out>
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v48_attn')
from core_attn import FullAttentionMixer,init_params
_sp43=_ilu.spec_from_file_location('_v43s','/data/workspace/v43_hygiene/screen.py')
_v43=_ilu.module_from_spec(_sp43);_sp43.loader.exec_module(_v43)
proj,gradfix=_v43.proj,_v43.gradfix
_sp44=_ilu.spec_from_file_location('_v44s','/data/workspace/v44_final/screen.py')
vs=_ilu.module_from_spec(_sp44);_sp44.loader.exec_module(vs)
RES='/data/workspace/v48_attn/results';STEPS=800

def adam(p,g,m,vv,t,lr,clip=1.0):
    b1,b2,eps=0.9,0.999,1e-8
    for k in p:
        gg=np.clip(g[k],-clip,clip)
        m[k]=b1*m[k]+(1-b1)*gg;vv[k]=b2*vv[k]+(1-b2)*gg*gg
        p[k]=p[k]-lr*(m[k]/(1-b1**t))/(np.sqrt(vv[k]/(1-b2**t))+eps)

def main(tag,bind,sharp,gam,lrm,outname,seed=7000):
    cc,tr,va,kp,_=R.load_data();V=cc.V
    P=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,V,size=y.shape),y),m) for x,y,m in Lk]
    rng=np.random.default_rng(seed);t0=time.time()
    arm=FullAttentionMixer(gamma=float(gam),sharp=bool(sharp))
    p=init_params(rng,V,gamma=float(gam))
    p={k:np.float64(v) for k,v in p.items()}
    if bind:proj(p,'p1')
    m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
    first=None;last=None
    for step in range(STEPS):
        x,y,_=R.build(tr,V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
        o=arm.forward(p,x,y,train=True)
        if first is None:first=o['loss']
        last=o['loss']
        g=gradfix(o['grads'],'p1') if bind else o['grads']
        g['gamma']=np.float64(0.0)
        adam(p,g,m,vv,step+1,R.LR*lrm)
        if bind:proj(p,'p1')
        p['gamma']=np.float64(float(gam))
    a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
    fb=vs.full_bpc(arm,p,va)
    out=dict(tag=tag,kind='full_attention',bind=bool(bind),sharp=bool(sharp),
             gamma=float(gam),lr_mult=float(lrm),steps=STEPS,seed=seed,
             main=a,gen=gg,leak=lk,pure_bpc_full=float(fb),
             collapsed=bool(last>=first*0.98),wall=round(time.time()-t0,1))
    json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print(f'  {tag:<26} EM主={a["em"]:.3f} 纯全={fb:.4f} bpc混={a["bpc"]:.4f} '
          f'{out["wall"]}s',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],int(a[2]),int(a[3]),float(a[4]),float(a[5]),a[6])
