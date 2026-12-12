#!/usr/bin/env python3
"""v72 统一协议：FastReadBlock vs 已知架构/原内容臂，同探针/同seed/同优化器。
用法: train.py <tag> <alpha> <qctx> <fmode> <fgate> <lr> <steps> <start> <count> <out>
固定: gammaA=0.1, bind=full, gammaB=10, half=16, prenorm=1, beta=2.0, gate=0, cosine
"""
import sys,json,time,importlib.util as _ilu,numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v72_fast')
from core_v72 import FastReadBlock,init_params,proj,gradfix
_sp44=_ilu.spec_from_file_location('_v44s','/data/workspace/v44_final/screen.py')
vs=_ilu.module_from_spec(_sp44);_sp44.loader.exec_module(vs)
RES='/data/workspace/v72_fast/results'
def adam(p,g,m,vv,t,lr,clip=1.0):
    b1,b2,eps=0.9,0.999,1e-8
    for k in p:
        gg=np.clip(g[k],-clip,clip)
        m[k]=b1*m[k]+(1-b1)*gg;vv[k]=b2*vv[k]+(1-b2)*gg*gg
        p[k]=p[k]-lr*(m[k]/(1-b1**t))/(np.sqrt(vv[k]/(1-b2**t))+eps)
def main(tag,al,qc,fmode,fgate,lr,steps,start,count,outname):
    cc,tr,va,kp,_=R.load_data();V=cc.V
    P=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,V,kp,n_probe=400,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,V,size=y.shape),y),m) for x,y,m in Lk]
    out=dict(meta=dict(tag=tag,kind='fastread',alpha=float(al),qctx=float(qc),
        fmode=fmode,fgate=float(fgate),
        lr=float(lr),steps=int(steps),cosine=True,gammaA=0.1,beta=2.0,
        param_count=12160,state_bytes=16384,flops='O(L·B·D)',
        note='零状态fast-weight读出分支；同探针/同seed流/同全量bpc'),per_seed=[])
    print(f'=== {tag} alpha={al} q={qc} fmode={fmode} fgate={fgate} lr={lr} steps={steps} | {count} seeds ===',flush=True)
    for s in range(start,start+count):
        seed=7000+s*101;t0=time.time();rg=np.random.default_rng(seed)
        arm=FastReadBlock(gammaA=0.1,qctx=float(qc),beta=2.0,alpha=float(al),
                         fmode=fmode,fgate=float(fgate))
        p=init_params(rg,V,gammaB=10.0);proj(p,'full')
        m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
        first=last=None
        for step in range(int(steps)):
            x,y,_=R.build(tr,V,kp,rg,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=arm.forward(p,x,y,train=True)
            if first is None:first=o['loss']
            last=o['loss'];g=gradfix(o['grads'],'full')
            eff=float(lr)*0.5*(1+np.cos(np.pi*step/int(steps)))
            adam(p,g,m,vv,step+1,eff)
            proj(p,'full');p['gamma']=np.float64(10.0)
        z=dict(seed=seed,main=R.metrics(arm,p,P),gen=R.metrics(arm,p,G),
               leak400=R.metrics(arm,p,Lk),pure_bpc_full=float(vs.full_bpc(arm,p,va)),
               collapsed=bool(last>=first*0.98),wall=round(time.time()-t0,1))
        out['per_seed'].append(z)
        print(f'  {tag} seed={seed}: 纯={z["pure_bpc_full"]:.4f} '
              f'混={z["main"]["bpc"]:.4f} EM={z["main"]["em"]:.3f} '
              f'nll={z["main"]["nll"]:.3f} {z["wall"]}s',flush=True)
        json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print('→',outname,'已落盘',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],a[2],a[3],a[4],a[5],a[6],a[7],int(a[8]),int(a[9]),a[10])
