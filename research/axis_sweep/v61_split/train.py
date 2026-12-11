#!/usr/bin/env python3
"""v54 与 tf_best 完全同协议（12,160 参数 / plain Adam / 同探针 / 同 full_bpc）。
用法: train.py <tag> <gammaA> <bind> <gammaB> <qctx> <half> <prenorm> <start> <count> <out> [lr] [steps]
"""
import sys,json,time,importlib.util as _ilu,numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v61_split')
from core_v61 import TempBlock,init_params,proj,gradfix
_sp44=_ilu.spec_from_file_location('_v44s','/data/workspace/v44_final/screen.py')
vs=_ilu.module_from_spec(_sp44);_sp44.loader.exec_module(vs)
RES='/data/workspace/v61_split/results'
def adam(p,g,m,vv,t,lr,clip=1.0):
    b1,b2,eps=0.9,0.999,1e-8
    for k in p:
        gg=np.clip(g[k],-clip,clip)
        m[k]=b1*m[k]+(1-b1)*gg;vv[k]=b2*vv[k]+(1-b2)*gg*gg
        p[k]=p[k]-lr*(m[k]/(1-b1**t))/(np.sqrt(vv[k]/(1-b2**t))+eps)
def main(tag,ga,bind,gb,ctx,hf,pn,start,count,outname,lr=0.02,steps=800):
    cc,tr,va,kp,_=R.load_data();V=cc.V
    P=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,V,size=y.shape),y),m) for x,y,m in Lk]
    out=dict(meta=dict(tag=tag,kind="split_block",gammaA=float(ga),gammaB=float(gb),
        bind=bind,qctx=float(ctx),half=int(hf),prenorm=bool(int(pn)),steps=int(steps),lr=float(lr),
        param_count=12160,state_bytes=16384,
        optimizer=f'plain Adam lr={lr} clip=1.0 steps={steps}（与 TF 网格同口径调优预算）',
        note='A/B 温度解耦，分通道绑定，零参数零状态改动'),per_seed=[])
    print(f'=== {tag} | {count} seeds ===',flush=True)
    for s in range(start,start+count):
        seed=7000+s*101;t0=time.time();rg=np.random.default_rng(seed)
        arm=TempBlock(gammaA=float(ga),qctx=float(ctx),half=int(hf),prenorm=bool(int(pn)))
        p=init_params(rg,V,gammaB=float(gb));proj(p,bind)
        m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
        first=last=None
        for step in range(int(steps)):
            x,y,_=R.build(tr,V,kp,rg,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=arm.forward(p,x,y,train=True)
            if first is None:first=o['loss']
            last=o['loss'];g=gradfix(o['grads'],bind)
            adam(p,g,m,vv,step+1,float(lr))
            proj(p,bind);p['gamma']=np.float64(float(gb))
        a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
        fb=vs.full_bpc(arm,p,va)
        z=dict(seed=seed,main=a,gen=gg,leak=lk,pure_bpc_full=float(fb),
               collapsed=bool(last>=first*0.98),wall=round(time.time()-t0,1))
        out['per_seed'].append(z)
        print(f'  {tag} seed={seed}: EM={a["em"]:.3f} 混={a["bpc"]:.4f} '
              f'纯={fb:.4f} nll={a["nll"]:.4f} {z["wall"]}s',flush=True)
        json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print('→',outname,'已落盘',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],a[2],a[3],a[4],a[5],a[6],a[7],int(a[8]),int(a[9]),a[10],
                   float(a[11]) if len(a)>11 else 0.02,int(a[12]) if len(a)>12 else 800)
