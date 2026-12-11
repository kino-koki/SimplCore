#!/usr/bin/env python3
"""v65 与我们完全同协议：12,160 参数 / 16,384 B 状态 / plain Adam / 同探针 / 同 full_bpc。
用法: train.py <tag> <gamma> <bind> <start> <count> <out>
"""
import sys,json,time,importlib.util as _ilu,numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v65_fair')
from core_v65 import FairTF,init_params,proj,gradfix
_sp44=_ilu.spec_from_file_location('_v44s','/data/workspace/v44_final/screen.py')
vs=_ilu.module_from_spec(_sp44);_sp44.loader.exec_module(vs)
RES='/data/workspace/v65_fair/results';STEPS=800
def adam(p,g,m,vv,t,lr=R.LR):
    b1,b2,eps=0.9,0.999,1e-8
    for k in p:
        gg=np.clip(g[k],-1,1)
        m[k]=b1*m[k]+(1-b1)*gg;vv[k]=b2*vv[k]+(1-b2)*gg*gg
        p[k]=p[k]-lr*(m[k]/(1-b1**t))/(np.sqrt(vv[k]/(1-b2**t))+eps)
def main(tag,gam,bind,start,count,outname,lr=0.02,steps=800,sched='plain'):
    cc,tr,va,kp,_=R.load_data();V=cc.V
    P=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    Lk400=R.probe_set(va,V,kp,n_probe=400,L=R.L,min_gap=R.GAP,seed=20261210)
    rl4=np.random.default_rng(31337)
    Lk400=[(x,np.where(m,rl4.integers(0,V,size=y.shape),y),m) for x,y,m in Lk400]
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,V,size=y.shape),y),m) for x,y,m in Lk]
    out=dict(meta=dict(tag=tag,kind='fair_tf',gamma=float(gam),bind=bind,
        param_count=12160,state_bytes=16384,flops='O(L·B)',lr=float(lr),steps=int(steps),sched=sched,
        optimizer=f'Adam lr={lr} {sched} steps={steps} clip=1.0，与内容臂同一实现',
        note='完整 Transformer 组件 + 与我们逐字节对等的状态/FLOPs 预算'),per_seed=[])
    print(f'=== {tag} | {count} seeds ===',flush=True)
    for s in range(start,start+count):
        seed=7000+s*101;t0=time.time();rg=np.random.default_rng(seed)
        arm=FairTF();p=init_params(rg,V,gamma=float(gam));proj(p,bind)
        m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
        first=last=None
        for step in range(int(steps)):
            x,y,_=R.build(tr,V,kp,rg,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=arm.forward(p,x,y,train=True)
            if first is None:first=o['loss']
            last=o['loss'];g=gradfix(o['grads'],bind)
            g['gamma']=np.float64(0.0)
            adam(p,g,m,vv,step+1,float(lr)*(0.5*(1+np.cos(np.pi*step/int(steps))) if sched=='cosine' else 1.0))
            proj(p,bind);p['gamma']=np.float64(float(gam))
        a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
        lk4=R.metrics(arm,p,Lk400)
        fb=vs.full_bpc(arm,p,va)
        z=dict(seed=seed,main=a,gen=gg,leak=lk,leak400=lk4,pure_bpc_full=float(fb),
               collapsed=bool(last>=first*0.98),wall=round(time.time()-t0,1))
        out['per_seed'].append(z)
        print(f'  {tag} seed={seed}: EM={a["em"]:.3f} 混={a["bpc"]:.4f} '
              f'纯={fb:.4f} nll={a["nll"]:.4f} {z["wall"]}s',flush=True)
        json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print('→',outname,'已落盘',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],a[2],a[3],int(a[4]),int(a[5]),a[6],
                   float(a[7]) if len(a)>7 else 0.02,
                   int(a[8]) if len(a)>8 else 800,
                   a[9] if len(a)>9 else 'plain')
