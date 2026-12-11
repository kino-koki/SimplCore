#!/usr/bin/env python3
"""v49 · 完整 Transformer 与 v47/v48 内容槽同协议训练。

同 seed / 同探针 / 同 full_bpc / 同 plain Adam(0.02,clip=1,800步) / 同数据。
用法: train.py <tag> <pos_mode> <bind> <gamma> <lrm> <start> <count> <out> [dff]
"""
import sys,json,time,importlib.util as _ilu,numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v49_tf')
from core_tf import FullTransformer,init_params
_sp43=_ilu.spec_from_file_location('_v43s','/data/workspace/v43_hygiene/screen.py')
_v43=_ilu.module_from_spec(_sp43);_sp43.loader.exec_module(_v43)
proj,gradfix=_v43.proj,_v43.gradfix
_sp44=_ilu.spec_from_file_location('_v44s','/data/workspace/v44_final/screen.py')
vs=_ilu.module_from_spec(_sp44);_sp44.loader.exec_module(vs)
RES='/data/workspace/v49_tf/results';STEPS=800

def adam(p,g,m,vv,t,lr,clip=1.0):
    b1,b2,eps=0.9,0.999,1e-8
    for k in p:
        gg=np.clip(g[k],-clip,clip)
        m[k]=b1*m[k]+(1-b1)*gg;vv[k]=b2*vv[k]+(1-b2)*gg*gg
        p[k]=p[k]-lr*(m[k]/(1-b1**t))/(np.sqrt(vv[k]/(1-b2**t))+eps)

def main(tag,pm,bind,gam,lrm,start,count,outname,dff=64):
    cc,tr,va,kp,_=R.load_data();V=cc.V
    P=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,V,size=y.shape),y),m) for x,y,m in Lk]
    out=dict(meta=dict(tag=tag,kind='full_transformer',pos_mode=pm,bind=bool(bind),
        gamma=float(gam),lr_mult=float(lrm),steps=STEPS,V=V,n_probe=R.N,
        dff=dff,optimizer='plain Adam lr=0.02×lrm clip=1.0，与 v47/v48 同一实现',
        note='完整块：多头+FFN+残差×2+RMSNorm×3+位置编码；参数多于内容臂，如实登记'),
        per_seed=[])
    print(f'=== {tag} | {count} seeds ===',flush=True)
    for s in range(start,start+count):
        seed=7000+s*101;t0=time.time();rg=np.random.default_rng(seed)
        arm=FullTransformer(pos_mode=pm,dff=dff)
        p=init_params(rg,V,L=R.L,pos_mode=pm,gamma=float(gam),dff=dff)
        if bind:proj(p,'p1')
        m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
        first=last=None
        for step in range(STEPS):
            x,y,_=R.build(tr,V,kp,rg,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=arm.forward(p,x,y,train=True)
            if first is None:first=o['loss']
            last=o['loss']
            g=gradfix(o['grads'],'p1') if bind else o['grads']
            g['gamma']=np.float64(0.0)
            adam(p,g,m,vv,step+1,R.LR*float(lrm))
            if bind:proj(p,'p1')
            p['gamma']=np.float64(float(gam))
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
    a=sys.argv;main(a[1],a[2],int(a[3]),float(a[4]),float(a[5]),int(a[6]),int(a[7]),a[8],int(a[9]) if len(a)>9 else 64)
