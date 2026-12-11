#!/usr/bin/env python3
"""网格最优 attention（b1s1g10l1）6-seeds 正式，与 v47 两臂同协议。"""
import sys,json,time,importlib.util as _ilu,numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v48_attn')
from core_attn import FullAttentionMixer,init_params
_sp43=_ilu.spec_from_file_location('_v43s','/data/workspace/v43_hygiene/screen.py')
_v43=_ilu.module_from_spec(_sp43);_sp43.loader.exec_module(_v43)
proj,gradfix=_v43.proj,_v43.gradfix
_sp44=_ilu.spec_from_file_location('_v44s','/data/workspace/v44_final/screen.py')
vs=_ilu.module_from_spec(_sp44);_sp44.loader.exec_module(vs)
RES='/data/workspace/v48_attn/results';STEPS=800;GAM=10.0
def adam(p,g,m,vv,t,lr=R.LR):
    b1,b2,eps=0.9,0.999,1e-8
    for k in p:
        gg=np.clip(g[k],-1,1)
        m[k]=b1*m[k]+(1-b1)*gg;vv[k]=b2*vv[k]+(1-b2)*gg*gg
        p[k]=p[k]-lr*(m[k]/(1-b1**t))/(np.sqrt(vv[k]/(1-b2**t))+eps)
def main(start,count,out):
    cc,tr,va,kp,_=R.load_data();V=cc.V
    P=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,V,size=y.shape),y),m) for x,y,m in Lk]
    o=dict(meta=dict(kind='full_attention_best',bind='p1',sharp=True,gamma=GAM,
        steps=STEPS,note='网格 b1s1g10l1 最优；与 v47 两臂同一 plain Adam + 同一 full_bpc'),
        per_seed=[])
    print(f'=== attn_best | {count} seeds ===',flush=True)
    for s in range(start,start+count):
        seed=7000+s*101;t0=time.time();rg=np.random.default_rng(seed)
        arm=FullAttentionMixer(gamma=GAM,sharp=True)
        p={k:np.float64(v) for k,v in init_params(rg,V,gamma=GAM).items()}
        proj(p,'p1')
        m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
        first=last=None
        for step in range(STEPS):
            x,y,_=R.build(tr,V,kp,rg,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            r=arm.forward(p,x,y,train=True)
            if first is None:first=r['loss']
            last=r['loss'];g=gradfix(r['grads'],'p1');g['gamma']=np.float64(0.0)
            adam(p,g,m,vv,step+1);proj(p,'p1');p['gamma']=np.float64(GAM)
        a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
        fb=vs.full_bpc(arm,p,va)
        z=dict(seed=seed,main=a,gen=gg,leak=lk,pure_bpc_full=float(fb),
               collapsed=bool(last>=first*0.98),wall=round(time.time()-t0,1))
        o['per_seed'].append(z)
        print(f'  best seed={seed}: EM={a["em"]:.3f} 混={a["bpc"]:.4f} '
              f'纯={fb:.4f} {z["wall"]}s',flush=True)
        json.dump(o,open(RES+'/'+out,'w'),indent=1,ensure_ascii=False)
    print('→',out,'已落盘',flush=True)
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
