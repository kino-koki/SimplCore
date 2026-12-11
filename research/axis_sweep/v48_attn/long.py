#!/usr/bin/env python3
"""v48 末尾验伪：attention 学不会 MQAR 是否只是欠拟合 / gap 太远。

配置：网格最优 b1s1g10l1，步数 ∈ {800,3200}，gap ∈ {96,16}，1-seed 定向。
"""
import sys,json,time,importlib.util as _ilu,numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v48_attn')
from core_attn import FullAttentionMixer,init_params
_sp43=_ilu.spec_from_file_location('_v43s','/data/workspace/v43_hygiene/screen.py')
_v43=_ilu.module_from_spec(_sp43);_sp43.loader.exec_module(_v43)
proj,gradfix=_v43.proj,_v43.gradfix
_sp44=_ilu.spec_from_file_location('_v44s','/data/workspace/v44_final/screen.py')
vs=_ilu.module_from_spec(_sp44);_sp44.loader.exec_module(vs)
RES='/data/workspace/v48_attn/results';GAM=10.0
def adam(p,g,m,vv,t,lr=R.LR):
    b1,b2,eps=0.9,0.999,1e-8
    for k in p:
        gg=np.clip(g[k],-1,1)
        m[k]=b1*m[k]+(1-b1)*gg;vv[k]=b2*vv[k]+(1-b2)*gg*gg
        p[k]=p[k]-lr*(m[k]/(1-b1**t))/(np.sqrt(vv[k]/(1-b2**t))+eps)
def main(tag,steps,gap,out):
    cc,tr,va,kp,_=R.load_data();V=cc.V
    kw=dict(L=R.L,min_gap=gap)
    P=R.probe_set(va,V,kp,n_probe=R.N,seed=20261208,**kw)
    G=R.probe_set(va,V,kp,n_probe=R.N,seed=20261209,key_source='all',**kw)
    Lk=R.probe_set(va,V,kp,n_probe=R.N,seed=20261210,**kw)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,V,size=y.shape),y),m) for x,y,m in Lk]
    rg=np.random.default_rng(7000);t0=time.time()
    arm=FullAttentionMixer(gamma=GAM,sharp=True)
    p={k:np.float64(v) for k,v in init_params(rg,V,gamma=GAM).items()};proj(p,'p1')
    m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
    first=last=None
    for step in range(steps):
        x,y,_=R.build(tr,V,kp,rg,bsz=R.BSZ,**kw)
        r=arm.forward(p,x,y,train=True)
        if first is None:first=r['loss']
        last=r['loss'];g=gradfix(r['grads'],'p1');g['gamma']=np.float64(0.0)
        adam(p,g,m,vv,step+1);proj(p,'p1');p['gamma']=np.float64(GAM)
    a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
    fb=vs.full_bpc(arm,p,va)
    d=dict(tag=tag,kind='full_attention',steps=steps,gap=gap,main=a,gen=gg,
           leak=lk,pure_bpc_full=float(fb),collapsed=bool(last>=first*0.98),
           wall=round(time.time()-t0,1))
    json.dump(d,open(RES+'/'+out,'w'),indent=1,ensure_ascii=False)
    print(f'  {tag:<20} EM主={a["em"]:.3f} 纯={fb:.4f} nll={a["nll"]:.4f} '
          f'{d["wall"]}s',flush=True)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
