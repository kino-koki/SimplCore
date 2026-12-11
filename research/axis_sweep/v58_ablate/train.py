#!/usr/bin/env python3
"""v58 TF 反向消融：从最优 rope/γ=0.1/bind0 逐步退化到内容槽读出。
用法: train.py <tag> <bind> <wo> <ffn> <norm> <window> <out>
"""
import sys,json,time,importlib.util as _ilu,numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v58_ablate')
from core_ab import FullTransformer,init_params
_sp43=_ilu.spec_from_file_location('_v43s','/data/workspace/v43_hygiene/screen.py')
_v43=_ilu.module_from_spec(_sp43);_sp43.loader.exec_module(_v43)
proj,gradfix=_v43.proj,_v43.gradfix
_sp44=_ilu.spec_from_file_location('_v44s','/data/workspace/v44_final/screen.py')
vs=_ilu.module_from_spec(_sp44);_sp44.loader.exec_module(vs)
RES='/data/workspace/v58_ablate/results';STEPS=800;GAM=0.1
def adam(p,g,m,vv,t,lr=R.LR):
    b1,b2,eps=0.9,0.999,1e-8
    for k in p:
        gg=np.clip(g[k],-1,1)
        m[k]=b1*m[k]+(1-b1)*gg;vv[k]=b2*vv[k]+(1-b2)*gg*gg
        p[k]=p[k]-lr*(m[k]/(1-b1**t))/(np.sqrt(vv[k]/(1-b2**t))+eps)
def main(tag,bind,wo,ffn,norm,window,outname,seed=7000):
    cc,tr,va,kp,_=R.load_data();V=cc.V
    P=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,V,size=y.shape),y),m) for x,y,m in Lk]
    rg=np.random.default_rng(seed);t0=time.time()
    arm=FullTransformer(pos_mode='rope',use_wo=bool(int(wo)),use_ffn=bool(int(ffn)),
                        use_norm=bool(int(norm)),window=int(window))
    p={k:np.float64(z) for k,z in init_params(rg,V,L=R.L,pos_mode='rope',gamma=GAM).items()}
    if int(bind):proj(p,'p1')
    m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
    first=last=None
    for step in range(STEPS):
        x,y,_=R.build(tr,V,kp,rg,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
        o=arm.forward(p,x,y,train=True)
        if first is None:first=o['loss']
        last=o['loss'];g=gradfix(o['grads'],'p1') if int(bind) else o['grads']
        g['gamma']=np.float64(0.0)
        adam(p,g,m,vv,step+1)
        if int(bind):proj(p,'p1')
        p['gamma']=np.float64(GAM)
    a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
    fb=vs.full_bpc(arm,p,va)
    d=dict(tag=tag,bind=int(bind),use_wo=int(wo),use_ffn=int(ffn),
           use_norm=int(norm),window=int(window),main=a,gen=gg,leak=lk,
           pure_bpc_full=float(fb),collapsed=bool(last>=first*0.98),
           wall=round(time.time()-t0,1))
    json.dump(d,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print(f'  {tag:<22} EM={a["em"]:.3f} 纯={fb:.4f} 混={a["bpc"]:.4f} {d["wall"]}s',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],a[2],a[3],a[4],a[5],a[6],a[7])
