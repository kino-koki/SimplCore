#!/usr/bin/env python3
"""v31 · 事实密度扫描：综合质量轴的交叉点在哪。

v23 做过 m∈{1,4,8,16} 但 (a) 无 tied 梯度修复 (b) 1-seed (c) ring 未全跑完。
本轮：两臂同 seed / 同步数 / 同 lr / 同探针，内容臂带 tiedfix，ring 完全自由。
把 bpc 拆成 query 位 / filler 位 / 整体三列，找「整体 bpc 反超」的临界 m*。

严格 16,384 B、零额外参数、零外部介质、非 Transformer、纯 CPU。
用法: density.py <kind content|ring> <m> <steps> <out.json> [seed]
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free')
import run as R
from data2 import load_data, build_m, probe_m
sys.path.insert(0,'/data/workspace/v18_cheap')
from ring_baseline import RingKVMixer
_sp=_ilu.spec_from_file_location('_v25c','/data/workspace/v25_res/core.py')
v25=_ilu.module_from_spec(_sp);_sp.loader.exec_module(v25)
RES='/data/workspace/v31_density/results'
L=512;GAP=96;BSZ=2;NP=40

def metrics2(arm,p,probes):
    qb=[];fb=[];ob=[];em=[]
    for x,y,msk in probes:
        o=arm.forward(p,x,y,train=False)
        z=o['logits']-o['logits'].max(-1,keepdims=True)
        e=np.exp(z);s=e.sum(-1,keepdims=True)
        n=-(z-np.log(s))[0,np.arange(x.shape[1]),y[0]]/np.log(2.0)
        m=msk[0]
        qb.append(float(n[m].mean()));fb.append(float(n[~m].mean()))
        ob.append(float(n.mean()))
        pr=o['logits'][0].argmax(-1)
        em.append(float((pr[m]==y[0][m]).mean()))
    return dict(query_bpc=float(np.mean(qb)),filler_bpc=float(np.mean(fb)),
                overall_bpc=float(np.mean(ob)),query_em=float(np.mean(em)),
                query_bpc_per=qb,filler_bpc_per=fb,overall_bpc_per=ob)

def main(kind,m,steps,outname,seed=7000):
    cc,tr,va,kp,_=load_data()
    P=probe_m(va,cc.V,kp,n_probe=NP,L=L,m=m,min_gap=GAP,seed=20261208)
    G=probe_m(va,cc.V,kp,n_probe=NP,L=L,m=m,min_gap=GAP,seed=20261209)
    Lk=probe_m(va,cc.V,kp,n_probe=NP,L=L,m=m,min_gap=GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(msk,rl.integers(0,cc.V,size=y.shape),y),msk) for x,y,msk in Lk]
    content=(kind=='content')
    if content:
        arm=v25.DualViewMixer(lam=0.995,beta=0.0,gamma=3.0,write_B=False,
                              c_bigram=0.0,c_trigram=0.0)
        rng=np.random.default_rng(seed);p=R.f32(v25.init_params(rng,V=cc.V,gamma=3.0))
        R.project(p,'p0',0.0)
    else:
        arm=RingKVMixer()
        rng=np.random.default_rng(seed);p=R.f32(R.init_aligned(rng,V=cc.V))
    mm={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
    first=None;last=None;t0=time.time()
    for step in range(steps):
        x,y,_=build_m(tr,cc.V,kp,rng,L=L,m=m,min_gap=GAP,bsz=BSZ)
        o=arm.forward(p,x,y,train=True)
        if first is None:first=o['loss']
        last=o['loss']
        g=o['grads']
        if content:
            g['Wk']=g['Wk']+g['Wq'];g['E']=g['E']+g['O'].T
        g['gamma']=np.float64(0.0)
        R.adam_step(p,g,mm,vv,step+1,set())
        if content:
            R.project(p,'p0',0.0);p['gamma']=np.float32(3.0)
    a=metrics2(arm,p,P);gg=metrics2(arm,p,G);lk=metrics2(arm,p,Lk)
    out=dict(kind=kind,m=m,steps=steps,L=L,seed=seed,
             state_bytes=16384,tiedfix=content,main=a,gen=gg,leak=lk,
             converged=bool(last<first*0.98),wall=round(time.time()-t0,1))
    json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print(f'  {kind:<9} m={m:<3} EM={a["query_em"]:.3f} '
          f'q_bpc={a["query_bpc"]:.3f} f_bpc={a["filler_bpc"]:.3f} '
          f'ALL={a["overall_bpc"]:.3f} 泛EM={gg["query_em"]:.3f} '
          f'泄EM={lk["query_em"]:.3f} {out["wall"]}s',flush=True)
if __name__=='__main__':
    a=sys.argv
    main(a[1],int(a[2]),int(a[3]),a[4],int(a[5]) if len(a)>5 else 7000)
