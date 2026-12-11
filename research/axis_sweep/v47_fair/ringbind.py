#!/usr/bin/env python3
"""v47 判决实验：给 ring 施加与内容臂**完全相同**的参数绑定约束。

若 ring+bind 也拿到高 EM ⇒ 优势完全来自绑定/权重共享，与 mixer 无关，
前面所有「架构赢」的归因必须作废。
若 ring+bind 仍 chance ⇒ 绑定必须与内容寻址槽结合才有效。

两臂同一个 plain Adam、同一 full_bpc、同一探针。
用法: ringbind.py <tag> <bind> <start> <count> <out>
bind: none | full
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v18_cheap')
from ring_baseline import RingKVMixer
_sp43=_ilu.spec_from_file_location('_v43s','/data/workspace/v43_hygiene/screen.py')
_v43=_ilu.module_from_spec(_sp43);_sp43.loader.exec_module(_v43)
proj,gradfix=_v43.proj,_v43.gradfix
_sp44=_ilu.spec_from_file_location('_v44s','/data/workspace/v44_final/screen.py')
vs=_ilu.module_from_spec(_sp44);_sp44.loader.exec_module(vs)
RES='/data/workspace/v47_fair/results'
STEPS=800

def adam(p,g,m,vv,t,lr=R.LR,clip=1.0):
    b1,b2,eps=0.9,0.999,1e-8
    for k in p:
        gg=np.clip(g[k],-clip,clip)
        m[k]=b1*m[k]+(1-b1)*gg;vv[k]=b2*vv[k]+(1-b2)*gg*gg
        p[k]=p[k]-lr*(m[k]/(1-b1**t))/(np.sqrt(vv[k]/(1-b2**t))+eps)

def main(tag,bind,start,count,outname):
    cc,tr,va,kp,_=R.load_data();V=cc.V
    P=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,V,size=y.shape),y),m) for x,y,m in Lk]
    out=dict(meta=dict(tag=tag,kind='ring',bind=bind,steps=STEPS,V=V,
        optimizer='plain Adam lr=0.02 clip=1.0',
        note='ring 施加与内容臂相同的 proj 绑定（p1 模式）'),per_seed=[])
    print(f'=== ringbind {tag} | {count} seeds ===',flush=True)
    for s in range(start,start+count):
        seed=7000+s*101;t0=time.time();rng=np.random.default_rng(seed)
        arm=RingKVMixer();p=R.f32(R.init_aligned(rng,V=V))
        if bind=='full':proj(p,'p1')
        m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
        first=None;last=None
        for step in range(STEPS):
            x,y,_=R.build(tr,V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=arm.forward(p,x,y,train=True)
            if first is None:first=o['loss']
            last=o['loss'];g=gradfix(o['grads'],'p1') if bind=='full' else o['grads']
            g['gamma']=np.float64(0.0)
            adam(p,g,m,vv,step+1)
            if bind=='full':proj(p,'p1')
        a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
        fb=vs.full_bpc(arm,p,va)
        z=dict(seed=seed,main=a,gen=gg,leak=lk,pure_bpc_full=float(fb),
               collapsed=bool(last>=first*0.98),wall=round(time.time()-t0,1))
        out['per_seed'].append(z)
        print(f'  {tag} seed={seed}: EM主={a["em"]:.3f} bpc混={a["bpc"]:.4f} '
              f'纯全={fb:.4f} {z["wall"]}s',flush=True)
        json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print('→',outname,'已落盘',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],a[2],int(a[3]),int(a[4]),a[5])
