#!/usr/bin/env python3
"""v46 决定性正式判定：ring 得到同等优化器调优（cosine lr）后，
与 v43 内容臂 6-seeds 严格逐 seed 配对。

同 V=62 / 同 seed / 同探针 N=120 / 同 800 步 / 同参数 10,113 /
同状态 16,384 B / 同 batch / 同数据。唯一变量 = ring 的 lr 日程。
用法: formal.py <mode> <start> <count> <out>
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v18_cheap')
from ring_baseline import RingKVMixer
_sp44=_ilu.spec_from_file_location('_v44s','/data/workspace/v44_final/screen.py')
vs=_ilu.module_from_spec(_sp44);_sp44.loader.exec_module(vs)
RES='/data/workspace/v46_audit/results'
STEPS=800

def adam(p,g,m,vv,t,lr,clip=1.0):
    b1,b2,eps=0.9,0.999,1e-8
    for k in p:
        gg=np.clip(g[k],-clip,clip)
        m[k]=b1*m[k]+(1-b1)*gg;vv[k]=b2*vv[k]+(1-b2)*gg*gg
        p[k]=p[k]-lr*(m[k]/(1-b1**t))/(np.sqrt(vv[k]/(1-b2**t))+eps)

def main(mode,start,count,outname):
    cc,tr,va,kp,_=R.load_data();V=cc.V
    P=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,V,size=y.shape),y),m) for x,y,m in Lk]
    out=dict(meta=dict(kind='ring_tuned',mode=mode,steps=STEPS,seeds=count,
        V=V,n_probe=R.N,L=R.L,min_gap=R.GAP,
        param_count=10113,state_bytes=16384,
        note='ring 仅改 lr 日程；其余与 v43 内容臂严格同口径'),per_seed=[])
    print(f'=== ring {mode} | {count} seeds × {STEPS} 步 ===',flush=True)
    for s in range(start,start+count):
        seed=7000+s*101;t0=time.time();rng=np.random.default_rng(seed)
        arm=RingKVMixer();p=R.f32(R.init_aligned(rng,V=V))
        m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
        first=None;last=None
        for step in range(STEPS):
            t=step+1
            lr=R.LR*(0.5*(1+np.cos(np.pi*t/STEPS)) if mode=='cosine' else
                     (1.0 if t/STEPS<0.25 else (0.5 if t/STEPS<0.75 else 0.25)))
            x,y,_=R.build(tr,V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=arm.forward(p,x,y,train=True)
            if first is None:first=o['loss']
            last=o['loss'];g=o['grads'];g['gamma']=np.float64(0.0)
            adam(p,g,m,vv,t,lr)
        a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
        fb=vs.full_bpc(arm,p,va)
        z=dict(seed=seed,main=a,gen=gg,leak=lk,pure_bpc_full=float(fb),
               collapsed=bool(last>=first*0.98),wall=round(time.time()-t0,1))
        out['per_seed'].append(z)
        print(f'  {mode} seed={seed}: EM主={a["em"]:.3f} bpc混={a["bpc"]:.4f} '
              f'纯全={fb:.4f} {z["wall"]}s',flush=True)
        json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print('→',outname,'已落盘',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],int(a[2]),int(a[3]),a[4])
