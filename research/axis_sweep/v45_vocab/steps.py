#!/usr/bin/env python3
"""v45 步数公平性扫描：V=256 参数 22,529（2.2×），800 步可能欠拟合。

两臂同步数、同 seed、同探针、同 V，严格配对。
三阶段按 200:400:200 比例缩放，ring 直接缩放总步数。
用法: steps.py <tag> <kind> <hash> <steps> <out> [seed]
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v18_cheap')
from ring_baseline import RingKVMixer
from aligned import init_aligned
sys.path.insert(0,'/data/workspace/v45_vocab')
from codec import load_data as load_word
from core_v45 import DualChannelMixer,init_params
_sp44=_ilu.spec_from_file_location('_v44s','/data/workspace/v44_final/screen.py')
vs=_ilu.module_from_spec(_sp44);_sp44.loader.exec_module(vs)
proj,gradfix,reset_released,adam_r,full_bpc=(vs.proj,vs.gradfix,vs.reset_released,
                                             vs.adam_r,vs.full_bpc)
RES='/data/workspace/v45_vocab/results'
GAMMA,BETA,R_SLOW=5.0,2.0,0.1

def main(tag,kind,hm,steps,outname,seed=7000):
    cc,tr,va,meta=load_word();V=cc.V
    cnt=np.bincount(tr,minlength=V);kp=np.argsort(cnt)[:8].astype(np.int64)
    P=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,V,size=y.shape),y),m) for x,y,m in Lk]
    rng=np.random.default_rng(seed);t0=time.time()
    if kind=='ring':
        arm=RingKVMixer();p=R.f32(init_aligned(rng,V=V))
        m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
        first=None;last=None
        for step in range(steps):
            x,y,_=R.build(tr,V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=arm.forward(p,x,y,train=True)
            if first is None:first=o['loss']
            last=o['loss'];g=o['grads'];g['gamma']=np.float64(0.0)
            R.adam_step(p,g,m,vv,step+1,set())
    else:
        na,nb,nc=steps//4,steps//2,steps//4;na+=(steps-na-nb-nc)
        phases=[('p0',na,set()),('p2',nb,set()),('p1',nc,{'O'})]
        arm=DualChannelMixer(gamma=GAMMA,beta=BETA,rec_B=64,hash_mode=hm)
        p=R.f32(init_params(rng,V=V,gamma=GAMMA));proj(p,'p0')
        m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
        step=0;first=None;last=None
        for pi,(cur,nstep,slow) in enumerate(phases):
            if pi>0:reset_released(m,vv,phases[pi-1][0],cur)
            for _ in range(nstep):
                step+=1
                x,y,_=R.build(tr,V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
                o=arm.forward(p,x,y,train=True)
                if first is None:first=o['loss']
                last=o['loss'];g=gradfix(o['grads'],cur)
                g['gamma']=np.float64(0.0)
                adam_r(p,g,m,vv,step,slow,R_SLOW)
                proj(p,cur);p['gamma']=np.float32(GAMMA)
    a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
    fb=full_bpc(arm,p,va)
    out=dict(tag=tag,kind=kind,hash_mode=hm,V=V,B=64,steps=steps,seed=seed,
             param_count=sum(q.size for q in p.values()),state_bytes=16384,
             main=a,gen=gg,leak=lk,pure_bpc_full=float(fb),
             collapsed=bool(last>=first*0.98),wall=round(time.time()-t0,1))
    json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print(f'  {tag:<22} EM主={a["em"]:.3f} EM泛={gg["em"]:.3f} '
          f'nll={a["nll"]:.4f} bpc混={a["bpc"]:.3f} 纯全={fb:.4f} '
          f'{out["wall"]}s',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],a[2],a[3],int(a[4]),a[5],
                    int(a[6]) if len(a)>6 else 7000)
