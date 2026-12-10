#!/usr/bin/env python3
"""v45 · V=256（>B=64）词级词表下的严格同预算配对定向。

两臂同 ids / 同 V / 同 seed / 同探针 / 同 800 步 / 同参数量（22,529）。
唯一差异：内容臂的槽索引 hash 策略（全部零新参数 / 零新状态）。
用法: screen.py <tag> <kind content|ring> <hash_mode> <seed> <out>
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v18_cheap')
from ring_baseline import RingKVMixer
from aligned import init_aligned
sys.path.insert(0,'/data/workspace/v45_vocab')
from codec import load_data as load_word
from core_v45 import DualChannelMixer
_sp44=_ilu.spec_from_file_location('_v44s','/data/workspace/v44_final/screen.py')
vs=_ilu.module_from_spec(_sp44);_sp44.loader.exec_module(vs)
proj,gradfix,reset_released,adam_r,full_bpc=(vs.proj,vs.gradfix,vs.reset_released,
                                             vs.adam_r,vs.full_bpc)
RES='/data/workspace/v45_vocab/results'
GAMMA,BETA,R_SLOW=5.0,2.0,0.1
PHASES=[('p0',200,set()),('p2',400,set()),('p1',200,{'O'})]

def main(tag,kind,hm,seed,outname):
    cc,tr,va,meta=load_word()
    V=cc.V
    cnt=np.bincount(tr,minlength=V)
    kp=np.argsort(cnt)[:8].astype(np.int64)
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
        for step in range(800):
            x,y,_=R.build(tr,V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=arm.forward(p,x,y,train=True)
            if first is None:first=o['loss']
            last=o['loss'];g=o['grads'];g['gamma']=np.float64(0.0)
            R.adam_step(p,g,m,vv,step+1,set())
    else:
        arm=DualChannelMixer(gamma=GAMMA,beta=BETA,rec_B=64,hash_mode=hm)
        p=R.f32(vs.v.init_params(rng,V=V,gamma=GAMMA)) if hasattr(vs,'v') else None
        if p is None:
            # v44/screen.py 里 v 是模块级 DualChannelMixer 定义所在模块
            p=R.f32(_init_params(rng,V,GAMMA))
        proj(p,'p0')
        m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
        step=0;first=None;last=None
        for pi,(cur,nstep,slow) in enumerate(PHASES):
            if pi>0:reset_released(m,vv,PHASES[pi-1][0],cur)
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
    out=dict(tag=tag,kind=kind,hash_mode=hm,V=V,B=64,seed=seed,steps=800,
             param_count=sum(q.size for q in p.values()),state_bytes=16384,
             main=a,gen=gg,leak=lk,pure_bpc_full=float(fb),
             collapsed=bool(last>=first*0.98),wall=round(time.time()-t0,1))
    json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print(f'  {tag:<20} EM主={a["em"]:.3f} EM泛={gg["em"]:.3f} '
          f'EM泄={lk["em"]:.4f} nll={a["nll"]:.4f} bpc混={a["bpc"]:.3f} '
          f'纯全={fb:.4f} {out["wall"]}s',flush=True)

def _init_params(rng,V,gamma=5.0):
    import importlib.util as il
    sp=il.spec_from_file_location('_c45','/data/workspace/v45_vocab/core_v45.py')
    m=il.module_from_spec(sp);sp.loader.exec_module(m)
    return m.init_params(rng,V,gamma=gamma)

if __name__=='__main__':
    a=sys.argv;main(a[1],a[2],a[3],int(a[4]),a[5])
