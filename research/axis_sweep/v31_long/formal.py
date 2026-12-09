#!/usr/bin/env python3
"""v31 · 3000 步两臂同步 6-seeds 正式（零架构改动，只同步加训练）。

v27 1-seed: 3000 步 EM 0.975 / bpc 4.458（内容臂），但 ring 未同步跑。
本轮两臂同 seed / 同 3000 步 / 同 lr / 同探针，严格配对。
用法: formal.py <kind content|ring> <steps> <out.json> <seeds>
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free')
import run as R
sys.path.insert(0,'/data/workspace/v18_cheap')
from ring_baseline import RingKVMixer
_sp=_ilu.spec_from_file_location('_v25c','/data/workspace/v25_res/core.py')
v25=_ilu.module_from_spec(_sp);_sp.loader.exec_module(v25)
RES='/data/workspace/v31_long/results'

def main(kind,steps,outname,seeds=6):
    content=(kind=='content')
    cc,tr,va,kp,_=R.load_data()
    P=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,cc.V,size=y.shape),y),m) for x,y,m in Lk]
    out=dict(meta=dict(kind=kind,steps=steps,seeds=seeds,state_bytes=16384,
        tiedfix=content,lam=0.995,gamma=3.0,V=cc.V,L=R.L,min_gap=R.GAP,
        ring_window=64,chance_em=1/cc.V,probes=R.N,
        note='两臂同步加步数；内容臂 tied 梯度修复，ring 自由'),per_seed=[])
    print(f'=== {kind} | {seeds} seeds × {steps} 步 ===',flush=True)
    for s in range(seeds):
        seed=7000+s*101
        rng=np.random.default_rng(seed)
        if content:
            arm=v25.DualViewMixer(lam=0.995,beta=0.0,gamma=3.0,write_B=False,
                                  c_bigram=0.0,c_trigram=0.0)
            p=R.f32(v25.init_params(rng,V=cc.V,gamma=3.0));R.project(p,'p0',0.0)
        else:
            arm=RingKVMixer();p=R.f32(R.init_aligned(rng,V=cc.V))
        mm={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
        first=None;last=None;t0=time.time()
        for step in range(steps):
            x,y,_=R.build(tr,cc.V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=arm.forward(p,x,y,train=True)
            if first is None:first=o['loss']
            last=o['loss'];g=o['grads']
            if content:
                g['Wk']=g['Wk']+g['Wq'];g['E']=g['E']+g['O'].T
            g['gamma']=np.float64(0.0)
            R.adam_step(p,g,mm,vv,step+1,set())
            if content:
                R.project(p,'p0',0.0);p['gamma']=np.float32(3.0)
        a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
        pb=R.pure_bpc(arm,p,va,np.random.default_rng(95700+seed))
        z=dict(seed=seed,main=a,gen=gg,leak=lk,pure_bpc=pb,
               collapsed=bool(last>=first*0.98),wall=round(time.time()-t0,1))
        out['per_seed'].append(z)
        print(f'  seed {seed}: EM主={a["em"]:.3f} EM泛={gg["em"]:.3f} '
              f'EM泄={lk["em"]:.3f} nll主={a["nll"]:.4f} '
              f'bpc混={a["bpc"]:.3f} bpc纯={pb:.3f} {z["wall"]}s',flush=True)
        json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    ok=[z for z in out['per_seed'] if not z['collapsed']]
    out['summary']=dict(
      em_main=float(np.mean([z['main']['em'] for z in ok])),
      std_em=float(np.std([z['main']['em'] for z in ok])),
      em_gen=float(np.mean([z['gen']['em'] for z in ok])),
      em_leak=float(np.mean([z['leak']['em'] for z in ok])),
      nll_main=float(np.mean([z['main']['nll'] for z in ok])),
      bpc_mix=float(np.mean([z['main']['bpc'] for z in ok])),
      bpc_pure=float(np.mean([z['pure_bpc'] for z in ok])),
      collapsed=seeds-len(ok))
    json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print('→ '+outname+' 已落盘',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],int(a[2]),a[3],int(a[4]) if len(a)>4 else 6)
