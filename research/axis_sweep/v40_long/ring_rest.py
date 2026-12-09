#!/usr/bin/env python3
"""补跑 ring 800 步 seed 7303/7404/7505（与 v31_long/formal.py 同协议，仅 seed 偏移）。"""
import sys,json,time
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v18_cheap')
from ring_baseline import RingKVMixer
RES='/data/workspace/v31_long/results'
STEPS=800
def main(start=3,count=3,outname='ring800_rest.json'):
    cc,tr,va,kp,_=R.load_data()
    P=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,cc.V,size=y.shape),y),m) for x,y,m in Lk]
    per=[]
    for s in range(start,start+count):
        seed=7000+s*101
        arm=RingKVMixer();rng=np.random.default_rng(seed)
        p=R.f32(R.init_aligned(rng,V=cc.V))
        m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
        first=None;last=None;t0=time.time()
        for step in range(STEPS):
            x,y,_=R.build(tr,cc.V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=arm.forward(p,x,y,train=True)
            if first is None:first=o['loss']
            last=o['loss'];g=o['grads']
            g['gamma']=np.float64(0.0)
            R.adam_step(p,g,m,vv,step+1,set())
        a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
        pb=R.pure_bpc(arm,p,va,np.random.default_rng(95700+seed))
        per.append(dict(seed=seed,main=a,gen=gg,leak=lk,pure_bpc=pb,
                        collapsed=bool(last>=first*0.98),wall=round(time.time()-t0,1)))
        print(f'  seed {seed}: EM主={a["em"]:.3f} bpc混={a["bpc"]:.3f} '
              f'bpc纯={pb:.3f} {per[-1]["wall"]}s',flush=True)
        json.dump(dict(meta=dict(kind='ring',steps=STEPS,offset=start),per_seed=per),
                  open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
if __name__=='__main__':
    import sys
    main(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
