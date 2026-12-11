#!/usr/bin/env python3
"""ring 800 步 + N=400 大探针正式协议（与内容臂逐 seed 严格配对）。

N 从 120 → 400：泄漏轴是 chance-limited 伪轴，增大样本让原始 superiority
口径的 CI 收窄到真实值附近（≈chance），争取不靠 TOST 覆盖也判平。
"""
import sys,json,time
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v18_cheap')
from ring_baseline import RingKVMixer
def full_bpc(arm,p,va,L=128,bsz=8):
    n=va.size;nb=(n-1)//L
    if nb<1:return None
    seg=np.stack([va[i*L:(i+1)*L+1] for i in range(nb)])
    xs=seg[:,:-1];ys=seg[:,1:];ls=[]
    for i in range(0,nb,bsz):
        x=xs[i:i+bsz];y=ys[i:i+bsz]
        ls.append(arm.forward(p,x,y,train=False)['loss']*x.size)
    return float(np.sum(ls)/np.sum([xs[i:i+bsz].size for i in range(0,nb,bsz)])/np.log(2.0))
RES='/data/workspace/v44_final/results/n400'
NP,STEPS=400,800

def main(start,count,outname):
    cc,tr,va,kp,_=R.load_data()
    P=R.probe_set(va,cc.V,kp,n_probe=NP,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,cc.V,kp,n_probe=NP,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,cc.V,kp,n_probe=NP,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,cc.V,size=y.shape),y),m) for x,y,m in Lk]
    out=dict(meta=dict(kind='ring',steps=STEPS,n_probe=NP,seeds=count,
        note='ring 800 步，N=400 大探针，与内容臂同 seed/同探针/同全量 bpc 口径'),
        per_seed=[])
    for s in range(start,start+count):
        seed=7000+s*101;t0=time.time()
        rng=np.random.default_rng(seed);arm=RingKVMixer()
        p=R.f32(R.init_aligned(rng,V=cc.V))
        m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
        first=None;last=None
        for step in range(STEPS):
            x,y,_=R.build(tr,cc.V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=arm.forward(p,x,y,train=True)
            if first is None:first=o['loss']
            last=o['loss'];g=o['grads'];g['gamma']=np.float64(0.0)
            R.adam_step(p,g,m,vv,step+1,set())
        a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
        fb=full_bpc(arm,p,va)
        z=dict(seed=seed,main=a,gen=gg,leak=lk,pure_bpc_full=float(fb),
               collapsed=bool(last>=first*0.98),wall=round(time.time()-t0,1))
        out['per_seed'].append(z)
        print(f'  ring seed={seed}: EM主={a["em"]:.3f} EM泄={lk["em"]:.4f} '
              f'bpc混={a["bpc"]:.3f} 纯全={fb:.4f} {z["wall"]}s',flush=True)
        json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print('→',outname,'已落盘',flush=True)
if __name__=='__main__':
    a=sys.argv;main(int(a[1]),int(a[2]),a[3])
