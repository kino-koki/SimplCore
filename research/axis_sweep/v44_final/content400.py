#!/usr/bin/env python3
"""内容臂 v43 最佳配置（卫生 r=0.1）+ N=400 大探针正式协议，6 seeds。
与 ring400.py 逐 seed / 逐探针 / 全量 bpc 口径严格配对。
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sp=_ilu.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_ilu.module_from_spec(sp);sp.loader.exec_module(v)
_sp44=_ilu.spec_from_file_location('_v44s','/data/workspace/v44_final/screen.py')
vs=_ilu.module_from_spec(_sp44);_sp44.loader.exec_module(vs)
RES='/data/workspace/v44_final/results/n400'
NP,GAMMA,BETA=400,5.0,2.0
PHASES=[('p0',200,set()),('p2',400,set()),('p1',200,{'O'})]
R_SLOW=0.1

def main(start,count,outname):
    cc,tr,va,kp,_=R.load_data()
    P=R.probe_set(va,cc.V,kp,n_probe=NP,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,cc.V,kp,n_probe=NP,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,cc.V,kp,n_probe=NP,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,cc.V,size=y.shape),y),m) for x,y,m in Lk]
    out=dict(meta=dict(kind='v43_hygiene',steps=800,n_probe=NP,r_slow=R_SLOW,
        phases=[list(x[:2])+[sorted(x[2])] for x in PHASES],seeds=count,
        state_bytes=16384,param_count=10113,
        note='v43 卫生版，N=400 大探针；与 ring400 同 seed/同探针/同全量 bpc'),
        per_seed=[])
    for s in range(start,start+count):
        seed=7000+s*101;t0=time.time()
        rng=np.random.default_rng(seed)
        arm=v.DualChannelMixer(gamma=GAMMA,beta=BETA,rec_B=64)
        p=R.f32(v.init_params(rng,V=cc.V,gamma=GAMMA));vs.proj(p,'p0')
        m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
        step=0;first=None;last=None
        for pi,(cur,nstep,slow) in enumerate(PHASES):
            if pi>0:vs.reset_released(m,vv,PHASES[pi-1][0],cur)
            for _ in range(nstep):
                step+=1
                x,y,_=R.build(tr,cc.V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
                o=arm.forward(p,x,y,train=True)
                if first is None:first=o['loss']
                last=o['loss'];g=vs.gradfix(o['grads'],cur)
                g['gamma']=np.float64(0.0)
                vs.adam_r(p,g,m,vv,step,slow,R_SLOW)
                vs.proj(p,cur);p['gamma']=np.float32(GAMMA)
        a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
        fb=vs.full_bpc(arm,p,va)
        z=dict(seed=seed,main=a,gen=gg,leak=lk,pure_bpc_full=float(fb),
               collapsed=bool(last>=first*0.98),wall=round(time.time()-t0,1))
        out['per_seed'].append(z)
        print(f'  content seed={seed}: EM主={a["em"]:.3f} EM泄={lk["em"]:.4f} '
              f'bpc混={a["bpc"]:.3f} 纯全={fb:.4f} {z["wall"]}s',flush=True)
        json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print('→',outname,'已落盘',flush=True)
if __name__=='__main__':
    a=sys.argv;main(int(a[1]),int(a[2]),a[3])
