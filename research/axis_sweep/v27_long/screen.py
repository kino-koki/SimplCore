#!/usr/bin/env python3
"""v25 定向：tied 梯度修复 × 零状态残差。1 seed × 500 步，仅筛配置。

用法: screen.py <tag> <c1> <c2> <tiedfix 0|1> <steps> <out.json> [seed] [ring 0|1]
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free')
import run as R
_sp=_ilu.spec_from_file_location('_v26c','/data/workspace/v26_gate/core.py')
v25=_ilu.module_from_spec(_sp);_sp.loader.exec_module(v25)
RES='/data/workspace/v27_long/results'

def main(tag,c1,c2,tiedfix,steps,outname,seed=7000,ring=False,
         gate='wmax',lr=0.02,lam=0.995,gamma=3.0,mode='p0'):
    cc,tr,va,kp,_=R.load_data()
    P=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,cc.V,size=y.shape),y),m) for x,y,m in Lk]
    if ring:
        sys.path.insert(0,'/data/workspace/v18_cheap')
        from ring_baseline import RingKVMixer
        arm=RingKVMixer(); project=False
        # ring 无残差（对照用）；tiedfix 不适用
    else:
        arm=v25.DualViewMixer(lam=lam,beta=0.0,gamma=gamma,write_B=False,
                              c_bigram=c1,c_trigram=c2,gate_mode=gate)
        project=True
    rng=np.random.default_rng(seed);p=R.f32(v25.init_params(rng,V=cc.V,gamma=gamma))
    if project:R.project(p,mode,0.0)
    m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
    first=None;last=None;t0=time.time()
    for step in range(steps):
        x,y,_=R.build(tr,cc.V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
        o=arm.forward(p,x,y,train=True)
        if first is None:first=o['loss']
        last=o['loss']
        g=o['grads']
        if tiedfix and project:
            # 关键零成本修复：Wq≡Wk / O≡E.T 的梯度必须汇总到被保留的那一半
            g['Wk'] = g['Wk'] + g['Wq']
            g['E']  = g['E'] + g['O'].T
        g['gamma']=np.float64(0.0)      # 冻结 γ
        R.adam_step(p,g,m,vv,step+1,set(),lr=lr)
        if project:
            R.project(p,mode,0.0);p['gamma']=np.float32(gamma)
    a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
    pb=R.pure_bpc(arm,p,va,np.random.default_rng(95700))
    out=dict(tag=tag,c1=c1,c2=c2,tiedfix=bool(tiedfix),ring=bool(ring),
             gate=gate,lr=lr,lam=lam,gamma=gamma,mode=mode,
             steps=steps,seed=seed,main=a,gen=gg,leak=lk,pure_bpc=pb,
             converged=bool(last<first*0.98),wall=round(time.time()-t0,1))
    json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print(f'  {tag:<16} EM主={a["em"]:.3f} EM泛={gg["em"]:.3f} EM泄={lk["em"]:.3f} '
          f'nll主={a["nll"]:.4f} bpc混={a["bpc"]:.3f} bpc纯={pb:.3f} '
          f'{out["wall"]}s',flush=True)
if __name__=='__main__':
    a=sys.argv
    main(a[1],float(a[2]),float(a[3]),int(a[4]),int(a[5]),a[6],
         int(a[7]) if len(a)>7 else 7000, len(a)>8 and a[8]=='1',
         a[9] if len(a)>9 else 'wmax', float(a[10]) if len(a)>10 else 0.02,
         float(a[11]) if len(a)>11 else 0.995,
         float(a[12]) if len(a)>12 else 3.0,
         a[13] if len(a)>13 else 'p0')
