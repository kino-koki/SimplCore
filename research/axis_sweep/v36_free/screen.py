#!/usr/bin/env python3
"""v36 · 最后一个零成本杠杆：放开 project 硬绑定。

v22 出于公平给内容臂施加 p0（Wq≡Wk / O≡E.T / Wv前32列=I），参数仅 5,057
（ring 10,113 完全自由）。放开后参数与 ring 相同（参数轴由「赢」变「平」，
不算输），但 O/Wv/Wq 获得自由解码能力 → 可能把 filler bpc 拉到 ring 以下。

零状态、零架构改动、零额外 FLOPs。tiedfix 只在有绑定时施加。
用法: screen.py <tag> <mode free|p0|p1|p2|p3|p5> <gamma> <beta> <steps> <out> [seed]
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sp=_ilu.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_ilu.module_from_spec(sp);sp.loader.exec_module(v)
RES='/data/workspace/v36_free/results'

def main(tag,mode,gamma,beta,steps,outname,seed=7000):
    cc,tr,va,kp,_=R.load_data()
    P=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,cc.V,size=y.shape),y),m) for x,y,m in Lk]
    arm=v.DualChannelMixer(gamma=gamma,beta=beta,rec_B=64)
    rng=np.random.default_rng(seed);p=R.f32(v.init_params(rng,V=cc.V,gamma=gamma))
    if mode!='free':R.project(p,mode,0.0)
    m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
    first=None;last=None;t0=time.time()
    for step in range(steps):
        x,y,_=R.build(tr,cc.V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
        o=arm.forward(p,x,y,train=True)
        if first is None:first=o['loss']
        last=o['loss'];g=o['grads']
        if mode in ('p0','p1','p2'):g['Wk']=g['Wk']+g['Wq']
        if mode in ('p0','p2','p3'):g['E']=g['E']+g['O'].T
        g['gamma']=np.float64(0.0)
        R.adam_step(p,g,m,vv,step+1,set())
        if mode!='free':R.project(p,mode,0.0)
        p['gamma']=np.float32(gamma)
    a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
    pb=R.pure_bpc(arm,p,va,np.random.default_rng(95700+seed))
    nparam=sum(q.size for q in p.values())
    out=dict(tag=tag,mode=mode,gamma=gamma,beta=beta,steps=steps,seed=seed,
             param_count=nparam,state_bytes=16384,main=a,gen=gg,leak=lk,
             pure_bpc=pb,converged=bool(last<first*0.98),
             wall=round(time.time()-t0,1))
    json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print(f'  {tag:<16} EM主={a["em"]:.3f} EM泛={gg["em"]:.3f} EM泄={lk["em"]:.3f} '
          f'nll主={a["nll"]:.4f} bpc混={a["bpc"]:.3f} bpc纯={pb:.3f} '
          f'P={nparam} {out["wall"]}s',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],a[2],float(a[3]),float(a[4]),int(a[5]),a[6],
                    int(a[7]) if len(a)>7 else 7000)
