#!/usr/bin/env python3
"""v32 标准协议逐轴攻：覆盖写入 + 门控局部残差 + tied 梯度修复。

判据轴（对照 ring 6-seeds）：
  检索 EM>0.8 / 泛化 EM>0.05 / 泄漏<0.08 / 崩塌=0 / 状态=16384 / 参数≤10113
  bpc混<3.891 / bpc纯<3.741   ← 本轮主攻
用法: screen.py <tag> <c1> <c2> <gate none|wmax> <steps> <out.json> [seed]
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free')
import run as R
_sp=_ilu.spec_from_file_location('_v32c','/data/workspace/v32_combo/core.py')
v=_ilu.module_from_spec(_sp);_sp.loader.exec_module(v)
RES='/data/workspace/v32_combo/results'

def main(tag,c1,c2,gate,steps,outname,seed=7000):
    cc,tr,va,kp,_=R.load_data()
    P=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,cc.V,size=y.shape),y),m) for x,y,m in Lk]
    arm=v.DualViewMixer(lam=1.0,beta=0.0,gamma=3.0,write_B=False,
                        c_bigram=c1,c_trigram=c2,gate_mode=gate,overwrite=True)
    rng=np.random.default_rng(seed);p=R.f32(v.init_params(rng,V=cc.V,gamma=3.0))
    R.project(p,'p0',0.0)
    m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
    first=None;last=None;t0=time.time()
    for step in range(steps):
        x,y,_=R.build(tr,cc.V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
        o=arm.forward(p,x,y,train=True)
        if first is None:first=o['loss']
        last=o['loss'];g=o['grads']
        g['Wk']=g['Wk']+g['Wq'];g['E']=g['E']+g['O'].T
        g['gamma']=np.float64(0.0)
        R.adam_step(p,g,m,vv,step+1,set())
        R.project(p,'p0',0.0);p['gamma']=np.float32(3.0)
    a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
    pb=R.pure_bpc(arm,p,va,np.random.default_rng(95700+seed))
    out=dict(tag=tag,c1=c1,c2=c2,gate=gate,steps=steps,seed=seed,
             overwrite=True,tiedfix=True,state_bytes=16384,
             main=a,gen=gg,leak=lk,pure_bpc=pb,
             converged=bool(last<first*0.98),wall=round(time.time()-t0,1))
    json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print(f'  {tag:<18} EM主={a["em"]:.3f} EM泛={gg["em"]:.3f} EM泄={lk["em"]:.3f} '
          f'nll主={a["nll"]:.4f} bpc混={a["bpc"]:.3f} bpc纯={pb:.3f} '
          f'{out["wall"]}s',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],float(a[2]),float(a[3]),a[4],int(a[5]),a[6],
                    int(a[7]) if len(a)>7 else 7000)
