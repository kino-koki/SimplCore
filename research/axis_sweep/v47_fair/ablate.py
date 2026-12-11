#!/usr/bin/env python3
"""v47 · 残余不对等消融：把内容臂独有的优化器操作逐个去掉。

full      : proj 三段 + gradfix + reset_released（主组口径）
noreset   : 去掉 reset_released（阶段切换不重置动量）
nocourse  : 全程 p1，无三段课程，无 reset（只剩架构 + 参数绑定）
plainfree : 全程 p1 且不 project（完全自由参数，与 ring 自由度相同）

两臂仍是同一个 plain Adam、同一 full_bpc、同一探针。
用法: ablate.py <tag> <mode> <start> <count> <out>
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v18_cheap')
from ring_baseline import RingKVMixer
_sp43=_ilu.spec_from_file_location('_v43s','/data/workspace/v43_hygiene/screen.py')
_v43=_ilu.module_from_spec(_sp43);_sp43.loader.exec_module(_v43)
proj,gradfix,reset_released=_v43.proj,_v43.gradfix,_v43.reset_released
_sp44=_ilu.spec_from_file_location('_v44s','/data/workspace/v44_final/screen.py')
vs=_ilu.module_from_spec(_sp44);_sp44.loader.exec_module(vs)
sp=_ilu.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_ilu.module_from_spec(sp);sp.loader.exec_module(v)
RES='/data/workspace/v47_fair/results'
GAMMA,BETA,STEPS=5.0,2.0,800

def adam(p,g,m,vv,t,lr=R.LR,clip=1.0):
    b1,b2,eps=0.9,0.999,1e-8
    for k in p:
        gg=np.clip(g[k],-clip,clip)
        m[k]=b1*m[k]+(1-b1)*gg;vv[k]=b2*vv[k]+(1-b2)*gg*gg
        p[k]=p[k]-lr*(m[k]/(1-b1**t))/(np.sqrt(vv[k]/(1-b2**t))+eps)

def main(tag,mode,start,count,outname):
    cc,tr,va,kp,_=R.load_data();V=cc.V
    P=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,V,size=y.shape),y),m) for x,y,m in Lk]
    out=dict(meta=dict(tag=tag,mode=mode,steps=STEPS,V=V,n_probe=R.N,
        optimizer='plain Adam lr=0.02 clip=1.0，两臂共用',
        note='消融内容臂独有的优化器操作'),per_seed=[])
    print(f'=== ablate {tag} | {count} seeds ===',flush=True)
    for s in range(start,start+count):
        seed=7000+s*101;t0=time.time();rng=np.random.default_rng(seed)
        arm=v.DualChannelMixer(gamma=GAMMA,beta=BETA,rec_B=64)
        p=R.f32(v.init_params(rng,V=V,gamma=GAMMA))
        free=(mode=='plainfree')
        if not free:proj(p,'p0' if mode=='full' or mode=='noreset' else 'p1')
        m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
        if free or mode=='nocourse':
            phases=[('p1',STEPS,set())]
        else:
            phases=[('p0',200,set()),('p2',400,set()),('p1',200,set())]
        step=0;first=None;last=None
        for pi,(cur,nstep,slow) in enumerate(phases):
            if pi>0 and mode=='full':reset_released(m,vv,phases[pi-1][0],cur)
            for _ in range(nstep):
                step+=1
                x,y,_=R.build(tr,V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
                o=arm.forward(p,x,y,train=True)
                if first is None:first=o['loss']
                last=o['loss'];g=gradfix(o['grads'],cur)
                g['gamma']=np.float64(0.0)
                adam(p,g,m,vv,step)
                if not free:proj(p,cur);p['gamma']=np.float32(GAMMA)
        a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
        fb=vs.full_bpc(arm,p,va)
        z=dict(seed=seed,main=a,gen=gg,leak=lk,pure_bpc_full=float(fb),
               collapsed=bool(last>=first*0.98),wall=round(time.time()-t0,1))
        out['per_seed'].append(z)
        print(f'  {tag} seed={seed}: EM主={a["em"]:.3f} bpc混={a["bpc"]:.4f} '
              f'纯全={fb:.4f} {z["wall"]}s',flush=True)
        json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print('→',outname,'已落盘',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],a[2],int(a[3]),int(a[4]),a[5])
