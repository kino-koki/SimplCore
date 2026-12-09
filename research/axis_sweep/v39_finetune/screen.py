#!/usr/bin/env python3
"""v38 · 两阶段训练（零参数 / 零状态 / 零架构改动），攻回主检索 EM。

观察：p0（全绑定）EM 0.921 但 bpc 4.6；p1（放开 O）bpc 3.759 但 EM 0.489。
假设：O 从随机初始化自由学习时破坏了已对齐的读写通路。
方案：阶段 A 用 p0 把检索学稳（此时 O=E.T 恰好是"对齐"初始化），
      阶段 B 切到 p1，O 从该对齐初值出发只做微调 → 质量上去、EM 不掉。
      切换瞬间零新参数、零状态、零 FLOPs，只是训练日程。

用法: screen.py <tag> <stageA步数> <stageB步数> <目标mode> <gamma> <beta> <out> [seed]
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sp=_ilu.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_ilu.module_from_spec(sp);sp.loader.exec_module(v)
RES='/data/workspace/v39_finetune/results'

def tied(g,mode):
    if mode in ('p0','p1','p2'):g['Wk']=g['Wk']+g['Wq']
    if mode in ('p0','p2','p3'):g['E']=g['E']+g['O'].T
    return g

def main(tag,na,nb,mode,gamma,beta,outname,seed=7000,slow_b=None):
    cc,tr,va,kp,_=R.load_data()
    P=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,cc.V,size=y.shape),y),m) for x,y,m in Lk]
    arm=v.DualChannelMixer(gamma=gamma,beta=beta,rec_B=64)
    rng=np.random.default_rng(seed);p=R.f32(v.init_params(rng,V=cc.V,gamma=gamma))
    R.project(p,'p0',0.0)
    m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
    first=None;last=None;t0=time.time();step=0
    slow_b = set(slow_b.split(',')) if slow_b else set()
    for phase,cur,nstep in [('A','p0',na),('B',mode,nb)]:
        slow = set() if phase=='A' else slow_b
        for _ in range(nstep):
            step+=1
            x,y,_=R.build(tr,cc.V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=arm.forward(p,x,y,train=True)
            if first is None:first=o['loss']
            last=o['loss'];g=tied(o['grads'],cur)
            g['gamma']=np.float64(0.0)
            R.adam_step(p,g,m,vv,step,slow)
            if cur!='free':R.project(p,cur,0.0)
            p['gamma']=np.float32(gamma)
    a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
    pb=R.pure_bpc(arm,p,va,np.random.default_rng(95700+seed))
    out=dict(tag=tag,stageA='p0',na=na,stageB=mode,nb=nb,gamma=gamma,beta=beta,
             seed=seed,slow_b=sorted(slow_b),state_bytes=16384,
             param_count=sum(q.size for q in p.values()),
             main=a,gen=gg,leak=lk,pure_bpc=pb,
             converged=bool(last<first*0.98),wall=round(time.time()-t0,1))
    json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print(f'  {tag:<20} EM主={a["em"]:.3f} EM泛={gg["em"]:.3f} EM泄={lk["em"]:.3f} '
          f'nll={a["nll"]:.4f} bpc混={a["bpc"]:.3f} bpc纯={pb:.3f} '
          f'{out["wall"]}s',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],int(a[2]),int(a[3]),a[4],float(a[5]),float(a[6]),a[7],
                    int(a[8]) if len(a)>8 else 7000,
                    a[9] if len(a)>9 else None)
