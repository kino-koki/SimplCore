#!/usr/bin/env python3
"""v43 · 优化器卫生（零参数 / 零状态 / 零 FLOPs / 零架构改动）。

修 v41 三处缺陷：
 (1) project 硬覆盖侧的梯度不再喂给 adam_step（清零），m/vv 不再累积无效梯度
 (2) 阶段切换时，对「刚被释放」的参数重置 m/vv（历史全是无效梯度）
 (3) 终点改 p6 = 只保留 Wq=Wk、Wv/O 全自由 —— 不再把 Wv[:,:dv] 抹回 I
     （v41 的 C=p1 会回退，把 p2 学到的 Wv 前 32 列抹掉）

proj 覆盖关系：
  p0: Wq=Wk, Wv块=I, O=E.T
  p2: Wq=Wk,          O=E.T     (释放 Wv 块)
  p6: Wq=Wk                    (释放 O，且不回退 Wv)
  p1: Wq=Wk, Wv块=I           (O 自由，但 Wv 回退 —— 保留作对照)

用法: screen.py <tag> <na> <nb> <nc> <modeC> <gamma> <beta> <slowC> <hygiene 0|1> <out> [seed]
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sp=_ilu.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_ilu.module_from_spec(sp);sp.loader.exec_module(v)
RES='/data/workspace/v43_hygiene/results'
DV=32

def proj(p,mode):
    if mode in ('p0','p1','p2','p6'):p['Wq']=p['Wk']
    if mode in ('p0','p1'):p['Wv'][:,:DV]=np.eye(DV,dtype=p['Wv'].dtype)
    if mode in ('p0','p2'):p['O']=p['E'].T.copy()

def covered(mode):
    """返回被硬覆盖的 (参数, 块) 标记；Wv 用块级。"""
    c=set()
    if mode in ('p0','p1','p2','p6'):c.add('Wq')
    if mode in ('p0','p1'):c.add('Wv')
    if mode in ('p0','p2'):c.add('O')
    return c

def gradfix(g,mode):
    """累加绑定侧梯度到保留侧，并清零被覆盖侧（卫生）。"""
    if mode in ('p0','p1','p2','p6'):
        g['Wk']=g['Wk']+g['Wq'];g['Wq'][:]=0.0
    if mode in ('p0','p2'):
        g['E']=g['E']+g['O'].T;g['O'][:]=0.0
    if mode in ('p0','p1'):
        g['Wv'][:,:DV]=0.0
    return g

def gradfix_old(g,mode):
    """v41 原口径：只累加不清零。"""
    if mode in ('p0','p1','p2'):g['Wk']=g['Wk']+g['Wq']
    if mode in ('p0','p2','p3'):g['E']=g['E']+g['O'].T
    return g

def reset_released(m,vv,prev,cur):
    """阶段切换：对刚被释放的参数重置动量（v41 累积的是无效梯度）。"""
    rel=covered(prev)-covered(cur)
    for k in rel:
        if k=='Wv':m[k][:,:DV]=0.0;vv[k][:,:DV]=0.0
        else:m[k][:]=0.0;vv[k][:]=0.0
    return rel

def main(tag,na,nb,nc,modeC,gamma,beta,slowC,hy,outname,seed=7000):
    assert na+nb+nc==800
    cc,tr,va,kp,_=R.load_data()
    P=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,cc.V,size=y.shape),y),m) for x,y,m in Lk]
    slowC=set(slowC.split(',')) if slowC else set()
    phases=[('p0',na,set()),('p2',nb,{'Wv'} if not hy else set()),(modeC,nc,slowC)]
    arm=v.DualChannelMixer(gamma=gamma,beta=beta,rec_B=64)
    rng=np.random.default_rng(seed)
    p=R.f32(v.init_params(rng,V=cc.V,gamma=gamma));proj(p,'p0')
    m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
    step=0;first=None;last=None;t0=time.time();released=[]
    for pi,(cur,nstep,slow) in enumerate(phases):
        if hy and pi>0:
            rel=reset_released(m,vv,phases[pi-1][0],cur);released.append(sorted(rel))
        for _ in range(nstep):
            step+=1
            x,y,_=R.build(tr,cc.V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=arm.forward(p,x,y,train=True)
            if first is None:first=o['loss']
            last=o['loss']
            g=(gradfix if hy else gradfix_old)(o['grads'],cur)
            g['gamma']=np.float64(0.0)
            R.adam_step(p,g,m,vv,step,slow)
            proj(p,cur);p['gamma']=np.float32(gamma)
    a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
    pb=R.pure_bpc(arm,p,va,np.random.default_rng(95700+seed),reps=10)
    out=dict(tag=tag,na=na,nb=nb,nc=nc,modeC=modeC,gamma=gamma,beta=beta,
             slowC=sorted(slowC),hygiene=bool(hy),released=released,total_steps=800,
             seed=seed,state_bytes=16384,param_count=sum(q.size for q in p.values()),
             main=a,gen=gg,leak=lk,pure_bpc=pb,
             converged=bool(last<first*0.98),wall=round(time.time()-t0,1))
    json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print(f'  {tag:<24} EM主={a["em"]:.3f} EM泛={gg["em"]:.3f} nll={a["nll"]:.4f} '
          f'bpc混={a["bpc"]:.3f} bpc纯={pb:.3f} {out["wall"]}s',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],int(a[2]),int(a[3]),int(a[4]),a[5],float(a[6]),
                    float(a[7]),a[8],int(a[9]),a[10],int(a[11]) if len(a)>11 else 7000)
