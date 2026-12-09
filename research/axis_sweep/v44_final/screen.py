#!/usr/bin/env python3
"""v44 · 卫生版日程精修（零参数/零状态/零 FLOPs/零架构改动）。

v43 修好了覆盖侧梯度污染，但 slow 倍率仍沿用 v41 遗留的 r=0.1 —— 那是为了
压住污染动量而设的，卫生版已无污染 ⇒ 该倍率未必最优。本轮把 r_slow 参数化，
连同阶段比例一起扫，目标：EM主 ≥0.93 且 bpc纯（全量）仍显著赢 ring。

用法: screen.py <tag> <na> <nb> <nc> <r_slow> <slowC> <gamma> <beta> <out> [seed]
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sp=_ilu.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_ilu.module_from_spec(sp);sp.loader.exec_module(v)
_sp43=_ilu.spec_from_file_location('_v43s','/data/workspace/v43_hygiene/screen.py')
_v43s=_ilu.module_from_spec(_sp43);_sp43.loader.exec_module(_v43s)
proj,gradfix,reset_released=_v43s.proj,_v43s.gradfix,_v43s.reset_released
RES='/data/workspace/v44_final/results'
DV,GAMMA0,BETA0=32,5.0,2.0

def adam_r(p,g,m,vv,t,slow,r_slow,lr=R.LR,clip=1.0):
    b1,b2,eps=0.9,0.999,1e-8
    for k in p:
        gg=np.clip(g[k],-clip,clip)
        m[k]=b1*m[k]+(1-b1)*gg;vv[k]=b2*vv[k]+(1-b2)*gg*gg
        r=r_slow if k in slow else 1.0
        p[k]=p[k]-r*lr*(m[k]/(1-b1**t))/(np.sqrt(vv[k]/(1-b2**t))+eps)

def full_bpc(arm,p,va,L=128,bsz=8):
    n=va.size;nb=(n-1)//L
    seg=np.stack([va[i*L:(i+1)*L+1] for i in range(nb)])
    xs=seg[:,:-1];ys=seg[:,1:];ls=[]
    for i in range(0,nb,bsz):
        x=xs[i:i+bsz];y=ys[i:i+bsz]
        ls.append(arm.forward(p,x,y,train=False)['loss']*x.size)
    return float(np.sum(ls)/np.sum([xs[i:i+bsz].size for i in range(0,nb,bsz)])/np.log(2.0))

def main(tag,na,nb,nc,r_slow,slowC,gamma,beta,outname,seed=7000):
    assert na+nb+nc==800
    cc,tr,va,kp,_=R.load_data()
    P=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,cc.V,size=y.shape),y),m) for x,y,m in Lk]
    slowset=set(slowC.split(',')) if slowC else set()
    phases=[('p0',na,set()),('p2',nb,set()),('p1',nc,slowset)]
    arm=v.DualChannelMixer(gamma=gamma,beta=beta,rec_B=64)
    rng=np.random.default_rng(seed)
    p=R.f32(v.init_params(rng,V=cc.V,gamma=gamma));proj(p,'p0')
    m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
    step=0;first=None;last=None;t0=time.time()
    for pi,(cur,nstep,slow) in enumerate(phases):
        if pi>0:reset_released(m,vv,phases[pi-1][0],cur)
        for _ in range(nstep):
            step+=1
            x,y,_=R.build(tr,cc.V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=arm.forward(p,x,y,train=True)
            if first is None:first=o['loss']
            last=o['loss'];g=gradfix(o['grads'],cur)
            g['gamma']=np.float64(0.0)
            adam_r(p,g,m,vv,step,slow,r_slow)
            proj(p,cur);p['gamma']=np.float32(gamma)
    a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
    pb=full_bpc(arm,p,va)
    out=dict(tag=tag,na=na,nb=nb,nc=nc,r_slow=r_slow,slowC=sorted(slowset),
             gamma=gamma,beta=beta,total_steps=800,seed=seed,state_bytes=16384,
             param_count=sum(q.size for q in p.values()),
             main=a,gen=gg,leak=lk,pure_bpc_full=float(pb),
             converged=bool(last<first*0.98),wall=round(time.time()-t0,1))
    json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print(f'  {tag:<26} EM主={a["em"]:.3f} EM泛={gg["em"]:.3f} '
          f'nll={a["nll"]:.4f} bpc混={a["bpc"]:.3f} 纯全={pb:.4f} '
          f'{out["wall"]}s',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],int(a[2]),int(a[3]),int(a[4]),float(a[5]),a[6],
                    float(a[7]),float(a[8]),a[9],int(a[10]) if len(a)>10 else 7000)
