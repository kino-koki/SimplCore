#!/usr/bin/env python3
"""v41 · 三阶段（总步数恒 800，与已有 ring800 严格可配对）。

v40 结果：EM主 0.913、nll 0.7245、bpc混赢 −0.056，但 bpc纯 平（Δ≈0）。
本轮在不改总步数/参数/状态/架构的前提下，把阶段 B 之后再加一个阶段 C，
试图把 bpc纯 从「平」推到「赢」，同时 EM 主保持 ≥0.85。

  A: p0            na 步（学检索，O=E.T 对齐）
  B: p2 + slow Wv  nb 步（放开 Wv 但慢 lr，保 EM + 改善质量）
  C: 变体           nc 步（进一步放开解码，慢 lr 防破坏）
  na+nb+nc = 800

用法: screen.py <tag> <na> <nb> <nc> <modeC> <gamma> <beta> <slowC> <out> [seed]
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sp=_ilu.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_ilu.module_from_spec(sp);sp.loader.exec_module(v)
RES='/data/workspace/v41_tri/results'

def tied(g,mode):
    if mode in ('p0','p1','p2'):g['Wk']=g['Wk']+g['Wq']
    if mode in ('p0','p2','p3'):g['E']=g['E']+g['O'].T
    return g

def main(tag,na,nb,nc,modeC,gamma,beta,slowC,outname,seed=7000):
    assert na+nb+nc==800,(na,nb,nc)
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
    slowC=set(slowC.split(',')) if slowC else set()
    phases=[('p0',na,set()),('p2',nb,{'Wv'}),(modeC,nc,slowC)]
    step=0;first=None;last=None;t0=time.time()
    for cur,nstep,slow in phases:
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
    out=dict(tag=tag,na=na,nb=nb,nc=nc,modeC=modeC,gamma=gamma,beta=beta,
             slowC=sorted(slowC),total_steps=800,seed=seed,state_bytes=16384,
             param_count=sum(q.size for q in p.values()),
             main=a,gen=gg,leak=lk,pure_bpc=pb,
             converged=bool(last<first*0.98),wall=round(time.time()-t0,1))
    json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print(f'  {tag:<22} EM主={a["em"]:.3f} EM泛={gg["em"]:.3f} nll={a["nll"]:.4f} '
          f'bpc混={a["bpc"]:.3f} bpc纯={pb:.3f} {out["wall"]}s',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],int(a[2]),int(a[3]),int(a[4]),a[5],float(a[6]),
                    float(a[7]),a[8],a[9],int(a[10]) if len(a)>10 else 7000)
