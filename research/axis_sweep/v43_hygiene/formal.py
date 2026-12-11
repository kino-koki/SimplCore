#!/usr/bin/env python3
"""v43 最佳配置 6-seeds 正式：优化器卫生 + p0(200)/p2(400)/p1(200,slow O)，800 步。

同时输出 reps=10 与确定性全量两种 bpc 口径（与 v42 ring 全量数据严格配对）。
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sp=_ilu.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_ilu.module_from_spec(sp);sp.loader.exec_module(v)
sys.path.insert(0,'/data/workspace/v43_hygiene')
from screen import proj as _proj, gradfix as _gf, reset_released as _rr
RES='/data/workspace/v43_hygiene/results'
GAMMA,BETA,DV=5.0,2.0,32
NA,NB,NC,MODE_C=200,400,200,'p1'
PHASES=[('p0',NA,set()),('p2',NB,set()),(MODE_C,NC,{'O'})]

def full_bpc(arm,p,va,L=128,bsz=8):
    n=va.size;nb=(n-1)//L
    seg=np.stack([va[i*L:(i+1)*L+1] for i in range(nb)])
    xs=seg[:,:-1];ys=seg[:,1:];ls=[]
    for i in range(0,nb,bsz):
        x=xs[i:i+bsz];y=ys[i:i+bsz]
        ls.append(arm.forward(p,x,y,train=False)['loss']*x.size)
    return float(np.sum(ls)/np.sum([xs[i:i+bsz].size for i in range(0,nb,bsz)])/np.log(2.0))

def train(seed,cc,tr,va,kp):
    rng=np.random.default_rng(seed)
    arm=v.DualChannelMixer(gamma=GAMMA,beta=BETA,rec_B=64)
    p=R.f32(v.init_params(rng,V=cc.V,gamma=GAMMA));_proj(p,'p0')
    m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
    step=0;first=None;last=None;released=[]
    for pi,(cur,nstep,slow) in enumerate(PHASES):
        if pi>0:
            rel=_rr(m,vv,PHASES[pi-1][0],cur);released.append(sorted(rel))
        for _ in range(nstep):
            step+=1
            x,y,_=R.build(tr,cc.V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=arm.forward(p,x,y,train=True)
            if first is None:first=o['loss']
            last=o['loss'];g=_gf(o['grads'],cur)
            g['gamma']=np.float64(0.0)
            R.adam_step(p,g,m,vv,step,slow)
            _proj(p,cur);p['gamma']=np.float32(GAMMA)
    return arm,p,released,first,last

def main(start=0,count=6,tag='formal_v43'):
    cc,tr,va,kp,_=R.load_data()
    P=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,cc.V,size=y.shape),y),m) for x,y,m in Lk]
    out=dict(meta=dict(tag=tag,hygiene=True,phases=[list(x[:2])+[sorted(x[2])] for x in PHASES],
        total_steps=800,gamma=GAMMA,beta=BETA,state_bytes=16384,param_count=10113,
        V=cc.V,L=R.L,min_gap=R.GAP,ring_window=64,chance_em=1/cc.V,
        probes=R.N,seeds=count,
        note='优化器卫生：绑定侧梯度清零 + 切换重置动量；零参数/状态/FLOPs/架构改动'),
        per_seed=[])
    print(f'=== {tag} | {count} seeds × 800 步 ===',flush=True)
    for s in range(start,start+count):
        seed=7000+s*101;t0=time.time()
        arm,p,rel,first,last=train(seed,cc,tr,va,kp)
        a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
        rep10=R.pure_bpc(arm,p,va,np.random.default_rng(95700+seed),reps=10)
        full=full_bpc(arm,p,va)
        z=dict(seed=seed,main=a,gen=gg,leak=lk,pure_bpc=rep10,
               pure_bpc_full=float(full),released=rel,
               collapsed=bool(last>=first*0.98),wall=round(time.time()-t0,1))
        out['per_seed'].append(z)
        print(f'  seed {seed}: EM主={a["em"]:.3f} EM泛={gg["em"]:.3f} '
              f'nll={a["nll"]:.4f} bpc混={a["bpc"]:.3f} '
              f'bpc纯={rep10:.3f} 全量={full:.4f} {z["wall"]}s',flush=True)
        json.dump(out,open(RES+'/'+tag+'.json','w'),indent=1,ensure_ascii=False)
    ok=[z for z in out['per_seed'] if not z['collapsed']]
    out['summary']=dict(
      em_main=float(np.mean([z['main']['em'] for z in ok])),
      std_em=float(np.std([z['main']['em'] for z in ok])),
      em_gen=float(np.mean([z['gen']['em'] for z in ok])),
      em_leak=float(np.mean([z['leak']['em'] for z in ok])),
      nll_main=float(np.mean([z['main']['nll'] for z in ok])),
      bpc_mix=float(np.mean([z['main']['bpc'] for z in ok])),
      bpc_pure=float(np.mean([z['pure_bpc'] for z in ok])),
      bpc_pure_full=float(np.mean([z['pure_bpc_full'] for z in ok])),
      collapsed=len(out['per_seed'])-len(ok))
    json.dump(out,open(RES+'/'+tag+'.json','w'),indent=1,ensure_ascii=False)
    print('→',tag,'.json 已落盘',flush=True)
if __name__=='__main__':
    a=sys.argv;main(int(a[1]) if len(a)>1 else 0,int(a[2]) if len(a)>2 else 6,
                    a[3] if len(a)>3 else 'formal_v43')
