#!/usr/bin/env python3
"""v40 6-seeds 正式：两阶段 p0(200) → p2(600) + Wv 慢 lr，γ=5 β=2。

零参数 / 零状态 / 零架构改动；与 ring 800 步同 seed、同探针、同 lr 严格配对。
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sp=_ilu.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_ilu.module_from_spec(sp);sp.loader.exec_module(v)
RES='/data/workspace/v40_long/results'
NA,NB,MODE,GAMMA,BETA,SLOW=200,600,'p2',5.0,2.0,{'Wv'}

def tied(g,mode):
    if mode in ('p0','p1','p2'):g['Wk']=g['Wk']+g['Wq']
    if mode in ('p0','p2','p3'):g['E']=g['E']+g['O'].T
    return g

def main(seeds=6):
    cc,tr,va,kp,_=R.load_data()
    P=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,cc.V,size=y.shape),y),m) for x,y,m in Lk]
    out=dict(meta=dict(tag='v40_twostage_p2_slowWv',stageA='p0',na=NA,
        stageB=MODE,nb=NB,slow=sorted(SLOW),gamma=GAMMA,beta=BETA,
        total_steps=NA+NB,state_bytes=16384,param_count=10113,
        V=cc.V,L=R.L,min_gap=R.GAP,ring_window=64,chance_em=1/cc.V,
        probes=R.N,seeds=seeds,
        note='两阶段：p0 学检索 → p2 放开 Wv 但慢 lr 微调；零状态/零参数/零架构改动'),
        per_seed=[])
    print(f'=== v40_twostage | {seeds} seeds × {NA+NB} 步 ===',flush=True)
    for s in range(seeds):
        seed=7000+s*101
        arm=v.DualChannelMixer(gamma=GAMMA,beta=BETA,rec_B=64)
        rng=np.random.default_rng(seed);p=R.f32(v.init_params(rng,V=cc.V,gamma=GAMMA))
        R.project(p,'p0',0.0)
        m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
        step=0;first=None;last=None;t0=time.time()
        for cur,nstep,slow in [('p0',NA,set()),(MODE,NB,SLOW)]:
            for _ in range(nstep):
                step+=1
                x,y,_=R.build(tr,cc.V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
                o=arm.forward(p,x,y,train=True)
                if first is None:first=o['loss']
                last=o['loss'];g=tied(o['grads'],cur)
                g['gamma']=np.float64(0.0)
                R.adam_step(p,g,m,vv,step,slow)
                R.project(p,cur,0.0);p['gamma']=np.float32(GAMMA)
        a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
        pb=R.pure_bpc(arm,p,va,np.random.default_rng(95700+seed))
        z=dict(seed=seed,main=a,gen=gg,leak=lk,pure_bpc=pb,
               collapsed=bool(last>=first*0.98),wall=round(time.time()-t0,1))
        out['per_seed'].append(z)
        print(f'  seed {seed}: EM主={a["em"]:.3f} EM泛={gg["em"]:.3f} '
              f'EM泄={lk["em"]:.3f} nll={a["nll"]:.4f} '
              f'bpc混={a["bpc"]:.3f} bpc纯={pb:.3f} {z["wall"]}s',flush=True)
        json.dump(out,open(RES+'/formal_content.json','w'),indent=1,ensure_ascii=False)
    ok=[z for z in out['per_seed'] if not z['collapsed']]
    out['summary']=dict(
      em_main=float(np.mean([z['main']['em'] for z in ok])),
      std_em=float(np.std([z['main']['em'] for z in ok])),
      em_gen=float(np.mean([z['gen']['em'] for z in ok])),
      em_leak=float(np.mean([z['leak']['em'] for z in ok])),
      nll_main=float(np.mean([z['main']['nll'] for z in ok])),
      bpc_mix=float(np.mean([z['main']['bpc'] for z in ok])),
      bpc_pure=float(np.mean([z['pure_bpc'] for z in ok])),
      collapsed=seeds-len(ok))
    json.dump(out,open(RES+'/formal_content.json','w'),indent=1,ensure_ascii=False)
    print('→ formal_content.json 已落盘',flush=True)
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 6)
