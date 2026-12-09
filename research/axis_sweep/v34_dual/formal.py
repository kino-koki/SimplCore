#!/usr/bin/env python3
"""v34 最佳配置 6-seeds 正式（500 步，与 v22/v23/v25 严格同协议）。"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sp=_ilu.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_ilu.module_from_spec(sp);sp.loader.exec_module(v)
RES='/data/workspace/v34_dual/results'
GAMMA,BETA,REC_B,STEPS=5.0,2.0,64,500
def main(seeds=6):
    cc,tr,va,kp,_=R.load_data()
    P=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,cc.V,size=y.shape),y),m) for x,y,m in Lk]
    out=dict(meta=dict(tag='v34_dual',gamma=GAMMA,beta=BETA,rec_B=REC_B,
        steps=STEPS,state_bytes=16384,tiedfix=True,V=cc.V,L=R.L,
        min_gap=R.GAP,ring_window=64,chance_em=1/cc.V,probes=R.N,seeds=seeds,
        note='双独立读出+通道分离：A=64槽recency(16维), B=64槽内容覆盖(16维)'),
        per_seed=[])
    print(f'=== v34_dual | {seeds} seeds × {STEPS} 步 ===',flush=True)
    for s in range(seeds):
        seed=7000+s*101
        arm=v.DualChannelMixer(gamma=GAMMA,beta=BETA,rec_B=REC_B)
        rng=np.random.default_rng(seed);p=R.f32(v.init_params(rng,V=cc.V,gamma=GAMMA))
        R.project(p,'p0',0.0)
        m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
        first=None;last=None;t0=time.time()
        for step in range(STEPS):
            x,y,_=R.build(tr,cc.V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=arm.forward(p,x,y,train=True)
            if first is None:first=o['loss']
            last=o['loss'];g=o['grads']
            g['Wk']=g['Wk']+g['Wq'];g['E']=g['E']+g['O'].T
            g['gamma']=np.float64(0.0)
            R.adam_step(p,g,m,vv,step+1,set())
            R.project(p,'p0',0.0);p['gamma']=np.float32(GAMMA)
        a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
        pb=R.pure_bpc(arm,p,va,np.random.default_rng(95700+seed))
        z=dict(seed=seed,main=a,gen=gg,leak=lk,pure_bpc=pb,
               collapsed=bool(last>=first*0.98),wall=round(time.time()-t0,1))
        out['per_seed'].append(z)
        print(f'  seed {seed}: EM主={a["em"]:.3f} EM泛={gg["em"]:.3f} '
              f'EM泄={lk["em"]:.3f} nll主={a["nll"]:.4f} '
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
if __name__=='__main__':main()
