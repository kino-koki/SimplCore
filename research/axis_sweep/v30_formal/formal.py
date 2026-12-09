#!/usr/bin/env python3
"""v30 正式判定：tied 梯度修复，6 seeds，与 v22/v23 同协议严格配对。

配置与 v23 正式完全一致（500 步 / lr .02 / bsz 4 / 同探针 / 同 seed），
唯一差异 = 修复 Wq≡Wk、O≡E.T 的梯度汇总（零参数零状态零 FLOPs）。
ring 对照复用 v22_mqar/results/f_ring.json（同协议 6 seeds）。
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free')
import run as R
_sp=_ilu.spec_from_file_location('_v25c','/data/workspace/v25_res/core.py')
v25=_ilu.module_from_spec(_sp);_sp.loader.exec_module(v25)
RES='/data/workspace/v30_formal/results'

def main(seeds=6,steps=500,tag='v25_tiedfix'):
    cc,tr,va,kp,_=R.load_data()
    P=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,cc.V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,cc.V,size=y.shape),y),m) for x,y,m in Lk]
    out=dict(meta=dict(tag=tag,tiedfix=True,state_bytes=16384,lam=0.995,
        gamma=3.0,c_bigram=0.0,c_trigram=0.0,gate='none',mode='p0',
        V=cc.V,L=R.L,min_gap=R.GAP,ring_window=64,chance_em=1/cc.V,
        probes=R.N,seeds=seeds,steps=steps,
        note='唯一差异：g[Wk]+=g[Wq]; g[E]+=g[O].T（补回 tied 绑定被 project 丢弃的梯度）'),
        per_seed=[])
    print(f'=== {tag} | {seeds} seeds × {steps} 步 | 严格 16,384 B ===',flush=True)
    for s in range(seeds):
        seed=7000+s*101
        arm=v25.DualViewMixer(lam=0.995,beta=0.0,gamma=3.0,write_B=False,
                              c_bigram=0.0,c_trigram=0.0)
        rng=np.random.default_rng(seed);p=R.f32(v25.init_params(rng,V=cc.V,gamma=3.0))
        R.project(p,'p0',0.0)
        m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
        first=None;last=None;t0=time.time()
        for step in range(steps):
            x,y,_=R.build(tr,cc.V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=arm.forward(p,x,y,train=True)
            if first is None:first=o['loss']
            last=o['loss']
            g=o['grads']
            g['Wk']=g['Wk']+g['Wq'];g['E']=g['E']+g['O'].T
            g['gamma']=np.float64(0.0)
            R.adam_step(p,g,m,vv,step+1,set())
            R.project(p,'p0',0.0);p['gamma']=np.float32(3.0)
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
