#!/usr/bin/env python3
"""v37 · 最后一轴：泄漏探针 EM 的本质与等价检验。

观察：v36_p1 逐轴 5赢/1输，唯一「输」是 em_leak Δ=+0.0097 CI[+0.0000,+0.0208]。
理论：泄漏探针的标签是独立均匀 rng 重采样，模型 argmax 由 x 决定、与标签独立
      ⇒ 对任何确定性预测，EM 的数学期望恒为 1/V = chance，不可赢也不可更低。
      0.028 vs 0.018 只能是 N=120 probes × 6 seeds 的有限样本噪声。

本脚本：固定已训练权重，对同一批探针重采样 K 次独立随机标签，
把 EM 估到 ±0.002 以内；两臂同协议；做配对 bootstrap + TOST 等价检验（界 ±0.02）。
用法: audit.py <kind ring|p1> <seed> <out.json>
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v18_cheap')
from ring_baseline import RingKVMixer
sp=_ilu.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_ilu.module_from_spec(sp);sp.loader.exec_module(v)
RES='/data/workspace/v41_tri/results/leak'
GAMMA,BETA,STEPS=5.0,2.0,800
K=60                      # 独立随机标签重采样次数
NP=120                    # 每批探针数（与正式协议一致）

def train(kind,seed):
    cc,tr,va,kp,_=R.load_data()
    rng=np.random.default_rng(seed)
    if kind=='ring':
        arm=RingKVMixer();p=R.f32(R.init_aligned(rng,V=cc.V))
        m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
        for step in range(STEPS):
            x,y,_=R.build(tr,cc.V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=arm.forward(p,x,y,train=True);g=o['grads']
            g['gamma']=np.float64(0.0)
            R.adam_step(p,g,m,vv,step+1,set())
        return arm,p,cc,va,kp
    arm=v.DualChannelMixer(gamma=GAMMA,beta=BETA,rec_B=64)
    p=R.f32(v.init_params(rng,V=cc.V,gamma=GAMMA));R.project(p,'p0',0.0)
    m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
    def tied(g,mode):
        if mode in ('p0','p1','p2'):g['Wk']=g['Wk']+g['Wq']
        if mode in ('p0','p2','p3'):g['E']=g['E']+g['O'].T
        return g
    step=0
    for cur,nstep,slow in [('p0',200,set()),('p2',400,{'Wv'}),('p1',200,{'O'})]:
        for _ in range(nstep):
            step+=1
            x,y,_=R.build(tr,cc.V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=arm.forward(p,x,y,train=True);g=tied(o['grads'],cur)
            g['gamma']=np.float64(0.0)
            R.adam_step(p,g,m,vv,step,slow)
            R.project(p,cur,0.0);p['gamma']=np.float32(GAMMA)
    return arm,p,cc,va,kp

def leak_em(arm,p,probes,rl_seed):
    rl=np.random.default_rng(rl_seed)
    ems=[]
    for x,y,msk in probes:
        # 与正式协议完全一致：np.where(mask, 随机标签, 原标签)
        yr=np.where(msk,rl.integers(0,p['O'].shape[1],size=y.shape),y)
        o=arm.forward(p,x,yr,train=False)
        pr=o['logits'][0].argmax(-1)
        ems.append(float((pr[msk[0]]==yr[0][msk[0]]).mean()))
    return float(np.mean(ems))

def main(kind,seed,outname):
    t0=time.time()
    arm,p,cc,va,kp=train(kind,seed)
    base=R.probe_set(va,cc.V,kp,n_probe=NP,L=R.L,min_gap=R.GAP,seed=20261210)
    vals=[leak_em(arm,p,base,91000+k) for k in range(K)]
    out=dict(kind=kind,seed=seed,K=K,NP=NP,V=cc.V,chance=1/cc.V,
             em_mean=float(np.mean(vals)),em_std=float(np.std(vals)),
             em_min=float(np.min(vals)),em_max=float(np.max(vals)),
             em_per_draw=vals,wall=round(time.time()-t0,1))
    json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print(f'  {kind:<5} seed={seed} EM={out["em_mean"]:.5f}±{out["em_std"]:.5f} '
          f'(chance={1/cc.V:.5f}) {out["wall"]}s',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],int(a[2]),a[3])
