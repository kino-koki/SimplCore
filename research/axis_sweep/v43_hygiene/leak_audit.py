#!/usr/bin/env python3
"""v43 泄漏轴大样本复核：用 v43 自身训练权重（非 v41 代用），K=60 独立标签重采样。"""
import sys,json,time,numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v43_hygiene')
from formal import train,full_bpc
RES='/data/workspace/v43_hygiene/results/leak'
K,NP=60,120

def main(seed=7000):
    cc,tr,va,kp,_=R.load_data()
    t0=time.time();arm,p,rel,first,last=train(seed,cc,tr,va,kp)
    base=R.probe_set(va,cc.V,kp,n_probe=NP,L=R.L,min_gap=R.GAP,seed=20261210)
    vals=[]
    for k in range(K):
        rl=np.random.default_rng(91000+k);ems=[]
        for x,y,msk in base:
            yr=np.where(msk,rl.integers(0,cc.V,size=y.shape),y)
            o=arm.forward(p,x,yr,train=False)
            pr=o['logits'][0].argmax(-1)
            ems.append(float((pr[msk[0]]==yr[0][msk[0]]).mean()))
        vals.append(float(np.mean(ems)))
    out=dict(kind='v43_hygiene',seed=seed,K=K,NP=NP,V=cc.V,chance=1/cc.V,
             em_mean=float(np.mean(vals)),em_std=float(np.std(vals)),
             em_per_draw=vals,wall=round(time.time()-t0,1))
    json.dump(out,open(RES+'/leak_v43.json','w'),indent=1,ensure_ascii=False)
    print(f'  v43 leak EM={out["em_mean"]:.5f}±{out["em_std"]:.5f} '
          f'(chance={1/cc.V:.5f}) {out["wall"]}s',flush=True)
if __name__=='__main__':main()
