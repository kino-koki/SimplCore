#!/usr/bin/env python3
import sys,json,numpy as np
sys.path.insert(0,'/data/workspace/v65_fair')
from core_v65 import FairTF,init_params,proj,gradfix
out={}
for gam,bd in [(0.1,'free'),(0.1,'full'),(0.3,'free'),(1.0,'free')]:
    rng=np.random.default_rng(11);V,L=62,96
    p=init_params(rng,V,gamma=gam);proj(p,bd)
    arm=FairTF()
    b=1;x=rng.integers(0,V,(b,L));y=rng.integers(0,V,(b,L))
    g=gradfix(arm.forward(p,x,y,train=True)['grads'],bd)
    ae=[]
    for k in ['E','Wq','Wk','Wv','Wo','O','W1','W2']:
        a=p[k];gg=g[k]
        for _ in range(7):
            sl=np.unravel_index(rng.integers(0,a.size),a.shape);eps=1e-6
            a[sl]+=eps;proj(p,bd);lp=arm.forward(p,x,y,train=False)['loss']
            a[sl]-=2*eps;proj(p,bd);lm=arm.forward(p,x,y,train=False)['loss']
            a[sl]+=eps;proj(p,bd)
            ae.append(abs((lp-lm)/(2*eps)-gg[sl]))
    m=max(ae);out[f'g{gam}_{bd}']=dict(max_abs=m,pass_=bool(m<1e-6))
    print(f'  γ={gam} bind={bd}: {m:.3e}','PASS' if m<1e-6 else 'FAIL')
json.dump(out,open('/data/workspace/v65_fair/results/gradcheck.json','w'),indent=1)
