#!/usr/bin/env python3
import sys,json,numpy as np
sys.path.insert(0,'/data/workspace/v60_deep')
from core_v60 import DeepBlock,init_params
out={}
for ga,pn in [(0.1,True),(1.0,True),(10.0,False)]:
    rng=np.random.default_rng(11);V,L=62,96
    p=init_params(rng,V);arm=DeepBlock(gammaA=ga,prenorm=pn)
    b=1;x=rng.integers(0,V,(b,L));y=rng.integers(0,V,(b,L))
    g=arm.forward(p,x,y,train=True)['grads'];ae=[]
    for k in p:
        if k=='gamma':continue
        a=p[k];gg=g[k]
        for _ in range(5):
            sl=np.unravel_index(rng.integers(0,a.size),a.shape);eps=1e-6
            a[sl]+=eps;lp=arm.forward(p,x,y,train=False)['loss']
            a[sl]-=2*eps;lm=arm.forward(p,x,y,train=False)['loss']
            a[sl]+=eps;ae.append(abs((lp-lm)/(2*eps)-gg[sl]))
    m=max(ae);out[f'gA{ga}_pn{pn}']=dict(max_abs=m,pass_=bool(m<1e-6))
    print(f'  γA={ga:<5} prenorm={pn}: {m:.3e}','PASS' if m<1e-6 else 'FAIL')
json.dump(out,open('/data/workspace/v60_deep/results/gradcheck.json','w'),indent=1)
