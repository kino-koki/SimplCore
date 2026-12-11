#!/usr/bin/env python3
import sys,json,numpy as np
sys.path.insert(0,'/data/workspace/v57_avg')
from core_v57 import TempBlock,init_params
out={}
for ga,al in [(0.1,1.0),(1.0,1.0),(1.0,0.3),(10.0,2.0)]:
    rng=np.random.default_rng(11);V,L=62,96
    p=init_params(rng,V);arm=TempBlock(gammaA=ga,alpha=al)
    b=1;x=rng.integers(0,V,(b,L));y=rng.integers(0,V,(b,L))
    g=arm.forward(p,x,y,train=True)['grads'];ae=[]
    for k in ['E','Wk','Wv','Wq','O','W1','W2']:
        a=p[k];gg=g[k]
        for _ in range(7):
            sl=np.unravel_index(rng.integers(0,a.size),a.shape);eps=1e-6
            a[sl]+=eps;lp=arm.forward(p,x,y,train=False)['loss']
            a[sl]-=2*eps;lm=arm.forward(p,x,y,train=False)['loss']
            a[sl]+=eps;ae.append(abs((lp-lm)/(2*eps)-gg[sl]))
    m=max(ae);out[f'gA{ga}_a{al}']=dict(max_abs=m,pass_=bool(m<1e-6))
    print(f'  γA={ga:<5} α={al}: {m:.3e}','PASS' if m<1e-6 else 'FAIL')
json.dump(out,open('/data/workspace/v57_avg/results/gradcheck.json','w'),indent=1)
