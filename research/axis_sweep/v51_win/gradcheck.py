#!/usr/bin/env python3
import sys,json,numpy as np
sys.path.insert(0,'/data/workspace/v51_win')
from core_v51 import WinBlock,init_params
out={}
for sk,ctx in [('dense',0.0),('3',0.0),('3',0.5),('4',0.5)]:
    rng=np.random.default_rng(11);V,L=62,16
    p=init_params(rng,V);arm=WinBlock(sk,ctx)
    b=2;x=rng.integers(0,V,(b,L));y=rng.integers(0,V,(b,L))
    g=arm.forward(p,x,y,train=True)['grads']
    ae=[]
    for k in ['E','Wk','Wv','Wq','O','W1','W2']:
        a=p[k];gg=g[k]
        for _ in range(6):
            sl=np.unravel_index(rng.integers(0,a.size),a.shape);eps=1e-6
            a[sl]+=eps;lp=arm.forward(p,x,y,train=False)['loss']
            a[sl]-=2*eps;lm=arm.forward(p,x,y,train=False)['loss']
            a[sl]+=eps
            ae.append(abs((lp-lm)/(2*eps)-gg[sl]))
    m=max(ae);out[f'{sk}_q{ctx}']=dict(max_abs=m,pass_=bool(m<1e-6))
    print(f'  stride={sk:<5} qctx={ctx}: max|num-ana|={m:.3e}',
          'PASS' if m<1e-6 else 'FAIL')
json.dump(out,open('/data/workspace/v51_win/results/gradcheck.json','w'),indent=1)
