#!/usr/bin/env python3
import sys,numpy as np
sys.path.insert(0,'/data/workspace/v69_known')
from core_v69 import KnownBlock,init_params,proj,gradfix
rng=np.random.default_rng(11);V,L=62,96
p=init_params(rng,V,lam=-1.0);proj(p);arm=KnownBlock('gdn')
b=1;x=rng.integers(0,V,(b,L));y=rng.integers(0,V,(b,L))
g=gradfix(arm.forward(p,x,y,train=True)['grads'])
for k in ['E','Wq','Wk','Wv','Wo','O','W1','W2','lam']:
    a=np.atleast_1d(p[k]);gg=np.atleast_1d(g[k]);errs=[]
    for _ in range(12):
        sl=np.unravel_index(rng.integers(0,a.size),a.shape);eps=1e-6
        a[sl]+=eps;proj(p);lp=arm.forward(p,x,y,train=False)['loss']
        a[sl]-=2*eps;proj(p);lm=arm.forward(p,x,y,train=False)['loss']
        a[sl]+=eps;proj(p)
        num=(lp-lm)/(2*eps);errs.append((num,gg[sl],abs(num-gg[sl]),sl))
    m=max(errs,key=lambda z:z[2])
    print(f'  {k:<5} max|Δ|={m[2]:.3e}  num={m[0]:+.3e} ana={m[1]:+.3e} idx={m[3]}')
