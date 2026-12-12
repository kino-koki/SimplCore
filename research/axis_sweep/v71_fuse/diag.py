#!/usr/bin/env python3
import sys,numpy as np
sys.path.insert(0,'/data/workspace/v71_fuse')
from core_v71 import FusedBlock,init_params,proj,gradfix
rng=np.random.default_rng(11);V,L=62,96
p=init_params(rng,V,gammaB=10.0);proj(p,'full')
arm=FusedBlock(gammaA=0.1,qctx=0.0,beta=2.0,lam=0.9)
b=1;x=rng.integers(0,V,(b,L));y=rng.integers(0,V,(b,L))
g=gradfix(arm.forward(p,x,y,train=True)['grads'],'full')
for k in ['E','Wq','Wk','Wv','O','W1','W2','gamma']:
    a=p[k];gg=g[k];a=np.atleast_1d(a);gg=np.atleast_1d(gg);errs=[]
    for _ in range(10):
        sl=np.unravel_index(rng.integers(0,a.size),a.shape);eps=1e-6
        a[sl]+=eps;proj(p,'full');lp=arm.forward(p,x,y,train=False)['loss']
        a[sl]-=2*eps;proj(p,'full');lm=arm.forward(p,x,y,train=False)['loss']
        a[sl]+=eps;proj(p,'full')
        num=(lp-lm)/(2*eps);errs.append((num,gg[sl],abs(num-gg[sl])))
    m=max(errs,key=lambda z:z[2])
    print(f'  {k:<6} maxΔ={m[2]:.3e} num={m[0]:+.4e} ana={m[1]:+.4e}')
