#!/usr/bin/env python3
import sys,json,numpy as np
sys.path.insert(0,'/data/workspace/v64_gate')
from core_v64 import GateBlock,init_params,proj,gradfix
out={}
for ga,gt,be in [(0.1,0.0,2.0),(0.1,0.2,2.0),(0.1,0.5,2.0),(0.3,0.8,1.0)]:
    rng=np.random.default_rng(11);V,L=62,96
    p=init_params(rng,V);proj(p,'full')
    arm=GateBlock(gammaA=ga,gate=gt,beta=be)
    b=1;x=rng.integers(0,V,(b,L));y=rng.integers(0,V,(b,L))
    g=gradfix(arm.forward(p,x,y,train=True)['grads'],'full')
    ae=[]
    for k in ['E','Wk','Wv','Wq','Wo','O','W1','W2']:
        a=p[k];gg=g[k]
        for _ in range(7):
            sl=np.unravel_index(rng.integers(0,a.size),a.shape);eps=1e-6
            a[sl]+=eps;proj(p,'full');lp=arm.forward(p,x,y,train=False)['loss']
            a[sl]-=2*eps;proj(p,'full');lm=arm.forward(p,x,y,train=False)['loss']
            a[sl]+=eps;proj(p,'full')
            ae.append(abs((lp-lm)/(2*eps)-gg[sl]))
    m=max(ae);out[f'gA{ga}_gate{gt}_b{be}']=dict(max_abs=m,pass_=bool(m<1e-6))
    print(f'  γA={ga} gate={gt} β={be}: {m:.3e}','PASS' if m<1e-6 else 'FAIL')
json.dump(out,open('/data/workspace/v64_gate/results/gradcheck.json','w'),indent=1)
