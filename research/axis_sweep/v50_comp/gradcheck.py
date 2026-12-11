#!/usr/bin/env python3
import sys,json,numpy as np
sys.path.insert(0,'/data/workspace/v50_comp')
from core_v50 import ContentBlock,init_params
rng=np.random.default_rng(11);V=62
p=init_params(rng,V);arm=ContentBlock()
b,L=2,16;x=rng.integers(0,V,(b,L));y=rng.integers(0,V,(b,L))
g=arm.forward(p,x,y,train=True)['grads']
detail={};ae=[]
for k in ['E','Wk','Wv','Wq','O','W1','W2']:
    a=p[k];gg=g[k];mx=0
    for _ in range(7):
        sl=np.unravel_index(rng.integers(0,a.size),a.shape);eps=1e-6
        a[sl]+=eps;lp=arm.forward(p,x,y,train=False)['loss']
        a[sl]-=2*eps;lm=arm.forward(p,x,y,train=False)['loss']
        a[sl]+=eps
        mx=max(mx,abs((lp-lm)/(2*eps)-gg[sl]))
    detail[k]=mx;ae.append(mx)
m=max(ae)
print('  gradcheck:',json.dumps({k:round(z,10) for k,z in detail.items()}))
print('  max|num-ana| =',f'{m:.3e}','PASS' if m<1e-6 else 'FAIL')
json.dump(dict(max_abs=m,detail=detail,pass_=bool(m<1e-6)),
          open('/data/workspace/v50_comp/results/gradcheck.json','w'),indent=1)
