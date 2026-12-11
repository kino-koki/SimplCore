#!/usr/bin/env python3
import sys,json,numpy as np
sys.path.insert(0,'/data/workspace/v58_ablate')
from core_ab import FullTransformer,init_params
out={}
for flags in [dict(),dict(use_wo=False),dict(use_ffn=False),dict(use_norm=False),dict(window=64)]:
    rng=np.random.default_rng(11);V,L=62,16
    p=init_params(rng,V,L=L,pos_mode='rope');arm=FullTransformer(pos_mode='rope',**flags)
    b=2;x=rng.integers(0,V,(b,L));y=rng.integers(0,V,(b,L))
    g=arm.forward(p,x,y,train=True)['grads'];ae=[]
    for k in ['E','Wq','Wk','Wv','Wo','W1','W2','O']:
        a=p[k];gg=g[k]
        for _ in range(6):
            sl=np.unravel_index(rng.integers(0,a.size),a.shape);eps=1e-6
            a[sl]+=eps;lp=arm.forward(p,x,y,train=False)['loss']
            a[sl]-=2*eps;lm=arm.forward(p,x,y,train=False)['loss']
            a[sl]+=eps;ae.append(abs((lp-lm)/(2*eps)-gg[sl]))
    m=max(ae);out[str(flags)]=dict(max_abs=m,pass_=bool(m<1e-6))
    print(f'  {str(flags):<30} {m:.3e}','PASS' if m<1e-6 else 'FAIL')
json.dump(out,open('/data/workspace/v58_ablate/results/gradcheck.json','w'),indent=1)
