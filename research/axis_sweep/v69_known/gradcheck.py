#!/usr/bin/env python3
"""绑定态 gradcheck：扰动后重新 proj 模拟 O=E.T 参数共享。"""
import sys,json,numpy as np
sys.path.insert(0,'/data/workspace/v69_known')
from core_v69 import KnownBlock,init_params,proj,gradfix
out={}
for kind,lam in [('rwkv',-1.0),('gdn',-1.0),('mamba2',-0.5),('gdn',-2.0)]:
    rng=np.random.default_rng(11);V,L=62,96
    p=init_params(rng,V,lam=lam);proj(p)
    arm=KnownBlock(kind)
    b=1;x=rng.integers(0,V,(b,L));y=rng.integers(0,V,(b,L))
    g=gradfix(arm.forward(p,x,y,train=True)['grads'])
    ae=[]
    for k in ['E','Wq','Wk','Wv','Wo','O','W1','W2','lam']:
        gg=g[k]
        for _ in range(7):
            eps=1e-6
            if k=='lam':
                old=float(p['lam'])
                p['lam']=np.float64(old+eps);proj(p);lp=arm.forward(p,x,y,train=False)['loss']
                p['lam']=np.float64(old-eps);proj(p);lm=arm.forward(p,x,y,train=False)['loss']
                p['lam']=np.float64(old);proj(p)
                ae.append(abs((lp-lm)/(2*eps)-float(gg)))
            else:
                a=p[k];sl=np.unravel_index(rng.integers(0,a.size),a.shape)
                a[sl]+=eps;proj(p);lp=arm.forward(p,x,y,train=False)['loss']
                a[sl]-=2*eps;proj(p);lm=arm.forward(p,x,y,train=False)['loss']
                a[sl]+=eps;proj(p)
                ae.append(abs((lp-lm)/(2*eps)-gg[sl]))
    m=max(ae);out[f'{kind}_lam{lam}']=dict(max_abs=m,pass_=bool(m<1e-6))
    print(f'  {kind:<8} lam={lam:<5}: {m:.3e}','PASS' if m<1e-6 else 'FAIL')
json.dump(out,open('/data/workspace/v69_known/results/gradcheck.json','w'),indent=1)
