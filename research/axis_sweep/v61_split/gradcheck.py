#!/usr/bin/env python3
"""绑定态 gradcheck：每次数值扰动后重新 proj，模拟参数共享（正确口径）。
旧口径只扰 E 而不同步 O=E.T，故之前所有轮次都只在 free 态测反传。"""
import sys,json,numpy as np
sys.path.insert(0,'/data/workspace/v61_split')
from core_v61 import TempBlock,init_params,proj,gradfix
out={}
for ga,hf,ctx in [(0.1,16,0.0),(1.0,16,0.0),(0.1,24,0.5),(10.0,16,0.0)]:
    rng=np.random.default_rng(11);V,L=62,96
    p=init_params(rng,V);proj(p,'full')
    arm=TempBlock(gammaA=ga,qctx=ctx,half=hf)
    b=1;x=rng.integers(0,V,(b,L));y=rng.integers(0,V,(b,L))
    g=gradfix(arm.forward(p,x,y,train=True)['grads'],'full')
    ae=[]
    for k in ['E','Wk','Wv','Wq','O','W1','W2']:
        a=p[k];gg=g[k]
        for _ in range(7):
            sl=np.unravel_index(rng.integers(0,a.size),a.shape);eps=1e-6
            a[sl]+=eps;proj(p,'full')
            lp=arm.forward(p,x,y,train=False)['loss']
            a[sl]-=2*eps;proj(p,'full')
            lm=arm.forward(p,x,y,train=False)['loss']
            a[sl]+=eps;proj(p,'full')
            ae.append(abs((lp-lm)/(2*eps)-gg[sl]))
    m=max(ae);out[f'gA{ga}_h{hf}_q{ctx}']=dict(max_abs=m,pass_=bool(m<1e-6))
    print(f'  γA={ga:<5} HALF={hf} qctx={ctx}: {m:.3e}','PASS' if m<1e-6 else 'FAIL')
json.dump(out,open('/data/workspace/v61_split/results/gradcheck.json','w'),indent=1)
