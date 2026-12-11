#!/usr/bin/env python3
"""锐化版 attention 的数值梯度校验（两种模式都测）。"""
import sys,json,numpy as np
sys.path.insert(0,'/data/workspace/v48_attn')
from core_attn import FullAttentionMixer,init_params
out={}
for sharp in (False,True):
    rng=np.random.default_rng(11);V=62
    p=init_params(rng,V);arm=FullAttentionMixer(sharp=sharp)
    b,L=2,16;x=rng.integers(0,V,(b,L));y=rng.integers(0,V,(b,L))
    p['gamma']=np.float64(5.0)
    g=arm.forward(p,x,y,train=True)['grads']
    ae=[]
    for k in ['E','Wk','Wv','Wq','O']:
        a=p[k];gg=g[k]
        for _ in range(6):
            sl=np.unravel_index(rng.integers(0,a.size),a.shape);eps=1e-6
            a[sl]+=eps;lp=arm.forward(p,x,y,train=False)['loss']
            a[sl]-=2*eps;lm=arm.forward(p,x,y,train=False)['loss']
            a[sl]+=eps
            num=(lp-lm)/(2*eps)   # loss 是 bpc 口径，梯度是 nat 口径
            ae.append(abs(num-gg[sl]))
    mx=max(ae);out['sharp' if sharp else 'raw']=dict(max_abs=mx,pass_=bool(mx<1e-5))
    print(f'  {"锐化版" if sharp else "原始版"}: max|num-ana| = {mx:.3e}  '
          f'{"PASS" if mx<1e-5 else "FAIL"}')
json.dump(out,open('/data/workspace/v48_attn/results/gradcheck2.json','w'),indent=1)
