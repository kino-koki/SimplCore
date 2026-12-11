#!/usr/bin/env python3
"""v49 完整 Transformer 数值梯度校验（table / rope 两版）。"""
import sys,json,numpy as np
sys.path.insert(0,'/data/workspace/v49_tf')
from core_tf import FullTransformer,init_params
out={}
for pm in ('table','rope'):
    rng=np.random.default_rng(11);V,L=62,16
    p=init_params(rng,V,L=L,pos_mode=pm)
    arm=FullTransformer(pos_mode=pm)
    b=2;x=rng.integers(0,V,(b,L));y=rng.integers(0,V,(b,L))
    # 用 L=16 的 P 切片（init 给的 L=16）
    g=arm.forward(p,x,y,train=True)['grads']
    ae=[];detail={}
    for k in ['E','P','Wq','Wk','Wv','Wo','W1','W2','O']:
        if k not in p:continue
        a=p[k];gg=g[k];mx=0
        for _ in range(7):
            sl=np.unravel_index(rng.integers(0,a.size),a.shape);eps=1e-6
            a[sl]+=eps;lp=arm.forward(p,x,y,train=False)['loss']
            a[sl]-=2*eps;lm=arm.forward(p,x,y,train=False)['loss']
            a[sl]+=eps
            mx=max(mx,abs((lp-lm)/(2*eps)-gg[sl]))
        detail[k]=mx;ae.append(mx)
    m=max(ae);out[pm]=dict(max_abs=m,detail=detail,pass_=bool(m<1e-6))
    print(f'  {pm:<7} max|num-ana| = {m:.3e}  ',json.dumps({k:round(v,10) for k,v in detail.items()}),
          'PASS' if m<1e-6 else 'FAIL')
json.dump(out,open('/data/workspace/v49_tf/results/gradcheck.json','w'),indent=1)
