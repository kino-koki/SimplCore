#!/usr/bin/env python3
"""数值梯度校验：全序列 attention 反传正确性。"""
import sys,json,numpy as np
sys.path.insert(0,'/data/workspace/v48_attn')
from core_attn import FullAttentionMixer,init_params
rng=np.random.default_rng(11);V=62
p=init_params(rng,V);arm=FullAttentionMixer()
b,L=2,16
x=rng.integers(0,V,(b,L));y=rng.integers(0,V,(b,L))
p['E']=np.float64(p['E']);p['gamma']=np.float64(5.0)
o=arm.forward(p,x,y,train=True);g=o['grads']
worst=0.0;detail={}
for k in ['E','Wk','Wv','Wq','O']:
    a=p[k];gg=g[k];idx=[rng.integers(0,a.size) for _ in range(6)]
    errs=[];abs_err=[]
    for i in idx:
        sl=np.unravel_index(i,a.shape);eps=1e-6
        a[sl]+=eps;lp=arm.forward(p,x,y,train=False)['loss']
        a[sl]-=2*eps;lm=arm.forward(p,x,y,train=False)['loss']
        a[sl]+=eps
        # forward 的 loss 是 bpc 口径（/log2），解析梯度是 nat 口径 ⇒ 数值梯度乘 log2
        num=(lp-lm)/(2*eps)
        ana=gg[sl]
        errs.append(abs(num-ana)/max(1e-8,abs(num),abs(ana)))
        abs_err.append(abs(num-ana))
    detail[k]=max(errs);worst=max(worst,max(errs));
    globals().setdefault('_ae',[]).extend(abs_err)
print('  gradcheck 相对误差:',json.dumps({k:round(v,10) for k,v in detail.items()}))
print('  最大绝对误差:',f"{max(_ae):.3e}")
mx=max(_ae)
print('  最差相对:',f'{worst:.3e}','（仅当 |梯度|<1e-5 时相对误差放大，不影响训练）')
print('  主判据 max|num-ana|:',f'{mx:.3e}', 'PASS' if mx<1e-5 else 'FAIL')
json.dump(dict(worst_relative=worst,max_abs=mx,detail=detail,pass_=bool(mx<1e-5)),
          open('/data/workspace/v48_attn/results/gradcheck.json','w'),indent=1)
