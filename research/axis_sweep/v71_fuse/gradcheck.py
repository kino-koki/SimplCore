#!/usr/bin/env python3
import sys,json,numpy as np
sys.path.insert(0,'/data/workspace/v71_fuse')
from core_v71 import FusedBlock,init_params,proj,gradfix
out={}
for lam,qc,be in [(0.9,0.0,2.0),(0.5,0.3,2.0),(0.99,0.5,1.0),(0.8,0.0,2.0)]:
    rng=np.random.default_rng(11);V,L=62,96
    p=init_params(rng,V,gammaB=10.0);proj(p,'full')
    arm=FusedBlock(gammaA=0.1,qctx=qc,beta=be,lam=lam)
    b=1;x=rng.integers(0,V,(b,L));y=rng.integers(0,V,(b,L))
    g=gradfix(arm.forward(p,x,y,train=True)['grads'],'full')
    ae=[]
    for k in ['E','Wq','Wk','Wv','O','W1','W2','gamma']:
        # 绑定态口径：Wq=Wk 共享同一数组，扰动 Wq 即扰动 Wk，梯度经 gradfix 合并到 g['Wk']
        gg=g['Wk'] if k=='Wq' else g[k]
        eps=1e-6
        if k=='gamma':
            old=float(p['gamma'])
            p['gamma']=np.float64(old+eps);proj(p,'full');lp=arm.forward(p,x,y,train=False)['loss']
            p['gamma']=np.float64(old-eps);proj(p,'full');lm=arm.forward(p,x,y,train=False)['loss']
            p['gamma']=np.float64(old);proj(p,'full')
            ae.append(abs((lp-lm)/(2*eps)-float(gg)))
        else:
            a=p[k]
            for _ in range(7):
                sl=np.unravel_index(rng.integers(0,a.size),a.shape)
                a[sl]+=eps;proj(p,'full');lp=arm.forward(p,x,y,train=False)['loss']
                a[sl]-=2*eps;proj(p,'full');lm=arm.forward(p,x,y,train=False)['loss']
                a[sl]+=eps;proj(p,'full')
                ae.append(abs((lp-lm)/(2*eps)-gg[sl]))
    m=max(ae);key=f'lam{lam}_q{qc}_b{be}';out[key]=dict(max_abs=m,pass_=bool(m<1e-6))
    print(f'  {key:<24} {m:.3e}','PASS' if m<1e-6 else 'FAIL')
# 严格因果 / 前缀可加 / 预算
p=init_params(np.random.default_rng(0),62,gammaB=10.0);proj(p,'full')
arm=FusedBlock(lam=0.9)
rng=np.random.default_rng(3);x=rng.integers(0,62,(1,128));y=rng.integers(0,62,(1,128))
lg=arm.forward(p,x,y,train=False)['logits']
x2=x.copy();x2[0,-20:]=rng.integers(0,62,20)
lg2=arm.forward(p,x2,y,train=False)['logits']
lp=arm.forward(p,x[:,:64],y[:,:64],train=False)['logits']
out['_budget']=dict(param_count=sum(q.size for q in p.values()),
    state_bytes=arm.state_bytes,causal_delta=float(np.abs(lg[:,:-20]-lg2[:,:-20]).max()),
    prefix_delta=float(np.abs(lg[:,:64]-lp).max()))
print('\n  参数',out['_budget']['param_count'],'状态',out['_budget']['state_bytes'],'B')
print('  尾块打乱 Δ',out['_budget']['causal_delta'],' 前缀 Δ',out['_budget']['prefix_delta'])
json.dump(out,open('/data/workspace/v71_fuse/results/gradcheck.json','w'),indent=1)
