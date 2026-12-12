#!/usr/bin/env python3
import sys,json,numpy as np
sys.path.insert(0,'/data/workspace/v72_fast')
from core_v72 import FastReadBlock,init_params,proj,gradfix
out={}
for al,qc in [(0.0,0.0),(0.3,0.0),(1.0,0.0),(1.0,0.7),(2.0,1.0),(0.5,0.3)]:
    rng=np.random.default_rng(11);V,L=62,96
    p=init_params(rng,V,gammaB=10.0);proj(p,'full')
    arm=FastReadBlock(gammaA=0.1,qctx=qc,beta=2.0,alpha=al,fmode='Agate',fgate=0.5)
    b=1;x=rng.integers(0,V,(b,L));y=rng.integers(0,V,(b,L))
    g=gradfix(arm.forward(p,x,y,train=True)['grads'],'full')
    ae=[]
    for k in ['E','Wq','Wk','Wv','O','W1','W2','gamma']:
        gg=g['Wk'] if k=='Wq' else g[k];eps=1e-6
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
    m=max(ae);key=f'a{al}_q{qc}_Agate';out[key]=dict(max_abs=m,pass_=bool(m<1e-6))
    print(f'  {key:<16} {m:.3e}','PASS' if m<1e-6 else 'FAIL')
p=init_params(np.random.default_rng(0),62,gammaB=10.0);proj(p,'full')
arm=FastReadBlock(gammaA=0.1,fmode='A',alpha=1.0)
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
json.dump(out,open('/data/workspace/v72_fast/results/gradcheck.json','w'),indent=1)
