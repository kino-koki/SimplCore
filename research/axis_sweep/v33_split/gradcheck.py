#!/usr/bin/env python3
import sys,json,importlib.util as _ilu,numpy as np
_sp=_ilu.spec_from_file_location('_v33c','/data/workspace/v33_split/core.py')
v=_ilu.module_from_spec(_sp);_sp.loader.exec_module(v)
RES='/data/workspace/v33_split/results'
rng=np.random.default_rng(20261208);V=62;b=2;L=20
x=rng.integers(0,V,size=(b,L));y=rng.integers(0,V,size=(b,L))
probes=[('E',(3,0)),('E',(17,5)),('E',(0,31)),('Wk',(0,0)),('Wk',(7,31)),
        ('Wv',(1,3)),('Wv',(5,31)),('Wq',(2,7)),('Wq',(9,31)),
        ('O',(0,9)),('O',(31,61))]
arms=[('BL16',16),('BL24',24),('BL32',32),('BL40',40),('BL48',48)]
res={};print('=== v33 槽分组 gradcheck（float64）===')
for name,bl in arms:
    a=v.SplitRouterMixer(B_L=bl,gamma=3.0)
    p=v.init_params(rng,V,3.0)
    g=a.forward(p,x,y,train=True)['grads']
    def loss(pp):return a.forward(pp,x,y,train=False)['loss']
    eps=1e-6;errs=[]
    for k,ix in probes:
        a0=float(p[k][ix]);p[k][ix]=a0+eps;lp=loss(p);p[k][ix]=a0-eps;lm=loss(p);p[k][ix]=a0
        errs.append(abs((lp-lm)/(2*eps)-float(g[k][ix])))
    g0=float(p['gamma']);p['gamma']=np.float64(g0+eps);lp=loss(p)
    p['gamma']=np.float64(g0-eps);lm=loss(p);p['gamma']=np.float64(g0)
    errs.append(abs((lp-lm)/(2*eps)-float(g['gamma'])))
    mx=max(errs);res[name]=dict(max_abs_err=mx,pass_=mx<1e-4)
    print(f'  {name:<8} {"PASS" if mx<1e-4 else "FAIL"}  {mx:.3e}')
res['all_pass']=all(q['pass_'] for q in res.values() if isinstance(q,dict))
json.dump(res,open(RES+'/gradcheck.json','w'),indent=1)
print('→','ALL PASS' if res['all_pass'] else 'FAIL')
