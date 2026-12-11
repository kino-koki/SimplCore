#!/usr/bin/env python3
import sys,json,importlib.util as _ilu,numpy as np
_sp=_ilu.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_ilu.module_from_spec(_sp);_sp.loader.exec_module(v)
RES='/data/workspace/v34_dual/results'
rng=np.random.default_rng(20261208);V=62;b=2;L=20
x=rng.integers(0,V,size=(b,L));y=rng.integers(0,V,size=(b,L))
probes=[('E',(3,0)),('E',(17,5)),('E',(0,31)),('Wk',(0,0)),('Wk',(7,31)),
        ('Wv',(1,3)),('Wv',(5,31)),('Wq',(2,7)),('Wq',(9,31)),
        ('O',(0,9)),('O',(31,61))]
arms=[('rb64_b1',64,1.0),('rb48_b1',48,1.0),('rb32_b1',32,1.0),
      ('rb64_b05',64,0.5),('rb64_b2',64,2.0)]
res={};print('=== v34 gradcheck（float64）===')
for name,rb,beta in arms:
    a=v.DualChannelMixer(gamma=3.0,beta=beta,rec_B=rb)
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
    print(f'  {name:<12} {"PASS" if mx<1e-4 else "FAIL"}  {mx:.3e}')
res['all_pass']=all(q['pass_'] for q in res.values() if isinstance(q,dict))
json.dump(res,open(RES+'/gradcheck.json','w'),indent=1)
print('→','ALL PASS' if res['all_pass'] else 'FAIL')
