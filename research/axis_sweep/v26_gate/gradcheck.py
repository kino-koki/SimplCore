#!/usr/bin/env python3
import sys,json,importlib.util as _ilu,numpy as np
_sp=_ilu.spec_from_file_location('_v26c','/data/workspace/v26_gate/core.py')
v=_ilu.module_from_spec(_sp);_sp.loader.exec_module(v)
RES='/data/workspace/v26_gate/results'
rng=np.random.default_rng(20261208);V=62;b=2;L=20
x=rng.integers(0,V,size=(b,L));y=rng.integers(0,V,size=(b,L))
probes=[('E',(3,0)),('E',(17,5)),('E',(0,31)),('Wk',(0,0)),('Wk',(7,31)),
        ('Wv',(1,3)),('Wq',(2,7)),('O',(0,9)),('O',(31,61))]
arms=[('none_c05','none',0.5,0.0),('wmax_c05','wmax',0.5,0.0),
      ('wmax_c10','wmax',1.0,0.0),('wmax_c08c03','wmax',0.8,0.3),
      ('wmax_c15','wmax',1.5,0.0),('wmax_c2only','wmax',0.0,0.5)]
res={}
print('=== v26 门控残差 gradcheck（float64）===')
for name,gm,c1,c2 in arms:
    a=v.DualViewMixer(lam=0.995,beta=0.0,gamma=3.0,write_B=False,
                      c_bigram=c1,c_trigram=c2,gate_mode=gm)
    p=v.init_params(rng,V,gamma=3.0)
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
    print(f'  {name:<14} {"PASS" if mx<1e-4 else "FAIL"}  {mx:.3e}')
res['all_pass']=all(q['pass_'] for q in res.values() if isinstance(q,dict))
json.dump(res,open(RES+'/gradcheck.json','w'),indent=1)
print('→','ALL PASS' if res['all_pass'] else 'FAIL')
