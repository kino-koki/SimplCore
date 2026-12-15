

# Repo-relative axis root (hygiene).  Set SIMPLCORE_AXIS_ROOT to restore
# the original absolute sandbox root; default points at the in-repo copy.
import os as _sc_os
from pathlib import Path as _sc_Path
_AXIS_ROOT = _sc_os.environ.get('SIMPLCORE_AXIS_ROOT') or str(
    _sc_Path(__file__).resolve().parents[1])
#!/usr/bin/env python3
import sys,json,numpy as np
sys.path.insert(0,_AXIS_ROOT + '/selected')
from core import TempBlock,init_params
out={}
for ga,hf,pn in [(0.1,16,True),(1.0,16,True),(3.0,24,True),(0.3,16,False)]:
    rng=np.random.default_rng(11);V,L=62,96
    p=init_params(rng,V);arm=TempBlock(gammaA=ga,half=hf,prenorm=pn)
    b=1;x=rng.integers(0,V,(b,L));y=rng.integers(0,V,(b,L))
    g=arm.forward(p,x,y,train=True)['grads'];ae=[]
    for k in ['E','Wk','Wv','Wq','O','W1','W2']:
        a=p[k];gg=g[k]
        for _ in range(7):
            sl=np.unravel_index(rng.integers(0,a.size),a.shape);eps=1e-6
            a[sl]+=eps;lp=arm.forward(p,x,y,train=False)['loss']
            a[sl]-=2*eps;lm=arm.forward(p,x,y,train=False)['loss']
            a[sl]+=eps;ae.append(abs((lp-lm)/(2*eps)-gg[sl]))
    m=max(ae);out[f'gA{ga}_h{hf}_pn{pn}']=dict(max_abs=m,pass_=bool(m<1e-6))
    print(f'  γA={ga:<4} HALF={hf} prenorm={pn}: {m:.3e}','PASS' if m<1e-6 else 'FAIL')
json.dump(out,open(_AXIS_ROOT + '/selected/results/gradcheck.json','w'),indent=1)
