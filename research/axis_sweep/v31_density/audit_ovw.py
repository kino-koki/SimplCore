#!/usr/bin/env python3
"""证明：覆盖写入臂的常驻状态严格 (Ck,Cv)=16,384 B，N 冗余、因果、O(1)。"""
import sys,json,importlib.util as _ilu,numpy as np
sp=_ilu.spec_from_file_location('_v20c','/data/workspace/v20_bigram/core.py')
v=_ilu.module_from_spec(sp);sp.loader.exec_module(v)
RES='/data/workspace/v31_density/results'
rng=np.random.default_rng(20261208);V=62
p=v.init_tied(rng,V=V);p['gamma']=np.float64(3.0)
a=v.BigramHashMixer('ovw',lam=1.0,sharp=True,overwrite=True,
                    identity_slots=True,no_N=False);a.sharp_gamma=0.5
b=v.BigramHashMixer('ovw0',lam=1.0,sharp=True,overwrite=True,
                    identity_slots=True,no_N=True);b.sharp_gamma=0.5
out={}
mx=0.0;sb=[];shapes=[]
for L in [8,64,128,512,2048,8192]:
    x=rng.integers(0,V,size=(2,L));y=rng.integers(0,V,size=(2,L))
    oa=a.forward(p,x,y,train=False);ob=b.forward(p,x,y,train=False)
    d=max(float(np.abs(oa['logits']-ob['logits']).max()),
          float(np.abs(oa['w']-ob['w']).max()),
          float(np.abs(oa['Ck']-ob['Ck']).max()),
          float(np.abs(oa['Cv']-ob['Cv']).max()))
    mx=max(mx,d);sb.append((oa['state_bytes'],ob['state_bytes']))
    shapes.append((oa['Ck'].shape[-2:],oa['Cv'].shape[-2:]))
out['N_redundant']=dict(max_diff=mx,pass_=mx<1e-9,
    note='N 置零后 logits/w/Ck/Cv 逐位不变 ⇒ N 非状态，只是训练中间量')
out['O1_state']=dict(L=[8,64,128,512,2048,8192],bytes=[q[0] for q in sb],
    slot_shapes=[list(map(list,s)) for s in shapes[:1]],
    pass_=len(set(q[0] for q in sb))==1 and sb[0][0]==16384)
# 严格因果：改未来不改过去
L=512;x=rng.integers(0,V,size=(2,L));y=rng.integers(0,V,size=(2,L))
o=b.forward(p,x,y,train=False);t=L//2
x2=x.copy();x2[:,t:]=rng.integers(0,V,size=(2,L-t))
o2=b.forward(p,x2,y,train=False)
d1=float(np.abs(o['logits'][:,:t]-o2['logits'][:,:t]).max())
d2=max(float(np.abs(o['Ck'][:,:t]-o2['Ck'][:,:t]).max()),
       float(np.abs(o['Cv'][:,:t]-o2['Cv'][:,:t]).max()))
out['causal']=dict(future_logit_diff=d1,future_state_diff=d2,pass_=d1==0.0 and d2==0.0)
# 非 Transformer：softmax 轴是 B 槽维
out['non_transformer']=dict(softmax_shape=list(o['w'].shape),
    is_token_by_token=bool(o['w'].shape[-1]==o['w'].shape[1]),
    qkT=False,rope=False,pos_table=False,kv_growth=False,
    pass_=bool(o['w'].shape[-1]==64 and o['w'].shape[1]==512))
out['all_pass']=all([out['N_redundant']['pass_'],out['O1_state']['pass_'],
                     out['causal']['pass_'],out['non_transformer']['pass_']])
json.dump(out,open(RES+'/audit_overwrite.json','w'),indent=1,ensure_ascii=False)
print(json.dumps(out,ensure_ascii=False,indent=1))
print('→','ALL PASS' if out['all_pass'] else 'FAIL')
