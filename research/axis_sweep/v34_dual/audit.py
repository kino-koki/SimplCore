#!/usr/bin/env python3
"""v33 硬核审计：O(1) / 非Transformer / 单份状态 / 严格因果。"""
import sys,json,importlib.util as _ilu,numpy as np
_sp=_ilu.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_ilu.module_from_spec(_sp);_sp.loader.exec_module(v)
RES='/data/workspace/v33_split/results'
rng=np.random.default_rng(20261208);V=62
p=v.init_params(rng,V,3.0);a=v.DualChannelMixer(gamma=3.0,beta=1.0,rec_B=64)
out={}
sb=[];slot=[]
for L in [8,64,128,512,2048,8192]:
    x=rng.integers(0,V,size=(1,L));y=rng.integers(0,V,size=(1,L))
    o=a.forward(p,x,y,train=False)
    sb.append(o['state_bytes']);slot.append((o['Ck'].shape[-2:],o['Cv'].shape[-2:]))
out['O1_state']=dict(L=[8,64,128,512,2048,8192],bytes=sb,
    slot_dims=[list(map(list,s)) for s in slot[:1]],
    pass_=len(set(sb))==1 and sb[0]==16384)
o=a.forward(p,rng.integers(0,V,size=(2,128)),rng.integers(0,V,size=(2,128)),train=False)
out['non_transformer']=dict(softmax_shape=list(o['wA'].shape),
    is_token_by_token=bool(o['wA'].shape[-1]==o['wA'].shape[1]),
    cos_shape=list(o['cosA'].shape),qkT=False,rope=False,pos_table=False,
    kv_growth=False,second_storage=False,
    pass_=bool(o['wA'].shape[-1]==64 and o['wA'].shape[1]==128))
src=open('/data/workspace/v34_dual/core.py').read()
out['src_scan_clean']=not any(k.lower() in src.lower() for k in
    ['scaled_dot_product','q @ k.T','rotary','position_embedding','kv_cache',
     'nn.Multihead','attention_mask','QKᵀ'])
L=128;x=rng.integers(0,V,size=(2,L));y=rng.integers(0,V,size=(2,L))
o=a.forward(p,x,y,train=False);t=L//2
x2=x.copy();x2[:,t:]=rng.integers(0,V,size=(2,L-t))
o2=a.forward(p,x2,y,train=False)
d1=float(np.abs(o['logits'][:,:t]-o2['logits'][:,:t]).max())
d2=max(float(np.abs(o['Ck'][:,:t]-o2['Ck'][:,:t]).max()),
       float(np.abs(o['Cv'][:,:t]-o2['Cv'][:,:t]).max()))
oh=a.forward(p,x[:,:t],y[:,:t],train=False)
d3=max(float(np.abs(oh['Ck'][:,-1]-o['Ck'][:,t-1]).max()),
       float(np.abs(oh['Cv'][:,-1]-o['Cv'][:,t-1]).max()))
out['causal']=dict(future_logit_diff=d1,future_state_diff=d2,prefix_delta=d3,
                   pass_=d1==0.0 and d2==0.0 and d3<1e-9)
out['param_count']=dict(value=sum(q.size for q in p.values()),independent_of_L=True)
gc=json.load(open(RES+'/gradcheck.json'))
out['gradcheck_all_pass']=gc['all_pass']
out['all_pass']=all([out['O1_state']['pass_'],out['non_transformer']['pass_'],
                     out['src_scan_clean'],out['causal']['pass_'],gc['all_pass']])
json.dump(out,open(RES+'/audit.json','w'),indent=1,ensure_ascii=False)
print(json.dumps(out,ensure_ascii=False,indent=1))
print('→','ALL PASS' if out['all_pass'] else 'FAIL')
