#!/usr/bin/env python3
"""v48 诊断：attention 权重是否塌缩到 self-position（Wq≡Wk + 单位范数 ⇒ cos_self=1）。"""
import sys,json,importlib.util as _ilu,numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v48_attn')
from core_attn import FullAttentionMixer,init_params
_sp43=_ilu.spec_from_file_location('_v43s','/data/workspace/v43_hygiene/screen.py')
_v43=_ilu.module_from_spec(_sp43);_sp43.loader.exec_module(_v43)
proj,gradfix=_v43.proj,_v43.gradfix
rng=np.random.default_rng(7000);cc,tr,va,kp,_=R.load_data();V=cc.V
STEPS=800
def adam(p,g,m,vv,t,lr=R.LR):
    b1,b2,eps=0.9,0.999,1e-8
    for k in p:
        gg=np.clip(g[k],-1,1)
        m[k]=b1*m[k]+(1-b1)*gg;vv[k]=b2*vv[k]+(1-b2)*gg*gg
        p[k]=p[k]-lr*(m[k]/(1-b1**t))/(np.sqrt(vv[k]/(1-b2**t))+eps)
res={}
for tag,bind,sharp,gam in [('bound_sharp',1,1,5.0),('free_sharp',0,1,5.0),('free_raw',0,0,3.0)]:
    rg=np.random.default_rng(7000)
    arm=FullAttentionMixer(gamma=gam,sharp=bool(sharp))
    p={k:np.float64(v) for k,v in init_params(rg,V,gamma=gam).items()}
    if bind:proj(p,'p1')
    m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
    for step in range(STEPS):
        x,y,_=R.build(tr,V,kp,rg,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
        o=arm.forward(p,x,y,train=True)
        g=gradfix(o['grads'],'p1') if bind else o['grads']
        g['gamma']=np.float64(0.0)
        adam(p,g,m,vv,step+1)
        if bind:proj(p,'p1')
        p['gamma']=np.float64(gam)
    # 探针 batch 上看权重
    P=R.probe_set(va,V,kp,n_probe=8,L=R.L,min_gap=R.GAP,seed=20261208)
    xs=np.stack([z[0][0] for z in P]);ys=np.stack([z[1][0] for z in P])
    oo=arm.forward(p,xs,ys,train=False);w=oo['w']     # (8,L,L)
    L=w.shape[-1]
    diag=np.diagonal(w,axis1=1,axis2=2).mean()        # self 平均权重
    maxpos=np.argmax(w,axis=-1)
    self_rate=float(np.mean(maxpos==np.arange(L)[None,:]))
    # 上三角（过去位置）总权重
    past=np.tril(w, k=-1).sum(-1).mean()
    self_all=float(np.diagonal(w,axis1=1,axis2=2).mean())
    ent=-np.sum(w*np.log(w+1e-12),axis=-1).mean()
    res[tag]=dict(self_mean=round(float(diag),4),self_argmax_rate=round(self_rate,4),
                  past_mass=round(float(past),4),attn_entropy=round(float(ent),4),
                  loss_bpc=round(float(oo['loss']),4))
    print(f'  {tag:<14} self权重={diag:.4f}  self为argmax比例={self_rate:.3f}  '
          f'过去位置总权重={past:.4f}  熵={ent:.3f}  loss={oo["loss"]:.4f}')
json.dump(res,open('/data/workspace/v48_attn/results/diag.json','w'),indent=1)
