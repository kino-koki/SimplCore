#!/usr/bin/env python3
"""v48 · 与内容臂**完全同构参数**的全序列 causal softmax attention 基线。

参数张量逐位相同：E(V,32) / Wk(32,64) / Wv(32,64) / Wq(32,64) / O(32,V)。
唯一差异 = 聚合规则：
  内容臂   : softmax 只对 B=64 个定容槽  (b,L,B)  → 常驻状态 O(1)
  attention: softmax 对全 L 个位置      (b,L,L)  → KV 随 L 增长

两臂施加**同一份 proj(p1) 绑定**（Wq≡Wk / Wv[:,:32]≡I）、
同一 gradfix、同一 plain Adam、同一探针、同一 full_bpc。
⇒ 这是「唯一差异 = mixer」的最严格 attention 对照，不是 ring-KV 代理。
"""
import numpy as np
DK=DV=32

def _sharp(a,eps=1e-8):
    n=np.sqrt((a*a).sum(-1,keepdims=True))+eps
    return a/n,1.0/n

class FullAttentionMixer:
    def __init__(self,gamma=5.0,sharp=False):
        self.gamma0=float(gamma);self.sharp=bool(sharp)
    @property
    def state_bytes(self):
        # 全序列 KV：与 L 线性，返回 None 表示非 O(1)
        return None

    def forward(self,p,x,y,train=True):
        b,L=x.shape
        E,Wk,Wv,Wq,O=p['E'],p['Wk'],p['Wv'],p['Wq'],p['O']
        X=E[x]                                   # (b,L,32)
        kf=X@Wk;vf=X@Wv;qf=X@Wq                 # (b,L,64)
        k=kf[:,:,:DK];v=vf[:,:,:DV];q=qf[:,:,:DK]
        if self.sharp:
            # 与内容臂完全同口径：q/k 单位范数锐化，γ·cos 量级 O(1)
            qn,rinvq=_sharp(q);kn,rinvk=_sharp(k)
            g=float(p['gamma'])
            s=g*np.einsum('bld,bmd->blm',qn,kn)  # (b,L,L)
        else:
            qn,kn,rinvq,rinvk=q,k,None,None
            g=float(p['gamma'])/np.sqrt(DK)
            s=g*np.einsum('bld,bmd->blm',q,k)    # (b,L,L)
        # 严格因果：位置 l 只能看 m<=l
        cm=np.triu(np.ones((L,L),bool),1)
        s=np.where(cm[None,:,:],-1e9,s)
        z=s-s.max(-1,keepdims=True);e=np.exp(z);w=e/e.sum(-1,keepdims=True)
        o=np.einsum('blm,bmd->bld',w,v)          # (b,L,32)
        logits=o@O
        loss,prob=_ce(logits,y)
        if not train:
            return dict(loss=loss,logits=logits,w=w,o=o,
                        state_bytes=None)
        rows=np.arange(b)[:,None];cols=np.arange(L)[None,:]
        dl=prob.copy();dl[rows,cols,y]-=1.0;dl/=(b*L)
        gr={kk:np.zeros_like(vv) for kk,vv in p.items()}
        gr['O']=np.einsum('bld,blV->dV',o,dl)
        do=dl@O.T                                  # (b,L,32)
        dw=np.einsum('bld,bmd->blm',do,v)          # (b,L,L)
        dv=np.einsum('blm,bld->bmd',w,do)          # (b,L,32)
        ds=w*(dw-(dw*w).sum(-1,keepdims=True))
        ds=np.where(cm[None,:,:],0.0,ds)
        if self.sharp:
            dqn=np.einsum('blm,bmd->bld',ds,kn)*g
            dkn=np.einsum('blm,bld->bmd',ds,qn)*g
            dq=(dqn-qn*(dqn*qn).sum(-1,keepdims=True))*rinvq
            dk=(dkn-kn*(dkn*kn).sum(-1,keepdims=True))*rinvk
        else:
            dq=np.einsum('blm,bmd->bld',ds,k)*g        # (b,L,32)
            dk=np.einsum('blm,bld->bmd',ds,q)*g        # (b,L,32)
        def pad(a):return np.concatenate([a,np.zeros((b,L,64-DK),a.dtype)],-1)
        Pq,Pk,Pv=pad(dq),pad(dk),pad(dv)
        gr['Wq']=np.einsum('bld,ble->de',X,Pq)
        gr['Wk']=np.einsum('bld,ble->de',X,Pk)
        gr['Wv']=np.einsum('bld,ble->de',X,Pv)
        dX=Pq@Wq.T+Pk@Wk.T+Pv@Wv.T
        np.add.at(gr['E'],x.ravel(),dX.reshape(-1,32))
        gr['gamma']=np.float64(0.0)
        return dict(loss=loss,grads=gr)

def _ce(logits,y):
    z=logits-logits.max(-1,keepdims=True);e=np.exp(z);p=e/e.sum(-1,keepdims=True)
    return float(-np.log(p[np.arange(y.shape[0])[:,None],np.arange(y.shape[1])[None,:],y]+1e-12).mean()),p  # nat 口径，与内容臂 _ce 一致

def init_params(rng,V,gamma=5.0):
    sc=lambda *s:rng.normal(0,0.08,s).astype(np.float64)
    return dict(E=sc(V,32),Wk=sc(32,64),Wv=sc(32,64),Wq=sc(32,64),
                O=sc(32,V),gamma=np.float64(gamma))
