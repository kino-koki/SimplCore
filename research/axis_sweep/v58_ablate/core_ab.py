#!/usr/bin/env python3
"""v49 · 完整 Transformer 块基线（补齐 v48 的限定语）。

组件齐全：可学习位置编码 / RoPE / 多头 causal softmax attention /
残差 ×2 / RMSNorm ×3 / 点式 FFN(relu) / 输出投影。
参数骨架尽量贴近内容臂，且提供与内容臂同款 `proj(p1)` 绑定的选项。

forward 返回 (loss[nat], grads)；数值梯度用 core_tf._ce 的 nat 口径校验。
"""
import numpy as np
D=32;NH=2;DH=D//NH;DFF=64

def init_params(rng,V,L=128,pos_mode='table',gamma=None,dff=DFF):
    sc=lambda *s:rng.normal(0,0.08,s).astype(np.float64)
    p=dict(E=sc(V,D),Wq=sc(D,D),Wk=sc(D,D),Wv=sc(D,D),Wo=sc(D,D),
           W1=sc(D,dff),W2=sc(dff,D),O=sc(D,V))
    if pos_mode=='table':p['P']=sc(L,D)*0.1
    p['gamma']=np.float64(gamma if gamma is not None else 1.0/np.sqrt(DH))
    return p

def _rms(a,eps=1e-6):
    r=1.0/np.sqrt((a*a).mean(-1,keepdims=True)+eps)
    return a*r,r
def _rms_bw(a,r,dl):
    d=a.shape[-1]
    return r*dl-(r**3/d)*a*(dl*a).sum(-1,keepdims=True)

def _rope(X,backward=False):
    """固定二维旋转（零参数）。X:(b,L,D)，按 (2j,2j+1) 两两旋转。"""
    b,L,d=X.shape
    j=np.arange(d//2)
    theta=np.arange(L)[:,None]*(10000.0**(-2*j/d))[None,:]   # (L,d/2)
    c,s=np.cos(theta),np.sin(theta)
    x0=X[:,:,0::2];x1=X[:,:,1::2]
    if not backward:
        y0=x0*c[None]-x1*s[None];y1=x0*s[None]+x1*c[None]
        out=np.empty_like(X);out[:,:,0::2]=y0;out[:,:,1::2]=y1
        return out
    # R(θ)^T = R(-θ)
    y0=x0*c[None]+x1*s[None];y1=-x0*s[None]+x1*c[None]
    out=np.empty_like(X);out[:,:,0::2]=y0;out[:,:,1::2]=y1
    return out

class FullTransformer:
    def __init__(self,pos_mode='table',n_heads=NH,sharp=False,dff=DFF,
                 use_wo=True,use_ffn=True,use_norm=True,window=0):
        self.pos_mode=pos_mode;self.nh=n_heads;self.dh=D//n_heads
        self.sharp=bool(sharp);self.dff=dff
        self.use_wo=bool(use_wo);self.use_ffn=bool(use_ffn)
        self.use_norm=bool(use_norm);self.window=int(window)
    @property
    def state_bytes(self):return None   # KV 随 L 线性

    def forward(self,p,x,y,train=True):
        b,L=x.shape;nh=self.nh;dh=self.dh
        E,Wq,Wk,Wv,Wo,W1,W2,O=p['E'],p['Wq'],p['Wk'],p['Wv'],p['Wo'],p['W1'],p['W2'],p['O']
        X0=E[x].astype(np.float64)
        if self.pos_mode=='table':X0=X0+p['P'][:L][None,:,:]
        # --- sublayer 1: MHA ---
        H,r1=_rms(X0) if self.use_norm else (X0,None)
        q=(H@Wq).reshape(b,L,nh,dh).transpose(0,2,1,3)   # (b,nh,L,dh)
        k=(H@Wk).reshape(b,L,nh,dh).transpose(0,2,1,3)
        v=(H@Wv).reshape(b,L,nh,dh).transpose(0,2,1,3)
        if self.pos_mode=='rope':
            q=_rope(q.transpose(0,2,1,3).reshape(b,L,nh*dh)).reshape(b,L,nh,dh).transpose(0,2,1,3)
            k=_rope(k.transpose(0,2,1,3).reshape(b,L,nh*dh)).reshape(b,L,nh,dh).transpose(0,2,1,3)
        g=float(p['gamma'])
        sc=g*np.einsum('bhld,bhmd->bhlm',q,k)
        cm=np.triu(np.ones((L,L),bool),1)
        if self.window:cm=cm|(np.tril(np.ones((L,L),bool),-self.window-1))
        sc=np.where(cm[None,None,:,:],-1e9,sc)
        z=sc-sc.max(-1,keepdims=True);e=np.exp(z);w=e/e.sum(-1,keepdims=True)
        a=np.einsum('bhlm,bhmd->bhld',w,v).transpose(0,2,1,3).reshape(b,L,D)
        X1=X0+(a@Wo if self.use_wo else a)
        # --- sublayer 2: FFN ---
        if self.use_ffn:
            H2,r2=_rms(X1) if self.use_norm else (X1,None)
            u=H2@W1;act=np.maximum(u,0.0)
            X2=X1+act@W2
        else:X2=X1
        HF,rF=_rms(X2) if self.use_norm else (X2,None)
        logits=HF@O
        loss,prob=_ce(logits,y)
        if not train:return dict(loss=loss,logits=logits,w=w)
        rows=np.arange(b)[:,None];cols=np.arange(L)[None,:]
        dl=prob.copy();dl[rows,cols,y]-=1.0;dl/=(b*L)
        gr={kk:np.zeros_like(vv) for kk,vv in p.items()}
        gr['O']=np.einsum('bld,blV->dV',HF,dl)
        dHF=dl@O.T
        dX=_rms_bw(X2,rF,dHF) if self.use_norm else dHF
        if self.use_ffn:
            dact=dX@W2.T;gr['W2']=np.einsum('bld,ble->de',act,dX)
            du=dact*(u>0);gr['W1']=np.einsum('bld,ble->de',H2,du)
            dX=dX+(_rms_bw(X1,r2,du@W1.T) if self.use_norm else du@W1.T)
        if self.use_wo:
            gr['Wo']=np.einsum('bld,ble->de',a,dX);da=dX@Wo.T
        else:da=dX
        da4=da.reshape(b,L,nh,dh).transpose(0,2,1,3)     # (b,nh,L,dh)
        v4=v
        dv=np.einsum('bhlm,bhld->bhmd',w,da4)
        dw=np.einsum('bhld,bhmd->bhlm',da4,v4)
        ds=w*(dw-(dw*w).sum(-1,keepdims=True))
        ds=np.where(cm[None,None,:,:],0.0,ds)
        dq=np.einsum('bhlm,bhmd->bhld',ds,k)*g
        dk=np.einsum('bhlm,bhld->bhmd',ds,q)*g
        if self.pos_mode=='rope':
            dq=_rope(dq.transpose(0,2,1,3).reshape(b,L,nh*dh),True).reshape(b,L,nh,dh).transpose(0,2,1,3)
            dk=_rope(dk.transpose(0,2,1,3).reshape(b,L,nh*dh),True).reshape(b,L,nh,dh).transpose(0,2,1,3)
        dq=dq.transpose(0,2,1,3).reshape(b,L,D)
        dk=dk.transpose(0,2,1,3).reshape(b,L,D)
        dv=dv.transpose(0,2,1,3).reshape(b,L,D)
        gr['Wq']=np.einsum('bld,ble->de',H,dq)
        gr['Wk']=np.einsum('bld,ble->de',H,dk)
        gr['Wv']=np.einsum('bld,ble->de',H,dv)
        dH=dq@Wq.T+dk@Wk.T+dv@Wv.T
        dX=dX+(_rms_bw(X0,r1,dH) if self.use_norm else dH)
        np.add.at(gr['E'],x.ravel(),dX.reshape(-1,D))
        if self.pos_mode=='table':gr['P'][:L]+=dX.sum(0)
        gr['gamma']=np.float64(0.0)
        return dict(loss=loss,grads=gr)

def _ce(logits,y):
    z=logits-logits.max(-1,keepdims=True);e=np.exp(z);p=e/e.sum(-1,keepdims=True)
    return float(-np.log(p[np.arange(y.shape[0])[:,None],np.arange(y.shape[1])[None,:],y]+1e-12).mean()),p
