#!/usr/bin/env python3
"""v65 · 决定性对照：完整 Transformer 组件 + **与我们逐字节对等的便宜预算**。

前面 v49/v50 的「完整 Transformer」允许对方花 O(L) KV + O(L²) FLOPs，
却要求我们在 16,384 B 状态 / O(L·B) FLOPs 下赢质量 ⇒ 不是对等比较。

v65 给对方补齐全部组件（2 头 / Wo / 残差×2 / RMSNorm×3 / FFN），
但把状态硬限到 **64 槽 × (32k+32v) × 4 = 16,384 B**（与我们逐字节相同）、
softmax 形状 (b,L,2,64) 即 O(L·B) FLOPs。
参数 12,160 = tf_best = 我们，逐项对齐。

⇒ 唯一变量只剩 mixer 的读出/写入规则。
"""
import numpy as np, importlib.util as _il
_sp=_il.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_il.module_from_spec(_sp);_sp.loader.exec_module(v)
_gather_bwd=v._gather_bwd;_shift=v._shift
_sm=v._sm;_sm_bwd=v._sm_bwd;_sharp=v._sharp;_sharp_bwd=v._sharp_bwd
_softmax=v._softmax;_ce=v._ce
B=64;NH=2;DH=16;DFF=64

def _rms(a,eps=1e-6):
    r=1.0/np.sqrt((a*a).mean(-1,keepdims=True)+eps);return a*r,r
def _rms_bw(a,r,dl):
    d=a.shape[-1];return r*dl-(r**3/d)*a*(dl*a).sum(-1,keepdims=True)
def _gather(A,L,st):
    b=A.shape[0];h=A.shape[2];d=A.shape[3]
    idx=np.arange(L)[:,None]-st[None,:]
    valid=idx>=0;idxc=np.clip(idx,0,L-1)
    # A (b,L,h,d) → (b,L,B,h,d)
    out=A[:,idxc,:].reshape(b,L,B,h,d)*valid[None,:,:,None,None]
    return out,valid,idxc
def _gather_bw(dw,valid,idxc,shape):
    b,L,h,d=shape;out=np.zeros((b,L,h,d))
    idx=np.broadcast_to(idxc[None,:,:],(b,L,B)).reshape(-1)
    vals=(dw*valid[None,:,:,None,None]).reshape(-1,h,d)
    bb=np.broadcast_to(np.arange(b)[:,None,None],(b,L,B)).reshape(-1)
    np.add.at(out,(bb,idx),vals)
    return out

def init_params(rng,V,gamma=0.1):
    sc=lambda *s:rng.normal(0,0.08,s).astype(np.float64)
    return dict(E=sc(V,32),Wq=sc(32,32),Wk=sc(32,32),Wv=sc(32,32),Wo=sc(32,32),
                O=sc(32,V),W1=sc(32,DFF),W2=sc(DFF,32),gamma=np.float64(gamma))

BOUND={'full':('Wq','O','Wv'),'noO':('Wq','Wv'),'free':()}
def proj(p,mode):
    b=BOUND[mode]
    if 'Wq' in b:p['Wq']=p['Wk']
    if 'O' in b:p['O']=p['E'].T.copy()
    if 'Wv' in b:p['Wv'][:,:]=np.eye(32,dtype=p['Wv'].dtype)
def gradfix(g,mode):
    b=BOUND[mode]
    if 'Wq' in b:g['Wk']=g['Wk']+g['Wq'];g['Wq'][:]=0.0
    if 'O' in b:g['E']=g['E']+g['O'].T;g['O'][:]=0.0
    if 'Wv' in b:g['Wv'][:,:]=0.0
    return g

class FairTF:
    def __init__(self,window=64):
        self.window=int(window);self.st=np.arange(B)[:window]
    @property
    def state_bytes(self):return B*(32+32)*4

    def forward(self,p,x,y,train=True):
        b,L=x.shape;RB=self.window;st=self.st;gam=float(p['gamma'])
        E,Wq,Wk,Wv,Wo,O,W1,W2=p['E'],p['Wq'],p['Wk'],p['Wv'],p['Wo'],p['O'],p['W1'],p['W2']
        X0=E[x]
        Hn,rn=_rms(X0)
        q=(Hn@Wq).reshape(b,L,NH,DH)
        k=(Hn@Wk).reshape(b,L,NH,DH)
        vv=(Hn@Wv).reshape(b,L,NH,DH)
        Kg,valid,idxc=_gather(k,L,st)      # (b,L,RB,NH,DH)
        Vg,_,_=_gather(vv,L,st)
        sc=gam*np.einsum('blhd,bljhd->blhj',q,Kg)
        mask=np.where(valid[None,:,:],0.0,-1e9)[:,:,None,:]
        w=_softmax(sc+np.broadcast_to(mask,(b,L,NH,RB)),-1)
        a=np.einsum('blhj,bljhd->blhd',w,Vg).reshape(b,L,32)
        X1=X0+a@Wo
        Hh,r2=_rms(X1);u=Hh@W1;act=np.maximum(u,0.0)
        X2=X1+act@W2
        HF,rF=_rms(X2);logits=HF@O
        loss,prob=_ce(logits,y)
        if not train:return dict(loss=loss,logits=logits,state_bytes=self.state_bytes)
        rows=np.arange(b)[:,None];cols=np.arange(L)[None,:]
        dl=prob.copy();dl[rows,cols,y]-=1.0;dl/=(b*L)
        g={kk:np.zeros_like(zz) for kk,zz in p.items()}
        g['O']=np.einsum('bld,blV->dV',HF,dl)
        dX=_rms_bw(X2,rF,dl@O.T)
        dact=dX@W2.T;g['W2']=np.einsum('bld,ble->de',act,dX)
        du=dact*(u>0);g['W1']=np.einsum('bld,ble->de',Hh,du)
        dX=dX+_rms_bw(X1,r2,du@W1.T)
        g['Wo']=np.einsum('bld,ble->de',a,dX)
        da=(dX@Wo.T).reshape(b,L,NH,DH)
        dw=np.einsum('blhd,bljhd->blhj',da,Vg)
        ds=w*(dw-(w*dw).sum(-1,keepdims=True))
        ds=np.where(np.broadcast_to(mask==0,(b,L,NH,RB)),ds,0.0)
        dsc=ds*gam
        g['gamma']=np.float64((ds*sc/gam if gam else 0).sum())
        dq=np.einsum('blhj,bljhd->blhd',dsc,Kg)
        dKg=np.einsum('blhj,blhd->bljhd',dsc,q)
        dVg=np.einsum('blhj,blhd->bljhd',w,da)
        dq4=dq.reshape(b,L,32)
        g['Wq']=np.einsum('bld,ble->de',Hn,dq4)
        dk4=_gather_bw(dKg,valid,idxc,(b,L,NH,DH)).reshape(b,L,32)
        dv4=_gather_bw(dVg,valid,idxc,(b,L,NH,DH)).reshape(b,L,32)
        g['Wk']=np.einsum('bld,ble->de',Hn,dk4)
        g['Wv']=np.einsum('bld,ble->de',Hn,dv4)
        dHn=dq4@Wq.T+dk4@Wk.T+dv4@Wv.T
        dX0=dX+_rms_bw(X0,rn,dHn)
        np.add.at(g['E'],x,dX0)
        return dict(loss=loss,grads=g)
