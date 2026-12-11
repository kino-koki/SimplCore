#!/usr/bin/env python3
"""v28 · 通道分离二阶槽：同一份 16,384 B 状态里装两套 key，互不污染。

v24 失败根因：一阶 key 与二阶 key **相加**写进同一 32 维 Ck ⇒ 互相污染。
本轮改为把 dk=32 拆成两个 16 维通道：
    Ck[:, :, :,  0:16] = 一阶 key（jA = x_{t-1}）
    Ck[:, :, :, 16:32] = 二阶 key（jB = h2(x_{t-2}, x_{t-1})）
    Cv[:, :, :,  0:16] = 一阶 value
    Cv[:, :, :, 16:32] = 二阶 value
读出：
    cosA 用 qnA 的前 16 维 vs Ck 前 16 维
    cosB 用 qnB 的后 16 维 vs Ck 后 16 维
    cos = cosA + beta*cosB，w = softmax(gamma*cos)
    o = w @ (A 通道 value ⊕ B 通道 value)  —— 两个 16 维拼回 32 维
    logits = o @ O

零额外状态（仍 (Ck,Cv) = 64×64×4 = 16,384 B）、零额外参数、严格因果、
非 attention（softmax 只对 64 槽）、无第二套存储。
"""
import numpy as np
B, DK, DV, HALF = 64, 32, 32, 16
SHARP_GAMMA = 0.5
EPS = 1e-6

def _sm(x, eps=1.0):
    inv = 1.0/np.sqrt((x*x).sum(-1, keepdims=True)+eps)
    return x*inv, inv
def _sm_bwd(dy,x,inv):
    dot=(dy*x).sum(-1,keepdims=True);return inv*dy-(inv**3)*dot*x
def _softmax(z,axis=-1):
    e=np.exp(z-z.max(axis=axis,keepdims=True));return e/e.sum(axis=axis,keepdims=True)
def _ce(logits,y):
    b,L,V=logits.shape;z=logits-logits.max(-1,keepdims=True)
    e=np.exp(z);s=e.sum(-1,keepdims=True)
    rows=np.arange(b)[:,None];cols=np.arange(L)[None,:]
    return float(-(z-np.log(s))[rows,cols,y].mean()), e/s
def _shift(a,k=1):
    o=np.zeros_like(a)
    if k<a.shape[1]:o[:,k:]=a[:,:-k]
    return o
def _decay_state(G,lam):
    b,L=G.shape[:2];S=np.zeros(G.shape[2:],G.dtype);C=np.empty_like(G)
    for t in range(L):C[:,t]=S;S=lam*S+G[:,t]
    return C
def _decay_bwd(dC,lam):
    b,L=dC.shape[:2];dG=np.empty_like(dC);A=np.zeros(dC.shape[2:],dC.dtype)
    for t in range(L-1,-1,-1):dG[:,t]=A;A=dC[:,t]+lam*A
    return dG
def _sharp(qd,gs=SHARP_GAMMA):
    rm=np.sqrt((qd*qd).mean(-1,keepdims=True)+EPS);return (qd/rm)*gs,rm
def _sharp_bwd(dqn,qd,rm,gs=SHARP_GAMMA):
    dk=qd.shape[-1];dot=(dqn*qd).sum(-1,keepdims=True)
    return (gs/rm)*(dqn-qd*dot/(rm*rm*dk))
def _h2(a,b):return (a*37+b*17+a*b*7+11)%B

class ChannelMixer:
    def __init__(self,lam=0.995,beta=1.0,gamma=3.0,tiedfix_grad=True):
        self.lam=float(lam);self.beta=float(beta);self.gamma0=float(gamma)
        self.B,self.dk,self.dv=B,DK,DV
    @property
    def state_bytes(self):return self.B*(self.dk+self.dv)*4
    def forward(self,p,x,y,train=True):
        b,L=x.shape
        E,Wk,Wv,Wq,O=p['E'],p['Wk'],p['Wv'],p['Wq'],p['O']
        X=E[x];Xp=_shift(X,1);Xp2=_shift(X,2)
        xp=_shift(x,1);xp2=_shift(x,2)
        knA=(Xp@Wk)[:,:,:HALF]
        knB=((Xp+Xp2)@Wk)[:,:,:HALF]*0.5
        vn=(X@Wv)[:,:,:DV]
        qdA=(X@Wq)[:,:,:DK];qdB=((Xp+X)@Wq)[:,:,:DK]
        qnA_full,rmA=_sharp(qdA);qnB_full,rmB=_sharp(qdB)
        qnA=qnA_full[:,:,:HALF];qnB=qnB_full[:,:,HALF:]

        jA=np.clip(xp,0,B-1);jB=_h2(xp2,xp)
        ZA=np.eye(B,dtype=knA.dtype)[jA];ZB=np.eye(B,dtype=knB.dtype)[jB]
        Z=ZA+ZB
        # 通道分离：两套 key / value 各占 16 维
        Gk=np.zeros((b,L,B,DK),knA.dtype)
        Gv=np.zeros((b,L,B,DV),vn.dtype)
        Gk[:,:,:,:HALF]=ZA[:,:,:,None]*knA[:,:,None,:]
        Gk[:,:,:,HALF:]=ZB[:,:,:,None]*knB[:,:,None,:]
        Gv[:,:,:,:HALF]=ZA[:,:,:,None]*vn[:,:,None,:HALF]
        Gv[:,:,:,HALF:]=ZB[:,:,:,None]*vn[:,:,None,HALF:]
        Ck=_decay_state(Gk,self.lam);Cv=_decay_state(Gv,self.lam)
        MnA,invkA=_sm(Ck[:,:,:,:HALF]);MnB,invkB=_sm(Ck[:,:,:,HALF:])
        cosA=np.einsum('bljd,bld->blj',MnA,qnA)
        cosB=np.einsum('bljd,bld->blj',MnB,qnB)
        cos=cosA+self.beta*cosB
        w=_softmax(p['gamma']*cos,axis=-1)
        o=np.einsum('blj,bljd->bld',w,Cv)
        logits=o@O
        loss,prob=_ce(logits,y)
        if not train:
            return dict(loss=loss,logits=logits,w=w,Ck=Ck,Cv=Cv,
                        state_bytes=self.state_bytes,cosA=cosA,cosB=cosB)
        rows=np.arange(b)[:,None];cols=np.arange(L)[None,:]
        dl=prob.copy();dl[rows,cols,y]-=1.0;dl/=(b*L)
        g={k:np.zeros_like(v) for k,v in p.items()}
        g['O']=np.einsum('bld,blV->dV',o,dl)
        do=dl@O.T
        dCv=w[:,:,:,None]*do[:,:,None,:]
        dGv=_decay_bwd(dCv,self.lam)
        dvn=np.zeros((b,L,DV),vn.dtype)
        dvn[:,:,:HALF]=(ZA[:,:,:,None]*dGv[:,:,:,:HALF]).sum(2)
        dvn[:,:,HALF:]=(ZB[:,:,:,None]*dGv[:,:,:,HALF:]).sum(2)
        dw=np.einsum('bljd,bld->blj',Cv,do)
        dss=w*(dw-(w*dw).sum(-1,keepdims=True))
        dcos=dss*float(p['gamma'])
        g['gamma']=np.float64((dss*cos).sum())
        dcosA=dcos;dcosB=self.beta*dcos
        dMnA=dcosA[:,:,:,None]*qnA[:,:,None,:]
        dMnB=dcosB[:,:,:,None]*qnB[:,:,None,:]
        dCkA=_sm_bwd(dMnA,Ck[:,:,:,:HALF],invkA)
        dCkB=_sm_bwd(dMnB,Ck[:,:,:,HALF:],invkB)
        dqnA=np.einsum('blj,bljd->bld',dcosA,MnA)
        dqnB=np.einsum('blj,bljd->bld',dcosB,MnB)
        dGkA=_decay_bwd(dCkA,self.lam);dGkB=_decay_bwd(dCkB,self.lam)
        dknA=(ZA[:,:,:,None]*dGkA).sum(2)
        dknB=(ZB[:,:,:,None]*dGkB).sum(2)
        dqnA_full=np.zeros_like(qdA);dqnA_full[:,:,:HALF]=dqnA
        dqnB_full=np.zeros_like(qdB);dqnB_full[:,:,HALF:]=dqnB
        dqdA=_sharp_bwd(dqnA_full,qdA,rmA);dqdB=_sharp_bwd(dqnB_full,qdB,rmB)
        Wk_h,Wq_k,Wv_v=Wk[:,:HALF],Wq[:,:DK],Wv[:,:DV]
        g['Wk'][:,:HALF]=(np.einsum('bld,blj->dj',Xp,dknA)
                          +0.5*np.einsum('bld,blj->dj',Xp+Xp2,dknB))
        g['Wq'][:,:DK]=(np.einsum('bld,blj->dj',X,dqdA)
                        +np.einsum('bld,blj->dj',Xp+X,dqdB))
        g['Wv'][:,:DV]=np.einsum('bld,blj->dj',X,dvn)
        dX=dqdA@Wq_k.T+dvn@Wv_v.T
        dXp=(dqdB@Wq_k.T+dknA@Wk_h.T+0.5*(dknB@Wk_h.T))
        dXp2=0.5*(dknB@Wk_h.T)
        dXp[:,0]=0.0;dXp2[:,:2]=0.0
        np.add.at(g['E'],x,dX);np.add.at(g['E'],xp,dXp);np.add.at(g['E'],xp2,dXp2)
        return dict(loss=loss,grads=g)

def init_params(rng,V,gamma=3.0):
    sc=lambda *s:rng.normal(0,0.08,s).astype(np.float64)
    return dict(E=sc(V,32),Wk=sc(32,64),Wv=sc(32,64),Wq=sc(32,64),
                O=sc(32,V),gamma=np.float64(gamma))
