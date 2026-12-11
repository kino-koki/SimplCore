#!/usr/bin/env python3
"""v34 · 双独立读出 + 通道分离：A=位置级 recency，B=类型级内容覆盖。

v33 失败原因：单一 softmax 让 recency 自匹配槽垄断（cos 最高），内容槽永远
赢不了 ⇒ EM 0.275。修法 = 两组各自独立 softmax（v29 已验证的结构），
并把 v29 的两条通道重新分配：

  通道 A（dk/dv 前 16 维，64 槽）：位置级 recency 窗口（最近 64 个位置，
      与 ring baseline 同口径）→ 负责 filler 位局部 n-gram
  通道 B（dk/dv 后 16 维，64 槽）：类型级内容寻址（j=x[t-1] mod 64，
      覆盖写入 λ≡1）→ 负责 query 位长程精确检索

  wA = softmax(γ·cosA)、wB = softmax(γ·cosB) 各自独立（不竞争）
  o  = concat(wA@CvA, wB@CvB) = 32 维 → logits = o@O（O 不变）

状态严格 (Ck,Cv)=64×(32+32)×4=16,384 B，全用满；零新参数；
严格因果；softmax 只对 64 槽，非 (L,L)；无第二套存储。
"""
import numpy as np
B_SLOTS, HALF = 64, 16
DK, DV = 32, 32
SHARP_GAMMA = 0.5
EPS = 1e-6

def _sm(x,eps=1.0):
    inv=1.0/np.sqrt((x*x).sum(-1,keepdims=True)+eps);return x*inv,inv
def _sm_bwd(dy,x,inv):
    dot=(dy*x).sum(-1,keepdims=True);return inv*dy-(inv**3)*dot*x
def _softmax(z,axis=-1):
    e=np.exp(z-z.max(axis=axis,keepdims=True));return e/e.sum(axis=axis,keepdims=True)
def _ce(logits,y):
    b,L,V=logits.shape;z=logits-logits.max(-1,keepdims=True)
    e=np.exp(z);s=e.sum(-1,keepdims=True)
    rows=np.arange(b)[:,None];cols=np.arange(L)[None,:]
    return float(-(z-np.log(s))[rows,cols,y].mean()),e/s
def _shift(a,k=1):
    o=np.zeros_like(a)
    if k<a.shape[1]:o[:,k:]=a[:,:-k]
    return o
def _gather(A,L,B):
    b=A.shape[0];d=A.shape[2]
    idx=np.arange(L)[:,None]-(B-1)+np.arange(B)[None,:]
    valid=idx>=0;idxc=np.clip(idx,0,L-1)
    return A[:,idxc,:]*valid[None,:,:,None],valid,idxc
def _gather_bwd(dwin,valid,idxc,shape):
    b,L,d=shape;dA=np.zeros((b,L,d),dwin.dtype)
    idx=np.broadcast_to(idxc[None,:,:],dwin.shape[:3]).reshape(-1)
    vals=(dwin*valid[None,:,:,None]).reshape(-1,d)
    bb=np.broadcast_to(np.arange(b)[:,None,None],dwin.shape[:3]).reshape(-1)
    np.add.at(dA,(bb,idx),vals);return dA
def _overwrite_state(G,Z):
    b,L,Bh,d=G.shape;out=np.empty_like(G);S=np.zeros((b,Bh,d),G.dtype)
    m=(Z>0)[:,:,:,None].astype(G.dtype)
    for t in range(L):out[:,t]=S;S=m[:,t]*G[:,t]+(1.0-m[:,t])*S
    return out
def _overwrite_bwd(dR,Z):
    b,L,Bh,d=dR.shape;dG=np.empty_like(dR);A=np.zeros((b,Bh,d),dR.dtype)
    m=(Z>0)[:,:,:,None].astype(dR.dtype)
    for t in range(L-1,-1,-1):
        dG[:,t]=m[:,t]*A;A=dR[:,t]+(1.0-m[:,t])*A
    return dG
def _sharp(qd,gs=SHARP_GAMMA):
    rm=np.sqrt((qd*qd).mean(-1,keepdims=True)+EPS);return (qd/rm)*gs,rm
def _sharp_bwd(dqn,qd,rm,gs=SHARP_GAMMA):
    dk=qd.shape[-1];dot=(dqn*qd).sum(-1,keepdims=True)
    return (gs/rm)*(dqn-qd*dot/(rm*rm*dk))

class DualChannelMixer:
    def __init__(self,gamma=3.0,beta=1.0,rec_B=64):
        self.gamma0=float(gamma);self.beta=float(beta)
        self.rec_B=int(rec_B);self.B=B_SLOTS
        self.dk,self.dv=DK,DV
    @property
    def state_bytes(self):return self.B*(self.dk+self.dv)*4

    def forward(self,p,x,y,train=True):
        b,L=x.shape;RB=self.rec_B
        E,Wk,Wv,Wq,O=p['E'],p['Wk'],p['Wv'],p['Wq'],p['O']
        X=E[x]
        kn=(X@Wk)[:,:,:self.dk];vn=(X@Wv)[:,:,:self.dv]
        kn_prev=_shift(kn,1);xp=_shift(x,1)

        # 通道 A：recency 窗口（前 16 维）
        Kw,valid,idxc=_gather(kn[:,:,:HALF],L,RB)
        Vw,_,_=_gather(vn[:,:,:HALF],L,RB)
        # 通道 B：内容覆盖槽（后 16 维）
        jC=np.clip(xp,0,self.B-1)
        ZC=np.eye(self.B,dtype=kn.dtype)[jC]
        GkB=ZC[:,:,:,None]*kn_prev[:,:,None,HALF:]
        GvB=ZC[:,:,:,None]*vn[:,:,None,HALF:]
        CkB=_overwrite_state(GkB,ZC)
        CvB=_overwrite_state(GvB,ZC)
        # 同一份状态：A 占前 RB 槽的前 16 维，B 占全部 64 槽的后 16 维
        CkA=np.zeros((b,L,self.B,HALF),kn.dtype)
        CvA=np.zeros((b,L,self.B,HALF),vn.dtype)
        CkA[:,:,:RB]=Kw;CvA[:,:,:RB]=Vw
        Ck=np.concatenate([CkA,CkB],axis=-1)
        Cv=np.concatenate([CvA,CvB],axis=-1)
        MnA,invkA=_sm(Ck[:,:,:,:HALF])
        MnB,invkB=_sm(Ck[:,:,:,HALF:])
        qd=(X@Wq)[:,:,:self.dk]
        qn_full,rm=_sharp(qd)
        qnA=qn_full[:,:,:HALF];qnB=qn_full[:,:,HALF:]
        cosA=np.einsum('bljd,bld->blj',MnA,qnA)
        cosB=np.einsum('bljd,bld->blj',MnB,qnB)
        maskA=np.zeros((b,L,self.B),cosA.dtype)
        maskA[:,:,:RB]=np.where(valid[None,:,:],0.0,-1e9)
        wA=_softmax(float(p['gamma'])*cosA+maskA,axis=-1)
        wB=_softmax(float(p['gamma'])*cosB,axis=-1)
        oA=np.einsum('blj,bljd->bld',wA,Cv[:,:,:,:HALF])
        oB=np.einsum('blj,bljd->bld',wB,Cv[:,:,:,HALF:])
        o=np.concatenate([oA,self.beta*oB],axis=-1)
        logits=o@O
        loss,prob=_ce(logits,y)
        if not train:
            return dict(loss=loss,logits=logits,wA=wA,wB=wB,Ck=Ck,Cv=Cv,
                        cosA=cosA,cosB=cosB,state_bytes=self.state_bytes)
        rows=np.arange(b)[:,None];cols=np.arange(L)[None,:]
        dl=prob.copy();dl[rows,cols,y]-=1.0;dl/=(b*L)
        g={k:np.zeros_like(v) for k,v in p.items()}
        g['O']=np.einsum('bld,blV->dV',o,dl)
        do=dl@O.T
        doA=do[:,:,:HALF];doB=self.beta*do[:,:,HALF:]
        dCv=np.zeros((b,L,self.B,self.dv),Cv.dtype)
        dCv[:,:,:,:HALF]=wA[:,:,:,None]*doA[:,:,None,:]
        dCv[:,:,:,HALF:]=wB[:,:,:,None]*doB[:,:,None,:]
        dwA=np.einsum('bljd,bld->blj',Cv[:,:,:,:HALF],doA)
        dwB=np.einsum('bljd,bld->blj',Cv[:,:,:,HALF:],doB)
        dssA=wA*(dwA-(wA*dwA).sum(-1,keepdims=True))
        dssB=wB*(dwB-(wB*dwB).sum(-1,keepdims=True))
        dcosA=dssA*float(p['gamma']);dcosB=dssB*float(p['gamma'])
        g['gamma']=np.float64((dssA*cosA+dssB*cosB).sum())
        dMnA=dcosA[:,:,:,None]*qnA[:,:,None,:]
        dMnB=dcosB[:,:,:,None]*qnB[:,:,None,:]
        dqnA=np.einsum('blj,bljd->bld',dcosA,MnA)
        dqnB=np.einsum('blj,bljd->bld',dcosB,MnB)
        dCkA=_sm_bwd(dMnA,Ck[:,:,:,:HALF],invkA)
        dCkB=_sm_bwd(dMnB,Ck[:,:,:,HALF:],invkB)
        dqn_full=np.zeros_like(qd)
        dqn_full[:,:,:HALF]=dqnA;dqn_full[:,:,HALF:]=dqnB
        dqd=_sharp_bwd(dqn_full,qd,rm)
        # 通道 A 反传 → gather
        dKw=dCkA[:,:,:RB];dVw=dCv[:,:,:RB,:HALF]
        dknA=_gather_bwd(dKw,valid,idxc,kn[:,:,:HALF].shape)
        dvnA=_gather_bwd(dVw,valid,idxc,vn[:,:,:HALF].shape)
        # 通道 B 反传 → overwrite
        dGkB=_overwrite_bwd(dCkB,ZC);dGvB=_overwrite_bwd(dCv[:,:,:,HALF:],ZC)
        dknB_prev=(ZC[:,:,:,None]*dGkB).sum(2)   # (b,L,HALF)
        dvnB=(ZC[:,:,:,None]*dGvB).sum(2)
        # kn_prev[t]=kn[t-1] ⇒ 位置 t-1 收到 t 的梯度
        dknB=np.zeros((b,L,self.dk),kn.dtype)
        dknB[:,:-1,HALF:]=dknB_prev[:,1:]
        dvn=np.zeros((b,L,self.dv),vn.dtype)
        dvn[:,:,:HALF]=dvnA;dvn[:,:,HALF:]=dvnB
        dkn=np.zeros((b,L,self.dk),kn.dtype)
        dkn[:,:,:HALF]=dknA;dkn[:,:,HALF:]=dknB[:,:,HALF:]
        Wk_k,Wq_k,Wv_v=Wk[:,:self.dk],Wq[:,:self.dk],Wv[:,:self.dv]
        g['Wk'][:,:self.dk]=np.einsum('bld,blj->dj',X,dkn)
        g['Wq'][:,:self.dk]=np.einsum('bld,blj->dj',X,dqd)
        g['Wv'][:,:self.dv]=np.einsum('bld,blj->dj',X,dvn)
        dX=dkn@Wk_k.T+dqd@Wq_k.T+dvn@Wv_v.T
        np.add.at(g['E'],x,dX)
        return dict(loss=loss,grads=g)

def init_params(rng,V,gamma=3.0):
    sc=lambda *s:rng.normal(0,0.08,s).astype(np.float64)
    return dict(E=sc(V,32),Wk=sc(32,64),Wv=sc(32,64),Wq=sc(32,64),
                O=sc(32,V),gamma=np.float64(gamma))
