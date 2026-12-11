#!/usr/bin/env python3
"""v33 · 槽分组单一 softmax 自动路由（零参数 / 零状态增长 / 非 Transformer）。

v31 诊断出的根因：ring 在 filler 位赢，是因为它有「位置级」最近窗口（每个位置
一个槽、无碰撞、含自匹配）；内容臂的「类型级」恒等槽把同一 key 反复覆盖，
只保留最后一次，局部统计方差大 ⇒ filler bpc 恒输 ~0.5。

v33：把同一份 16,384 B 状态的 64 个槽分成两组，**单一 softmax 竞争路由**：
  组 L（B_L 个槽）：位置级 recency 窗口（最近 B_L 个位置的精确 K/V，含 t）
  组 C（B_C 个槽）：类型级内容寻址槽（j = x[t-1] mod B_C，覆盖写入）
  读出：q = Wq·E[x[t]] 对全部 64 槽做一次 cosine + 一次 softmax
        filler 位 → recency 自匹配槽 cos 最高 → 局部 n-gram 赢
        query 位 → 事实写入远离 recency 窗口 → 内容槽 cos 最高 → 精确检索赢

零新参数、零 mixer 状态增长（(Ck,Cv)=64×(32+32)×4=16,384 B 全用满）、
严格因果、非 (L,L) 分数矩阵、无第二套存储。tied 梯度修复在训练脚本。
"""
import numpy as np

DK, DV = 32, 32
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

def _gather(A,L,B):
    """位置级 recency 窗口：win[t,j]=A[t-B+1+j]，含 t，越界置 0。"""
    b=A.shape[0];d=A.shape[2]
    idx=np.arange(L)[:,None]-(B-1)+np.arange(B)[None,:]
    valid=idx>=0;idxc=np.clip(idx,0,L-1)
    win=A[:,idxc,:]*valid[None,:,:,None]
    return win,valid,idxc

def _gather_bwd(dwin,valid,idxc,A_shape):
    b,L,d=A_shape;dA=np.zeros((b,L,d),dwin.dtype)
    idx=np.broadcast_to(idxc[None,:,:],dwin.shape[:3]).reshape(-1)
    vals=(dwin*valid[None,:,:,None]).reshape(-1,d)
    bb=np.broadcast_to(np.arange(b)[:,None,None],dwin.shape[:3]).reshape(-1)
    np.add.at(dA,(bb,idx),vals)
    return dA

def _overwrite_state(G,Z):
    b,L,B,d=G.shape;out=np.empty_like(G);S=np.zeros((b,B,d),G.dtype)
    m=(Z>0)[:,:,:,None].astype(G.dtype)
    for t in range(L):out[:,t]=S;S=m[:,t]*G[:,t]+(1.0-m[:,t])*S
    return out
def _overwrite_bwd(dR,Z):
    b,L,B,d=dR.shape;dG=np.empty_like(dR);A=np.zeros((b,B,d),dR.dtype)
    m=(Z>0)[:,:,:,None].astype(dR.dtype)
    for t in range(L-1,-1,-1):
        dG[:,t]=m[:,t]*A;A=dR[:,t]+(1.0-m[:,t])*A
    return dG

def _sharp(qd,gs=SHARP_GAMMA):
    rm=np.sqrt((qd*qd).mean(-1,keepdims=True)+EPS);return (qd/rm)*gs,rm
def _sharp_bwd(dqn,qd,rm,gs=SHARP_GAMMA):
    dk=qd.shape[-1];dot=(dqn*qd).sum(-1,keepdims=True)
    return (gs/rm)*(dqn-qd*dot/(rm*rm*dk))

class SplitRouterMixer:
    """B_L + B_C = 64；单一 softmax 对全部 64 槽自动路由。"""
    def __init__(self,B_L=32,gamma=3.0,lam_c=1.0):
        self.B_L=int(B_L);self.B_C=64-self.B_L;self.B=64
        self.dk,self.dv=DK,DV
        self.gamma0=float(gamma);self.lam_c=float(lam_c)
    @property
    def state_bytes(self):
        return self.B*(self.dk+self.dv)*4          # 16,384

    def forward(self,p,x,y,train=True):
        b,L=x.shape;BL,BC=self.B_L,self.B_C
        E,Wk,Wv,Wq,O=p['E'],p['Wk'],p['Wv'],p['Wq'],p['O']
        X=E[x]
        kn=(X@Wk)[:,:,:self.dk];vn=(X@Wv)[:,:,:self.dv]
        kn_prev=_shift(kn,1);xp=_shift(x,1)

        # 组 L：位置级 recency 窗口
        Kw,valid,idxc=_gather(kn,L,BL)
        Vw,_,_=_gather(vn,L,BL)
        # 组 C：类型级内容寻址（覆盖写入，key=prev token，value=current token）
        jC=np.clip(xp,0,BC-1)
        ZC=np.eye(BC,dtype=kn.dtype)[jC]                  # (b,L,BC)
        GkC=ZC[:,:,:,None]*kn_prev[:,:,None,:]
        GvC=ZC[:,:,:,None]*vn[:,:,None,:]
        CkC=_overwrite_state(GkC,ZC)
        CvC=_overwrite_state(GvC,ZC)
        # 单一状态：两组拼在同一 (Ck,Cv)
        Ck=np.concatenate([Kw,CkC],axis=2)                # (b,L,64,dk)
        Cv=np.concatenate([Vw,CvC],axis=2)                # (b,L,64,dv)
        Mn,invk=_sm(Ck)
        qd=(X@Wq)[:,:,:self.dk]
        qn,rm=_sharp(qd)
        cos=np.einsum('bljd,bld->blj',Mn,qn)
        # 越界的 recency 槽屏蔽（与 ring 同口径）
        mask=np.zeros((b,L,self.B),dtype=cos.dtype)
        mask[:,:,:BL]=np.where(valid[None,:,:],0.0,-1e9)
        w=_softmax(float(p['gamma'])*cos+mask,axis=-1)
        o=np.einsum('blj,bljd->bld',w,Cv)
        logits=o@O
        loss,prob=_ce(logits,y)
        if not train:
            return dict(loss=loss,logits=logits,w=w,Ck=Ck,Cv=Cv,
                        cos=cos,state_bytes=self.state_bytes)
        rows=np.arange(b)[:,None];cols=np.arange(L)[None,:]
        dl=prob.copy();dl[rows,cols,y]-=1.0;dl/=(b*L)
        g={k:np.zeros_like(v) for k,v in p.items()}
        g['O']=np.einsum('bld,blV->dV',o,dl)
        do=dl@O.T
        dCv=w[:,:,:,None]*do[:,:,None,:]
        dw=np.einsum('bljd,bld->blj',Cv,do)
        dss=w*(dw-(w*dw).sum(-1,keepdims=True))
        dcos=dss*float(p['gamma'])
        g['gamma']=np.float64((dss*cos).sum())
        dMn=dcos[:,:,:,None]*qn[:,:,None,:]
        dqn=np.einsum('blj,bljd->bld',dcos,Mn)
        dCk=_sm_bwd(dMn,Ck,invk)
        dqd=_sharp_bwd(dqn,qd,rm)
        # 拆回两组
        dKw=dCk[:,:,:BL];dVw=dCv[:,:,:BL]
        dCkC=dCk[:,:,BL:];dCvC=dCv[:,:,BL:]
        dkn_win=_gather_bwd(dKw,valid,idxc,kn.shape)
        dvn_win=_gather_bwd(dVw,valid,idxc,vn.shape)
        dGkC=_overwrite_bwd(dCkC,ZC)
        dGvC=_overwrite_bwd(dCvC,ZC)
        dkn_prev=(ZC[:,:,:,None]*dGkC).sum(2)
        dvn_content=(ZC[:,:,:,None]*dGvC).sum(2)
        dkn=dkn_win.copy();dkn[:,:-1]+=dkn_prev[:,1:]
        dvn=dvn_win+dvn_content
        Wk_k,Wq_k,Wv_v=Wk[:,:self.dk],Wq[:,:self.dk],Wv[:,:self.dv]
        g['Wk'][:,:self.dk]=np.einsum('bld,blj->dj',X,dkn)
        g['Wq'][:,:self.dk]=np.einsum('bld,blj->dj',X,dqd)
        g['Wv'][:,:self.dv]=np.einsum('bld,blj->dj',X,dvn)
        dX=(dkn@Wk_k.T+dqd@Wq_k.T+dvn@Wv_v.T)
        np.add.at(g['E'],x,dX)
        return dict(loss=loss,grads=g)

def init_params(rng,V,gamma=3.0):
    sc=lambda *s:rng.normal(0,0.08,s).astype(np.float64)
    return dict(E=sc(V,32),Wk=sc(32,64),Wv=sc(32,64),Wq=sc(32,64),
                O=sc(32,V),gamma=np.float64(gamma))
