#!/usr/bin/env python3
"""v64 · 最后一处差异：B 通道锐检索信号按自然锐度门注入，不污染 LM 统计。

v63 补齐 Wo 后仍 3.6976（TF 3.3758）。逐项对齐后只剩一处：
  B 通道 oB（β=2、γB=10 锐 softmax）**每个位置**都经 Wo 混进残差，
  Wo 本应学会抑制，但锐 softmax 梯度饱和、800 步学不动 ⇒ 污染 A 通道局部统计。

零参数 / 零状态 / 零 FLOPs 的修法：用 wB 自身的锐度做门
  sharp = (wB.max(-1) > gate)      ← 只在「确实是检索型 query」的位置开
  o = concat(oA, beta*oB*sharp)
门是硬阈值的分段常数（不反传），gradcheck 在远离阈值处有效。

底子 v63（点积 A + 分通道绑定 + Wo），参数 12,160 / 状态 16,384 B 全不变。
"""
import numpy as np, importlib.util as _il
_sp=_il.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_il.module_from_spec(_sp);_sp.loader.exec_module(v)
_gather_bwd=v._gather_bwd;_overwrite_state=v._overwrite_state;_overwrite_bwd=v._overwrite_bwd
_sm=v._sm;_sm_bwd=v._sm_bwd;_sharp=v._sharp;_sharp_bwd=v._sharp_bwd
_shift=v._shift;_softmax=v._softmax;_ce=v._ce
B_SLOTS=64;DK=DV=32;DFF=64;H=16

def _gather_s(A,L,st):
    idx=np.arange(L)[:,None]-st[None,:]
    valid=idx>=0;idxc=np.clip(idx,0,L-1)
    return A[:,idxc,:]*valid[None,:,:,None],valid,idxc
def _shift_bwd(dy,k=1):
    o=np.zeros_like(dy)
    if k<dy.shape[1]:o[:,:-k]=dy[:,k:]
    return o
def _rms(a,eps=1e-6):
    r=1.0/np.sqrt((a*a).mean(-1,keepdims=True)+eps);return a*r,r
def _rms_bw(a,r,dl):
    d=a.shape[-1];return r*dl-(r**3/d)*a*(dl*a).sum(-1,keepdims=True)

def init_params(rng,V,gammaB=10.0):
    sc=lambda *s:rng.normal(0,0.08,s).astype(np.float64)
    return dict(E=sc(V,32),Wk=sc(32,32),Wv=sc(32,32),Wq=sc(32,32),Wo=sc(32,32),
                O=sc(32,V),W1=sc(32,DFF),W2=sc(DFF,32),gamma=np.float64(gammaB))
BOUND={'full':('Wq','O','Wv'),'noO':('Wq','Wv'),'noV':('Wq','O'),'free':(),'QV':('Wq','Wv')}
def proj(p,mode):
    b=BOUND[mode]
    if 'Wq' in b:p['Wq'][:,H:]=p['Wk'][:,H:]
    if 'O' in b:p['O']=p['E'].T.copy()
    if 'Wv' in b:p['Wv'][:,H:]=0.0;p['Wv'][H:,H:]=np.eye(32-H)
def gradfix(g,mode):
    b=BOUND[mode]
    if 'Wq' in b:g['Wk'][:,H:]=g['Wk'][:,H:]+g['Wq'][:,H:];g['Wq'][:,H:]=0.0
    if 'O' in b:g['E']=g['E']+g['O'].T;g['O'][:]=0.0
    if 'Wv' in b:g['Wv'][:,H:]=0.0
    return g

class GateBlock:
    def __init__(self,gammaA=0.1,qctx=0.0,prenorm=True,beta=2.0,gate=0.3):
        self.gA=float(gammaA);self.qctx=float(qctx);self.prenorm=bool(prenorm)
        self.beta=float(beta);self.gate=float(gate);self.B=B_SLOTS
    @property
    def state_bytes(self):return self.B*(DK+DV)*4

    def forward(self,p,x,y,train=True):
        b,L=x.shape;RB=B_SLOTS;st=np.arange(RB)
        E,Wk,Wv,Wq,Wo,O,W1,W2=p['E'],p['Wk'],p['Wv'],p['Wq'],p['Wo'],p['O'],p['W1'],p['W2']
        gA,gB=self.gA,float(p['gamma'])
        X0=E[x]
        Hn,rn=_rms(X0) if self.prenorm else (X0,None)
        kn=Hn@Wk;vn=Hn@Wv
        kn_prev=_shift(kn,1);xp=_shift(x,1)
        Kw,valid,idxc=_gather_s(kn[:,:,:H],L,st)
        Vw,_,_=_gather_s(vn[:,:,:H],L,st)
        ZC=np.eye(self.B,dtype=kn.dtype)[np.clip(xp,0,self.B-1)]
        GkB=ZC[:,:,:,None]*kn_prev[:,:,None,H:]
        GvB=ZC[:,:,:,None]*vn[:,:,None,H:]
        CkB=_overwrite_state(GkB,ZC);CvB=_overwrite_state(GvB,ZC)
        CkA=np.zeros((b,L,self.B,H),kn.dtype);CvA=np.zeros((b,L,self.B,H),vn.dtype)
        CkA[:,:,:RB]=Kw;CvA[:,:,:RB]=Vw
        Ck=np.concatenate([CkA,CkB],-1);Cv=np.concatenate([CvA,CvB],-1)
        MnA=Ck[:,:,:,:H];MnB,invkB=_sm(Ck[:,:,:,H:])
        qd0=Hn@Wq;qd=qd0+self.qctx*_shift(qd0,1)
        qn_full,rm=_sharp(qd)
        qnA=qd[:,:,:H];qnB=qn_full[:,:,H:]
        scA=np.einsum('bljd,bld->blj',MnA,qnA)
        cosB=np.einsum('bljd,bld->blj',MnB,qnB)
        maskA=np.where(valid[None,:,:],0.0,-1e9)
        wA=_softmax(gA*scA+maskA,-1);wB=_softmax(gB*cosB,-1)
        oA=np.einsum('blj,bljd->bld',wA,Cv[:,:,:,:H])
        oB=np.einsum('blj,bljd->bld',wB,Cv[:,:,:,H:])
        if self.gate>0:
            sharp=(wB.max(-1)>self.gate)[...,None].astype(oB.dtype)
        else:sharp=np.ones_like(oB[:,:,:1])
        o=np.concatenate([oA,self.beta*oB*sharp],-1)
        X1=X0+o@Wo
        Hh,r2=_rms(X1);u=Hh@W1;act=np.maximum(u,0.0)
        X2=X1+act@W2
        HF,rF=_rms(X2);logits=HF@O
        loss,prob=_ce(logits,y)
        if not train:return dict(loss=loss,logits=logits,state_bytes=self.state_bytes)
        rows=np.arange(b)[:,None];cols=np.arange(L)[None,:]
        dl=prob.copy();dl[rows,cols,y]-=1.0;dl/=(b*L)
        g={k:np.zeros_like(z) for k,z in p.items()}
        g['O']=np.einsum('bld,blV->dV',HF,dl)
        dHF=dl@O.T;dX=_rms_bw(X2,rF,dHF)
        dact=dX@W2.T;g['W2']=np.einsum('bld,ble->de',act,dX)
        du=dact*(u>0);g['W1']=np.einsum('bld,ble->de',Hh,du)
        dX=dX+_rms_bw(X1,r2,du@W1.T)
        g['Wo']=np.einsum('bld,ble->de',o,dX)
        do=dX@Wo.T
        doA=do[:,:,:H];doB=self.beta*(do[:,:,H:]*sharp)
        dCv=np.zeros((b,L,self.B,DV))
        dCv[:,:,:,:H]=wA[:,:,:,None]*doA[:,:,None,:]
        dCv[:,:,:,H:]=wB[:,:,:,None]*doB[:,:,None,:]
        dwA=np.einsum('bljd,bld->blj',Cv[:,:,:,:H],doA)
        dwB=np.einsum('bljd,bld->blj',Cv[:,:,:,H:],doB)
        dssA=wA*(dwA-(wA*dwA).sum(-1,keepdims=True))
        dssB=wB*(dwB-(wB*dwB).sum(-1,keepdims=True))
        dscA=dssA*gA;dcosB=dssB*gB
        g['gamma']=np.float64((dssB*cosB).sum())
        dCkA=dscA[:,:,:,None]*qnA[:,:,None,:]
        dqnA=np.einsum('blj,bljd->bld',dscA,MnA)
        dMnB=dcosB[:,:,:,None]*qnB[:,:,None,:]
        dqnB=np.einsum('blj,bljd->bld',dcosB,MnB)
        dCkB=_sm_bwd(dMnB,Ck[:,:,:,H:],invkB)
        dqnB_only=np.zeros_like(qd);dqnB_only[:,:,H:]=dqnB
        dqd=_sharp_bwd(dqnB_only,qd,rm);dqd[:,:,:H]+=dqnA
        dqd0=dqd+self.qctx*_shift_bwd(dqd,1)
        dKw=dCkA[:,:,:RB];dVw=dCv[:,:,:RB,:H]
        dknA=_gather_bwd(dKw,valid,idxc,kn[:,:,:H].shape)
        dvnA=_gather_bwd(dVw,valid,idxc,vn[:,:,:H].shape)
        dGkB=_overwrite_bwd(dCkB,ZC);dGvB=_overwrite_bwd(dCv[:,:,:,H:],ZC)
        dknB_prev=(ZC[:,:,:,None]*dGkB).sum(2)
        dvnB=(ZC[:,:,:,None]*dGvB).sum(2)
        dknB=np.zeros((b,L,DK));dknB[:,:-1,H:]=dknB_prev[:,1:]
        dvn=np.zeros((b,L,DV));dvn[:,:,:H]=dvnA;dvn[:,:,H:]=dvnB
        dkn=np.zeros((b,L,DK));dkn[:,:,:H]=dknA;dkn[:,:,H:]=dknB[:,:,H:]
        g['Wk']=np.einsum('bld,blj->dj',Hn,dkn)
        g['Wq']=np.einsum('bld,blj->dj',Hn,dqd0)
        g['Wv']=np.einsum('bld,blj->dj',Hn,dvn)
        dHn=dkn@Wk.T+dqd0@Wq.T+dvn@Wv.T
        dX0=dX+(_rms_bw(X0,rn,dHn) if self.prenorm else dHn)
        np.add.at(g['E'],x,dX0)
        return dict(loss=loss,grads=g)
