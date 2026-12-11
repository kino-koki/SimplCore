#!/usr/bin/env python3
"""v51 · 在**同一份 16,384 B 状态**里重组信息，攻通用 LM 质量轴。

三个零成本/等预算杠杆（都保 O(1) 状态、O(L·B) FLOPs、softmax 只对 B=64 槽）：
1. `stride`：A 通道 recency 的时间分层。原版 64 槽覆盖最近 64 个位置；
   tiered 版前 32 槽精确存 0..31，后 32 槽按步长 s 抽 32+s..32+31s，
   覆盖到 ~126 个位置 ⇒ 与完整 TF 的 L=128 视野对齐，**不增一个字节**。
2. `qctx`：query 加前一 token 的投影（2-gram 查询），零参数。
3. `bind` 模式：p1 三条绑定可分别放开，释放自由度给质量轴，
   参数存储仍 12,160 不变。

mixer 反传逐行复用 v34（只泛化 _gather 的 stride 与 qctx 的 shift），
head 复用 v50（残差 + FFN + RMSNorm）。
"""
import numpy as np, importlib.util as _il
_sp=_il.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_il.module_from_spec(_sp);_sp.loader.exec_module(v)
B_SLOTS=v.B_SLOTS;DK=v.DK;DV=v.DV;HALF=v.HALF
_gather_bwd=v._gather_bwd;_overwrite_state=v._overwrite_state;_overwrite_bwd=v._overwrite_bwd
_sm=v._sm;_sm_bwd=v._sm_bwd;_sharp=v._sharp;_sharp_bwd=v._sharp_bwd
_shift=v._shift;_softmax=v._softmax;_ce=v._ce
DFF=32;BETA=2.0;RB=64

def strides(kind):
    if kind=='dense':return np.arange(RB)
    s=int(kind)
    return np.r_[np.arange(32),32+s*np.arange(32)]

def _gather_s(A,L,st):
    # 与 v34._gather 同布局：idxc (L,RB)，A[:,idxc,:] → (b,L,RB,d)
    idx=np.arange(L)[:,None]-st[None,:]
    valid=idx>=0;idxc=np.clip(idx,0,L-1)
    return A[:,idxc,:]*valid[None,:,:,None],valid,idxc

def _shift_bwd(dy,k=1):
    o=np.zeros_like(dy)
    if k<dy.shape[1]:o[:,:-k]=dy[:,k:]
    return o

def init_params(rng,V,gamma=10.0):
    sc=lambda *s:rng.normal(0,0.08,s).astype(np.float64)
    return dict(E=sc(V,32),Wk=sc(32,64),Wv=sc(32,64),Wq=sc(32,64),
                O=sc(32,V),W1=sc(32,DFF),W2=sc(DFF,32),gamma=np.float64(gamma))

BOUND={'full':('Wq','O','Wv'),'noO':('Wq','Wv'),'noQ':('O','Wv'),
       'noV':('Wq','O'),'free':()}
def proj(p,mode):
    b=BOUND[mode]
    if 'Wq' in b:p['Wq']=p['Wk']
    if 'O' in b:p['O']=p['E'].T.copy()
    if 'Wv' in b:p['Wv'][:,:DV]=np.eye(DV,dtype=p['Wv'].dtype)
def gradfix(g,mode):
    b=BOUND[mode]
    if 'Wq' in b:g['Wk']=g['Wk']+g['Wq'];g['Wq'][:]=0.0
    if 'O' in b:g['E']=g['E']+g['O'].T;g['O'][:]=0.0
    if 'Wv' in b:g['Wv'][:,:DV]=0.0
    return g

def _rms(a,eps=1e-6):
    r=1.0/np.sqrt((a*a).mean(-1,keepdims=True)+eps);return a*r,r
def _rms_bw(a,r,dl):
    d=a.shape[-1];return r*dl-(r**3/d)*a*(dl*a).sum(-1,keepdims=True)

class WinBlock:
    def __init__(self,stride_kind='dense',qctx=0.0):
        self.stride=strides(stride_kind);self.qctx=float(qctx);self.B=B_SLOTS
    @property
    def state_bytes(self):return self.B*(DK+DV)*4

    def forward(self,p,x,y,train=True):
        b,L=x.shape;RB=B_SLOTS;st=self.stride
        E,Wk,Wv,Wq,O,W1,W2=p['E'],p['Wk'],p['Wv'],p['Wq'],p['O'],p['W1'],p['W2']
        X=E[x]
        kn=(X@Wk)[:,:,:DK];vn=(X@Wv)[:,:,:DV]
        kn_prev=_shift(kn,1);xp=_shift(x,1)
        Kw,valid,idxc=_gather_s(kn[:,:,:HALF],L,st)
        Vw,_,_=_gather_s(vn[:,:,:HALF],L,st)
        jC=np.clip(xp,0,self.B-1)
        ZC=np.eye(self.B,dtype=kn.dtype)[jC]
        GkB=ZC[:,:,:,None]*kn_prev[:,:,None,HALF:]
        GvB=ZC[:,:,:,None]*vn[:,:,None,HALF:]
        CkB=_overwrite_state(GkB,ZC);CvB=_overwrite_state(GvB,ZC)
        CkA=np.zeros((b,L,self.B,HALF),kn.dtype);CvA=np.zeros((b,L,self.B,HALF),vn.dtype)
        CkA[:,:,:RB]=Kw;CvA[:,:,:RB]=Vw
        Ck=np.concatenate([CkA,CkB],axis=-1);Cv=np.concatenate([CvA,CvB],axis=-1)
        MnA,invkA=_sm(Ck[:,:,:,:HALF]);MnB,invkB=_sm(Ck[:,:,:,HALF:])
        qd0=(X@Wq)[:,:,:DK]
        qd=qd0+self.qctx*_shift(qd0,1)
        qn_full,rm=_sharp(qd)
        qnA=qn_full[:,:,:HALF];qnB=qn_full[:,:,HALF:]
        cosA=np.einsum('bljd,bld->blj',MnA,qnA);cosB=np.einsum('bljd,bld->blj',MnB,qnB)
        maskA=np.zeros((b,L,self.B),cosA.dtype)
        maskA[:,:,:RB]=np.where(valid[None,:,:],0.0,-1e9)
        wA=_softmax(float(p['gamma'])*cosA+maskA,axis=-1)
        wB=_softmax(float(p['gamma'])*cosB,axis=-1)
        oA=np.einsum('blj,bljd->bld',wA,Cv[:,:,:,:HALF])
        oB=np.einsum('blj,bljd->bld',wB,Cv[:,:,:,HALF:])
        o=np.concatenate([oA,BETA*oB],axis=-1)
        X1=X+o
        H,r2=_rms(X1);u=H@W1;act=np.maximum(u,0.0)
        X2=X1+act@W2
        HF,rF=_rms(X2)
        logits=HF@O
        loss,prob=_ce(logits,y)
        if not train:return dict(loss=loss,logits=logits,wA=wA,wB=wB,Ck=Ck,Cv=Cv,
                                state_bytes=self.state_bytes)
        rows=np.arange(b)[:,None];cols=np.arange(L)[None,:]
        dl=prob.copy();dl[rows,cols,y]-=1.0;dl/=(b*L)
        g={k:np.zeros_like(z) for k,z in p.items()}
        g['O']=np.einsum('bld,blV->dV',HF,dl)
        dHF=dl@O.T;dX=_rms_bw(X2,rF,dHF)
        dact=dX@W2.T;g['W2']=np.einsum('bld,ble->de',act,dX)
        du=dact*(u>0);g['W1']=np.einsum('bld,ble->de',H,du)
        dX=dX+_rms_bw(X1,r2,du@W1.T)
        do=dX.copy()
        doA=do[:,:,:HALF];doB=BETA*do[:,:,HALF:]
        dCv=np.zeros((b,L,self.B,DV),Cv.dtype)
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
        dqd0=dqd+self.qctx*_shift_bwd(dqd,1)
        dKw=dCkA[:,:,:RB];dVw=dCv[:,:,:RB,:HALF]
        dknA=_gather_bwd(dKw,valid,idxc,kn[:,:,:HALF].shape)
        dvnA=_gather_bwd(dVw,valid,idxc,vn[:,:,:HALF].shape)
        dGkB=_overwrite_bwd(dCkB,ZC);dGvB=_overwrite_bwd(dCv[:,:,:,HALF:],ZC)
        dknB_prev=(ZC[:,:,:,None]*dGkB).sum(2)
        dvnB=(ZC[:,:,:,None]*dGvB).sum(2)
        dknB=np.zeros((b,L,DK),kn.dtype);dknB[:,:-1,HALF:]=dknB_prev[:,1:]
        dvn=np.zeros((b,L,DV),vn.dtype)
        dvn[:,:,:HALF]=dvnA;dvn[:,:,HALF:]=dvnB
        dkn=np.zeros((b,L,DK),kn.dtype)
        dkn[:,:,:HALF]=dknA;dkn[:,:,HALF:]=dknB[:,:,HALF:]
        Wk_k,Wq_k,Wv_v=Wk[:,:DK],Wq[:,:DK],Wv[:,:DV]
        g['Wk'][:,:DK]=np.einsum('bld,blj->dj',X,dkn)
        g['Wq'][:,:DK]=np.einsum('bld,blj->dj',X,dqd0)
        g['Wv'][:,:DV]=np.einsum('bld,blj->dj',X,dvn)
        dX=dX+dkn@Wk_k.T+dqd0@Wq_k.T+dvn@Wv_v.T
        np.add.at(g['E'],x,dX)
        return dict(loss=loss,grads=g)
