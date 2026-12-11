#!/usr/bin/env python3
"""v59 · β 消融 + 零参数自然锐度门（双通道温度解耦底子）：软 A 通道管 LM 质量，锐 B 通道管精确检索。

此前所有轮次 A/B 共用 γ=10（为检索选的）。但 TF 网格最优 γ=0.1，
软平均对字符级 n-gram 平滑至关重要。内容槽天然有两组独立 softmax：
  wA = softmax(γA · cosA + mask)   γA 可小（0.1~3）
  wB = softmax(γB · cosB)          γB 保持 10（尖锐检索）
零参数 / 零状态 / 零 FLOPs 改动；γA 是固定超参，不进参数账。

底子是 v52（死参数回收，FFN dff=80，参数 12,160 = tf_best），
另带 `prenorm` 开关（零参数 RMSNorm）。
"""
import numpy as np, importlib.util as _il
_sp=_il.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_il.module_from_spec(_sp);_sp.loader.exec_module(v)
_gather_bwd=v._gather_bwd;_overwrite_state=v._overwrite_state;_overwrite_bwd=v._overwrite_bwd
_sm=v._sm;_sm_bwd=v._sm_bwd;_sharp=v._sharp;_sharp_bwd=v._sharp_bwd
_shift=v._shift;_softmax=v._softmax;_ce=v._ce
B_SLOTS=64;DK=DV=32;DFF=80;BETA=2.0

def strides(kind):
    if kind=='dense':return np.arange(64)
    s=int(kind);return np.r_[np.arange(32),32+s*np.arange(32)]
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
    return dict(E=sc(V,32),Wk=sc(32,32),Wv=sc(32,32),Wq=sc(32,32),
                O=sc(32,V),W1=sc(32,DFF),W2=sc(DFF,32),gamma=np.float64(gammaB))

BOUND={'full':('Wq','O','Wv'),'noO':('Wq','Wv'),'noQ':('O','Wv'),
       'noV':('Wq','O'),'free':(),
       'onlyQ':('Wq',),'onlyO':('O',),'onlyV':('Wv',),
       'QO':('Wq','O'),'QV':('Wq','Wv'),'OV':('O','Wv')}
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

class TempBlock:
    def __init__(self,gammaA=1.0,qctx=0.0,half=16,prenorm=True,stride_kind='dense',beta=2.0,gate=0.0):
        self.gA=float(gammaA);self.qctx=float(qctx);self.H=int(half);self.beta=float(beta);self.gate=float(gate)
        self.prenorm=bool(prenorm);self.stride=strides(stride_kind);self.B=B_SLOTS
    @property
    def state_bytes(self):return self.B*(DK+DV)*4

    def forward(self,p,x,y,train=True):
        b,L=x.shape;RB=B_SLOTS;H=self.H;st=self.stride
        E,Wk,Wv,Wq,O,W1,W2=p['E'],p['Wk'],p['Wv'],p['Wq'],p['O'],p['W1'],p['W2']
        gA,gB=self.gA,float(p['gamma'])
        sharp=None
        X0=E[x]
        Hn,rn=_rms(X0) if self.prenorm else (X0,None)
        kn=Hn@Wk;vn=Hn@Wv
        kn_prev=_shift(kn,1);xp=_shift(x,1)
        Kw,valid,idxc=_gather_s(kn[:,:,:H],L,st)
        Vw,_,_=_gather_s(vn[:,:,:H],L,st)
        jC=np.clip(xp,0,self.B-1)
        ZC=np.eye(self.B,dtype=kn.dtype)[jC]
        GkB=ZC[:,:,:,None]*kn_prev[:,:,None,H:]
        GvB=ZC[:,:,:,None]*vn[:,:,None,H:]
        CkB=_overwrite_state(GkB,ZC);CvB=_overwrite_state(GvB,ZC)
        CkA=np.zeros((b,L,self.B,H),kn.dtype);CvA=np.zeros((b,L,self.B,H),vn.dtype)
        CkA[:,:,:RB]=Kw;CvA[:,:,:RB]=Vw
        Ck=np.concatenate([CkA,CkB],axis=-1);Cv=np.concatenate([CvA,CvB],axis=-1)
        MnA,invkA=_sm(Ck[:,:,:,:H]);MnB,invkB=_sm(Ck[:,:,:,H:])
        qd0=Hn@Wq
        qd=qd0+self.qctx*_shift(qd0,1)
        qn_full,rm=_sharp(qd)
        qnA=qn_full[:,:,:H];qnB=qn_full[:,:,H:]
        cosA=np.einsum('bljd,bld->blj',MnA,qnA);cosB=np.einsum('bljd,bld->blj',MnB,qnB)
        maskA=np.zeros((b,L,self.B),cosA.dtype)
        maskA[:,:,:RB]=np.where(valid[None,:,:],0.0,-1e9)
        wA=_softmax(gA*cosA+maskA,axis=-1)      # 软：局部平滑统计
        wB=_softmax(gB*cosB,axis=-1)            # 锐：精确检索
        oA=np.einsum('blj,bljd->bld',wA,Cv[:,:,:,:H])
        oB=np.einsum('blj,bljd->bld',wB,Cv[:,:,:,H:])
        if self.gate>0:
            # 零参数自然锐度门：wB 尖锐才认为当前是检索型 query
            sharp=(wB.max(-1)>self.gate)[...,None].astype(oB.dtype)
            o=np.concatenate([oA,self.beta*oB*sharp],axis=-1)
        else:
            o=np.concatenate([oA,self.beta*oB],axis=-1)
        X1=X0+o
        Hh,r2=_rms(X1);u=Hh@W1;act=np.maximum(u,0.0)
        X2=X1+act@W2
        HF,rF=_rms(X2)
        logits=HF@O
        loss,prob=_ce(logits,y)
        if not train:return dict(loss=loss,logits=logits,wA=wA,wB=wB,state_bytes=self.state_bytes)
        rows=np.arange(b)[:,None];cols=np.arange(L)[None,:]
        dl=prob.copy();dl[rows,cols,y]-=1.0;dl/=(b*L)
        g={k:np.zeros_like(z) for k,z in p.items()}
        g['O']=np.einsum('bld,blV->dV',HF,dl)
        dHF=dl@O.T;dX=_rms_bw(X2,rF,dHF)
        dact=dX@W2.T;g['W2']=np.einsum('bld,ble->de',act,dX)
        du=dact*(u>0);g['W1']=np.einsum('bld,ble->de',Hh,du)
        dX=dX+_rms_bw(X1,r2,du@W1.T)
        do=dX.copy()
        doA=do[:,:,:H];doB=self.beta*(do[:,:,H:]*sharp) if self.gate>0 else self.beta*do[:,:,H:]
        dCv=np.zeros((b,L,self.B,DV),Cv.dtype)
        dCv[:,:,:,:H]=wA[:,:,:,None]*doA[:,:,None,:]
        dCv[:,:,:,H:]=wB[:,:,:,None]*doB[:,:,None,:]
        dwA=np.einsum('bljd,bld->blj',Cv[:,:,:,:H],doA)
        dwB=np.einsum('bljd,bld->blj',Cv[:,:,:,H:],doB)
        dssA=wA*(dwA-(wA*dwA).sum(-1,keepdims=True))
        dssB=wB*(dwB-(wB*dwB).sum(-1,keepdims=True))
        dcosA=dssA*gA;dcosB=dssB*gB
        g['gamma']=np.float64((dssB*cosB).sum())   # γA 固定，无梯度
        dMnA=dcosA[:,:,:,None]*qnA[:,:,None,:]
        dMnB=dcosB[:,:,:,None]*qnB[:,:,None,:]
        dqnA=np.einsum('blj,bljd->bld',dcosA,MnA)
        dqnB=np.einsum('blj,bljd->bld',dcosB,MnB)
        dCkA=_sm_bwd(dMnA,Ck[:,:,:,:H],invkA)
        dCkB=_sm_bwd(dMnB,Ck[:,:,:,H:],invkB)
        dqn_full=np.zeros_like(qd)
        dqn_full[:,:,:H]=dqnA;dqn_full[:,:,H:]=dqnB
        dqd=_sharp_bwd(dqn_full,qd,rm)
        dqd0=dqd+self.qctx*_shift_bwd(dqd,1)
        dKw=dCkA[:,:,:RB];dVw=dCv[:,:,:RB,:H]
        dknA=_gather_bwd(dKw,valid,idxc,kn[:,:,:H].shape)
        dvnA=_gather_bwd(dVw,valid,idxc,vn[:,:,:H].shape)
        dGkB=_overwrite_bwd(dCkB,ZC);dGvB=_overwrite_bwd(dCv[:,:,:,H:],ZC)
        dknB_prev=(ZC[:,:,:,None]*dGkB).sum(2)
        dvnB=(ZC[:,:,:,None]*dGvB).sum(2)
        dknB=np.zeros((b,L,DK),kn.dtype);dknB[:,:-1,H:]=dknB_prev[:,1:]
        dvn=np.zeros((b,L,DV),vn.dtype)
        dvn[:,:,:H]=dvnA;dvn[:,:,H:]=dvnB
        dkn=np.zeros((b,L,DK),kn.dtype)
        dkn[:,:,:H]=dknA;dkn[:,:,H:]=dknB[:,:,H:]
        g['Wk']=np.einsum('bld,blj->dj',Hn,dkn)
        g['Wq']=np.einsum('bld,blj->dj',Hn,dqd0)
        g['Wv']=np.einsum('bld,blj->dj',Hn,dvn)
        dHn=dkn@Wk.T+dqd0@Wq.T+dvn@Wv.T
        dX0=dX+(_rms_bw(X0,rn,dHn) if self.prenorm else dHn)
        np.add.at(g['E'],x,dX0)
        return dict(loss=loss,grads=g)
