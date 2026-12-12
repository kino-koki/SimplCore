#!/usr/bin/env python3
"""v72 · 零状态成本杠杆：把状态里从未被读出的 fast-weight 信息接进读出端。

v69 诊断：已知高效架构赢在「累积式 fast-weight 状态组织」——
`S=Σ_s v_s⊗k_s`（32×32），读出 `o=S q/√32`。
我们状态是 `Ck (64×32)` + `Cv (64×32)` = 4096 float = 16,384 B（是对方 4×），
但**只用 softmax(wB) 加权平均 Cv**，Ck 除算 cos 外从未参与读出 ⇒
等于把 4× 的状态压成一个 32 维加权平均，信息在读出端被浪费。

本轮**不加一个 bit、不加一个参数、不改写入/状态组织/qctx/训练日程**，
只把已有状态里现成的 `Σ_j Ck[j]⊗Cv[j]` 用线性核接出来：

    s   = <Ck, qn_full> / √DK            # (b,L,64) 线性核分数
    oF  = <s, Cv>                        # (b,L,32) = (CkᵀCv) q / √DK
    X1  = X0 + o + α·oF

这与 KnownBlock 的 `P=<k,q>/√32` 同构，是**读出增强**而非新状态。
`fmode` 为零参数读出调度：`full`=全通道叠加 / `A`=只加到软统计半通道 /
`gate`=只在非检索型 token 启用（用 wB 锐度自然门，stop-grad）/ `Agate`=两者同时。
这是**读出增强**而非新状态：
- 状态仍 16,384 B 恒定，参数仍 12,160（α 是结构常数，无梯度）
- FLOPs O(L·B·D) 同阶，softmax 仍只对 64 槽（无 QKᵀ / 无 (L,L) 分数）
- 严格因果、前缀可加、B 通道锐检索逐位不变
- 纯度：非 Transformer，属线性 fast-weight / delta-rule 族

由 v68_step/core_v68.py 精确注入生成，其余逐位一致。
"""
import numpy as np, importlib.util as _il
_sp=_il.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_il.module_from_spec(_sp);_sp.loader.exec_module(v)
_ce=v._ce;_softmax=v._softmax
B_SLOTS=64;DK=32;DV=32;DFF=80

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
_shift=v._shift;_sm=v._sm;_sm_bwd=v._sm_bwd;_gather_bwd=v._gather_bwd
_overwrite_state=v._overwrite_state;_overwrite_bwd=v._overwrite_bwd
_sharp=v._sharp;_sharp_bwd=v._sharp_bwd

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

class FastReadBlock:
    def __init__(self,gammaA=0.1,qctx=0.0,half=16,prenorm=True,
                 stride_kind='dense',beta=2.0,gate=0.0,alpha=0.0,
                 fmode='full',fgate=0.5):
        self.gA=float(gammaA);self.qctx=float(qctx);self.H=int(half);self.beta=float(beta)
        self.gate=float(gate);self.alpha=float(alpha)
        self.fmode=str(fmode);self.fgate=float(fgate)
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
        wA=_softmax(gA*cosA+maskA,axis=-1)
        wB=_softmax(gB*cosB,axis=-1)
        oA=np.einsum('blj,bljd->bld',wA,Cv[:,:,:,:H])
        oB=np.einsum('blj,bljd->bld',wB,Cv[:,:,:,H:])
        if self.gate>0:
            sharp=(wB.max(-1)>self.gate)[...,None].astype(oB.dtype)
            o=np.concatenate([oA,self.beta*oB*sharp],axis=-1)
        else:
            o=np.concatenate([oA,self.beta*oB],axis=-1)
        # ---- 零状态 fast-weight 读出：用状态里现成的 Σ Ck⊗Cv ----
        sf=np.einsum('bljd,bld->blj',Ck,qn_full)/np.sqrt(DK)   # (b,L,64)
        oF=np.einsum('blj,bljd->bld',sf,Cv)                    # (b,L,32)
        # 零参数读出调度：A 半通道截断 / 非检索型 token 门（stop-grad）
        oFadd=oF.copy();sharpF=None
        if self.fmode in ('A','Agate'):oFadd[:,:,H:]=0.0
        if self.fmode in ('gate','Agate'):
            sharpF=(wB.max(-1)>self.fgate)[...,None].astype(oF.dtype)
            oFadd=oFadd*(1.0-sharpF)
        o=o+self.alpha*oFadd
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
        # ---- oF 分支反传（累加到已有梯度上）----
        doF=self.alpha*do
        if self.fmode in ('gate','Agate'):doF=doF*(1.0-sharpF)
        if self.fmode in ('A','Agate'):doF[:,:,H:]=0.0
        dsf=np.einsum('bld,bljd->blj',doF,Cv)
        dCvF=np.einsum('blj,bld->bljd',sf,doF)
        dCkF=dsf[:,:,:,None]*qn_full[:,:,None,:]/np.sqrt(DK)
        dqF=np.einsum('blj,bljd->bld',dsf,Ck)/np.sqrt(DK)
        doA=do[:,:,:H];doB=self.beta*(do[:,:,H:]*sharp) if self.gate>0 else self.beta*do[:,:,H:]
        dCv=np.zeros((b,L,self.B,DV),Cv.dtype)
        dCv[:,:,:,:H]=wA[:,:,:,None]*doA[:,:,None,:]
        dCv[:,:,:,H:]=wB[:,:,:,None]*doB[:,:,None,:]
        dCv+=dCvF
        dwA=np.einsum('bljd,bld->blj',Cv[:,:,:,:H],doA)
        dwB=np.einsum('bljd,bld->blj',Cv[:,:,:,H:],doB)
        dssA=wA*(dwA-(wA*dwA).sum(-1,keepdims=True))
        dssB=wB*(dwB-(wB*dwB).sum(-1,keepdims=True))
        dcosA=dssA*gA;dcosB=dssB*gB
        g['gamma']=np.float64((dssB*cosB).sum())
        dMnA=dcosA[:,:,:,None]*qnA[:,:,None,:]
        dMnB=dcosB[:,:,:,None]*qnB[:,:,None,:]
        dqnA=np.einsum('blj,bljd->bld',dcosA,MnA)
        dqnB=np.einsum('blj,bljd->bld',dcosB,MnB)
        dCkA=_sm_bwd(dMnA,Ck[:,:,:,:H],invkA)
        dCkB=_sm_bwd(dMnB,Ck[:,:,:,H:],invkB)
        dCkA+=dCkF[:,:,:,:H];dCkB+=dCkF[:,:,:,H:]
        dqn_full=np.zeros_like(qd)
        dqn_full[:,:,:H]=dqnA;dqn_full[:,:,H:]=dqnB
        dqn_full+=dqF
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
