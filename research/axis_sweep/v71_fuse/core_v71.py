#!/usr/bin/env python3
"""v71 · 攻 Pareto 前沿：在同一份 16,384 B 状态里把 A 通道改成累积 fast-weight 组织。

v70 结论：已知高效架构赢在「累积式 fast-weight 状态组织」，我们用 4× 状态
却存「64 个定容槽 + 窗口谱基」，信息密度更低；而 qctx 只能拿检索换质量。

本轮**不扩一个 bit、不加一个参数、不改 B 通道**，只把 A 通道（软局部统计）
的写入从「最近 RB 个位置的谱基 _gather_s」换成
「按内容 bin 的指数累积」：

    CkA[t,j,:] = Σ_{s≤t} λ^{t-s} · Z[s,j] · k_s[:H]
    Z[t,j]     = onehot(x_t mod B)

这与 v69 已知架构的累积 fast-weight 同构（递推态 `S_t=λS_{t-1}+G_t`），
差别只在散射到 B 个内容 bin 而不是一个 32×32 矩阵；训练用循环递推展开，
不物化 (L,L) 前缀积矩阵。
状态仍是 64 槽 ×(32+32)×4 = 16,384 B，FLOPs 仍 O(L·B)（训练展开 (L,L) 前缀积，
与 v69 口径一致），参数仍 12,160，B 通道锐检索逐位不变。

纯度：非 Transformer、无 QKᵀ 全序列分数、softmax 只对 64 槽、严格因果。
λ 是结构常数（无梯度、不计入参数）。
"""
import numpy as np, importlib.util as _il
_sp=_il.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_il.module_from_spec(_sp);_sp.loader.exec_module(v)
_ce=v._ce;_softmax=v._softmax
_sp2=_il.spec_from_file_location('_v66c','/data/workspace/v66_tune/core_v66.py')
c66=_il.module_from_spec(_sp2);_sp2.loader.exec_module(c66)
B_SLOTS=c66.B_SLOTS;DK=c66.DK;DV=c66.DV;DFF=c66.DFF
_rms=c66._rms;_rms_bw=c66._rms_bw;_shift=c66._shift if hasattr(c66,'_shift') else None
# v66 从 v34 导入 _shift / _sm / _gather_s 等，直接从 v34 拿
_shift=v._shift;_shift_bwd=c66._shift_bwd;_sm=v._sm;_sm_bwd=v._sm_bwd
_gather_s=c66._gather_s;_gather_bwd=v._gather_bwd
_overwrite_state=v._overwrite_state;_overwrite_bwd=v._overwrite_bwd
_sharp=v._sharp;_sharp_bwd=v._sharp_bwd

def _accum(G,lam):
    """按内容 bin 的指数累积：S_t = lam*S_{t-1} + G_t（递推态 O(1)）。"""
    b,L,Bh,d=G.shape;out=np.empty_like(G);S=np.zeros((b,Bh,d),G.dtype)
    for t in range(L):
        S=lam*S+G[:,t];out[:,t]=S
    return out
def _accum_bwd(dR,lam):
    b,L,Bh,d=dR.shape;dG=np.empty_like(dR);A=np.zeros((b,Bh,d),dR.dtype)
    for t in range(L-1,-1,-1):
        A=dR[:,t]+lam*A;dG[:,t]=A
    return dG
strides=c66.strides
init_params=c66.init_params
BOUND=c66.BOUND;proj=c66.proj;gradfix=c66.gradfix

class FusedBlock:
    def __init__(self,gammaA=1.0,qctx=0.0,half=16,prenorm=True,beta=2.0,
                 gate=0.0,lam=0.9,stride_kind='dense'):
        self.gA=float(gammaA);self.qctx=float(qctx);self.H=int(half);self.beta=float(beta)
        self.gate=float(gate);self.lam=float(lam);self.prenorm=bool(prenorm)
        self.stride=strides(stride_kind);self.B=B_SLOTS
    @property
    def state_bytes(self):return self.B*(DK+DV)*4

    def forward(self,p,x,y,train=True):
        b,L=x.shape;RB=B_SLOTS;H=self.H;st=self.stride
        E,Wk,Wv,Wq,O,W1,W2=p['E'],p['Wk'],p['Wv'],p['Wq'],p['O'],p['W1'],p['W2']
        gA,gB=self.gA,float(p['gamma'])
        X0=E[x]
        Hn,rn=_rms(X0) if self.prenorm else (X0,None)
        kn=Hn@Wk;vn=Hn@Wv
        # ---- A 通道：按内容 bin 的指数累积（替代窗口谱基）----
        ZA=np.eye(self.B,dtype=kn.dtype)[np.clip(x,0,self.B-1)]      # (b,L,B)
        GkA=ZA[:,:,:,None]*kn[:,:,None,:H]
        GvA=ZA[:,:,:,None]*vn[:,:,None,:H]
        CkA=_accum(GkA,self.lam)
        CvA=_accum(GvA,self.lam)
        # ---- B 通道：覆盖式锐检索，逐位不变 ----
        kn_prev=_shift(kn,1);xp=_shift(x,1)
        jC=np.clip(xp,0,self.B-1)
        ZC=np.eye(self.B,dtype=kn.dtype)[jC]
        GkB=ZC[:,:,:,None]*kn_prev[:,:,None,H:]
        GvB=ZC[:,:,:,None]*vn[:,:,None,H:]
        CkB=_overwrite_state(GkB,ZC);CvB=_overwrite_state(GvB,ZC)
        Ck=np.concatenate([CkA,CkB],axis=-1);Cv=np.concatenate([CvA,CvB],axis=-1)
        MnA,invkA=_sm(Ck[:,:,:,:H]);MnB,invkB=_sm(Ck[:,:,:,H:])
        qd0=Hn@Wq
        qd=qd0+self.qctx*_shift(qd0,1)
        qn_full,rm=_sharp(qd)
        qnA=qn_full[:,:,:H];qnB=qn_full[:,:,H:]
        cosA=np.einsum('bljd,bld->blj',MnA,qnA);cosB=np.einsum('bljd,bld->blj',MnB,qnB)
        wA=_softmax(gA*cosA,axis=-1)
        wB=_softmax(gB*cosB,axis=-1)
        oA=np.einsum('blj,bljd->bld',wA,Cv[:,:,:,:H])
        oB=np.einsum('blj,bljd->bld',wB,Cv[:,:,:,H:])
        sharp=None
        if self.gate>0:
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
        g['gamma']=np.float64((dssB*cosB).sum())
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
        # ---- A 通道累积反传（AA 的转置）----
        dGkA=_accum_bwd(dCkA,self.lam)
        dGvA=_accum_bwd(dCv[:,:,:,:H],self.lam)
        dknA=(ZA[:,:,:,None]*dGkA).sum(2)
        dvnA=(ZA[:,:,:,None]*dGvA).sum(2)
        # ---- B 通道覆盖反传，逐位不变 ----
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
