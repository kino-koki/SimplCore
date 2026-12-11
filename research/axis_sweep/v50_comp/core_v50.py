#!/usr/bin/env python3
"""v50 · 内容槽 + 与完整 Transformer 同等组件（残差 / FFN / RMSNorm）。

参数 12,160 = tf_best 12,160，逐位对齐；唯一差异仍是 mixer 聚合规则：
  softmax 对 B=64 定容槽 (b,L,B)  vs  (b,L,L) 全序列。
常驻状态仍 O(1) 16,384 B；严格因果、前缀可加继承 v34。

结构：
  X0 = E[x]
  o  = 内容槽读出 (b,L,32)      ← 与 v34 完全相同的 mixer
  X1 = X0 + o                  ← 残差 1（零参数）
  H  = rms(X1); X2 = X1 + relu(H@W1)@W2   ← FFN + 残差 2
  logits = rms(X2) @ O

mixer 的 forward/反传**逐行复用 v34_dual/core.py**（辅助函数 + 124–162 行），
只把 head 从 `o@O` 换成上面这段，避免重写引入反传 bug。
"""
import numpy as np, importlib.util as _il
_sp=_il.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_il.module_from_spec(_sp);_sp.loader.exec_module(v)
B_SLOTS=v.B_SLOTS;DK=v.DK;DV=v.DV;HALF=v.HALF
_gather=v._gather;_gather_bwd=v._gather_bwd
_overwrite_state=v._overwrite_state;_overwrite_bwd=v._overwrite_bwd
_sm=v._sm;_sm_bwd=v._sm_bwd;_sharp=v._sharp;_sharp_bwd=v._sharp_bwd
_shift=v._shift;_softmax=v._softmax;_ce=v._ce
DFF=32;BETA=2.0

def init_params(rng,V,gamma=5.0):
    sc=lambda *s:rng.normal(0,0.08,s).astype(np.float64)
    return dict(E=sc(V,32),Wk=sc(32,64),Wv=sc(32,64),Wq=sc(32,64),
                O=sc(32,V),W1=sc(32,DFF),W2=sc(DFF,32),gamma=np.float64(gamma))

def _rms(a,eps=1e-6):
    r=1.0/np.sqrt((a*a).mean(-1,keepdims=True)+eps);return a*r,r
def _rms_bw(a,r,dl):
    d=a.shape[-1];return r*dl-(r**3/d)*a*(dl*a).sum(-1,keepdims=True)

class ContentBlock:
    def __init__(self,rec_B=64):
        self.rec_B=int(rec_B);self.B=B_SLOTS
    @property
    def state_bytes(self):return self.B*(DK+DV)*4

    def forward(self,p,x,y,train=True):
        b,L=x.shape;RB=self.rec_B
        E,Wk,Wv,Wq,O,W1,W2=p['E'],p['Wk'],p['Wv'],p['Wq'],p['O'],p['W1'],p['W2']
        X=E[x]
        kn=(X@Wk)[:,:,:DK];vn=(X@Wv)[:,:,:DV]
        kn_prev=_shift(kn,1);xp=_shift(x,1)
        Kw,valid,idxc=_gather(kn[:,:,:HALF],L,RB)
        Vw,_,_=_gather(vn[:,:,:HALF],L,RB)
        jC=np.clip(xp,0,self.B-1)
        ZC=np.eye(self.B,dtype=kn.dtype)[jC]
        GkB=ZC[:,:,:,None]*kn_prev[:,:,None,HALF:]
        GvB=ZC[:,:,:,None]*vn[:,:,None,HALF:]
        CkB=_overwrite_state(GkB,ZC);CvB=_overwrite_state(GvB,ZC)
        CkA=np.zeros((b,L,self.B,HALF),kn.dtype);CvA=np.zeros((b,L,self.B,HALF),vn.dtype)
        CkA[:,:,:RB]=Kw;CvA[:,:,:RB]=Vw
        Ck=np.concatenate([CkA,CkB],axis=-1);Cv=np.concatenate([CvA,CvB],axis=-1)
        MnA,invkA=_sm(Ck[:,:,:,:HALF]);MnB,invkB=_sm(Ck[:,:,:,HALF:])
        qd=(X@Wq)[:,:,:DK];qn_full,rm=_sharp(qd)
        qnA=qn_full[:,:,:HALF];qnB=qn_full[:,:,HALF:]
        cosA=np.einsum('bljd,bld->blj',MnA,qnA);cosB=np.einsum('bljd,bld->blj',MnB,qnB)
        maskA=np.zeros((b,L,self.B),cosA.dtype)
        maskA[:,:,:RB]=np.where(valid[None,:,:],0.0,-1e9)
        wA=_softmax(float(p['gamma'])*cosA+maskA,axis=-1)
        wB=_softmax(float(p['gamma'])*cosB,axis=-1)
        oA=np.einsum('blj,bljd->bld',wA,Cv[:,:,:,:HALF])
        oB=np.einsum('blj,bljd->bld',wB,Cv[:,:,:,HALF:])
        o=np.concatenate([oA,BETA*oB],axis=-1)
        # ---- 新 head（与完整 Transformer 同等组件）----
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
        dHF=dl@O.T
        dX=_rms_bw(X2,rF,dHF)
        dact=dX@W2.T;g['W2']=np.einsum('bld,ble->de',act,dX)
        du=dact*(u>0);g['W1']=np.einsum('bld,ble->de',H,du)
        dX=dX+_rms_bw(X1,r2,du@W1.T)
        # ---- 以下逐行复用 v34 mixer 反传，do := 残差分支梯度 dX ----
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
        dKw=dCkA[:,:,:RB];dVw=dCv[:,:,:RB,:HALF]
        dknA=_gather_bwd(dKw,valid,idxc,kn[:,:,:HALF].shape)
        dvnA=_gather_bwd(dVw,valid,idxc,vn[:,:,:HALF].shape)
        dGkB=_overwrite_bwd(dCkB,ZC);dGvB=_overwrite_bwd(dCv[:,:,:,HALF:],ZC)
        dknB_prev=(ZC[:,:,:,None]*dGkB).sum(2)
        dvnB=(ZC[:,:,:,None]*dGvB).sum(2)
        dknB=np.zeros((b,L,DK),kn.dtype)
        dknB[:,:-1,HALF:]=dknB_prev[:,1:]
        dvn=np.zeros((b,L,DV),vn.dtype)
        dvn[:,:,:HALF]=dvnA;dvn[:,:,HALF:]=dvnB
        dkn=np.zeros((b,L,DK),kn.dtype)
        dkn[:,:,:HALF]=dknA;dkn[:,:,HALF:]=dknB[:,:,HALF:]
        Wk_k,Wq_k,Wv_v=Wk[:,:DK],Wq[:,:DK],Wv[:,:DV]
        g['Wk'][:,:DK]=np.einsum('bld,blj->dj',X,dkn)
        g['Wq'][:,:DK]=np.einsum('bld,blj->dj',X,dqd)
        g['Wv'][:,:DV]=np.einsum('bld,blj->dj',X,dvn)
        # 残差：X 同时收 head 的 dX 与 mixer 反传的 dX
        dX=dX+dkn@Wk_k.T+dqd@Wq_k.T+dvn@Wv_v.T
        np.add.at(g['E'],x,dX)
        return dict(loss=loss,grads=g)
