#!/usr/bin/env python3
"""v60 · 等参数 + 同位宽 **双块堆叠**（最后一个结构杠杆）。

参数 12,160 = tf_best；状态 16,384 B = 之前逐字节相同（每块 8,192 B）：
  E(62,32)1984 + O(32,62)1984 + 2×[Wk/Wv/Wq(32,16)=1536 + Wo(16,32)=512
                                  + W1(32,32)/W2(32,32)=2048] = 12,160
  每块状态 = 64 槽 × (16+16) × 4 = 8,192 B

每块：RMSNorm → 定容槽 mixer（两组独立 softmax，只对 B=64 槽）
      → Wo → 残差 → RMSNorm → FFN(relu) → 残差
两块串联共享 E/O；softmax 形状 (b,L,64) 非 (L,L)。
⇒ O(1) 状态、O(L·B) FLOPs（常数 2×）、严格因果、前缀可加全部保留。
"""
import numpy as np, importlib.util as _il
_sp=_il.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_il.module_from_spec(_sp);_sp.loader.exec_module(v)
_gather_bwd=v._gather_bwd;_overwrite_state=v._overwrite_state;_overwrite_bwd=v._overwrite_bwd
_sm=v._sm;_sm_bwd=v._sm_bwd;_sharp=v._sharp;_sharp_bwd=v._sharp_bwd
_shift=v._shift;_softmax=v._softmax;_ce=v._ce
B=64;DK=DV=16;HALF=8;DFF=32;BETA=2.0;NB=2

def init_params(rng,V,gammaB=10.0):
    sc=lambda *s:rng.normal(0,0.08,s).astype(np.float64)
    p=dict(E=sc(V,32),O=sc(32,V),gamma=np.float64(gammaB))
    for i in range(NB):
        p[f'Wk{i}']=sc(32,16);p[f'Wv{i}']=sc(32,16);p[f'Wq{i}']=sc(32,16)
        p[f'Wo{i}']=sc(16,32);p[f'W1_{i}']=sc(32,DFF);p[f'W2_{i}']=sc(DFF,32)
    return p
BOUND={'full':('Wq','O','Wv'),'noO':('Wq','Wv'),'noV':('Wq','O'),'free':(),
       'onlyQ':('Wq',)}
def proj(p,mode):
    b=BOUND[mode]
    for i in range(NB):
        if 'Wq' in b:p[f'Wq{i}']=p[f'Wk{i}']
        if 'Wv' in b:p[f'Wv{i}'][:,:]=0.0;p[f'Wv{i}'][:16,:]=np.eye(16)
    if 'O' in b:p['O']=p['E'].T.copy()
def gradfix(g,mode):
    b=BOUND[mode]
    for i in range(NB):
        if 'Wq' in b:g[f'Wk{i}']=g[f'Wk{i}']+g[f'Wq{i}'];g[f'Wq{i}'][:]=0.0
        if 'Wv' in b:g[f'Wv{i}'][:16,:]=0.0
    if 'O' in b:g['E']=g['E']+g['O'].T;g['O'][:]=0.0
    return g
def _rms(a,eps=1e-6):
    r=1.0/np.sqrt((a*a).mean(-1,keepdims=True)+eps);return a*r,r
def _rms_bw(a,r,dl):
    d=a.shape[-1];return r*dl-(r**3/d)*a*(dl*a).sum(-1,keepdims=True)

class DeepBlock:
    def __init__(self,gammaA=1.0,prenorm=True):
        self.gA=float(gammaA);self.prenorm=bool(prenorm)
    @property
    def state_bytes(self):return NB*B*(DK+DV)*4

    def _mixer_fwd(self,p,i,X):
        b,L=X.shape;H=HALF;st=np.arange(B)
        Wk,Wv,Wq,Wo=p[f'Wk{i}'],p[f'Wv{i}'],p[f'Wq{i}'],p[f'Wo{i}']
        Hn,rn=_rms(X) if self.prenorm else (X,None)
        kn=Hn@Wk;vn=Hn@Wv
        kn_prev=_shift(kn,1);xp=_shift(kn,1)*0  # xp 需要 token id，另见 fwd
        return dict(Hn=Hn,rn=rn,kn=kn,vn=vn,kn_prev=kn_prev)

    def forward(self,p,x,y,train=True):
        b,L=x.shape;H=HALF;st=np.arange(B)
        X=E0=p['E'][x]
        xp=_shift(x,1);ZC=np.eye(B,dtype=np.float64)[np.clip(xp,0,B-1)]
        cache=[];gB=float(p['gamma']);gA=self.gA
        for i in range(NB):
            Wk,Wv,Wq,Wo,W1,W2=p[f'Wk{i}'],p[f'Wv{i}'],p[f'Wq{i}'],p[f'Wo{i}'],p[f'W1_{i}'],p[f'W2_{i}']
            Hn,rn=_rms(X) if self.prenorm else (X,None)
            kn=Hn@Wk;vn=Hn@Wv;qd=Hn@Wq
            kn_prev=_shift(kn,1)
            idx=np.arange(L)[:,None]-st[None,:]
            valid=idx>=0;idxc=np.clip(idx,0,L-1)
            Kw=kn[:,idxc,:H]*valid[None,:,:,None]
            Vw=vn[:,idxc,:H]*valid[None,:,:,None]
            GkB=ZC[:,:,:,None]*kn_prev[:,:,None,H:]
            GvB=ZC[:,:,:,None]*vn[:,:,None,H:]
            CkB=_overwrite_state(GkB,ZC);CvB=_overwrite_state(GvB,ZC)
            CkA=np.zeros((b,L,B,H));CvA=np.zeros((b,L,B,H))
            CkA[:,:,:B]=Kw;CvA[:,:,:B]=Vw
            Ck=np.concatenate([CkA,CkB],-1);Cv=np.concatenate([CvA,CvB],-1)
            MnA,invkA=_sm(Ck[:,:,:,:H]);MnB,invkB=_sm(Ck[:,:,:,H:])
            qn,rm=_sharp(qd);qnA,qnB=qn[:,:,:H],qn[:,:,H:]
            cosA=np.einsum('bljd,bld->blj',MnA,qnA);cosB=np.einsum('bljd,bld->blj',MnB,qnB)
            maskA=np.where(valid[None,:,:],0.0,-1e9)
            wA=_softmax(gA*cosA+maskA,-1);wB=_softmax(gB*cosB,-1)
            oA=np.einsum('blj,bljd->bld',wA,Cv[:,:,:,:H]);oB=np.einsum('blj,bljd->bld',wB,Cv[:,:,:,H:])
            o=np.concatenate([oA,BETA*oB],-1)
            X1=X+o@Wo
            Hh,r2=_rms(X1) if self.prenorm else (X1,None)
            u=Hh@W1;act=np.maximum(u,0.0)
            X2=X1+act@W2
            cache.append(dict(X=X,Hn=Hn,rn=rn,kn=kn,vn=vn,qd=qd,rm=rm,qn=qn,
                Ck=Ck,Cv=Cv,invkA=invkA,invkB=invkB,MnA=MnA,MnB=MnB,
                wA=wA,wB=wB,cosA=cosA,cosB=cosB,qnA=qnA,qnB=qnB,
                o=o,X1=X1,Hh=Hh,r2=r2,u=u,act=act,X2=X2,
                valid=valid,idxc=idxc,ZC=ZC,
                Wk=Wk,Wv=Wv,Wq=Wq,Wo=Wo,W1=W1,W2=W2))
            X=X2
        HF,rF=_rms(X) if self.prenorm else (X,None)
        logits=HF@p['O']
        loss,prob=_ce(logits,y)
        if not train:return dict(loss=loss,logits=logits,state_bytes=self.state_bytes)
        rows=np.arange(b)[:,None];cols=np.arange(L)[None,:]
        dl=prob.copy();dl[rows,cols,y]-=1.0;dl/=(b*L)
        g={k:np.zeros_like(z) for k,z in p.items()}
        g['O']=np.einsum('bld,blV->dV',HF,dl)
        dX=_rms_bw(X,rF,dl@p['O'].T) if self.prenorm else dl@p['O'].T
        g['gamma']=np.float64(0.0)
        for i in range(NB-1,-1,-1):
            c=cache[i];Wo,W1,W2=c['Wo'],c['W1'],c['W2']
            Wk,Wv,Wq=c['Wk'],c['Wv'],c['Wq']
            dact=dX@W2.T;g[f'W2_{i}']=np.einsum('bld,ble->de',c['act'],dX)
            du=dact*(c['u']>0);g[f'W1_{i}']=np.einsum('bld,ble->de',c['Hh'],du)
            dX=dX+(_rms_bw(c['X1'],c['r2'],du@W1.T) if self.prenorm else du@W1.T)
            g[f'Wo{i}']=np.einsum('bld,ble->de',c['o'],dX)
            do=dX@Wo.T
            doA=do[:,:,:H];doB=BETA*do[:,:,H:]
            Cv=c['Cv'];MnA,MnB=c['MnA'],c['MnB']
            dCv=np.zeros((b,L,B,DV))
            dCv[:,:,:,:H]=c['wA'][:,:,:,None]*doA[:,:,None,:]
            dCv[:,:,:,H:]=c['wB'][:,:,:,None]*doB[:,:,None,:]
            dwA=np.einsum('bljd,bld->blj',Cv[:,:,:,:H],doA)
            dwB=np.einsum('bljd,bld->blj',Cv[:,:,:,H:],doB)
            dssA=c['wA']*(dwA-(c['wA']*dwA).sum(-1,keepdims=True))
            dssB=c['wB']*(dwB-(c['wB']*dwB).sum(-1,keepdims=True))
            dcosA=dssA*gA;dcosB=dssB*gB
            g['gamma']+=np.float64((dssB*c['cosB']).sum())
            dMnA=dcosA[:,:,:,None]*c['qnA'][:,:,None,:]
            dMnB=dcosB[:,:,:,None]*c['qnB'][:,:,None,:]
            dqnA=np.einsum('blj,bljd->bld',dcosA,MnA)
            dqnB=np.einsum('blj,bljd->bld',dcosB,MnB)
            dCkA=_sm_bwd(dMnA,c['Ck'][:,:,:,:H],c['invkA'])
            dCkB=_sm_bwd(dMnB,c['Ck'][:,:,:,H:],c['invkB'])
            dqn=np.zeros_like(c['qd']);dqn[:,:,:H]=dqnA;dqn[:,:,H:]=dqnB
            dqd=_sharp_bwd(dqn,c['qd'],c['rm'])
            dKw=dCkA;dVw=dCv[:,:,:,:H]
            dknA=_gather_bwd(dKw,c['valid'],c['idxc'],c['kn'][:,:,:H].shape)
            dvnA=_gather_bwd(dVw,c['valid'],c['idxc'],c['vn'][:,:,:H].shape)
            dGkB=_overwrite_bwd(dCkB,c['ZC']);dGvB=_overwrite_bwd(dCv[:,:,:,H:],c['ZC'])
            dknB_prev=(c['ZC'][:,:,:,None]*dGkB).sum(2)
            dvnB=(c['ZC'][:,:,:,None]*dGvB).sum(2)
            dknB=np.zeros((b,L,DK));dknB[:,:-1,H:]=dknB_prev[:,1:]
            dvn=np.zeros((b,L,DV));dvn[:,:,:H]=dvnA;dvn[:,:,H:]=dvnB
            dkn=np.zeros((b,L,DK));dkn[:,:,:H]=dknA;dkn[:,:,H:]=dknB[:,:,H:]
            g[f'Wk{i}']=np.einsum('bld,blj->dj',c['Hn'],dkn)
            g[f'Wq{i}']=np.einsum('bld,blj->dj',c['Hn'],dqd)
            g[f'Wv{i}']=np.einsum('bld,blj->dj',c['Hn'],dvn)
            dHn=dkn@Wk.T+dqd@Wq.T+dvn@Wv.T
            dX=dX+(_rms_bw(c['X'],c['rn'],dHn) if self.prenorm else dHn)
        np.add.at(g['E'],x,dX)
        return dict(loss=loss,grads=g)
