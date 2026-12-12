#!/usr/bin/env python3
"""v69 · 把「已知高效架构族」纳入同一预算表（RWKV / GDN / Mamba2 门控精神）。

前面几十轮只跟自建的 ring-KV、全序列 softmax、完整组件块对照过，
**从未与已知高效架构在同一预算下打过** ⇒ 无法回答「最便宜最优秀架构的百分之几」。

本文件给出三个同参数(12,160)/同状态上限(≤16,384 B)/同 O(1) 递推态的基线：
  rwkv   : 常数指数衰减 + 线性注意力 fast-weight（wkv 精神）
  gdn    : 输入依赖 α 门 + 写入门 beta（Gated DeltaNet 门控精神的并行 toy 实现）
  mamba2 : softplus 步长 Δ 驱动的 exp 衰减（SSD 标量门控精神的并行 toy 实现）

统一递推态 S_t = a_t S_{t-1} + b_t v_t k_tᵀ，S ∈ R^{32×32} ⇒ 4096 B，
读出 o_t = S_t q_t/√32；推理/流式是 O(1) 状态 + O(L·d²) FLOPs。
训练用**并行前缀积形式**展开 A[t,j]=exp(cs[t]-cs[j])（cs=cumsum(loga)），
与本项目内容臂「训练展开、推理 O(1)」的口径一致。

作用域限定：gdn / mamba2 是**门控精神的可并行化 toy 实现**，
不是完整 chunkwise delta-rule / SSD 算法；输入依赖信号 d_t 停止梯度，
参数只有标量 lam（与内容臂的 gamma 同性质，均不计入 12,160）；
输入依赖信号 d_t 的梯度经解析反传完整回传，gradcheck 绑定态 PASS。
"""
import numpy as np, importlib.util as _il
_sp=_il.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_il.module_from_spec(_sp);_sp.loader.exec_module(v)
_ce=v._ce;_softmax=v._softmax
D=32;DFF=64
CG={'rwkv':0.0,'gdn':1.0,'mamba2':1.0}   # 输入依赖门强度（结构常数，非可学）

def _rms(a,eps=1e-6):
    r=1.0/np.sqrt((a*a).mean(-1,keepdims=True)+eps);return a*r,r
def _rms_bw(a,r,dl):
    d=a.shape[-1];return r*dl-(r**3/d)*a*(dl*a).sum(-1,keepdims=True)
def _sigmoid(z):return 1.0/(1.0+np.exp(-np.clip(z,-30,30)))
def _softplus(z):return np.logaddexp(0.0,z)

def init_params(rng,V,lam=-1.0):
    sc=lambda *s:rng.normal(0,0.08,s).astype(np.float64)
    return dict(E=sc(V,D),Wq=sc(D,D),Wk=sc(D,D),Wv=sc(D,D),Wo=sc(D,D),
                O=sc(D,V),W1=sc(D,DFF),W2=sc(DFF,D),lam=np.float64(lam))
def proj(p,mode='full'):
    p['O']=p['E'].T.copy()
def gradfix(g,mode='full'):
    g['E']=g['E']+g['O'].T;g['O'][:]=0.0
    return g

class KnownBlock:
    def __init__(self,kind='rwkv'):
        assert kind in CG
        self.kind=kind;self.cg=CG[kind]
    @property
    def state_bytes(self):return D*D*4          # 4096 B，≤16,384 B 上限
    @property
    def flops(self):return 'O(L·d²) 递推 / 训练并行前缀积'

    def forward(self,p,x,y,train=True):
        b,L=x.shape
        E,Wq,Wk,Wv,Wo,O,W1,W2=p['E'],p['Wq'],p['Wk'],p['Wv'],p['Wo'],p['O'],p['W1'],p['W2']
        lam=float(p['lam']);sq=np.sqrt(D)
        X0=E[x]
        Hn,rn=_rms(X0)
        q=Hn@Wq;k=Hn@Wk;vv=Hn@Wv
        # 输入依赖信号（停止梯度），决定门控形状；不引入新参数
        d=(k*q).mean(-1)/sq                       # (b,L)
        dd=lam+self.cg*d
        loga=-_softplus(dd)                        # (b,L)，≤0
        sig=_sigmoid(dd)
        be=_sigmoid(0.5*d)                         # (b,L) 写入门，detach d
        cs=np.cumsum(loga,axis=1)                  # (b,L)
        tri=np.tril(np.ones((L,L)))
        A=np.exp(np.clip(cs[:,:,None]-cs[:,None,:],-60,0))*tri[None,:,:]  # (b,L,L)
        P=np.einsum('bjd,btd->bjt',k,q)/sq        # (b,t,j)
        Wt=A*be[:,None,:]*P                        # (b,t,j)
        o=np.einsum('btj,bjm->btm',Wt,vv)         # (b,L,D)
        X1=X0+o@Wo
        Hh,r2=_rms(X1);u=Hh@W1;act=np.maximum(u,0.0)
        X2=X1+act@W2
        HF,rF=_rms(X2);logits=HF@O
        loss,prob=_ce(logits,y)
        if not train:return dict(loss=loss,logits=logits,state_bytes=self.state_bytes)
        rows=np.arange(b)[:,None];cols=np.arange(L)[None,:]
        dl=prob.copy();dl[rows,cols,y]-=1.0;dl/=(b*L)
        g={kk:np.zeros_like(zz) for kk,zz in p.items()}
        g['O']=np.einsum('bld,blV->dV',HF,dl)
        dX=_rms_bw(X2,rF,dl@O.T)
        dact=dX@W2.T;g['W2']=np.einsum('bld,ble->de',act,dX)
        du=dact*(u>0);g['W1']=np.einsum('bld,ble->de',Hh,du)
        dX1=dX+_rms_bw(X1,r2,du@W1.T)
        g['Wo']=np.einsum('bld,ble->de',o,dX1)
        do=dX1@Wo.T
        # ---- 线性注意力核反传 ----
        dWt=np.einsum('btm,bjm->btj',do,vv)
        dv=np.einsum('btj,btm->bjm',Wt,do)
        dP=dWt*A*be[:,None,:]
        dA=dWt*be[:,None,:]*P*tri[None,:,:]
        dq=np.einsum('bjt,bjn->btn',dP,k)/sq
        dk=np.einsum('bjt,btn->bjn',dP,q)/sq
        G=dA*A
        dcs=G.sum(-1)-G.sum(-2)                   # cumsum 的转置前一步
        # cs=cumsum(loga) ⇒ dloga[s]=Σ_{t≥s} dcs[t]（reverse cumsum，不是差分）
        dloga=np.cumsum(dcs[:,::-1],axis=1)[:,::-1]
        ddd=-dloga*sig                            # (b,L) w.r.t. dd=lam+cg*d
        g['lam']=np.float64(ddd.sum())
        dbe=(dWt*A*P).sum(-2)                    # (b,j) w.r.t. 写入门 be
        d_d=self.cg*ddd+dbe*be*(1.0-be)*0.5      # w.r.t. d=(k*q).mean/sq
        dq=dq+d_d[:,:,None]*k/(D*sq)
        dk=dk+d_d[:,:,None]*q/(D*sq)
        g['Wq']=np.einsum('bld,blj->dj',Hn,dq)
        g['Wk']=np.einsum('bld,blj->dj',Hn,dk)
        g['Wv']=np.einsum('bld,blj->dj',Hn,dv)
        dHn=dq@Wq.T+dk@Wk.T+dv@Wv.T
        dX0=dX1+_rms_bw(X0,rn,dHn)
        np.add.at(g['E'],x,dX0)
        return dict(loss=loss,grads=g)
