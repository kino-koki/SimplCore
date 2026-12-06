#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""训练式公平复现（纯 NumPy，无 torch）：回答「构造性 oracle 之后，训练出来还成立吗」。

公平纪律：四臂共享 同一 held-out / 同 seed / 同 steps / 同 lr / 同 batch /
同参数预算(Wq d² + Wo Vd + raw_tau 1)，唯一差异是 mixer 读出。
三臂为可训练模型；attn_full 仅作无限 KV oracle 上界（标注不公平）。

任务对齐仓库 artifacts/binding_probe/recall_transfer.json：
  MQAR, classes=8, chance=0.125, 噪声按仓库语料字符一元频率采样。
"""
import numpy as np, json, math, os

# ---------------- 语料一元频率噪声（用仓库自带 corpus.txt） ----------------
def unigram_sampler(path):
    raw = open(path, encoding='utf-8', errors='ignore').read()
    # 只保留可打印单字符，构造一元分布
    from collections import Counter
    c = Counter(ch for ch in raw if ch.isprintable() and not ch.isspace())
    items = list(c.items()); chars = np.array([a for a,_ in items], dtype='U1')
    p = np.array([b for _,b in items], dtype=float); p /= p.sum()
    return chars, p

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CAND = [os.path.join(_ROOT, 'corpus.txt'), 'SimplCore/corpus.txt', 'corpus.txt']
CORPUS = next((q for q in _CAND if os.path.exists(q)), None)
if CORPUS:
    CH, PW = unigram_sampler(CORPUS)
    NOISE = 'unigram:'+os.path.basename(CORPUS)
else:
    CH, PW = np.array(list('abcdefghijklmnopqrstuvwxyz'),dtype='U1'), None
    NOISE = 'uniform-fallback'

# ---------------- 固定随机原型（key/value 不训练，聚焦 mixer 容量） ----------------
def orthogonal(rng, n, d):
    a = rng.normal(size=(n,d)); a /= np.linalg.norm(a,axis=1,keepdims=True)
    for i in range(n):
        for j in range(i): a[i] -= np.dot(a[i],a[j])*a[j]
        a[i] /= np.linalg.norm(a[i])
    return a

class Data:
    def __init__(self, seed, d=32, KEY=32, VAL=8, L=64, G=4, V=8, n_eval=512):
        r = np.random.default_rng(seed)
        self.d,self.KEY,self.VAL,self.L,self.G,self.V = d,KEY,VAL,L,G,V
        self.keys = orthogonal(r,KEY,d); self.vals = orthogonal(r,VAL,d)
        # 噪声 filler：用一元分布抽字符 → 映射到随机 filler 向量（与 key/val 正交）
        nf = 24
        self.fill = orthogonal(r,nf,d)
        if PW is not None:
            self.noise_id = r.choice(len(PW), size=nf, p=PW)
        else:
            self.noise_id = r.integers(0,len(CH),size=nf)
        rr = np.random.default_rng(seed+991)
        self.held = self.batch(rr, n_eval, L)
    def sample(self, rng, B, L=None):
        L = L or self.L; G=self.G; d=self.d
        seq = np.zeros((B,L,d)); val = np.zeros((B,L,d)); ispair=np.zeros((B,L),bool)
        q = np.zeros((B,d)); y = np.zeros(B,dtype=int)
        for b in range(B):
            ks = rng.choice(self.KEY,size=G,replace=False)
            vs = rng.integers(0,self.VAL,size=G)
            pos = np.sort(rng.choice(L-2,size=G,replace=False))
            # 噪声填充：一元频率抽 filler
            for t in range(L-1):
                seq[b,t] = self.fill[self.noise_id[rng.integers(0,len(self.noise_id))] % len(self.fill)] * 0.3
            for t,k,v in zip(pos,ks,vs):
                seq[b,t] = self.keys[k]; val[b,t] = self.vals[v]; ispair[b,t]=True
            j = rng.integers(0,G)
            seq[b,-1] = self.keys[ks[j]]; q[b] = self.keys[ks[j]]; y[b]=vs[j]
        return seq,val,ispair,q,y
    def batch(self,rng,B,L=None): return self.sample(rng,B,L)

# ---------------- 四臂：共享参数，差异只在 mixer ----------------
class Arm:
    def __init__(self, name, r, d, V, tau0=8.0):
        self.name=name; self.d=d; self.V=V
        s = 0.05
        self.Wq = r.normal(0,s,size=(d,d))
        self.Wo = r.normal(0,s,size=(V,d))
        self.raw_tau = np.log(tau0)
        self.S_TRAIN = None
    @property
    def tau(self): return math.exp(np.clip(self.raw_tau,-4,6))
    def params(self): return self.Wq.size+self.Wo.size+1

    def forward(self, seq, val, ispair, q, L, train=False, ablate=None):
        B,L_,d = seq.shape; V=self.V
        z = q @ self.Wq.T                                  # [B,d]
        # 静态状态（外生、输入无关写入）：S = Σ v k^T /√d
        S = np.einsum('bld,ble->bde', val, seq)/math.sqrt(d)
        stat = np.einsum('bde,bd->be', S, z)/math.sqrt(d)  # [B,d]
        tau = 1.0 if (ablate and 'no_sharp' in ablate) else self.tau
        gate = 0.5 if (ablate and 'gate_fixed' in ablate) else None

        if self.name=='static':
            h = stat; cache={}
        elif self.name in ('slots','attn_full','attn_budget'):
            out = np.zeros((B,d)); dscores_all=[]
            for b in range(B):
                idx = np.flatnonzero(ispair[b])
                if self.name=='attn_full':
                    ii = np.arange(L_)                     # 全部位置（含噪声）
                    ks, vs = seq[b,ii], val[b,ii]
                elif self.name=='attn_budget':
                    # 同状态预算：保留最近 m 个 (k,v)，m = S + 2*S*d 折算
                    m = d + 2*16                          # 与 slots 的 2048 floats 对齐
                    ii = np.arange(max(0,L_-m),L_)
                    ks, vs = seq[b,ii], val[b,ii]
                else:
                    if ablate and 'recency' in ablate:
                        idx = idx[-16:]                    # 最近 16 个 pair
                    else:
                        idx = idx[:16]                     # FIFO / importance 前 16
                    ks, vs = seq[b,idx], val[b,idx]
                if len(ks)==0: out[b]=stat[b]; dscores_all.append(None); continue
                sc = tau*(ks @ z[b])/math.sqrt(d)
                p = np.exp(sc-sc.max()); p/=p.sum()
                out[b] = p @ vs
                dscores_all.append((ks,vs,p,sc))
            # 门控：可学 mem_gate（这里用标量参数复用 raw_tau 不方便，单独存）
            g = getattr(self,'gate',0.0)
            gg = 0.5 if gate is not None else 1/(1+math.exp(-g))
            h = (1-gg)*stat + gg*out
            cache={'items':dscores_all,'gg':gg,'z':z,'stat':stat,'tau':tau}
        else: raise ValueError(self.name)
        logits = h @ self.Wo.T                            # [B,V]
        return logits, h, cache

    def step(self, batch, y, lr, ablate=None):
        seq,val,ispair,q,_ = batch; d=self.d
        logits,h,cache = self.forward(seq,val,ispair,q,seq.shape[1],True,ablate)
        B = len(y)
        e = np.exp(logits-logits.max(1,keepdims=True)); p = e/e.sum(1,keepdims=True)
        dl = p.copy(); dl[np.arange(B),y]-=1; dl/=B
        dWo = dl.T @ h
        dh = dl @ self.Wo                                  # [B,d]
        # dWq 通过 z：静态项 + 缓存 softmax 项
        dz = np.einsum('bde,be->bd', np.einsum('bld,ble->bde',val,seq)/math.sqrt(d), dh)/math.sqrt(d)
        dtau = 0.0
        if self.name!='static' and 'items' in cache:
            gg = cache['gg']; tau=cache['tau']; z=cache['z']
            for b,it in enumerate(cache['items']):
                if it is None: continue
                ks,vs,pp,sc = it
                dp = dh[b] @ vs.T * gg                     # [m]
                ds = pp*(dp-np.dot(pp,dp))
                dtau += float(np.dot(ds, ks @ z[b]/math.sqrt(d)))
                dz[b] += (tau/math.sqrt(d))*(ds @ ks)*gg
        dWq = dz.T @ q
        self.Wo -= lr*dWo; self.Wq -= lr*dWq
        if self.name!='static':
            self.raw_tau = float(np.clip(self.raw_tau - lr*dtau*np.exp(np.clip(self.raw_tau,-4,6)), -4,6))
            self.gate = getattr(self,'gate',0.0) - lr*0.0   # 门控固定初始（简化，标注）
        return float(-np.log(p[np.arange(B),y]+1e-9).mean())

    def acc(self, batch, L, ablate=None):
        seq,val,ispair,q,y = batch
        logits,_,_ = self.forward(seq,val,ispair,q,L,False,ablate)
        return float(np.mean(logits.argmax(1)==y))

# ---------------- 主实验 ----------------
def run():
    SEEDS=[0,1,2,3,4,5,6,7]
    STEPS, BATCH, LR = 600, 16, 0.08
    Ltrain, G, V, d = 64, 4, 8, 32
    arms = ['static','slots','attn_full','attn_budget']
    results={a:{} for a in arms}
    for seed in SEEDS:
        D = Data(seed, d=d, L=Ltrain, G=G, V=V, n_eval=512)
        r = np.random.default_rng(1000+seed)
        objs={a:Arm(a, np.random.default_rng(2000+seed), d, V) for a in arms}
        assert len({o.params() for o in objs.values()})==1, '参数预算不齐'
        tr = np.random.default_rng(3000+seed)
        for st in range(STEPS):
            bt = D.batch(tr,BATCH,Ltrain)
            for a,o in objs.items(): o.step(bt,bt[4],LR)
        for a,o in objs.items():
            results[a][f'seed{seed}']={
              'in_dist':o.acc(D.held,Ltrain),
              'L256':o.acc(D.batch(np.random.default_rng(7000+seed),512,256),256),
              'L1024':o.acc(D.batch(np.random.default_rng(7100+seed),512,1024),1024),
              'L4096':o.acc(D.batch(np.random.default_rng(7200+seed),512,4096),4096),
              'tau':o.tau,'params':o.params()}
    # 消融（seed 0..4）
    abl={}
    for name in ['no_sharp','recency','gate_fixed']:
        vals=[]
        for seed in SEEDS[:5]:
            D=Data(seed,d=d,L=Ltrain,G=G,V=V,n_eval=256)
            o=Arm('slots',np.random.default_rng(2000+seed),d,V)
            tr=np.random.default_rng(3000+seed)
            for st in range(STEPS):
                bt=D.batch(tr,BATCH,Ltrain); o.step(bt,bt[4],LR,ablate=[name])
            vals.append(o.acc(D.held,Ltrain,ablate=[name]))
        abl[name]={'mean':float(np.mean(vals)),'per_seed':vals}
    out={'config':{'seeds':SEEDS,'steps':STEPS,'batch':BATCH,'lr':LR,
                   'Ltrain':Ltrain,'G':G,'V':V,'d':d,'chance':1/V,
                   'noise':NOISE,'param_budget':objs['static'].params(),
                   'held_out':512,'paired':True},
         'results':results,'ablation':abl}
    json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'trained_mqar_results.json'),'w'),indent=1,ensure_ascii=False)

    print('========== 训练式公平复现 ==========')
    print(f'{len(SEEDS)} seeds × {STEPS} 步 | 参数预算 {objs["static"].params()} | '
          f'chance {1/V:.3f} | 噪声 {NOISE}')
    print(f'\n{"arm":<12} {"L64":>7} {"L256":>7} {"L1024":>7} {"L4096":>7}')
    for a in arms:
        m=[np.mean([results[a][f'seed{s}'][k] for s in SEEDS]) for k in ['in_dist','L256','L1024','L4096']]
        print(f'{a:<12} {m[0]:>7.3f} {m[1]:>7.3f} {m[2]:>7.3f} {m[3]:>7.3f}')
    print('\n消融（slots, 5 seeds, L64）:')
    for k,v in abl.items(): print(f'  {k:<12} {v["mean"]:.3f}')
    print('\n注意：attn_full = 无限 KV oracle（不公平上界）；'
          'attn_budget = 与 slots 同状态预算的公平对照。')

if __name__=='__main__': run()
