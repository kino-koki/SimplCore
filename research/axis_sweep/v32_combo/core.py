#!/usr/bin/env python3
"""v32 · 覆盖写入 × w_max 门控局部残差（零参数 / 零状态 / 非 Transformer）。

组合两个已单独验证的正交机制：
  (1) 覆盖写入（λ≡1，同槽保留最后一次）→ 长程检索 EM 0.816 @ m=16
      （v31 diag C_overwrite；N 冗余已证，常驻状态严格 16,384 B）
  (2) w_max 门控局部残差 → 在 filler 位补局部 n-gram，query 位自动关闭
  (3) tied 梯度修复在训练脚本（g[Wk]+=g[Wq], g[E]+=g[O].T）

目标：逐轴攻下 filler bpc / 整体 bpc / 纯真实语料 bpc，同时保住长程 EM。
状态严格 (Ck,Cv)=64×(32+32)×4=16,384 B；softmax 只对 64 槽；严格因果。

v26 原说明：

v25 结论：tied 梯度修复把 bpc 混 4.663→4.520 且 EM 保住 0.925；
但固定系数残差会让 EM 崩（c1=0.5 → EM 0.525）。

本轮：用读出置信度自动开关残差。
  gate = 1 - w.max(-1)      # 命中内容槽 w_max≈0.985 → gate≈0.015（关）
                            # 未命中 w≈1/B        → gate≈0.984（开）
  logits = o@O + gate·(c1·E[x_{t-1}]@O + c2·E[x_{t-2}]@O)

零新参数、零新超参（gate 由已有 w 算出）、零 mixer 状态、严格因果、非 attention。
query 位保留精确检索，filler 位补局部 bigram ⇒ 目标：两质量轴同时改善。

v25 原说明：

两处此前被漏掉的零成本杠杆：
  (A) project 每步硬覆盖 Wq≡Wk / O≡E.T，但 g['Wq'] / g['O'] 的梯度被静默丢弃
      ⇒ tied weight 梯度流不完整；ring 臂完全自由、梯度完整。修复在训练脚本：
      g['Wk'] += g['Wq']; g['E'] += g['O'].T（零参数/零状态/零额外 FLOPs）。
  (B) 零状态局部残差：logits += c1·(E[x_{t-1}] @ O) + c2·(E[x_{t-2}] @ O)。
      复用已有 E/O，零新参数；x_{t-1}/x_{t-2} 在流式生成时是上一步输出（输入寄存器），
      不是 mixer 常驻状态 ⇒ (Ck,Cv) 仍严格 16,384 B，与 ring 对等。
      严格因果（只读历史，t<2 位为 0）、非 attention、零 (L,L) 分数。

原 v24 双视角说明（本轮默认 beta=0 / write_B=False，不用它）：

v23 结论：严格 16,384 B 同位宽下，检索轴真超（EM 0.921），
但通用 LM 轴输 0.771 bpc，40+ 配置全部落在 Pareto 前沿。
根因：一阶恒等槽只能表达 bigram MLE；ring-KV 的自由 Wq/Wk/O + 精确位置槽
能表达 3–6 阶局部 n-gram。

本轮新机制（零额外状态 / 零额外参数 / FLOPs 同阶 / 严格因果）：
  写入 t：同时写两个槽
    Tier A  jA = x[t-1]                 key = Wk·E[x[t-1]]           value = E[x[t]]
    Tier B  jB = h2(x[t-2], x[t-1])   key = Wk·(E[x[t-2]]+E[x[t-1]])  value = E[x[t]]
  读出 t：用两个 query 视角查同一份 (Ck,Cv)
    qnA = sharp(Wq·E[x[t]])             → 命中「以当前为 prev」的一阶槽（bigram）
    qnB = sharp(Wq·(E[x[t-1]]+E[x[t]])) → 命中历史相同 2-gram 的二阶槽（trigram）
    w = softmax(γ·(cosA + β·cosB))

β=0 退化为 v23。h2 是确定性算术哈希（零参数、不反传）。
常驻状态仍严格 (Ck,Cv) = 64×(32+32)×4 = 16,384 B，与 ring baseline 逐字节相同。
注意：二阶槽只由「历史中出现过相同 2-gram」命中，不读未来 ⇒ 严格因果。
"""
import numpy as np

B, DK, DV = 64, 32, 32
SHARP_GAMMA = 0.5          # 固定 RMSNorm-γ，零参数
EPS = 1e-6

def _sm(x, eps=1.0):
    s = (x*x).sum(-1, keepdims=True) + eps
    inv = 1.0/np.sqrt(s)
    return x*inv, inv

def _sm_bwd(dy, x, inv):
    dot = (dy*x).sum(-1, keepdims=True)
    return inv*dy - (inv**3)*dot*x

def _softmax(z, axis=-1):
    m = z.max(axis=axis, keepdims=True); e = np.exp(z-m)
    return e/e.sum(axis=axis, keepdims=True)

def _ce(logits, y):
    b, L, V = logits.shape
    z = logits - logits.max(-1, keepdims=True)
    e = np.exp(z); s = e.sum(-1, keepdims=True)
    rows = np.arange(b)[:, None]; cols = np.arange(L)[None, :]
    nll = float(-(z - np.log(s))[rows, cols, y].mean())
    return nll, e/s

def _shift(a, k=1):
    """a[:,t] → a[:,t-k]，前 k 位填 0。"""
    out = np.zeros_like(a)
    if k < a.shape[1]: out[:, k:] = a[:, :-k]
    return out

def _decay_state(G, lam):
    """C[t]=S[t]（写入前状态）；S[t+1]=lam·S[t]+G[t]，S[0]=0。严格因果。"""
    b, L = G.shape[:2]
    S = np.zeros(G.shape[2:], dtype=G.dtype)      # (B,d)
    C = np.empty_like(G)
    for t in range(L):
        C[:, t] = S
        S = lam*S + G[:, t]
    return C

def _overwrite_state(G, Z):
    """覆盖写入：S[t]=写入前状态；S[t+1]=m·G[t]+(1−m)·S[t]。严格因果。"""
    b,L,B,d=G.shape;out=np.empty_like(G);S=np.zeros((b,B,d),G.dtype)
    m=(Z>0)[:,:,:,None].astype(G.dtype)
    for t in range(L):out[:,t]=S;S=m[:,t]*G[:,t]+(1.0-m[:,t])*S
    return out

def _overwrite_bwd(dR, Z):
    b,L,B,d=dR.shape;dG=np.empty_like(dR);A=np.zeros((b,B,d),dR.dtype)
    m=(Z>0)[:,:,:,None].astype(dR.dtype)
    for t in range(L-1,-1,-1):
        dG[:,t]=m[:,t]*A;A=dR[:,t]+(1.0-m[:,t])*A
    return dG

def _decay_bwd(dC, lam):
    b, L = dC.shape[:2]
    dG = np.empty_like(dC)
    A = np.zeros(dC.shape[2:], dtype=dC.dtype)    # dS[t+1]
    for t in range(L-1, -1, -1):
        dG[:, t] = A
        A = dC[:, t] + lam*A
    return dG

def _sharp(qd, gs=SHARP_GAMMA):
    rm = np.sqrt((qd*qd).mean(-1, keepdims=True) + EPS)
    return (qd/rm)*gs, rm

def _sharp_bwd(dqn, qd, rm, gs=SHARP_GAMMA):
    dk = qd.shape[-1]
    dot = (dqn*qd).sum(-1, keepdims=True)
    return (gs/rm)*(dqn - qd*dot/(rm*rm*dk))

def _h2(a, b):
    """确定性算术哈希（零参数，不反传），输出 [0,B)。"""
    return (a*37 + b*17 + a*b*7 + 11) % B

class DualViewMixer:
    def __init__(self, lam=0.995, beta=0.0, gamma=3.0, alpha=1.0,
                 write_B=False, c_bigram=0.0, c_trigram=0.0,
                 gate_mode='none', overwrite=False):
        self.lam = float(lam); self.beta = float(beta)
        self.c_bigram = float(c_bigram); self.c_trigram = float(c_trigram)
        self.gate_mode = gate_mode
        self.overwrite = bool(overwrite)
        # write_B=None → 跟随 beta>0；显式 False 可只关写入做退化验证
        self.write_B = (float(beta) > 0) if write_B is None else bool(write_B)
        self.gamma0 = float(gamma); self.alpha = float(alpha)
        self.B, self.dk, self.dv = B, DK, DV

    @property
    def state_bytes(self):
        return self.B*(self.dk + self.dv)*4      # 16,384

    def forward(self, p, x, y, train=True):
        b, L = x.shape
        E, Wk, Wv, Wq, O = p['E'], p['Wk'], p['Wv'], p['Wq'], p['O']
        X = E[x]                                   # (b,L,d)
        Xp = _shift(X, 1); Xp2 = _shift(X, 2)     # 前 1/2 位填 0
        xp = _shift(x, 1); xp2 = _shift(x, 2)     # 前 1/2 位填 0（padding id）

        knA = (Xp @ Wk)[:, :, :self.dk]
        knB = ((Xp + Xp2) @ Wk)[:, :, :self.dk]*0.5
        vn = (X @ Wv)[:, :, :self.dv]
        qdA = (X @ Wq)[:, :, :self.dk]
        qdB = ((Xp + self.alpha*X) @ Wq)[:, :, :self.dk]
        qnA, rmA = _sharp(qdA); qnB, rmB = _sharp(qdB)

        jA = np.clip(xp, 0, self.B-1)
        jB = _h2(xp2, xp)
        ZA = np.eye(self.B, dtype=knA.dtype)[jA]   # (b,L,B)
        ZB = np.eye(self.B, dtype=knA.dtype)[jB]
        ZB_eff = ZB if self.write_B else np.zeros_like(ZB)
        Z = ZA + ZB_eff
        Kn = (ZA[:, :, :, None]*knA[:, :, None, :]
              + ZB_eff[:, :, :, None]*knB[:, :, None, :])
        Gk = Kn
        Gv = Z[:, :, :, None]*vn[:, :, None, :]

        if self.overwrite:
            Ck = _overwrite_state(Gk, Z)
            Cv = _overwrite_state(Gv, Z)
        else:
            Ck = _decay_state(Gk, self.lam)
            Cv = _decay_state(Gv, self.lam)
        Mn, invk = _sm(Ck)
        cosA = np.einsum('bljd,bld->blj', Mn, qnA)
        cosB = np.einsum('bljd,bld->blj', Mn, qnB)
        cos = cosA + self.beta*cosB
        w = _softmax(p['gamma']*cos, axis=-1)
        o = np.einsum('blj,bljd->bld', w, Cv)
        res = self.c_bigram*(Xp @ O) + self.c_trigram*(Xp2 @ O)
        if self.gate_mode == 'wmax':
            wmax = w.max(-1)
            gate = 1.0 - wmax                       # (b,L)
            logits = o @ O + gate[:, :, None]*res
        else:
            gate = np.ones((b, L), dtype=res.dtype)
            logits = o @ O + res
        loss, prob = _ce(logits, y)
        if not train:
            return dict(loss=loss, logits=logits, w=w, Ck=Ck, Cv=Cv,
                        jA=jA, jB=jB, Z=Z, state_bytes=self.state_bytes,
                        cosA=cosA, cosB=cosB)
        rows = np.arange(b)[:, None]; cols = np.arange(L)[None, :]
        dl = prob.copy(); dl[rows, cols, y] -= 1.0; dl /= (b*L)
        g = {k: np.zeros_like(v) for k, v in p.items()}

        g['O'] = (np.einsum('bld,blV->dV', o, dl)
                  + self.c_bigram*np.einsum('bld,blV->dV', gate[:, :, None]*Xp, dl)
                  + self.c_trigram*np.einsum('bld,blV->dV', gate[:, :, None]*Xp2, dl))
        do = dl @ O.T
        dCv = w[:, :, :, None]*do[:, :, None, :]
        dGv = _overwrite_bwd(dCv, Z) if self.overwrite else _decay_bwd(dCv, self.lam)
        dvn = (Z[:, :, :, None]*dGv).sum(2)          # (b,L,dv)

        dw = np.einsum('bljd,bld->blj', Cv, do)
        if self.gate_mode == 'wmax':
            # gate = 1 - max(w) → d(max w)/dw = one_hot(argmax)
            dgate = (dl*res).sum(-1)                # (b,L)
            hot = np.eye(self.B, dtype=w.dtype)[w.argmax(-1)]
            dw = dw - dgate[:, :, None]*hot
        dss = w*(dw - (w*dw).sum(-1, keepdims=True))
        dcos = dss*float(p['gamma'])
        g['gamma'] = np.float64((dss*cos).sum())
        dcosA = dcos
        dcosB = self.beta*dcos
        dMn = (dcosA[:, :, :, None]*qnA[:, :, None, :]
               + dcosB[:, :, :, None]*qnB[:, :, None, :])
        dqnA = np.einsum('blj,bljd->bld', dcosA, Mn)
        dqnB = np.einsum('blj,bljd->bld', dcosB, Mn)
        dCk = _sm_bwd(dMn, Ck, invk)
        dGk = _overwrite_bwd(dCk, Z) if self.overwrite else _decay_bwd(dCk, self.lam)
        dknA = (ZA[:, :, :, None]*dGk).sum(2)
        dknB = (ZB_eff[:, :, :, None]*dGk).sum(2)

        dqdA = _sharp_bwd(dqnA, qdA, rmA)
        dqdB = _sharp_bwd(dqnB, qdB, rmB)

        Wk_k, Wq_k, Wv_v = Wk[:, :self.dk], Wq[:, :self.dk], Wv[:, :self.dv]
        g['Wk'][:, :self.dk] = (np.einsum('bld,blj->dj', Xp, dknA)
                                + 0.5*np.einsum('bld,blj->dj', Xp+Xp2, dknB))
        g['Wq'][:, :self.dk] = (np.einsum('bld,blj->dj', X, dqdA)
                                + np.einsum('bld,blj->dj', Xp+self.alpha*X, dqdB))
        g['Wv'][:, :self.dv] = np.einsum('bld,blj->dj', X, dvn)

        dX = (dqdA @ Wq_k.T + dqdB @ Wq_k.T + dvn @ Wv_v.T)
        dXp = (self.alpha*(dqdB @ Wq_k.T)
               + dknA @ Wk_k.T + 0.5*(dknB @ Wk_k.T))
        dXp2 = 0.5*(dknB @ Wk_k.T)
        dXp = dXp + self.c_bigram*gate[:, :, None]*(dl @ O.T)
        dXp2 = dXp2 + self.c_trigram*gate[:, :, None]*(dl @ O.T)
        # padding 位不回传
        dXp[:, 0] = 0.0; dXp2[:, :2] = 0.0
        np.add.at(g['E'], x, dX)
        np.add.at(g['E'], xp, dXp)
        np.add.at(g['E'], xp2, dXp2)
        return dict(loss=loss, grads=g)

def init_params(rng, V, gamma=3.0):
    sc = lambda *s: rng.normal(0, 0.08, s).astype(np.float64)
    return dict(E=sc(V, 32), Wk=sc(32, 64), Wv=sc(32, 64), Wq=sc(32, 64),
                O=sc(32, V), gamma=np.float64(gamma))
