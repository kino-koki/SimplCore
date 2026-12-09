#!/usr/bin/env python3
"""诊断：project 硬覆盖的参数，其梯度未清零 → Adam 动量被无效梯度污染。

project 每步覆盖：p0/p1/p2 → Wq=Wk；p0/p1/p3 → Wv[:,:dv]=I；p0/p2/p3 → O=E.T
tied() 只把梯度累加到保留侧（Wk / E），没有清零被覆盖侧（Wq / Wv块 / O）。
⇒ adam_step 仍用这些无效梯度更新 m/vv；阶段切换、参数被释放时，
  历史动量会一次性作用到自由参数上 —— v41 的 slow lr 其实是在掩盖这个缺陷。
"""
import numpy as np,json,importlib.util as _ilu,sys,time
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sp=_ilu.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_ilu.module_from_spec(sp);sp.loader.exec_module(v)
RES='/data/workspace/v43_hygiene/results'
GAMMA,BETA=5.0,2.0;SEED=7000

def tied(g,mode):
    if mode in ('p0','p1','p2'):g['Wk']=g['Wk']+g['Wq']
    if mode in ('p0','p2','p3'):g['E']=g['E']+g['O'].T
    return g

def zero_covered(g,mode,dv):
    """清零被 project 硬覆盖侧的梯度（累加之后调用）。"""
    if mode in ('p0','p1','p2'):g['Wq'][:]=0.0
    if mode in ('p0','p1','p3'):g['Wv'][:,:dv]=0.0
    if mode in ('p0','p2','p3'):g['O'][:]=0.0
    return g

def run(hygiene):
    cc,tr,va,kp,_=R.load_data()
    dv=32
    arm=v.DualChannelMixer(gamma=GAMMA,beta=BETA,rec_B=64)
    rng=np.random.default_rng(SEED)
    p=R.f32(v.init_params(rng,V=cc.V,gamma=GAMMA));R.project(p,'p0',0.0)
    m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
    phases=[('p0',200,set()),('p2',400,{'Wv'}),('p1',200,{'O'})]
    step=0;rec=[]
    for pi,(cur,nstep,slow) in enumerate(phases):
        if hygiene and pi>0:
            # 阶段切换：即将释放的参数，历史 m/vv 全是无效梯度 → 重置
            release=[]
            if cur=='p2':release=['Wv']        # p0 释放 Wv 块
            if cur=='p1':release=['O']         # p2 释放 O
            for k in release:m[k][:]=0.0;vv[k][:]=0.0
        for i in range(nstep):
            step+=1
            x,y,_=R.build(tr,cc.V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=arm.forward(p,x,y,train=True);g=tied(o['grads'],cur)
            g['gamma']=np.float64(0.0)
            if hygiene:zero_covered(g,cur,dv)
            before={k:np.array(p[k],copy=True) for k in ['Wq','Wv','O']}
            R.adam_step(p,g,m,vv,step,slow)
            if i==0:
                rec.append(dict(phase=cur,step=step,
                    m_Wq=float(np.linalg.norm(m['Wq'])),
                    m_O=float(np.linalg.norm(m['O'])),
                    m_Wv_block=float(np.linalg.norm(m['Wv'][:,:dv])),
                    dWv_block=float(np.linalg.norm(p['Wv'][:,:dv]-before['Wv'][:,:dv])),
                    dO=float(np.linalg.norm(p['O']-before['O']))))
            R.project(p,cur,0.0);p['gamma']=np.float32(GAMMA)
    return rec

out={}
for name,hy in [('v41_原始',False),('v43_卫生',True)]:
    out[name]=run(hy)
    print(f'=== {name} ===')
    for r in out[name]:
        print(f"  阶段 {r['phase']} 首步: |m_Wq|={r['m_Wq']:.4f} "
              f"|m_O|={r['m_O']:.4f} |m_Wv块|={r['m_Wv_block']:.4f} "
              f"ΔWv块={r['dWv_block']:.4f} ΔO={r['dO']:.4f}")
json.dump(out,open(RES+'/diag.json','w'),indent=1,ensure_ascii=False)
