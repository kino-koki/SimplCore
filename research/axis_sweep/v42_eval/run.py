#!/usr/bin/env python3
"""v42 · 最后一轴的统计功效复核（不改架构 / 不改训练 / 不改参数）。

v41_a 的 bpc纯 Δ=-0.0055 CI[-0.0231,+0.0120] 判「平」。原 pure_bpc 用
`reps=10` 次随机采样，测量噪声可能掩盖真实差异。本轮把评估换成
**确定性全量口径**：把验证集切成不重叠 L 块，全量算 loss（两臂同块、同 seed）。
同时保留原 reps=10 口径作 sanity，验证能复现正式数值。

零状态 / 零参数 / 零 FLOPs 训练改动；只改测量，不改模型。
用法: run.py <kind content|ring> <start> <count> <tag>
"""
import sys,json,time,importlib.util as _ilu,os
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v18_cheap')
from ring_baseline import RingKVMixer
sp=_ilu.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_ilu.module_from_spec(sp);sp.loader.exec_module(v)
RES='/data/workspace/v42_eval/results'
STEPS=800;GAMMA,BETA=5.0,2.0

def tied(g,mode):
    if mode in ('p0','p1','p2'):g['Wk']=g['Wk']+g['Wq']
    if mode in ('p0','p2','p3'):g['E']=g['E']+g['O'].T
    return g

def full_bpc(arm,p,va,L=128,bsz=8):
    """确定性全量：验证集切成不重叠 L+1 段，全量 loss / ln2。"""
    n=va.size;nb=(n-1)//L
    if nb<1:return None
    seg=np.stack([va[i*L:(i+1)*L+1] for i in range(nb)])   # (nb,L+1)
    xs=seg[:,:-1];ys=seg[:,1:]
    ls=[]
    for i in range(0,nb,bsz):
        x=xs[i:i+bsz];y=ys[i:i+bsz]
        ls.append(arm.forward(p,x,y,train=False)['loss']*x.size)
    return float(np.sum(ls)/np.sum([xs[i:i+bsz].size for i in range(0,nb,bsz)])/np.log(2.0))

def train(kind,seed,cc,tr,va,kp):
    rng=np.random.default_rng(seed)
    if kind=='ring':
        arm=RingKVMixer();p=R.f32(R.init_aligned(rng,V=cc.V))
        m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
        for step in range(STEPS):
            x,y,_=R.build(tr,cc.V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=arm.forward(p,x,y,train=True);g=o['grads']
            g['gamma']=np.float64(0.0)
            R.adam_step(p,g,m,vv,step+1,set())
    else:
        arm=v.DualChannelMixer(gamma=GAMMA,beta=BETA,rec_B=64)
        p=R.f32(v.init_params(rng,V=cc.V,gamma=GAMMA));R.project(p,'p0',0.0)
        m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
        step=0
        for cur,nstep,slow in [('p0',200,set()),('p2',400,{'Wv'}),('p1',200,{'O'})]:
            for _ in range(nstep):
                step+=1
                x,y,_=R.build(tr,cc.V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
                o=arm.forward(p,x,y,train=True);g=tied(o['grads'],cur)
                g['gamma']=np.float64(0.0)
                R.adam_step(p,g,m,vv,step,slow)
                R.project(p,cur,0.0);p['gamma']=np.float32(GAMMA)
    return arm,p

def main(kind,start,count,tag):
    cc,tr,va,kp,_=R.load_data()
    out=dict(kind=kind,steps=STEPS,tag=tag,per_seed=[])
    for s in range(start,start+count):
        seed=7000+s*101;t0=time.time()
        arm,p=train(kind,seed,cc,tr,va,kp)
        rep10=R.pure_bpc(arm,p,va,np.random.default_rng(95700+seed),reps=10)
        full=full_bpc(arm,p,va)
        z=dict(seed=seed,pure_bpc_reps10=float(rep10),pure_bpc_full=float(full),
               wall=round(time.time()-t0,1))
        out['per_seed'].append(z)
        print(f'  {kind:<8} seed={seed} reps10={rep10:.4f} '
              f'全量={full:.4f} {z["wall"]}s',flush=True)
        json.dump(out,open(RES+f'/{tag}.json','w'),indent=1,ensure_ascii=False)
    print('→',tag,'.json 已落盘',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],int(a[2]),int(a[3]),a[4])
