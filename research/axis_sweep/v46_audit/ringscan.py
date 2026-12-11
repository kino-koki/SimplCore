#!/usr/bin/env python3
"""v46 审计 · ring 优化器公平性证伪。

核心质疑：内容臂 v43/v44 用了三阶段日程 + slow lr + 动量重置 + 梯度卫生，
ring 是朴素单阶段 Adam。**优化器预算不对等**可能制造假的质量轴优势。
本脚本给 ring 同等的优化器调优自由度，看它能否追平/反超。

所有配置保持：同 V=62 / 同 seed / 同探针 / 同 800 步 / 同参数 10,113 /
同状态 16,384 B / 同 batch / 同数据。唯一变量是优化器超参与日程。
用法: ringscan.py <tag> <mode> <lr_mult> <steps> <out> [seed]

mode: plain | cosine | warmup | threestage | clip05 | clip20
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v18_cheap')
from ring_baseline import RingKVMixer
_sp44=_ilu.spec_from_file_location('_v44s','/data/workspace/v44_final/screen.py')
vs=_ilu.module_from_spec(_sp44);_sp44.loader.exec_module(vs)
RES='/data/workspace/v46_audit/results'

def adam(p,g,m,vv,t,lr,clip,set_slow=None):
    b1,b2,eps=0.9,0.999,1e-8
    for k in p:
        gg=np.clip(g[k],-clip,clip)
        m[k]=b1*m[k]+(1-b1)*gg;vv[k]=b2*vv[k]+(1-b2)*gg*gg
        p[k]=p[k]-lr*(m[k]/(1-b1**t))/(np.sqrt(vv[k]/(1-b2**t))+eps)

def main(tag,mode,lrm,steps,outname,seed=7000):
    cc,tr,va,kp,_=R.load_data();V=cc.V
    P=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,V,size=y.shape),y),m) for x,y,m in Lk]
    rng=np.random.default_rng(seed);t0=time.time()
    arm=RingKVMixer();p=R.f32(R.init_aligned(rng,V=V))
    m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
    base=R.LR*lrm;clip=1.0
    if mode=='clip05':clip=0.5
    if mode=='clip20':clip=2.0
    first=None;last=None
    for step in range(steps):
        t=step+1
        if mode=='cosine':lr=base*0.5*(1+np.cos(np.pi*t/steps))
        elif mode=='warmup':lr=base*min(1.0,t/200.0)
        elif mode=='threestage':
            # 模拟内容臂三阶段的 lr 强度分布（p0 正常 / p2 慢 / p1 慢）
            frac=t/steps
            lr=base*(1.0 if frac<0.25 else (0.5 if frac<0.75 else 0.25))
        else:lr=base
        x,y,_=R.build(tr,V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
        o=arm.forward(p,x,y,train=True)
        if first is None:first=o['loss']
        last=o['loss'];g=o['grads'];g['gamma']=np.float64(0.0)
        adam(p,g,m,vv,t,lr,clip)
    a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
    fb=vs.full_bpc(arm,p,va)
    out=dict(tag=tag,kind='ring',mode=mode,lr_mult=lrm,steps=steps,seed=seed,
             param_count=sum(q.size for q in p.values()),state_bytes=arm.state_bytes,
             main=a,gen=gg,leak=lk,pure_bpc_full=float(fb),
             collapsed=bool(last>=first*0.98),wall=round(time.time()-t0,1))
    json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print(f'  {tag:<24} EM主={a["em"]:.3f} EM泛={gg["em"]:.3f} '
          f'nll={a["nll"]:.4f} bpc混={a["bpc"]:.4f} 纯全={fb:.4f} '
          f'{out["wall"]}s',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],a[2],float(a[3]),int(a[4]),a[5],
                    int(a[6]) if len(a)>6 else 7000)
