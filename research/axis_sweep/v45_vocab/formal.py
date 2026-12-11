#!/usr/bin/env python3
"""v45 正式 6-seeds 配对：V=256 词级 / B=64 / xor hash / 1600 步。

两臂同 ids / 同 V / 同 seed / 同探针 / 同步数 / 同参数量 22,529 /
同状态 16,384 B。bpc 用确定性全量口径（两臂同块同 seed）。
用法: formal.py <kind content|ring> <start> <count> <out>
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v18_cheap')
from ring_baseline import RingKVMixer
from aligned import init_aligned
sys.path.insert(0,'/data/workspace/v45_vocab')
from codec import load_data as load_word
from core_v45 import DualChannelMixer,init_params
_sp44=_ilu.spec_from_file_location('_v44s','/data/workspace/v44_final/screen.py')
vs=_ilu.module_from_spec(_sp44);_sp44.loader.exec_module(vs)
proj,gradfix,reset_released,adam_r,full_bpc=(vs.proj,vs.gradfix,vs.reset_released,
                                             vs.adam_r,vs.full_bpc)
RES='/data/workspace/v45_vocab/results'
GAMMA,BETA,R_SLOW,STEPS=5.0,2.0,0.1,800
NA,NB,NC=200,400,200
PHASES=[('p0',NA,set()),('p2',NB,set()),('p1',NC,{'O'})]

def main(kind,start,count,outname,B=64):
    cc,tr,va,meta=load_word();V=cc.V
    cnt=np.bincount(tr,minlength=V);kp=np.argsort(cnt)[:8].astype(np.int64)
    P=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,V,size=y.shape),y),m) for x,y,m in Lk]
    out=dict(meta=dict(kind=kind,V=V,B=B,hash='xor' if kind=='content' else 'n/a',
        steps=STEPS,seeds=count,param_count=22529,state_bytes=B*64*4,
        codec='word-level top-255+UNK, 同源莎剧语料',
        n_probe=R.N,L=R.L,min_gap=R.GAP,chance_em=1/V,
        note='V>B 词级严格配对；B 由 B 扫描定为 =V；800 步与 v44 同步数'),
        per_seed=[])
    print(f'=== v45 formal {kind} | {count} seeds × {STEPS} 步 ===',flush=True)
    for s in range(start,start+count):
        seed=7000+s*101;t0=time.time();rng=np.random.default_rng(seed)
        first=None;last=None
        if kind=='ring':
            arm=RingKVMixer(B=B);p=R.f32(init_aligned(rng,V=V))
            m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
            for step in range(STEPS):
                x,y,_=R.build(tr,V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
                o=arm.forward(p,x,y,train=True)
                if first is None:first=o['loss']
                last=o['loss'];g=o['grads'];g['gamma']=np.float64(0.0)
                R.adam_step(p,g,m,vv,step+1,set())
        else:
            arm=DualChannelMixer(gamma=GAMMA,beta=BETA,rec_B=64,hash_mode='xor',B=B)
            p=R.f32(init_params(rng,V=V,gamma=GAMMA));proj(p,'p0')
            m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
            step=0
            for pi,(cur,nstep,slow) in enumerate(PHASES):
                if pi>0:reset_released(m,vv,PHASES[pi-1][0],cur)
                for _ in range(nstep):
                    step+=1
                    x,y,_=R.build(tr,V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
                    o=arm.forward(p,x,y,train=True)
                    if first is None:first=o['loss']
                    last=o['loss'];g=gradfix(o['grads'],cur)
                    g['gamma']=np.float64(0.0)
                    adam_r(p,g,m,vv,step,slow,R_SLOW)
                    proj(p,cur);p['gamma']=np.float32(GAMMA)
        a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
        fb=full_bpc(arm,p,va)
        z=dict(seed=seed,main=a,gen=gg,leak=lk,pure_bpc_full=float(fb),
               collapsed=bool(last>=first*0.98),wall=round(time.time()-t0,1))
        out['per_seed'].append(z)
        print(f'  {kind} seed={seed}: EM主={a["em"]:.3f} EM泛={gg["em"]:.3f} '
              f'EM泄={lk["em"]:.4f} nll={a["nll"]:.4f} bpc混={a["bpc"]:.3f} '
              f'纯全={fb:.4f} {z["wall"]}s',flush=True)
        json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print('→',outname,'已落盘',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],int(a[2]),int(a[3]),a[4],
                     int(a[5]) if len(a)>5 else 64)
