#!/usr/bin/env python3
"""v46 · V=256 / B=64（保持 16 KiB 同位宽）：选择性写入门能否恢复 EM？

假设：B=64 时 256 种词全写槽 ⇒ 每槽被 ~4 种词覆盖，事实 key 被后续
filler 覆盖 ⇒ EM 0.34。若降低写入密度（门控），槽内容更纯 ⇒ EM 应回升，
且 **状态一个 bit 不多花**。门控全部零新参数 / 零新状态 / 零架构类型改动。
用法: gatescan.py <tag> <gate> <k> <out> [seed] [steps]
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
GAMMA,BETA,R_SLOW=5.0,2.0,0.1

def main(tag,gate,k,outname,seed=7000,steps=800,sel='rare'):
    cc,tr,va,meta=load_word();V=cc.V
    cnt=np.bincount(tr,minlength=V);kp=np.argsort(cnt)[:8].astype(np.int64)
    P=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,V,size=y.shape),y),m) for x,y,m in Lk]
    # 打乱 value 对照：检验门控是否泄漏 k→v 配对
    Psh=[(x,np.where(m,rl.integers(0,V,size=y.shape),y),m) for x,y,m in P]
    if sel=='rare':   rare=np.argsort(cnt)[:8].astype(np.int64)      # 最低频 8 词（=key_pool）
    elif sel=='top':  rare=np.argsort(cnt)[-8:].astype(np.int64)     # 最高频 8 词
    elif sel=='rand': rare=np.random.default_rng(999).choice(V,8,replace=False).astype(np.int64)
    else: raise ValueError(sel)
    na,nb,nc=steps//4,steps//2,steps//4;na+=(steps-na-nb-nc)
    phases=[('p0',na,set()),('p2',nb,set()),('p1',nc,{'O'})]
    rng=np.random.default_rng(seed);t0=time.time()
    arm=DualChannelMixer(gamma=GAMMA,beta=BETA,rec_B=64,hash_mode='xor',B=64,
                         write_gate=gate,gate_k=k,rare_ids=rare)
    p=R.f32(init_params(rng,V=V,gamma=GAMMA));proj(p,'p0')
    m={q:np.zeros_like(z) for q,z in p.items()};vv={q:np.zeros_like(z) for q,z in p.items()}
    step=0;first=None;last=None
    for pi,(cur,nstep,slow) in enumerate(phases):
        if pi>0:reset_released(m,vv,phases[pi-1][0],cur)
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
    sh=R.metrics(arm,p,Psh);fb=full_bpc(arm,p,va)
    out=dict(tag=tag,gate=gate,gate_k=k,sel=sel,rare_ids=rare.tolist(),V=V,B=64,steps=steps,seed=seed,
             param_count=sum(q.size for q in p.values()),state_bytes=16384,
             main=a,gen=gg,leak=lk,shuffled=sh,pure_bpc_full=float(fb),
             collapsed=bool(last>=first*0.98),wall=round(time.time()-t0,1))
    json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print(f'  {tag:<20} EM主={a["em"]:.3f} EM泛={gg["em"]:.3f} '
          f'EM打乱={sh["em"]:.3f} nll={a["nll"]:.4f} bpc混={a["bpc"]:.3f} '
          f'纯全={fb:.4f} {out["wall"]}s',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],a[2],int(a[3]),a[4],
                    int(a[5]) if len(a)>5 else 7000,
                    int(a[6]) if len(a)>6 else 800,
                    a[7] if len(a)>7 else 'rare')
