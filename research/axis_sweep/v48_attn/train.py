#!/usr/bin/env python3
"""v48 · attention + 同等绑定 + 同等 plain Adam（v47 终局协议的第三臂）。

与 v47 `fx_c_*`(内容槽) / `rb_full*`(ring+绑定) 逐位同协议：
全程 p1 proj、gradfix、无课程、无慢 lr、800 步、同探针、同 full_bpc。
唯一差异 = mixer 换成全序列 causal softmax attention。
用法: train.py <start> <count> <out>
"""
import sys,json,time,importlib.util as _ilu
import numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v48_attn')
from core_attn import FullAttentionMixer,init_params
_sp43=_ilu.spec_from_file_location('_v43s','/data/workspace/v43_hygiene/screen.py')
_v43=_ilu.module_from_spec(_sp43);_sp43.loader.exec_module(_v43)
proj,gradfix=_v43.proj,_v43.gradfix
_sp44=_ilu.spec_from_file_location('_v44s','/data/workspace/v44_final/screen.py')
vs=_ilu.module_from_spec(_sp44);_sp44.loader.exec_module(vs)
RES='/data/workspace/v48_attn/results';STEPS=800

def adam(p,g,m,vv,t,lr=R.LR,clip=1.0):
    b1,b2,eps=0.9,0.999,1e-8
    for k in p:
        gg=np.clip(g[k],-clip,clip)
        m[k]=b1*m[k]+(1-b1)*gg;vv[k]=b2*vv[k]+(1-b2)*gg*gg
        p[k]=p[k]-lr*(m[k]/(1-b1**t))/(np.sqrt(vv[k]/(1-b2**t))+eps)

def main(sharp,start,count,outname):
    cc,tr,va,kp,_=R.load_data();V=cc.V
    P=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,V,size=y.shape),y),m) for x,y,m in Lk]
    out=dict(meta=dict(kind='full_attention',bind='p1',sharp=bool(sharp),steps=STEPS,V=V,n_probe=R.N,
        optimizer='plain Adam lr=0.02 clip=1.0，与 v47 两臂完全同一实现',
        state_bytes_note='全序列 KV 随 L 线性，非 O(1)',
        note='参数张量与内容臂逐位同构；唯一差异 = softmax 从 (b,L,B) 换成 (b,L,L)'),
        per_seed=[])
    print(f'=== full_attention + p1 | sharp={sharp} | {count} seeds ===',flush=True)
    for s in range(start,start+count):
        seed=7000+s*101;t0=time.time();rng=np.random.default_rng(seed)
        arm=FullAttentionMixer(gamma=5.0,sharp=sharp)
        p=init_params(rng,V,gamma=5.0);proj(p,'p1')
        p={k:np.float64(v) if k!='gamma' else np.float64(v) for k,v in p.items()}
        m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
        first=None;last=None
        for step in range(STEPS):
            x,y,_=R.build(tr,V,kp,rng,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=arm.forward(p,x,y,train=True)
            if first is None:first=o['loss']
            last=o['loss']
            g=gradfix(o['grads'],'p1')
            adam(p,g,m,vv,step+1)
            proj(p,'p1');p['gamma']=np.float64(5.0)
        a=R.metrics(arm,p,P);gg=R.metrics(arm,p,G);lk=R.metrics(arm,p,Lk)
        fb=vs.full_bpc(arm,p,va)
        z=dict(seed=seed,main=a,gen=gg,leak=lk,pure_bpc_full=float(fb),
               collapsed=bool(last>=first*0.98),wall=round(time.time()-t0,1))
        out['per_seed'].append(z)
        print(f'  attn seed={seed}: EM主={a["em"]:.3f} bpc混={a["bpc"]:.4f} '
              f'纯全={fb:.4f} nll={a["nll"]:.4f} {z["wall"]}s',flush=True)
        json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print('→',outname,'已落盘',flush=True)
if __name__=='__main__':
    a=sys.argv;main(bool(int(a[1])),int(a[2]),int(a[3]),a[4])
