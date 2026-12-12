#!/usr/bin/env python3
"""v67 · 严格同等训练步数(800/800) + 长度外推轴。
用法: train.py <arm:content|fair> <start> <count> <out>
两臂同 lr=0.02/0.05 cosine 800步、同探针、同全量 bpc；训练后保存权重并
在 L=128/256/512/1024 上做长上下文外推探针（训练只在 L=128）。
"""
import sys,json,time,importlib.util as _ilu,numpy as np
sys.path.insert(0,'/data/workspace/v23_free');import run as R
sys.path.insert(0,'/data/workspace/v66_tune');from core_v66 import TempBlock,init_params as ip_c,proj as pr_c,gradfix as gf_c
sys.path.insert(0,'/data/workspace/v65_fair');from core_v65 import FairTF,init_params as ip_f,proj as pr_f,gradfix as gf_f
_sp44=_ilu.spec_from_file_location('_v44s','/data/workspace/v44_final/screen.py')
vs=_ilu.module_from_spec(_sp44);_sp44.loader.exec_module(vs)
RES='/data/workspace/v67_step/results';STEPS=800
EXT=[128,256,512,1024]
def adam(p,g,m,vv,t,lr,clip=1.0):
    b1,b2,eps=0.9,0.999,1e-8
    for k in p:
        gg=np.clip(g[k],-clip,clip)
        m[k]=b1*m[k]+(1-b1)*gg;vv[k]=b2*vv[k]+(1-b2)*gg*gg
        p[k]=p[k]-lr*(m[k]/(1-b1**t))/(np.sqrt(vv[k]/(1-b2**t))+eps)
def main(arm,start,count,outname):
    cc,tr,va,kp,_=R.load_data();V=cc.V
    P=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261208)
    G=R.probe_set(va,V,kp,n_probe=R.N,L=R.L,min_gap=R.GAP,seed=20261209,key_source='all')
    Lk=R.probe_set(va,V,kp,n_probe=400,L=R.L,min_gap=R.GAP,seed=20261210)
    rl=np.random.default_rng(31337)
    Lk=[(x,np.where(m,rl.integers(0,V,size=y.shape),y),m) for x,y,m in Lk]
    # 长度外推探针：事实段尽量远，query 在末尾；各 L 用独立 seed
    EX={}
    for L in EXT:
        gap=max(R.GAP,L-32) if L>R.L else R.GAP
        EX[L]=R.probe_set(va,V,kp,n_probe=120,L=L,min_gap=gap,seed=20261208+L)
    out=dict(meta=dict(arm=arm,steps=STEPS,cosine=True,
        lr=0.05 if arm=='content' else 0.02,
        param_count=12160,state_bytes=16384,flops='O(L·B)',
        lengths=EXT,note='严格同 800 步；训练仅 L=128，外推探针 L=128/256/512/1024'),per_seed=[])
    print(f'=== {arm} | {count} seeds ===',flush=True)
    for s in range(start,start+count):
        seed=7000+s*101;t0=time.time();rg=np.random.default_rng(seed)
        lr=0.05 if arm=='content' else 0.02
        if arm=='content':
            a=TempBlock(gammaA=0.1,beta=1.0);p=ip_c(rg,V,gammaB=10.0)
            pr, gf, gam, bind = pr_c, gf_c, 10.0, 'full'
        else:
            a=FairTF();p=ip_f(rg,V,gamma=0.3)
            pr, gf, gam, bind = pr_f, gf_f, 0.3, 'free'
        pr(p,bind)
        m={k:np.zeros_like(z) for k,z in p.items()};vv={k:np.zeros_like(z) for k,z in p.items()}
        first=last=None
        for step in range(STEPS):
            x,y,_=R.build(tr,V,kp,rg,L=R.L,min_gap=R.GAP,bsz=R.BSZ)
            o=a.forward(p,x,y,train=True)
            if first is None:first=o['loss']
            last=o['loss'];g=gf(o['grads'],bind)
            g['gamma']=np.float64(0.0)
            adam(p,g,m,vv,step+1,lr*0.5*(1+np.cos(np.pi*step/STEPS)))
            pr(p,bind);p['gamma']=np.float64(gam)
        z=dict(seed=seed,main=R.metrics(a,p,P),gen=R.metrics(a,p,G),
               leak400=R.metrics(a,p,Lk),pure_bpc_full=float(vs.full_bpc(a,p,va)),
               collapsed=bool(last>=first*0.98),wall=round(time.time()-t0,1))
        z['ext']={str(L):R.metrics(a,p,EX[L]) for L in EXT}
        np.savez_compressed(f'{RES}/w_{arm}_{seed}.npz',**{k:np.asarray(v) for k,v in p.items()})
        out['per_seed'].append(z)
        e=z['ext']
        print(f'  {arm} seed={seed}: 纯={z["pure_bpc_full"]:.4f} EM={z["main"]["em"]:.3f} '
              f'外推EM ' + ' '.join(f'{L}:{e[str(L)]["em"]:.3f}' for L in EXT) + f' {z["wall"]}s',flush=True)
        json.dump(out,open(RES+'/'+outname,'w'),indent=1,ensure_ascii=False)
    print('→',outname,'已落盘',flush=True)
if __name__=='__main__':
    a=sys.argv;main(a[1],int(a[2]),int(a[3]),a[4])
