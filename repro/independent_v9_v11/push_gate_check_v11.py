# -*- coding: utf-8 -*-
"""v9-v11 包门禁复核(轻量): JSON 完整 / 最终判定 / 双形式 / 梯度 / 短训确定性。"""
import json,math,os,importlib.util,numpy as np,sys
os.chdir(os.path.dirname(os.path.abspath(__file__)) or ".")
need=["v9b_validate_results.json","v9c_grid_results.json","v9d_final_results.json",
      "v10_probe_results.json","v11_A_seed11.json","v11_A_seed22.json","v11_A_seed33.json",
      "v11_alibi_results.json"]
ok=True
for f in need:
    raw=open(f,encoding="utf-8").read(); d=json.loads(raw)
    good=("NaN" not in raw and "Infinity" not in raw)
    print(" ",f,"OK" if good else "FAIL"); ok&=good
fin=json.load(open("v11_alibi_results.json"))["final"]
ok &= (fin["COMPLETE_BEYOND"] is False and fin["MECHANICAL_COMPLETE"] is False)
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
V9=load("v9","complete_beyond_v9.py")
tr,te,V,_=V9.load_corpus()
cfg=dict(D=32,V=V,L=48,Vc=64,M=64,n_eval=25,n_eval_ood=15,ood_L=(96,192,384),train=tr,test=te)
o=dict(layers=2,M=64,alpha=0.0,beta=1.0,Hmult=2,lr=3e-3,curriculum=(48,96,192))
a,b=V9.build_pair(cfg,o,1); rng=np.random.default_rng(9)
x,y,dts=V9.sample_window(tr,48,rng)
e1,_=V9.grad_check(a,x,dts,y,rng); e2,_=V9.grad_check(b,x,dts,y,rng)
U=np.random.default_rng(1).normal(0,1,(48,64)); K=V9.kernel(V9.make_basis(64),48)
yy,c=V9.fft_conv_fwd(U,K); ref=np.zeros_like(U)
for t in range(48): ref[t]=np.einsum("tm,tm->m",K[:t+1][::-1],U[:t+1])
dual=float(np.max(np.abs(yy-ref)))
def one():
    aa,bb=V9.build_pair(cfg,o,11)
    V9.train_arm(aa,tr,48,200,1011,3e-3,(48,96,192)); V9.train_arm(bb,tr,48,200,1011,3e-3,(48,96,192))
    m=V9.measure(cfg,aa,bb,11,20,10,(96,192,384)); return [m["A1"],m["A2min"],m["A3"]]
p,q=one(),one(); det=all(math.isclose(u,v,abs_tol=1e-12) for u,v in zip(p,q))
ok &= dual<1e-9 and e1<5e-3 and e2<5e-3 and det
print("  dual",dual,"grad",e1,e2,"det",det,"COMPLETE_BEYOND",fin["COMPLETE_BEYOND"])
print("GATE:","PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
