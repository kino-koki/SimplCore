# -*- coding: utf-8 -*-
"""推送前可复现性门禁复核（轻量版）。完整曲线见 limit_test_v8_results.json。"""
import json, math, os, sys, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)) or ".")
jsons = ["sgc_sidecar_final_results.json","complete_beyond_results.json",
         "complete_beyond_v3_results.json","complete_beyond_v4_results.json",
         "final_decisive_results.json","decisive_v6_results.json",
         "limit_optimize_v7_results.json","limit_test_v8_results.json"]
ok = True
for f in jsons:
    raw = open(f, encoding="utf-8").read()
    d = json.loads(raw)
    ok &= ("NaN" not in raw and "Infinity" not in raw and "fingerprint" in d)
    print("  json", f, "OK" if ok else "FAIL")
import importlib.util
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
V4=load("v4","complete_beyond_v4.py"); V7=load("v7","limit_optimize_v7.py")
U=np.random.default_rng(1).normal(0,1,(48,32))
dual=float(np.max(np.abs(V4.direct_causal_conv(U,V4.make_basis(32))-V4.fft_dual(U,V4.make_basis(32)))))
tr,te,V,_=V4.load_corpus(); L=32
rng=np.random.default_rng(9); x,y,dts=V4.sample_window(tr,L,rng)
e1,_=V7.grad_check(V7.SGCArmV7(32,V,64,seed=1,M=64,alpha=0.5,residual=True,rms=True),x,dts,y,rng)
e2,_=V7.grad_check(V7.AttentionArmV7(32,V,64,seed=1,rms=True),x,dts,y,rng)
def one():
    a=V7.SGCArmV7(32,V,64,seed=11,M=64,alpha=0.5,residual=True,rms=True)
    b=V7.AttentionArmV7(32,V,64,seed=11,rms=True)
    V7.train_arm(a,tr,L,300,1011,3e-3,None); V7.train_arm(b,tr,L,300,1011,3e-3,None)
    return V7.eval_arm(a,te,L,7011,40)[0], V7.eval_arm(b,te,L,7011,40)[0]
p,q=one(),one()
det=all(math.isclose(a,b,abs_tol=1e-12) for a,b in zip(p,q))
v8=json.load(open("limit_test_v8_results.json")); f=v8["final_verdict"]; a=v8["T1_steps_curve"]["aggregate"]
cons = (f["A1_at_6000"]==a["step6000"]["A1"] and f["A2min_at_6000"]==a["step6000"]["A2min"]
        and f["QUALITY_COMPLETE_STABLE"]==(v8["T1_steps_curve"]["stable_window"]["longest_consecutive"]>=3))
ok &= (dual<1e-9 and e1<5e-3 and e2<5e-3 and det and cons)
print("  dual",dual,"grad",e1,e2,"deterministic",det,"consistency",cons)
print("GATE:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
