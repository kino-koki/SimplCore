import sys,json,ctypes as ct,numpy as np,sgc_fast as F
lib=F._lib;P=ct.POINTER(ct.c_float);NULL=ct.cast(None,P)
def p(a):return a.ctypes.data_as(P)
label=sys.argv[1];L,D,M=map(int,sys.argv[2:5])
x=np.ones((8,1),np.float32);rho=np.full(8,0.9,np.float32);th=np.full(8,0.1,np.float32)
a=np.ones((8,1),np.float32);out=np.full((8,),0xDEAD,np.float32)
sr=np.full((8,),0xDEAD,np.float32);si=np.full((8,),0xDEAD,np.float32)
ar=[p(x),p(rho),p(th),p(a),NULL,NULL,NULL,L,D,M,p(out),p(sr),p(si)]
rc=lib.sgc_iir_stepwise(*ar)
print(json.dumps({'label':label,'rc':rc,'out_written':bool(np.any(out!=np.float32(0xDEAD)))}))
