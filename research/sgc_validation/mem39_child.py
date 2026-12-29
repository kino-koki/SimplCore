import sys,json,resource,numpy as np,sgc_core as C,sgc_fast as F,run_lab as LAB
arm,L,D=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
rho,th=C.make_poles(64,'layered_i2',L_ref=4096,seed=3)
rng=np.random.default_rng(0)
a=(rng.standard_normal((64,D))/8).astype(np.float32)
x=rng.standard_normal((L,D)).astype(np.float32)
base=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
expr={'numpy_kernel':'y=C.kernel(rho,th,a,L)','cpp_kernel':'y=F.kernel_analytic(rho,th,a,L)',
      'numpy_iir':'y,s=C.iir_stepwise(x,rho,th,a)','cpp_iir':'y,s=F.iir_stepwise(x,rho,th,a)',
      'numpy_loc':'y=LAB.local_conv(x)','cpp_loc':'y=F.local_conv(x)'}[arm]
exec(expr)
peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(json.dumps({'arm':arm,'L':L,'D':D,'base_K':base,'peak_K':peak,'delta_K':peak-base}))
