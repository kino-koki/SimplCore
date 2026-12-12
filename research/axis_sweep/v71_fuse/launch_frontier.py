import subprocess,os
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
KEY='v71_fuse/'+'train.py'
# 定向最优：lam=0.99 qctx=1.0 纯3.4164 / EM0.583（v70 q1.5 是 3.4196 / 0.0833）
for i,(st,n) in enumerate([(0,'front_a.json'),(1,'front_b.json'),(2,'front_c.json'),
                            (3,'front_d.json'),(4,'front_e.json'),(5,'front_f.json')]):
    log=open(f'/data/workspace/v71_fuse/results/{n}.log','w')
    subprocess.Popen(['taskset','-c',str(i%3),'python3',KEY,
                      '0.99','1.0','2.0','0.08','800',str(st),'1',n],
                     cwd='/data/workspace',stdout=log,stderr=subprocess.STDOUT,env=env)
print('6 进程已启动：lam=0.99 qctx=1.0 正式 6 seeds',flush=True)
