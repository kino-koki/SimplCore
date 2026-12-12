import subprocess,os,time
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
KEY='v71_fuse/'+'train.py'
for i,(st,n) in enumerate([(0,'final_a.json'),(1,'final_b.json'),(2,'final_c.json'),
                            (3,'final_d.json'),(4,'final_e.json'),(5,'final_f.json')]):
    log=open(f'/data/workspace/v71_fuse/results/{n}.log','w')
    subprocess.Popen(['taskset','-c',str(i%3),'python3',KEY,
                      '0.90','0.0','2.0','0.08','800',str(st),'1',n],
                     cwd='/data/workspace',stdout=log,stderr=subprocess.STDOUT,env=env)
print('6 进程已启动：lam=0.9 qctx=0 β=2.0 lr=0.08 800步，6 seeds',flush=True)
