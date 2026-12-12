import subprocess,os
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
KEY='v72_fast/'+'train.py'
for i,(st,n) in enumerate([(0,'final_a.json'),(1,'final_b.json'),(2,'final_c.json'),
                            (3,'final_d.json'),(4,'final_e.json'),(5,'final_f.json')]):
    log=open(f'/data/workspace/v72_fast/results/{n}.log','w')
    subprocess.Popen(['taskset','-c',str(i%3),'python3',KEY,
                      'AG10','1.0','0.0','Agate','0.5','0.08','800',str(st),'1',n],
                     cwd='/data/workspace',stdout=log,stderr=subprocess.STDOUT,env=env)
print('6 进程已启动：α=1.0 Agate 正式 6 seeds',flush=True)
