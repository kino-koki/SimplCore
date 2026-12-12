import subprocess,os
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
KEY='v71_fuse/'+'train.py'
cfgs=[('q03_l09','0.90','0.3'),('q05_l09','0.90','0.5'),('q07_l09','0.90','0.7'),
      ('q05_l05','0.50','0.5'),('q10_l09','0.90','1.0'),('q10_l099','0.99','1.0')]
for i,(t,la,q) in enumerate(cfgs):
    log=open(f'/data/workspace/v71_fuse/results/s_{t}.log','w')
    subprocess.Popen(['taskset','-c',str(i%3),'python3',KEY,
                      la,q,'2.0','0.08','800','0','1',f's_{t}.json'],
                     cwd='/data/workspace',stdout=log,stderr=subprocess.STDOUT,env=env)
print('6 配置已启动（qctx×lam 组合）',flush=True)
