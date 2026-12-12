import subprocess,os,signal,time
KEY='v71_fuse/'+'train.py'
out=subprocess.check_output(['ps','-eo','pid=,cmd=']).decode()
pids=[]
for l in out.splitlines():
    if KEY in l and 'restart.py' not in l and 'kill_old.py' not in l:
        try:pids.append(int(l.split()[0]))
        except:pass
for p in pids:
    try:os.kill(p,signal.SIGTERM)
    except:pass
print('killed',len(pids),flush=True)
time.sleep(2)
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
cfgs=[('l050','0.50'),('l080','0.80'),('l090','0.90'),('l095','0.95'),('l099','0.99'),('l070','0.70')]
for i,(t,la) in enumerate(cfgs):
    log=open(f'/data/workspace/v71_fuse/results/s_{t}.log','w')
    subprocess.Popen(['taskset','-c',str(i%3),'python3',KEY,
                      la,'0.0','2.0','0.08','800','0','1',f's_{t}.json'],
                     cwd='/data/workspace',stdout=log,stderr=subprocess.STDOUT,env=env)
print('6 配置干净启动',flush=True)
