import subprocess,os,signal
out=subprocess.check_output(['ps','-eo','pid=,cmd=']).decode()
pids=[]
for l in out.splitlines():
    if 'v71_fuse/'+'train.py' in l and l.rstrip().endswith('.json'):
        nm=l.rstrip().split()[-1]
        if nm.startswith('s_'):pids.append(int(l.split()[0]))
for p in pids:
    try:os.kill(p,signal.SIGTERM)
    except:pass
print('暂停定向',len(pids),'个；正式 6 seeds 继续',flush=True)
