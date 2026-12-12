import subprocess,os,signal
out=subprocess.check_output(['ps','-eo','pid=,cmd=']).decode()
pids=[]
for l in out.splitlines():
    if 'v71_fuse/'+'train.py' in l:
        try:pids.append(int(l.split()[0]))
        except:pass
for p in pids:
    try:os.kill(p,signal.SIGTERM)
    except:pass
print('killed',len(pids))
