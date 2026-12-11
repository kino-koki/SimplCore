#!/usr/bin/env python3
"""长度外推轴：位置表 vs RoPE vs 内容槽的 max_len 行为（结构断言，不训练）。"""
import sys,json,numpy as np
sys.path.insert(0,'/data/workspace/v49_tf')
from core_tf import FullTransformer,init_params
sys.path.insert(0,'/data/workspace/v34_dual')
from core import DualChannelMixer
V=62
arm_r=FullTransformer(pos_mode='rope');pr=init_params(np.random.default_rng(0),V,128,'rope')
arm_t=FullTransformer(pos_mode='table');pt=init_params(np.random.default_rng(0),V,128,'table')
cs=DualChannelMixer(gamma=5.0,beta=2.0,rec_B=64)
pc=None
import importlib.util as il
sp=il.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py');m=il.module_from_spec(sp);sp.loader.exec_module(m)
pc=m.init_params(np.random.default_rng(0),V,gamma=5.0)
res={}
for L in (128,256,512,1024,2048):
    x=np.random.default_rng(1).integers(0,V,(1,L));y=np.random.default_rng(2).integers(0,V,(1,L))
    row=dict(L=L)
    for nm,arm,p in [('rope',arm_r,pr),('table',arm_t,pt),('content',cs,pc)]:
        try:
            o=arm.forward(p,x,y,train=False)
            row[nm]=dict(ok=True,loss=round(float(o['loss']),4))
        except Exception as e:
            row[nm]=dict(ok=False,err=type(e).__name__+': '+str(e)[:80])
    res[L]=row
    print(f'  L={L:>5}: rope={row["rope"]["ok"]} table={row["table"]["ok"]} '
          f'content={row["content"]["ok"]}'
          +(f'  table_err={row["table"].get("err","")}' if not row['table']['ok'] else ''))
json.dump(res,open('/data/workspace/v49_tf/results/extrap.json','w'),indent=1,ensure_ascii=False)
