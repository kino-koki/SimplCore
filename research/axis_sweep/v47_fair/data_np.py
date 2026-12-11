#!/usr/bin/env python3
"""去先验数据：与 v22_mqar/data.py 逐行相同，唯一差异是不做
`filler[isin(key_pool)] = repl` 替换 ⇒ filler 里自然保留低频 key。

用于检验「内容寻址优势是否只是任务构造送分」：若去掉替换后
内容臂仍赢，则内容寻址归因成立；若崩到 chance，则优势来自
「key 在 filler 中唯一」这个人工先验。
"""
import numpy as np

def build(real_ids,V,key_pool,rng,L=128,min_gap=96,bsz=4,key_source='pool'):
    n=real_ids.size
    xs=np.empty((bsz,L),np.int64);ys=np.empty((bsz,L),np.int64)
    mask=np.zeros((bsz,L),bool)
    for b in range(bsz):
        k=(int(key_pool[rng.integers(0,len(key_pool))])
           if key_source=='pool' else int(rng.integers(0,V)))
        v=int(rng.integers(0,V))
        while v==k:v=int(rng.integers(0,V))
        st=int(rng.integers(0,n-L-2))
        filler=real_ids[st:st+L+1].copy()
        # 【唯一差异】不做 key_pool 替换；为保持 rng 流逐位一致，
        # 仍执行原代码的 repl 计算（只是不写回）
        repl=(k+7)%V
        while repl in key_pool:repl=(repl+1)%V
        seg=filler.copy()
        p=int(rng.integers(2,max(3,L-min_gap-8)))
        seg[p]=k;seg[p+1]=v
        qlo=p+2+min_gap
        if qlo>=L:qlo=max(p+2,L-2)
        q=int(rng.integers(qlo,L)) if qlo<L else L-1
        seg[q]=k
        if q+1<=L:seg[q+1]=v
        x=seg[:-1];y=seg[1:]
        xs[b]=x;ys[b]=y
        if q<L:mask[b,q]=True
    return xs,ys,mask

def probe_set(real_ids,V,key_pool,n_probe=120,L=128,min_gap=96,
              seed=20261208,key_source='pool'):
    rng=np.random.default_rng(seed);out=[]
    for _ in range(n_probe):
        x,y,m=build(real_ids,V,key_pool,rng,L=L,min_gap=min_gap,
                    bsz=1,key_source=key_source)
        out.append((x,y,m))
    return out
