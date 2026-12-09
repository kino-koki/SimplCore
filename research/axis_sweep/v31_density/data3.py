#!/usr/bin/env python3
"""v31 数据修正：事实 key 无放回不重复 + key 池可扩到 m。

v23/data2.py 的两个缺陷：
  (1) key_pool 只有 8 个低频字符，m 个事实有放回抽样 ⇒ 同一 key 对应多个 value，
      恒等槽必然覆盖冲突（信息论限制，不是架构缺陷）
  (2) filler 把 key 池字符全替换成 repl，若池太小会人为简化语料
本版：key_pool 取 K 个低频字符（K≥m），事实 key 用 permutation 无放回。
"""
import sys, numpy as np
sys.path.insert(0,'/data/workspace/v18_cheap')
from char_data import load_data as load_real

def build_m(real_ids,V,key_pool,rng,L=512,m=8,min_gap=96,bsz=2):
    K=len(key_pool)
    assert K>=m, f'key_pool {K} < m {m}（会强制重复）'
    n=real_ids.size
    xs=np.empty((bsz,L),np.int64);ys=np.empty((bsz,L),np.int64)
    mask=np.zeros((bsz,L),bool)
    repl=(int(key_pool[0])+7)%V
    while repl in key_pool:repl=(repl+1)%V
    for b in range(bsz):
        st=int(rng.integers(0,n-L-2));seg=real_ids[st:st+L+1].copy()
        seg[np.isin(seg,key_pool)]=repl
        ks=rng.permutation(key_pool)[:m]                 # 无放回，key 唯一
        vs=rng.integers(0,V,size=m).astype(np.int64)
        for i in range(m):
            if vs[i] in key_pool:vs[i]=(vs[i]+13)%V
        fact_lo,fact_hi=2,max(3,L//4-4)
        p=np.linspace(fact_lo,fact_hi,m).astype(int)
        qlo=max(L//2,fact_hi+min_gap+2)
        q=np.linspace(qlo,L-2,m).astype(int)
        for i in range(m):
            seg[p[i]]=ks[i];seg[p[i]+1]=vs[i]
            seg[q[i]]=ks[i]
            if q[i]+1<=L:seg[q[i]+1]=vs[i]
            mask[b,q[i]]=True
        xs[b]=seg[:-1];ys[b]=seg[1:]
    return xs,ys,mask

def probe_m(real_ids,V,key_pool,n_probe=40,L=512,m=8,min_gap=96,seed=20261208):
    rng=np.random.default_rng(seed)
    return [build_m(real_ids,V,key_pool,rng,L=L,m=m,min_gap=min_gap,bsz=1)
            for _ in range(n_probe)]

def load_data(K=32):
    cc,tr,va,meta=load_real()
    cnt=np.bincount(tr,minlength=cc.V)
    return cc,tr,va,np.argsort(cnt)[:K].astype(np.int64),meta
