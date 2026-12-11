#!/usr/bin/env python3
"""参数/自由度/状态账：完整 Transformer vs 内容槽。"""
import sys,json,importlib.util as _ilu,numpy as np
sys.path.insert(0,'/data/workspace/v49_tf')
from core_tf import init_params
_sp=_ilu.spec_from_file_location('_v34c','/data/workspace/v34_dual/core.py')
v=_ilu.module_from_spec(_sp);_sp.loader.exec_module(v)
rng=np.random.default_rng(0)
c=v.init_params(rng,62,gamma=5.0)
print(f'{"":<26}{"内容槽":>10}{"TF-table":>11}{"TF-rope":>11}')
def tot(p):return sum(q.size for q in p.values())
ct=tot(c);tt=tot(init_params(rng,62,128,'table'));tr=tot(init_params(rng,62,128,'rope'))
print(f'{"存储参数（不含 gamma）":<26}{ct-1:>10}{tt-1:>11}{tr-1:>11}')
# p1 绑定自由度：Wq≡Wk、Wv[:,:32]=I、O=Eᵀ
def free(p):
    f=sum(q.size for q in p.values())-1
    f-=p['Wq'].size                       # Wq 绑定
    f-=p['O'].size                        # O 绑定
    if p['Wv'].shape[1]>=32:f-=32*32     # Wv 前 32 列=I
    return f
print(f'{"p1 绑定后自由度":<26}{free(c):>10}{free(init_params(rng,62,128,"table")):>11}'
      f'{free(init_params(rng,62,128,"rope")):>11}')
print(f'{"常驻状态（B=64）":<26}{64*64*4:>10}{"O(L) KV":>11}{"O(L) KV":>11}')
print(f'{"位置表 max_len":<26}{"无":>10}{128:>11}{"无":>11}')
d=dict(content=dict(params=ct-1,free_p1=free(c),state_bytes=16384,pos_table=False),
       tf_table=dict(params=tt-1,free_p1=free(init_params(rng,62,128,'table')),
                     state_bytes=None,pos_table=128),
       tf_rope=dict(params=tr-1,free_p1=free(init_params(rng,62,128,'rope')),
                    state_bytes=None,pos_table=False))
json.dump(d,open('/data/workspace/v49_tf/results/params.json','w'),indent=1)
