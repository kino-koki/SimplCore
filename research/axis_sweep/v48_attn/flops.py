#!/usr/bin/env python3
"""v48 · 补上判定表一直缺失的 FLOPs 轴（解析账，乘加各计 1 flop）。

三臂参数同构，共同部分：
  X=E[x]                     0（查表）
  k/v/q = X@W*  ×3          3·b·L·d·64, d=32
  logits = o@O               b·L·32·V
mixer 聚合部分（差异所在）：
  内容槽 : 状态构造 + softmax(b,L,B) + 2 路 einsum(b,L,B,16)
           ≈ b·L·B·(16+16+32) + b·L·B·3
  ring   : 同内容槽 A 通道（B=64 窗口），略去 B 通道
  attn   : score(b,L,L,32) + softmax(b,L,L) + w@v(b,L,L,32)
           = b·L²·32 + b·L²·3 + b·L²·32
⇒ 内容槽/ring 对 L 线性（B 常数），attention 对 L 平方。
"""
import json
b,d,V,B=4,32,62,64
def common(L):return 3*b*L*d*64 + b*L*32*V
def content(L):return common(L)+b*L*B*(16+16+32)+b*L*B*3
def ring(L):return common(L)+b*L*B*(16+16)+b*L*B*3
def attn(L):return common(L)+b*L*L*32+b*L*L*3+b*L*L*32
rows=[]
print(f'{"L":>8}{"内容槽(M)":>12}{"ring(M)":>11}{"attn(M)":>11}{"attn/内容":>11}{"Δ状态B":>12}')
for L in [128,512,2048,8192,32768,131072]:
    c,r,a=content(L),ring(L),attn(L)
    kv=L*2*32*4          # attention KV 常驻字节（b=1, k+v, fp32）
    print(f'{L:>8}{c/1e6:>12.2f}{r/1e6:>11.2f}{a/1e6:>11.2f}{a/c:>11.2f}{kv:>12,}')
    rows.append(dict(L=L,content=c,ring=r,attn=a,ratio=a/c,attn_kv_bytes=kv,
                     content_state_bytes=B*64*4))
# 找 attention 与内容槽 FLOPs 相等的交叉点
import numpy as np
for L in range(16,4097):
    if attn(L)>content(L):
        print(f'\n  FLOPs 交叉点 L≈{L}（超过此长度 attention 更贵）');break
else:print('\n  L≤4096 内 attention 始终更贵')
json.dump(dict(rows=rows,note='解析账，b=4/d=32/V=62/B=64；乘加各计 1 flop'),
          open('/data/workspace/v48_attn/results/flops.json','w'),indent=1)
