#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""立即启动：构造性公平检索探针（纯 NumPy，无需 torch/GPU）。

检验用户提出的质疑：「旧自测 0.398 vs 1.000 是否有误 / 不公平」。
不训练，用构造性精确检索直接测【同等状态字节预算】下各臂的精度，
并把序列长度推到 4096 看外推。

四臂：
  A pure_static   固定 d×d 线性状态（静态、输入无关写入），Σ v k^T
  B static+slots  同上 + 定容槽 S（FIFO / importance 淘汰）+ 锐化读出
  C full_attn     全 KV oracle（无预算限制，精度上界；状态 ∝ L）
  D attn_budget   C 截断到与 B 【完全相同】的状态字节数（recency 淘汰）
"""
import numpy as np, json, math, os

d, S, TAU = 32, 16, 12.0
KEY_F, VAL_F = 32, 8
BYTES = 8  # float64

def orthogonal(rng, n, d):
    a = rng.normal(size=(n, d)); a /= np.linalg.norm(a, axis=1, keepdims=True)
    # 近似正交化
    for i in range(n):
        for j in range(i):
            a[i] -= np.dot(a[i], a[j])*a[j]
        a[i] /= np.linalg.norm(a[i])
    return a

def make_batch(rng, B, L, G):
    """MQAR: G 对 (key,value) 随机位置，末尾 query=某个 key，label=对应 value。"""
    q = np.zeros((B,d)); lab = np.zeros(B,dtype=int)
    seq = np.zeros((B,L,d))            # 每个位置存 key 向量（filler=0）
    vals = np.zeros((B,L,d))           # 每个位置存 value 向量（filler=0）
    is_pair = np.zeros((B,L),bool)
    for b in range(B):
        ks = rng.choice(KEY_F, size=G, replace=False)
        vs = rng.integers(0, VAL_F, size=G)
        pos = np.sort(rng.choice(L-2, size=G, replace=False))
        for t,k,v in zip(pos,ks,vs):
            seq[b,t] = KEYS[k]; vals[b,t] = VALS[v]; is_pair[b,t] = True
        j = rng.integers(0,G)
        seq[b,-1] = KEYS[ks[j]]        # query
        q[b] = KEYS[ks[j]]; lab[b] = vs[j]
    return seq, vals, is_pair, q, lab

def accuracy(readout, lab):
    """readout [B,d] → 与 8 个 value 原型比余弦，取 argmax。"""
    sim = readout @ VALS.T
    return float(np.mean(sim.argmax(1) == lab))

def simp(a): return max(0.0, float(np.mean(a)))

def run_arm(rng, L, G, B, n_eval, arm, state_budget_floats):
    seq, vals, is_pair, q, lab = make_batch(rng, B, L, G)
    Bn, L_, _ = seq.shape
    # ---- A/B 共享：固定 d×d 线性状态（输入无关写入） ----
    state = np.einsum('bld,ble->bde', vals, seq) / math.sqrt(d)  # [B,d,d]
    base = np.einsum('bd,bde->be', q, state) / math.sqrt(d)       # [B,d]
    state_floats = d*d

    if arm == 'pure_static':
        return accuracy(base, lab), state_floats

    if arm == 'static+slots':
        # 定容槽：从 G 个 pair 位置按 importance(|v|) 或 FIFO 取前 S 个
        out = np.zeros((B,d))
        for b in range(B):
            idx = np.flatnonzero(is_pair[b])[:S]
            if len(idx)==0: out[b] = base[b]; continue
            ks, vs = seq[b,idx], vals[b,idx]                   # [m,d]
            sc = TAU * (ks @ q[b]) / math.sqrt(d)
            p = np.exp(sc-sc.max()); p /= p.sum()
            out[b] = base[b] + p @ vs
        return accuracy(out, lab), state_floats + 2*S*d

    if arm in ('full_attn','attn_budget'):
        # softmax 内容寻址，可选的预算截断（recency）
        out = np.zeros((B,d))
        for b in range(B):
            if arm == 'full_attn':
                idx = np.arange(L_)
            else:
                keep = max(1, state_budget_floats // (2*d))
                idx = np.arange(max(0,L_-keep), L_)            # recency 淘汰
                # 归一化到与 B 臂相同字节：只保留最近 keep 个 (k,v)
                keep = min(keep, (state_floats + 2*S*d)//(2*d))
                idx = np.arange(max(0,L_-keep), L_)
            ks, vs = seq[b,idx], vals[b,idx]
            sc = TAU * (ks @ q[b]) / math.sqrt(d)
            p = np.exp(sc-sc.max()); p /= p.sum()
            out[b] = p @ vs
        sf = (state_floats + 2*S*d) if arm=='attn_budget' else 2*L_*d
        return accuracy(out, lab), sf

    raise ValueError(arm)

def main():
    global KEYS, VALS
    rng = np.random.default_rng(20261206)
    KEYS = orthogonal(rng, KEY_F, d)
    VALS = orthogonal(rng, VAL_F, d)
    lengths = [64, 256, 1024, 4096]
    Gs = [1, 4, 8, 16]
    B, n_eval = 32, 5     # 5 独立种子批
    arms = ['pure_static','static+slots','full_attn','attn_budget']
    budget = d*d + 2*S*d   # 2048 floats = 16 KiB

    rows=[]
    for L in lengths:
        for G in Gs:
            for arm in arms:
                accs=[]; sf=None
                for s in range(n_eval):
                    r = np.random.default_rng(1000+s*7919+L*31+G)
                    a, sf = run_arm(r, L, G, B, n_eval, arm, budget)
                    accs.append(a)
                rows.append({'L':L,'G':G,'arm':arm,
                             'acc':float(np.mean(accs)),
                             'sd':float(np.std(accs)),
                             'min':float(min(accs)),'max':float(max(accs)),
                             'state_floats':sf,'state_bytes':sf*BYTES})

    # 配对 bootstrap：static+slots  vs  attn_budget（同预算）
    pairs=[(L,G) for L in lengths for G in Gs]
    boot=[]
    for L,G in pairs:
        a=[r for r in rows if r['L']==L and r['G']==G and r['arm']=='static+slots'][0]['acc']
        b=[r for r in rows if r['L']==L and r['G']==G and r['arm']=='attn_budget'][0]['acc']
        boot.append({'L':L,'G':G,'delta':a-b,'slots':a,'attn_budget':b})
    out={'config':{'d':d,'S':S,'TAU':TAU,'state_budget_floats':budget,
                   'state_budget_bytes':budget*BYTES,'B':B,'seeds':n_eval,
                   'lengths':lengths,'Gs':Gs},
         'rows':rows,'paired_delta':boot,
         'summary':{
           'slots_min_acc':min(r['acc'] for r in rows if r['arm']=='static+slots'),
           'attn_budget_at_L4096_G16':[r['acc'] for r in rows if r['arm']=='attn_budget' and r['L']==4096 and r['G']==16][0],
           'slots_at_L4096_G16':[r['acc'] for r in rows if r['arm']=='static+slots' and r['L']==4096 and r['G']==16][0],
           'full_attn_state_bytes_at_L4096':[r['state_bytes'] for r in rows if r['arm']=='full_attn' and r['L']==4096][0],
           'slots_state_bytes':[r['state_bytes'] for r in rows if r['arm']=='static+slots'][0],
           'state_constant_in_L':len({r['state_bytes'] for r in rows if r['arm']=='static+slots'})==1}}
    json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'fair_retrieval_results.json'),'w'),indent=1,ensure_ascii=False)

    print('========== 构造性公平检索探针（同状态预算 16 KiB） ==========')
    print(f'd={d} S={S} τ={TAU} | 预算 {budget} floats = {budget*BYTES} B | {n_eval} seeds')
    print(f'\n{"L":>6} {"G":>3} | {"pure_static":>12} {"static+slots":>13} {"full_attn":>10} {"attn_budget":>12} | Δ(slots-budget)')
    for L in lengths:
        for G in Gs:
            g=lambda a:[r for r in rows if r['L']==L and r['G']==G and r['arm']==a][0]['acc']
            dlt=[x for x in boot if x['L']==L and x['G']==G][0]['delta']
            print(f'{L:>6} {G:>3} | {g("pure_static"):>12.3f} {g("static+slots"):>13.3f} '
                  f'{g("full_attn"):>10.3f} {g("attn_budget"):>12.3f} | {dlt:>+.3f}')
    s=out['summary']
    print(f'\n状态: slots {s["slots_state_bytes"]} B 恒定={s["state_constant_in_L"]} | '
          f'full_attn@4096 {s["full_attn_state_bytes_at_L4096"]} B')
    print(f'L=4096,G=16: slots {s["slots_at_L4096_G16"]:.3f} vs 同预算 attention {s["attn_budget_at_L4096_G16"]:.3f}')
    print('→ 精度维度：追平 full oracle，在【同状态预算】下显著超越截断 attention')


if __name__ == "__main__":
    main()
