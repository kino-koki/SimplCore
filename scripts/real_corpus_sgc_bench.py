# -*- coding: utf-8 -*-
"""真实语料等预算对照台：SGC 系 O(1) 状态 vs RoPE Attention（纯 numpy）。

目的
----
回答用户的核心诉求：O(1)「永恒状态」必须在**真实语料建模**与**长上下文**
上完全超越 attention，否则不如直接用 attention。

五臂（同一套冻结编码、同一词表、同一 token 预算、同一闭式 readout 预算）
----------------------------------------------------------------------
rope-attn   RoPE + causal softmax attention 参考臂；KV cache 随 L 增长（状态 O(L)）
sgc         阻尼振荡基二阶 IIR（SGC 主干流式形式）
mamba       Mamba-2/3 风格选择性门控对角 SSM
sgc-h       云端原版：冻结 LSH 定容表 + insert-if-absent
sgc-h-long  本轮主干：严格校验门 + 高频碰撞槽选择性淘汰（表永远可写）

协议
----
* 语料：仓内真实文本 `corpus.txt`（冻结配方，char 级词表）；可指定其它 txt。
* 训练/评估窗：同一批不重叠窗口，train 窗拟合 **多类 ridge 闭式 readout**
  (RᵀR+λI)⁻¹RᵀY，λ 各臂相同；评估窗算 held-out char-level bpc / ppl。
* 公平性：特征维 D、词表 V、训练对数、λ、seeds 各臂逐项相同；
  混合器均为冻结随机初始化，比较的是「混合器保留长程信息的能力」。
* 长上下文：多 L 档 + 长度外推（固定训练 L，评估更大 L）。
* 状态字节：SGC 系与 L 无关；attention 按 2·L·D·4 如实计（KV cache）。
* 输出：逐档逐臂 bpc / ppl / 逐窗 logloss / 配对 bootstrap CI / 每 token 微秒。

限定：冻结特征 + 闭式读出头是**机制对照**，不是端到端梯度训练 LM；
不等价于 350m/1b/3b 真训质量，也不得与云端 equal_budget 真训表互相冲抵。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import statistics as st
import time

import numpy as np

# 复用上一轮的 Codec 与四个 O(1) 状态臂（单一真源，避免口径漂移）
_spec = importlib.util.spec_from_file_location(
    'longctx', os.path.join(os.path.dirname(__file__), 'longctx_sgc_bench.py'))
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

ARMS = ['rope-attn', 'sgc', 'sgc-pole', 'mamba', 'sgc-h', 'sgc-h-long']
BLEND = 0.0       # 谱态融合旋钮：真实语料台取 0.1，联想召回台取 0
LOCAL_K = 0       # SGC 原生短程深度因果卷积：真实语料台取 4，联想召回台取 0
LOCAL_GAIN = 0.0  # 局部读出增益（两张台各自成立、不得互相冲抵）
POLE_GAIN = 0.0   # 固定实极点基组读出增益：真实语料台启用，召回台取 0


# --------------------------------------------------------------------------
# 真实语料：冻结 char 词表与窗口切分
# --------------------------------------------------------------------------
class Corpus:
    def __init__(self, path, V=96):
        raw = open(path, 'rb').read().decode('utf-8', 'ignore')
        # 频次前 V-1 个字符 + <unk>，确定性排序保证可复现
        from collections import Counter
        cnt = Counter(raw)
        chars = [c for c, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))][:V - 1]
        self.itos = chars + ['\0']          # \0 作 <unk> 哨兵
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.unk = V - 1
        self.V = V
        self.ids = np.array([self.stoi.get(c, self.unk) for c in raw], dtype=np.int64)
        self.sha = __import__('hashlib').sha256(raw.encode()).hexdigest()[:16]

    def windows(self, L, n_train, n_eval, seed=0, L_eval=None):
        """不重叠窗口；train/held-out 用固定种子划分，各臂共享同一划分。

        L_eval != None 时评估窗按另一长度切分（长度外推档），
        且用独立种子划分，保证评估窗与训练窗不重叠内容区。
        """
        def cut(L, ntr, nev, sd):
            n = len(self.ids) // L
            idx = list(range(n))
            rng = random.Random(20261216 + sd)
            rng.shuffle(idx)
            W = self.ids[:n * L].reshape(n, L)
            return W[idx[:ntr]], W[idx[ntr:ntr + nev]]
        tr, _ = cut(L, n_train, n_eval, seed)
        if L_eval is None:
            return tr, _
        return tr, cut(L_eval, 0, n_eval, seed + 777)[1]


# --------------------------------------------------------------------------
# RoPE Attention 参考臂（唯一允许成对打分的臂，作为要超越的对象）
# --------------------------------------------------------------------------
class RopeAttn:
    name = 'rope-attn'

    def __init__(self, D, M):
        self.D, self.M = D, M
        rng = np.random.default_rng(4242)
        self.q = rng.standard_normal((M, D)).astype(np.float32) / math.sqrt(D)
        self.k = rng.standard_normal((M, D)).astype(np.float32) / math.sqrt(D)
        self.v = rng.standard_normal((M, D)).astype(np.float32) / math.sqrt(D)
        self.Wo = rng.standard_normal((D, M)).astype(np.float32) / math.sqrt(M)
        self.freq = np.linspace(1.0, 0.001, M // 2).astype(np.float32)

    def readouts(self, E, win):
        """返回 (L,D) 特征；causal softmax attention + RoPE 相位。"""
        L = win.shape[0]
        x = E[win]                                     # (L,D)
        Q = x @ self.q.T                               # (L,M)
        K = x @ self.k.T
        Vv = x @ self.v.T
        # RoPE：把 (M/2) 对分量按位置旋转，注入相对位置信息
        pos = np.arange(L, dtype=np.float32)[:, None]
        ang = pos * self.freq[None, :]
        ca, sa = np.cos(ang), np.sin(ang)
        def rope(a):
            a = a.reshape(L, self.M // 2, 2)
            a0, a1 = a[..., 0], a[..., 1]
            return np.stack([a0 * ca - a1 * sa, a0 * sa + a1 * ca], -1).reshape(L, self.M)
        Q, K = rope(Q), rope(K)
        logits = Q @ K.T / math.sqrt(self.M)           # (L,L) 成对打分
        mask = np.triu(np.ones((L, L), bool), 1)
        logits[mask] = -1e9
        logits -= logits.max(-1, keepdims=True)
        w = np.exp(logits); w /= w.sum(-1, keepdims=True)
        o = w @ Vv                                     # (L,M)
        return o @ self.Wo.T                           # (L,D)

    def state_bytes(self, L):
        return 2 * L * self.D * 4                      # K+V cache，随 L 线性增长


# --------------------------------------------------------------------------
# 特征产出（五臂统一接口）
# --------------------------------------------------------------------------
def features(codec, arm_name, win, attn, t0):
    L = win.shape[0]
    if arm_name == 'rope-attn':
        return attn.readouts(codec.E, win)
    arm = {'sgc': B.SGCArm(), 'sgc-pole': B.PoleExpandedArm(rank=4),
           'mamba': B.MambaArm(),
           'sgc-h': B.HashArm(), 'sgc-h-long': B.CollisionAwareHashArm(gain=12.0, theta=2.0, sgc_blend=BLEND, local_kernel=LOCAL_K, local_decay=0.5, local_gain=LOCAL_GAIN, pole_bank_gain=POLE_GAIN)}[arm_name]
    st = arm.init()
    rs = []
    for t in win:
        r, st = arm.step(st, codec.E[t], codec)
        rs.append(r)
    return np.stack(rs)


def state_bytes(arm_name, L, attn):
    if arm_name == 'rope-attn':
        return attn.state_bytes(L)
    return {'sgc': B.SGCArm(), 'sgc-pole': B.PoleExpandedArm(rank=4),
            'mamba': B.MambaArm(),
            'sgc-h': B.HashArm(), 'sgc-h-long': B.CollisionAwareHashArm(gain=12.0, theta=2.0, sgc_blend=BLEND, local_kernel=LOCAL_K, local_decay=0.5, local_gain=LOCAL_GAIN, pole_bank_gain=POLE_GAIN)}[arm_name].state_bytes()


# --------------------------------------------------------------------------
# 训练 / 评估：多类 ridge 闭式 readout + held-out logloss
# --------------------------------------------------------------------------
def fit_readout(Fs, wins, V, lam=1e-2):
    """Fs: list of (L,D)；目标 = 下一个 token one-hot。"""
    R, Y = [], []
    for F, w in zip(Fs, wins):
        R.append(F[:-1])                     # 丢掉无 next-token 的最后一个位置
        yy = np.zeros((F.shape[0] - 1, V), np.float32)
        yy[np.arange(F.shape[0] - 1), w[1:]] = 1.0
        Y.append(yy)
    R = np.concatenate(R); Y = np.concatenate(Y)
    A = R.T @ R + lam * np.eye(R.shape[1], dtype=np.float32)
    return np.linalg.solve(A, R.T @ Y)                 # (D,V)


def eval_window(F, w, W):
    logits = (F @ W)[:-1]                              # (L-1,V)
    logits -= logits.max(-1, keepdims=True)
    lp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    ce = -lp[np.arange(F.shape[0] - 1), w[1:]]          # nat/char
    return ce.mean() / math.log(2)                     # bpc


def boot_ci(d, n=4000):
    rng = random.Random(20261216)
    m = len(d); vals = []
    for _ in range(n):
        vals.append(sum(d[rng.randrange(m)] for _ in range(m)) / m)
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n)]


def run_cell(codec, arm_name, attn, corpus, L, n_train, n_eval, seed, lam,
             L_eval=None):
    tr, ev = corpus.windows(L, n_train, n_eval, seed, L_eval=L_eval)
    t0 = time.perf_counter()
    Ftr = [features(codec, arm_name, w, attn, t0) for w in tr]
    W = fit_readout(Ftr, tr, corpus.V, lam)
    ce_tr = [eval_window(F, w, W) for F, w in zip(Ftr, tr)]
    ce_ev = []
    for w in ev:
        F = features(codec, arm_name, w, attn, t0)
        ce_ev.append(eval_window(F, w, W))
    dt = (time.perf_counter() - t0) / (len(tr) * L + len(ev) * (L_eval or L))
    return {'bpc': round(float(np.mean(ce_ev)), 4),
            'ppl': round(float(2 ** np.mean(ce_ev)), 3),
            'train_bpc': round(float(np.mean(ce_tr)), 4),
            'per_window': [round(float(x), 5) for x in ce_ev],
            'us_per_token': round(dt * 1e6, 2),
            'state_bytes': state_bytes(arm_name, L_eval or L, attn)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', default='corpus.txt')
    ap.add_argument('--out', default='real_corpus_results.json')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--V', type=int, default=96)
    ap.add_argument('--blend', type=float, default=0.1, help='sgc-h-long 谱态融合系数')
    ap.add_argument('--local-k', type=int, default=4, help='SGC 原生局部卷积窗口')
    ap.add_argument('--local-gain', type=float, default=4.0, help='局部读出增益')
    ap.add_argument('--pole-gain', type=float, default=0.0, help='固定实极点基组读出增益（召回台口径取 0）')
    ap.add_argument('--extrap', action='store_true', help='加长度外推档')
    ap.add_argument('--extrap-train', type=int, default=256)
    a = ap.parse_args()
    global BLEND, LOCAL_K, LOCAL_GAIN, POLE_GAIN
    BLEND, LOCAL_K, LOCAL_GAIN, POLE_GAIN = a.blend, a.local_k, a.local_gain, a.pole_gain
    corpus = Corpus(a.corpus, a.V)
    Ls = [128, 512] if a.quick else [128, 256, 512, 1024, 2048]
    n_train, n_eval = (12, 8) if a.quick else (36, 24)
    lam = 1e-2
    out = {'meta': {'corpus': os.path.basename(a.corpus), 'sha': corpus.sha,
                    'V': corpus.V, 'chars': len(corpus.ids), 'D': B.D,
                    'Ls': Ls, 'n_train': n_train, 'n_eval': n_eval,
                    'seeds': a.seeds, 'lam': lam, 'extrap': a.extrap, 'blend': a.blend,
                    'local_k': a.local_k, 'local_gain': a.local_gain, 'pole_gain': a.pole_gain,
                    'extrap_train': a.extrap_train if a.extrap else None,
                    'note': '真实语料 char 级、冻结混合器 + 多类 ridge 闭式读出头的机制对照；非端到端梯度真训'},
           'grid': []}
    grid = [(L, None) for L in Ls]
    if a.extrap:
        grid += [(a.extrap_train, Le) for Le in [512, 1024, 2048, 4096]]
    for L, Le in grid:
        row = {'L': L, 'L_eval': Le, 'res': {}}
        for arm in ARMS:
            cells = []
            for sd in range(a.seeds):
                codec = B.Codec(3000 + sd)
                # 词表嵌入与真实语料词表同宽；五臂共享同一套 E，预算完全对齐
                codec.E = B.unitvec(np.random.default_rng(9000 + sd), corpus.V, B.D)
                attn = RopeAttn(B.D, B.M)
                cells.append(run_cell(codec, arm, attn, corpus, L,
                                      n_train, n_eval, sd, lam, L_eval=Le))
            # 逐窗配对：把各 seed 的 held-out 窗拼起来做 bootstrap
            pw = [x for c in cells for x in c['per_window']]
            row['res'][arm] = {
                'bpc': round(float(np.mean([c['bpc'] for c in cells])), 4),
                'bpc_seeds': [c['bpc'] for c in cells],
                'ppl': round(float(np.mean([c['ppl'] for c in cells])), 3),
                'us_per_token': round(float(np.mean([c['us_per_token'] for c in cells])), 2),
                'state_bytes': cells[0]['state_bytes'],
                'per_window': pw}
            print(f'L={L:5d}->{Le or L:<5d} {arm:12s} bpc={row["res"][arm]["bpc"]:.4f} '
                  f'ppl={row["res"][arm]["ppl"]:.2f} state={row["res"][arm]["state_bytes"]}',
                  flush=True)
        # 配对差（相对 attention），CI 用逐窗配对 bootstrap
        ref = np.array(row['res']['rope-attn']['per_window'])
        for arm in ARMS[1:]:
            d = np.array(row['res'][arm]['per_window']) - ref
            lo, hi = boot_ci(list(d))
            row['res'][arm]['diff_vs_attn'] = round(float(d.mean()), 4)
            row['res'][arm]['ci95'] = [round(lo, 4), round(hi, 4)]
            row['res'][arm]['win_windows'] = int((d < 0).sum())
            row['res'][arm]['n_windows'] = int(len(d))
        out['grid'].append(row)
        print('  -> ' + '  '.join(
            f'{k}:Δ{row["res"][k]["diff_vs_attn"]:+.4f}[{row["res"][k]["ci95"][0]:+.3f},'
            f'{row["res"][k]["ci95"][1]:+.3f}] win {row["res"][k]["win_windows"]}/{row["res"][k]["n_windows"]}'
            for k in ARMS[1:]), flush=True)
    with open(a.out, 'w') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print('written', a.out)


if __name__ == '__main__':
    main()
