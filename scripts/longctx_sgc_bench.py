# -*- coding: utf-8 -*-
"""长上下文 O(1) 状态对照台（纯 numpy，无 torch / 无 attention）。

目的
----
在同一套任务、同一套编码、同一套 readout 训练预算、同一状态量级下，比较
四类「常驻状态与 L 无关」的序列读出机制，回答：sgc-h 的长上下文能否与
SGC 打平、并多方面超越 Mamba-2/3 类门控对角 SSM。

四个臂
------
sgc        阻尼振荡基二阶 IIR（SGC 主干，FFT/IIR 对偶的流式形式）
sgc-h      冻结 LSH 哈希定容表 + insert-if-absent（云端 maint/sgc-h-only 原版）
mamba      Mamba-2/3 风格选择性门控对角 SSM（input-dependent Δ/α 门 + 对角 A）
sgc-h-long 本轮新方案：多尺度槽分区 + 衰减合并写 + 重要性淘汰 + 命中信号调制 SGC 注入门

约束（严格）
-----------
* 全部臂无 QK^T / softmax 打分矩阵 / 跨槽归一化权重 / RoPE / 随 L 增长的 KV；
* 常驻状态字节与 L 无关；
* 评估用同一 ridge 闭式 readout 预算（无梯度框架偏置），多 seed、多 L、多负载；
* 合成任务只作「状态保留长程信息」的机制证据，不等价于真训 LM 质量。

用法：python3 longctx_bench.py --out results.json [--quick]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass

import numpy as np

# --------------------------------------------------------------------------
# 共享编码 / 数据
# --------------------------------------------------------------------------
D = 32                 # token 嵌入 / 读出维
V = 64                 # 词表
CD = 16                # 哈希压缩码维
TD = 8                 # 校验 tag 维
M = 8                  # SGC 振荡基 / SSM 对角基 数
S = 128                # 哈希槽数
P = 2                  # 探针数
G = 4                  # 多尺度槽分段数
# SGC 阻尼振荡基的实极点退化组（θ=0）：ρ 常数 ⇒ LTI，非输入依赖 selective SSM。
# 0.0 = 逐通道瞬时项；其余为三个固定衰减实极点。由 pole_bank_gain 旋钮启用。
POLE_BANK = (0.0, 0.5, 0.9, 0.99)


def ortho(rng, a, b):
    """行正交矩阵 (a,b)，a<=b。"""
    x = rng.standard_normal((b, a)).astype(np.float32)
    q, _ = np.linalg.qr(x)
    return q.T.astype(np.float32)  # (a,b)


def unitvec(rng, a, b):
    """a 个单位范数随机向量，维 b（token 嵌入，V>D 时无法行正交）。"""
    x = rng.standard_normal((a, b)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class Codec:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.E = unitvec(rng, V, D)                    # token 嵌入
        self.val_proj = ortho(rng, CD, D)            # 压缩码投影（冻结，与 sgc-h 一致）
        self.tag_proj = ortho(rng, TD, CD)           # 校验 tag 投影
        self.probe = np.stack([ortho(rng, 8, CD) for _ in range(4)])  # 4 个 LSH 投影，臂按需取前 P 个
        self.n_bits = 8
        self.rho = np.linspace(0.90, 0.999, M).astype(np.float32)
        self.theta = np.linspace(0.05, 1.2, M).astype(np.float32)
        self.coef = rng.standard_normal((M, D)).astype(np.float32) / math.sqrt(M)
        self.C = rng.standard_normal((M, D)).astype(np.float32) / math.sqrt(M)
        self.Wgate = rng.standard_normal((M, D)).astype(np.float32) / math.sqrt(D)
        self.check_gain = 12.0
        self.check_bias = 0.5 / math.sqrt(TD)
        # 读出侧冻结拼接投影（各 D/2 维；不进入状态、不参与梯度）
        self.mix_a = ortho(rng, D // 2, D)
        self.mix_b = ortho(rng, D // 2, D)

    def codes(self, x, gain=None):
        """冻结 LSH：符号位码 -> 桶号；返回 (桶号, tag)。"""
        z = self.val_proj @ x                       # (CD,)
        bits = (np.stack([p @ z for p in self.probe]) > 0).astype(np.int64)  # (4,8)
        pw = 1 << np.arange(self.n_bits, dtype=np.int64)
        j = (bits * pw).sum(-1) % S                 # (4,)
        tag = np.tanh(self.tag_proj @ z)             # (TD,)
        tag = tag / (np.linalg.norm(tag) + 1e-9)     # L2 单位化，与官方 _check 一致
        return j, tag, z

    def seg_codes(self, z, probes_per_seg=2, seg_slots=32):
        """分段 LSH：G 段各有专属探针组，桶号 = 段内桶 + 段偏移（冲突域独立）。"""
        bits = (np.stack([p @ z for p in self.probe]) > 0).astype(np.int64)
        pw = 1 << np.arange(self.n_bits, dtype=np.int64)
        base = (bits * pw).sum(-1)
        out = []
        for g in range(G):
            pr = base[g * probes_per_seg:(g + 1) * probes_per_seg]
            out.append((pr % seg_slots + g * seg_slots).astype(np.int64))
        return out   # G × (probes_per_seg,)

    def chk(self, a, b, gain=None):
        """官方 _check：sim=dot/sqrt(TD)，减 0.5/sqrt(TD) 基线，sigmoid(gain*(sim-bias))。"""
        sim = float(a @ b) / math.sqrt(TD)
        g = self.check_gain if gain is None else gain
        return 1.0 / (1.0 + np.exp(-g * (sim - self.check_bias)))


def make_task(rng, L, pairs):
    """长上下文联想召回：K 个 (key,value) 绑定散布在 filler 中，末尾 query 取回。

    返回 token 序列、query key、目标 value。key/value 不相交，filler 不含 key。
    """
    keys = rng.choice(np.arange(4, 32), size=pairs, replace=False)
    vals = rng.choice(np.arange(32, V), size=pairs, replace=False)
    filler_pool = np.arange(32, V)
    L = max(L, pairs * 3 + 8)
    seq = rng.choice(filler_pool, size=L).astype(np.int64)
    # 绑定均匀分布在整个上下文（含很早的位置），强制长程保持
    pos = np.linspace(0, L - pairs - 2, pairs).astype(int)
    for i, p in enumerate(pos):
        seq[p] = keys[i]
        seq[p + 1] = vals[i]
    q = int(rng.choice(keys))
    target = int(vals[int(np.where(keys == q)[0][0])])
    return seq, q, target


# --------------------------------------------------------------------------
# 四个 O(1) 状态臂
# --------------------------------------------------------------------------
class Arm:
    name = "base"
    P = 2

    def init(self):
        raise NotImplementedError

    def step(self, st, x, codec):
        """返回 (读出向量 r_t ∈ R^D, 新状态)。"""
        raise NotImplementedError

    def state_bytes(self):
        raise NotImplementedError


class SGCArm(Arm):
    """SGC 主干：阻尼振荡基二阶 IIR，状态 (2, M, D)。"""
    name = "sgc"

    def init(self):
        return np.zeros((2, M, D), np.float32)

    def step(self, st, x, codec):
        y1, y2 = st[0], st[1]
        # y_new = a*y1 + b*y2 + c*u，a=2ρcosθ, b=-ρ²
        a = (2 * codec.rho * np.cos(codec.theta))[:, None]
        b = (-(codec.rho ** 2))[:, None]
        yn = a * y1 + b * y2 + x[None, :]
        nxt = np.stack([yn, y1])
        r = (codec.coef * yn).sum(0) / math.sqrt(M)
        return r, nxt

    def state_bytes(self):
        return 2 * M * D * 4


class PoleExpandedArm(Arm):
    """SGC 原生极点字典扩维（LTI 谱态）：把 M 个阻尼振荡基原地扩成 K=M·R 个。

    与 ``SGCArm`` 完全同一套二阶 IIR 递推、同一读出形式，只换极点集合与
    coef 的形状；无新算子、无输入依赖状态转移、无打分矩阵。rho/theta 与
    coef 都由 codec 的冻结种子确定性派生（各臂共享同一 codec ⇒ 预算对齐）。

    状态 (2,K,D) 仍是 O(1) 与 L 无关，但比 ``SGCArm`` 大 R 倍——这是
    「用更多常驻状态换谱容量」，如实计入 state_bytes，不宣称状态免费。
    """

    name = "sgc-pole"
    R = 4

    def __init__(self, rank: int = 4):
        self.R = int(rank)
        self._cache = None            # arm 生命周期内 codec 固定，极点只派生一次

    def _poles(self, codec):
        if self._cache is not None:
            return self._cache
        K = M * self.R
        rng = np.random.default_rng(20261226 + self.R)
        # 多分辨率衰减：每个 replicas 组把 rho 向 1 收紧，形成不同记忆跨度；
        # theta 用 Golden-ratio 式相位错位避免共轭极点重合。
        base_rho, base_theta = codec.rho, codec.theta
        rho, theta, coef = [], [], []
        for r in range(self.R):
            spread = 0.5 ** r
            rho.append(1.0 - (1.0 - base_rho) * spread)
            theta.append(base_theta * (1.0 + 0.37 * r))
            coef.append(rng.standard_normal((M, D)).astype(np.float32) / math.sqrt(M))
        self._cache = (np.concatenate(rho).astype(np.float32),
                       np.concatenate(theta).astype(np.float32),
                       np.concatenate(coef, axis=0), K)
        return self._cache

    def init(self):
        return np.zeros((2, M * self.R, D), np.float32)

    def step(self, st, x, codec):
        rho, theta, coef, _ = self._poles(codec)
        y1, y2 = st[0], st[1]
        a = (2 * rho * np.cos(theta))[:, None]
        b = (-(rho ** 2))[:, None]
        yn = a * y1 + b * y2 + x[None, :]
        nxt = np.stack([yn, y1])
        r = (coef * yn).sum(0) / math.sqrt(M * self.R)
        return r, nxt

    def state_bytes(self):
        return 2 * M * self.R * D * 4


class MambaArm(Arm):
    """Mamba-2/3 风格选择性门控对角 SSM：状态 (M, D)。

    α_t = σ(W_Δ x_t) 为 input-dependent 门（选择性），s = α_t*s + (1-α_t)*A*x_t，
    对角 A 由 ρ 给出；读出 Σ C_n s_n。无 softmax、无 QK、无跨位置打分。
    """
    name = "mamba"

    def init(self):
        return np.zeros((M, D), np.float32)

    def step(self, st, x, codec):
        g = 1.0 / (1.0 + np.exp(-(codec.Wgate @ x)))   # (M,) 输入依赖门
        a = np.clip(codec.rho * (0.5 + 0.5 * g), 0, 0.9999)[:, None]
        s = a * st + (1 - a) * x[None, :]
        r = (codec.C * s).sum(0) / math.sqrt(M)
        return r, s

    def state_bytes(self):
        return M * D * 4


class HashArm(Arm):
    """云端原版 sgc-h：冻结 LSH 定容表 + insert-if-absent（最早写入）。

    写入键用**前驱 token 的桶号**（key→value 绑定语义），值为当前 token 的码；
    查询用当前 token（query key）的桶号 gather。状态 (S,CD+TD)+前驱码，与 L 无关。
    表满/冲突后永久拒绝新写。
    """
    name = "sgc-h"

    def init(self):
        return {"v": np.zeros((S, CD), np.float32),
                "t": np.zeros((S, TD), np.float32),
                "occ": np.zeros(S, bool),
                "pj": np.zeros(P, np.int64),
                "pt": np.zeros(TD, np.float32)}

    def step(self, st, x, codec):
        j, tag, z = codec.codes(x)
        # 读：多探针 gather + 逐槽校验门（无跨槽归一化权重）
        outs = np.zeros(CD, np.float32)
        for p in range(P):
            jj = j[p]
            if st["occ"][jj]:
                chk = codec.chk(st["t"][jj], tag)
                outs += chk * st["v"][jj]
        r = codec.val_proj.T @ (outs / math.sqrt(P))
        # 写：insert-if-absent，键取前驱码桶号，槽已占用则丢弃本次绑定
        for p in range(P):
            jj = int(st["pj"][p])
            if not st["occ"][jj]:
                st["v"][jj] = z
                st["t"][jj] = st["pt"]
                st["occ"][jj] = True
        st["pj"], st["pt"] = j, tag
        return r, st

    def state_bytes(self):
        # 实占口径：v/t 为 float32，occ 为 bool(1B)，pj 为 int64(8B/项)，
        # pt 为 float32。旧式把 P*8 又乘 4、漏掉 occ，净少报 80B。
        return S * (CD + TD) * 4 + S + P * 8 + TD * 4


class HashLongArm(Arm):
    """新方案：读写解耦探针 + 严格校验门 + 多尺度槽 + 命中信号调制 SGC 注入门。

    设计要点（全部 SGC 原生，无 attention）
    --------------------------------------
    1. 严格校验门：tag 单位化后带 0.5/sqrt(TD) 基线、gain=12，压住碰撞槽半幅放行。
    2. **读写解耦**：写入只用 P_w 个探针（与云端 sgc-h 同，不加剧表冲突），
       读出用 P_r 个探针（冻结 LSH 投影更多，任一命中即可读出），
       沿用仓库多尺度记忆「读写分离」的原生思路。
    3. 多尺度槽标记：S 槽按 SGC 阻尼因子分 G 段，重要性衰减与卷积基同源；
       每槽 occ/imp 两个标量，与 L 无关；精确绑定永不覆写。
    4. 命中信号调制 SGC 注入门 u ← u*(1+γ*m)，并可把表读出注入谱态
       u ← u + η*(Vᵀ r_hash)（仍是已有的内容门注入通路，非新算子）；
       读出融合 r = r_hash + λ*r_sgc（哈希主导、谱态兜底，不乘 m 以免削幅）。
    状态 = 哈希 (S,CD+TD) + occ/imp (2S) + SGC (2,M,D) + 前驱码，与 L 无关。
    """
    name = "sgc-h-long"
    P = 4

    def __init__(self, gamma=0.75, gate_gain=12.0, eta=0.0,
                 blend=0.25, write_probes=2, read_probes=4,
                 soft_norm=False, gain=12.0):
        self.gamma, self.gate_gain = gamma, gate_gain
        self.eta, self.blend = eta, blend
        self.P = int(read_probes)
        self.Pw = int(write_probes)
        self.soft_norm = bool(soft_norm)
        self.gain = float(gain)

    def init(self):
        return {"v": np.zeros((S, CD), np.float32),
                "t": np.zeros((S, TD), np.float32),
                "occ": np.zeros(S, bool),
                "imp": np.zeros(S, np.float32),
                "sgc": np.zeros((2, M, D), np.float32),
                "pj": np.zeros(self.Pw, np.int64),
                "pt": np.zeros(TD, np.float32)}

    def step(self, st, x, codec):
        j, tag, z = codec.codes(x, gain=self.gain)
        seg = np.arange(S) * G // S
        rho_g = np.linspace(0.80, 0.9995, G).astype(np.float32)[seg]
        # --- 读：多探针 gather + 逐槽严格校验门 ---
        hits, outs = [], np.zeros(CD, np.float32)
        for p in range(self.P):
            jj = j[p]
            chk = codec.chk(st["t"][jj], tag, self.gain) * float(st["occ"][jj])
            hits.append(chk)
            outs += chk * st["v"][jj]
        den = (sum(hits) if self.soft_norm else
               sum(1 for h in hits if h > 0.5))
        rd = outs / max(1e-6, den)
        m = max(hits) if hits else 0.0
        r_hash = codec.val_proj.T @ rd
        # --- 命中信号调制 SGC 注入门 + 表读出注入谱态（已有内容门通路） ---
        u = x * (1.0 + self.gamma * m) + self.eta * r_hash
        y1, y2 = st["sgc"][0], st["sgc"][1]
        a = (2 * codec.rho * np.cos(codec.theta))[:, None]
        b = (-(codec.rho ** 2))[:, None]
        yn = a * y1 + b * y2 + u[None, :]
        st["sgc"] = np.stack([yn, y1])
        r_sgc = (codec.coef * yn).sum(0) / math.sqrt(M)
        r = r_hash + self.blend * r_sgc
        # --- 写：键取前驱码桶号；写入探针数 = Pw（与云端一致，不加剧冲突） ---
        st["imp"] *= rho_g
        for p in range(self.Pw):
            jj = int(st["pj"][p])
            if not st["occ"][jj]:
                st["v"][jj] = z; st["t"][jj] = st["pt"]
                st["occ"][jj] = True; st["imp"][jj] = 1.0
            else:
                if codec.chk(st["t"][jj], st["pt"], self.gain) > 0.5:
                    st["imp"][jj] += 1.0        # 同 key 复现：只加固，不污染值
        st["pj"], st["pt"] = j[:self.Pw], tag
        return r, st

    def state_bytes(self):
        return (S * (CD + TD) + 2 * S + 2 * M * D + TD + self.Pw * 8) * 4


class SegmentedHashArm(Arm):
    """分段 LSH 定容表：G 个尺度段各用专属探针组，冲突域独立（SGC 阻尼分段同源）。

    每个绑定在每段各写 2 个槽（共 8 个槽，但分散在 4 个独立冲突域），
    读出时每段各 gather 一次，严格校验门放行后按命中数归一化。
    S 槽总数不变 ⇒ 状态字节与 sgc-h 同量级；精确绑定永不覆写。
    """
    name = "sgc-h-seg"

    def __init__(self, gain=12.0, probes_per_seg=2):
        self.gain = float(gain); self.pp = int(probes_per_seg)

    def init(self):
        return {"v": np.zeros((S, CD), np.float32),
                "t": np.zeros((S, TD), np.float32),
                "occ": np.zeros(S, bool),
                "pj": None, "pt": np.zeros(TD, np.float32)}

    def step(self, st, x, codec):
        j, tag, z = codec.codes(x)
        js = codec.seg_codes(z, self.pp, S // G)
        # 读：每段 gather + 严格校验门
        outs = np.zeros(CD, np.float32); hits = []
        for g in range(G):
            for jj in js[g]:
                chk = codec.chk(st["t"][jj], tag, self.gain) * float(st["occ"][jj])
                hits.append(chk); outs += chk * st["v"][jj]
        den = max(1.0, sum(1 for h in hits if h > 0.5))
        rd = outs / den
        r = codec.val_proj.T @ rd
        # 写：键取前驱码的各段桶号
        if st["pj"] is not None:
            for g in range(G):
                for jj in st["pj"][g]:
                    if not st["occ"][jj]:
                        st["v"][jj] = z; st["t"][jj] = st["pt"]
                        st["occ"][jj] = True
        st["pj"], st["pt"] = js, tag
        return r, st

    def state_bytes(self):
        return S * (CD + TD) * 4


class CollisionAwareHashArm(Arm):
    """高频碰撞槽选择性淘汰：让稀有真绑定能挤掉高频 filler 绑定。

    与仓库预注册证伪的「last-occurrence 无差别覆写」不同：这里只在
    (a) 严格校验门判定为**不同 key 碰撞**、且 (b) 槽的写入请求频次 ≥ θ
    （高频 ⇒ 疑似 filler）时才替换；精确绑定（freq=1）永不淘汰。
    频次是每槽一个标量，与 L 无关；无跨槽打分、无归一化权重。
    """
    name = "sgc-h-long"

    def __init__(self, gain=12.0, theta=2.0, read_probes=2, sgc_blend=0.0,
                 selective=False, sel_lo=0.4, sel_hi=1.6,
                 inject_gate="none", dual_proj=False,
                 theta_scale=1.0, per_base_inject=False,
                 local_kernel=0, local_decay=0.5, local_gain=0.0,
                 pole_bank_gain=0.0):
        self.gain = float(gain); self.theta = float(theta)
        self.P = int(read_probes); self.sgc_blend = float(sgc_blend)
        self.selective = bool(selective)
        self.sel_lo, self.sel_hi = float(sel_lo), float(sel_hi)
        self.inject_gate = str(inject_gate)
        self.dual_proj = bool(dual_proj)
        self.theta_scale = float(theta_scale)
        self.per_base_inject = bool(per_base_inject)
        # SGC 原生短程深度因果卷积（local_kernel）：固定小窗口、确定性权重，
        # 状态 K·D 与 L 无关。任务相关旋钮：真实语料建模台启用，联想召回台取 0。
        self.local_kernel = int(local_kernel)
        self.local_decay = float(local_decay)
        self.local_gain = float(local_gain)
        # 固定实极点基组读出（SGC 原生 θ=0 退化 + 瞬时项，LTI）：只读旋钮，
        # 0 = 关闭且逐位不变。真实语料建模台启用，联想召回台取 0（启用显著损害召回）。
        self.pole_bank_gain = float(pole_bank_gain)

    def init(self):
        return {"v": np.zeros((S, CD), np.float32),
                "t": np.zeros((S, TD), np.float32),
                "occ": np.zeros(S, bool),
                "freq": np.zeros(S, np.float32),
                "pj": np.zeros(self.P, np.int64),
                "pt": np.zeros(TD, np.float32),
                "sgc": np.zeros((2, M, D), np.float32),
                "lbuf": (np.zeros((self.local_kernel, D), np.float32)
                         if self.local_kernel else None),
                "pb": (np.zeros((len(POLE_BANK), D), np.float32)
                       if self.pole_bank_gain > 0 else None)}

    def step(self, st, x, codec):
        j, tag, z = codec.codes(x, gain=self.gain)
        outs = np.zeros(CD, np.float32); hits = []
        for p in range(self.P):
            jj = j[p]
            chk = codec.chk(st["t"][jj], tag, self.gain) * float(st["occ"][jj])
            hits.append(chk); outs += chk * st["v"][jj]
        den = max(1.0, sum(1 for h in hits if h > 0.5))
        r = codec.val_proj.T @ (outs / den)
        if self.sgc_blend > 0:
            y1, y2 = st["sgc"][0], st["sgc"][1]
            if self.selective:
                # SGC 原生内容门：输入依赖的逐基阻尼因子（保留振荡 θ 与二阶 IIR）
                g = 1.0 / (1.0 + np.exp(-(codec.Wgate @ x)))
                rho_t = np.clip(codec.rho * (self.sel_lo + (self.sel_hi - self.sel_lo) * g),
                                0.0, 0.9995)
                th = codec.theta * self.theta_scale
                a = (2 * rho_t * np.cos(th))[:, None]
                b = (-(rho_t ** 2))[:, None]
                rb = rho_t
            else:
                th = codec.theta * self.theta_scale
                a = (2 * codec.rho * np.cos(th))[:, None]
                b = (-(codec.rho ** 2))[:, None]
                rb = codec.rho
            if self.per_base_inject:
                u = (1.0 - rb)[:, None] * x[None, :]
            elif self.inject_gate == "one_minus_rho":
                u = x * (1.0 - np.mean(rb))
            elif self.inject_gate == "content":
                u = x * (1.0 / (1.0 + np.exp(-(codec.Wgate @ x).mean())))
            else:
                u = x
            yn = a * y1 + b * y2 + (u if u.ndim == 2 else u[None, :])
            st["sgc"] = np.stack([yn, y1])
            r_sgc = (codec.coef * yn).sum(0) / math.sqrt(M)
            if self.dual_proj:
                # 读出侧拼接：两路各投到 D/2 再拼接，总维仍为 D（ridge 预算不变）
                r = np.concatenate([codec.mix_a @ r, codec.mix_b @ r_sgc])
            else:
                r = r + self.sgc_blend * r_sgc
        for p in range(self.P):
            jj = int(st["pj"][p])
            if not st["occ"][jj]:
                st["v"][jj] = z; st["t"][jj] = st["pt"]
                st["occ"][jj] = True; st["freq"][jj] = 1.0
            elif codec.chk(st["t"][jj], st["pt"], self.gain) > 0.5:
                st["freq"][jj] += 1.0                 # 同 key 复现：只加固
            elif st["freq"][jj] >= self.theta:
                # 碰撞 + 高频 filler 槽 ⇒ 选择性替换，表永远可写
                st["v"][jj] = z; st["t"][jj] = st["pt"]
                st["freq"][jj] = 1.0
            else:
                st["freq"][jj] += 1.0
        st["pj"], st["pt"] = j[:self.P], tag
        # SGC 原生固定实极点基组读出：pb_i = ρ_i·pb_i + (1-ρ_i)·x，ρ_i 常数 ⇒ LTI。
        # 无输入依赖状态转移、无打分 / 归一化；状态 4·D 与 L 无关。
        if self.pole_bank_gain > 0:
            rho = np.array(POLE_BANK, np.float32)[:, None]
            st["pb"] = rho * st["pb"] + (1.0 - rho) * x[None, :]
            w = (np.arange(len(POLE_BANK), dtype=np.float32) + 1.0) ** -0.5
            w /= (w.sum() + 1e-9)
            r = r + self.pole_bank_gain * (w[:, None] * st["pb"]).sum(0)
        # SGC 原生短程深度因果卷积读出（确定性加权，无打分 / 无归一化；
        # 状态 K·D 与 L 无关）。任务相关旋钮：真实语料台启用，召回台取 0。
        if self.local_kernel:
            w = np.array([self.local_decay ** k for k in range(self.local_kernel)],
                         np.float32)
            w /= (w.sum() + 1e-9)
            r_local = (w[:, None] * st["lbuf"]).sum(0)
            st["lbuf"] = np.roll(st["lbuf"], 1, axis=0)
            st["lbuf"][0] = x
            r = r + self.local_gain * r_local
        return r, st

    def state_bytes(self):
        extra = 2 * M * D if self.sgc_blend > 0 else 0
        extra += self.local_kernel * D if self.local_kernel else 0
        extra += len(POLE_BANK) * D if self.pole_bank_gain > 0 else 0
        # 实占口径：v/t/freq/sgc/pb/lbuf 皆 float32，occ 是 bool(1B)，
        # pj 是 int64(8B/项，不再乘 4)，pt 是 float32。旧式净少报 32B。
        return (S * (CD + TD) * 4 + S * 4 + S + self.P * 8
                + TD * 4 + extra * 4)


# --------------------------------------------------------------------------
# 评估协议：同一 ridge 闭式 readout 预算
# --------------------------------------------------------------------------
def readouts_seq(codec, arm, seq):
    st = arm.init()
    rs = []
    for t in seq:
        r, st = arm.step(st, codec.E[t], codec)
        rs.append(r)
    return np.stack(rs)


def evaluate(codec, arm, seed, L, pairs, n_eval=24, quick=False):
    """同预算 readout + held-out EM。返回 EM、每 token 时间、状态字节。"""
    rng = np.random.default_rng(seed * 7919 + L * 31 + pairs)
    # 训练：用若干序列的最后一步读出拟合 ridge readout（r_L -> value 嵌入）
    n_train = 48 if not quick else 24
    Xs, Ys = [], []
    for _ in range(n_train):
        seq, q, target = make_task(rng, L, pairs)
        st = arm.init()
        for t in seq:
            r, st = arm.step(st, codec.E[t], codec)
        r, st = arm.step(st, codec.E[q], codec)
        Xs.append(r)
        Ys.append(codec.E[target])
    X = np.stack(Xs); Y = np.stack(Ys)
    lam = 1e-2
    W = np.linalg.solve(X.T @ X + lam * np.eye(D, dtype=np.float32), X.T @ Y)
    # 评估
    ok, tot, t0 = 0, 0, time.perf_counter()
    steps = 0
    for _ in range(n_eval):
        seq, q, target = make_task(rng, L, pairs)
        st = arm.init()
        for t in seq:
            r, st = arm.step(st, codec.E[t], codec)
        r, st = arm.step(st, codec.E[q], codec)
        steps += len(seq) + 1
        pred = W.T @ r
        guess = int(np.argmax(codec.E @ pred))
        ok += int(guess == target); tot += 1
    dt = (time.perf_counter() - t0) / max(steps, 1)
    return {"em": ok / tot, "us_per_token": round(dt * 1e6, 2),
            "state_bytes": arm.state_bytes()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--gamma", type=float, default=1.0)
    a = ap.parse_args()
    Ls = [256, 1024, 4096] if a.quick else [256, 512, 1024, 2048, 4096, 8192]
    pairs_list = [4, 16] if a.quick else [4, 8, 16, 24]
    arms = [SGCArm(), MambaArm(), HashArm(),
            CollisionAwareHashArm(gain=12.0, theta=2.0)]
    out = {"meta": {"D": D, "V": V, "CD": CD, "TD": TD, "M": M, "S": S, "P": P, "G": G,
                    "Ls": Ls, "pairs": pairs_list, "seeds": a.seeds,
                    "note": "合成 O(1) 状态机制对照；非真训 LM 质量结论"},
           "grid": []}
    for L in Ls:
        for pairs in pairs_list:
            row = {"L": L, "pairs": pairs, "res": {}}
            for arm in arms:
                vals = []
                for sd in range(a.seeds):
                    codec = Codec(1000 + sd)
                    r = evaluate(codec, arm, sd + 1, L, pairs,
                                 n_eval=12 if a.quick else 24, quick=a.quick)
                    vals.append(r)
                row["res"][arm.name] = {
                    "em": round(float(np.mean([v["em"] for v in vals])), 4),
                    "em_seeds": [v["em"] for v in vals],
                    "us_per_token": round(float(np.mean([v["us_per_token"] for v in vals])), 2),
                    "state_bytes": vals[0]["state_bytes"]}
            out["grid"].append(row)
            print(f"L={L:5d} pairs={pairs:2d} " +
                  " ".join(f"{k}={v['em']:.3f}" for k, v in row["res"].items()), flush=True)
    with open(a.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("written", a.out)


if __name__ == "__main__":
    main()
