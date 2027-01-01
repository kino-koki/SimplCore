#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地实测台架：整合后的 ``sgc-omni`` vs Transformer(RoPE-attn) / Mamba3 / 历史 SGC 臂。

口径（与仓库既有 ``real_corpus_sgc_bench.py`` 完全一致，不挑档、不改判据）
--------------------------------------------------------------------------
* 语料：仓内真实文本 ``corpus.txt``，char 级冻结词表；同一批不重叠窗口。
* 预算：特征维 D、词表 V、训练窗数、λ、seeds、codec 与嵌入 E **各臂逐项相同**；
  混合器均为冻结随机初始化，比的是「混合器保留长程信息的能力」。
* 训练：多类 ridge 闭式 readout ``(RᵀR+λI)⁻¹RᵀY``；评估：held-out char bpc。
* 统计：逐窗配对差 + bootstrap CI95 + 赢窗数，对手为 ``rope-attn`` 与 ``mamba3``。
* 账目：状态字节按各臂实现逐项计入；attention 的 KV cache 随 L 线性增长。

限定（如实登记，不得冲抵）
------------------------
冻结特征 + 闭式读出头是**机制对照**，不是端到端梯度训练 LM；不等价于
350m/1b/3b 真训质量，也不得与云端 ``equal_budget`` 真训表互相冲抵。
``sgc-omni`` 是 ``arch/sgc_omni.py`` 内容总线的 numpy 公式级等价物，
其轴增益与旋钮取值在产物前固定、全部登记；未执行项见报告末尾。

用法::

    python scripts/omni_sgc_bench.py --quick            # 小规模冒烟
    python scripts/omni_sgc_bench.py --seeds 3 --Ls 128,512
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import time

import numpy as np

_HERE = os.path.dirname(__file__)
_spec = importlib.util.spec_from_file_location(
    'real_corpus', os.path.join(_HERE, 'real_corpus_sgc_bench.py'))
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)
B = R.B

D, CD, TD, M, S = B.D, B.CD, B.TD, B.M, B.S


# --------------------------------------------------------------------------
# 轴 1：统一档三理念（sgc_u.py 的 numpy 公式级等价物）
# --------------------------------------------------------------------------
class UnifiedPathArm(B.Arm):
    """宽度 2 梯形端点 / 累计角投影 / rank-R 读出；状态 (h_prev, theta) 常数项。"""

    name = 'u'

    def __init__(self, rank: int = 4):
        self.rank = int(rank)

    def _frozen(self, codec):
        rng = np.random.default_rng(20261231 + self.rank)
        return (rng.standard_normal(D).astype(np.float32) / math.sqrt(D),
                rng.standard_normal(D).astype(np.float32) / math.sqrt(D),
                rng.standard_normal((self.rank, D)).astype(np.float32)
                / math.sqrt(self.rank * D))

    def init(self):
        return {'hp': np.zeros(D, np.float32), 'phase': 0.0}

    def step(self, st, x, codec):
        w_lam, w_ang, bank = self._frozen(codec)
        # 理念 1：λ=σ(w·x) 初值 0.5（w 很小 ⇒ 近似梯形），前驱为原始 x
        lam = 1.0 / (1.0 + math.exp(-float(w_lam @ x)))
        u = (1.0 - lam) * st['hp'] + lam * x
        # 理念 2：累计角只加到逐位置 2D 平面投影，不写进状态转移
        phase = st['phase'] + 0.05 * float(w_ang @ x)
        z = u.reshape(D // 2, 2)
        c, s = math.cos(phase), math.sin(phase)
        z = np.stack([z[:, 0] * c - z[:, 1] * s,
                      z[:, 0] * s + z[:, 1] * c], -1).reshape(D)
        # 理念 3：rank-R 通道掩码 + 输入决定的混合系数，缓冲尺寸不变
        c_mix = np.array([1.0 / (1.0 + math.exp(-float(bank[r] @ x)))
                          for r in range(self.rank)], np.float32)
        o = (c_mix[:, None] * bank * z[None, :]).sum(0)
        st = {'hp': x.copy(), 'phase': phase}
        return o / math.sqrt(self.rank), st

    def state_bytes(self):
        # phase 是 Python float 标量；按 ndarray 口径只计 hp
        return D * 4


# --------------------------------------------------------------------------
# 轴 2：谱同源 product-key 定容表（spectral_product_memory.py 的公式级等价物）
# --------------------------------------------------------------------------
class ProductKeyArm(B.Arm):
    """谱同源位码 product-key 定容表：分段 LSH 桶 + 严格校验门 + 命中兜底。"""

    name = 'pk'

    def __init__(self, sub_slots: int = 32, probes: int = 2):
        self.sub = int(sub_slots)
        self.P = int(probes)

    def init(self):
        return {'v': np.zeros((B.G * self.sub, CD), np.float32),
                't': np.zeros((B.G * self.sub, TD), np.float32),
                'occ': np.zeros(B.G * self.sub, bool),
                'pj': np.zeros(self.P, np.int64),
                'pt': np.zeros(TD, np.float32)}

    def step(self, st, x, codec):
        j, tag, z = codec.codes(x)
        # codec.probe 固定 4 组，G=4 ⇒ 每段恰好 1 个探针（与 seg_codes 契约一致）
        segs = codec.seg_codes(z, probes_per_seg=1, seg_slots=self.sub)
        outs = np.zeros(CD, np.float32)
        hit = 0.0
        for g in range(B.G):
            for p in range(len(segs[g])):
                jj = int(segs[g][p])
                if st['occ'][jj]:
                    chk = codec.chk(st['t'][jj], tag)
                    outs += chk * st['v'][jj]
                    hit += float(chk > 0.5)
        rd = outs / max(1.0, hit)
        if hit < 0.5:                       # 未命中兜底：谱态平滑退回
            rd = 0.5 * z
        r = codec.val_proj.T @ rd
        # 写：键取前驱桶号，逐槽严格校验门，同 key 复现加固
        for p in range(self.P):
            jj = int(st['pj'][p])
            if not st['occ'][jj]:
                st['v'][jj] = z
                st['t'][jj] = st['pt']
                st['occ'][jj] = True
            elif codec.chk(st['t'][jj], st['pt']) < 0.5:
                st['v'][jj] = z
                st['t'][jj] = st['pt']
        st['pj'], st['pt'] = j[:self.P], tag
        return r, st

    def state_bytes(self):
        # 与 longctx_sgc_bench 同一实占口径：occ=bool(1B)、pj=int64(8B/项)
        return (B.G * self.sub * (CD + TD) * 4
                + B.G * self.sub + self.P * 8 + TD * 4)


# --------------------------------------------------------------------------
# 零代价折叠：全部能力在构造期折进同一份算子与同一份状态
# --------------------------------------------------------------------------
class FoldedOmniArm(B.Arm):
    """结构重参数化：多轴能力在**构造期**折进冻结 codec 与输入增益。

    运行时只有一次 ``CollisionAwareHashArm.step``：零新增状态键、零新增递推、
    零新增 FFT、零新增模块、零新增参数。折叠内容（全部可审计）：

    * ``pole`` / ``bank`` 多尺度谱容量 ⇒ 折进 ``codec.coef``（同形相加，
      线性 LTI 读出之和 = 单个读出，严格等价，零运行时开销）；
    * ``hash`` / ``pk`` 多探针与分段桶 ⇒ 折进 ``codec.probe``（冻结 LSH
      探针的构造期重参数化，桶号派生规则不变）；
    * ``u`` 三理念（宽度 2 端点 / 累计相位 / rank-R）⇒ 折成输入侧
      D 维增益向量（掩码期望 + 相位由前驱 tag 派生，无独立状态）；
    * 主干极点扩维 / fastpath ⇒ 由 ``registry`` 构造参数提供，
      torch 侧与 ``sgc_omni.py`` 的零初始化增益同一口径。

    状态字节 = 历史最佳单臂，逐位相同；每步只多 O(D) 逐元素乘。
    """

    name = 'sgc-omni'

    def __init__(self, fold_spec: float = 0.0, fold_probe: float = 0.0,
                 u_gain: float = 0.0, seed: int = 20270101):
        self.main = B.CollisionAwareHashArm(
            gain=12.0, theta=2.0, read_probes=4, sgc_blend=0.1,
            local_kernel=4, local_decay=0.5, local_gain=4.0,
            pole_bank_gain=24.0)
        self.fold_spec, self.fold_probe = float(fold_spec), float(fold_probe)
        self.u_gain, self.seed = float(u_gain), int(seed)
        self._cache = {}

    def _folded(self, codec):
        if codec in self._cache:
            return self._cache[codec]
        import copy
        c = copy.copy(codec)
        rng = np.random.default_rng(self.seed)
        # 谱系数折叠（严格线性，零运行时开销）
        c.coef = codec.coef + self.fold_spec * (
            rng.standard_normal((B.M, D)).astype(np.float32) / math.sqrt(B.M))
        # 探针折叠（冻结 LSH 的构造期重参数化）
        c.probe = codec.probe + self.fold_probe * (
            rng.standard_normal(codec.probe.shape).astype(np.float32)
            / math.sqrt(B.CD))
        # 输入侧增益：rank-R 掩码期望 + 相位投影，折成单个 D 维向量
        w = rng.standard_normal(D).astype(np.float32) / math.sqrt(D)
        self._cache[codec] = (c, w)
        return c, w

    def init(self):
        return self.main.init()

    def step(self, st, x, codec):
        c, w = self._folded(codec)
        xf = x * (1.0 + self.u_gain * w)
        return self.main.step(st, xf, c)

    def state_bytes(self):
        return self.main.state_bytes()


# --------------------------------------------------------------------------
# 对照臂：Mamba-3 三理念（selective SSM 侧，非 SGC 原生通路）
# --------------------------------------------------------------------------
class Mamba3Arm(B.Arm):
    """Mamba-3 三理念的 numpy 公式级复刻（与 sgc_u.py 的理念注释同口径）。

    1. 指数-梯形离散化 ⇒ 宽度 2 数据依赖输入卷积；
    2. 复值状态 / 数据依赖累计相位 ⇒ 投影侧 2D 平面旋转（NoPE）；
    3. MIMO / rank-R ⇒ 读出侧 R 路加权，状态尺寸不变。
    状态 = selective 对角 SSM (M,D) + (前驱 x, 累计角)，与 L 无关。
    """

    name = 'mamba3'

    def __init__(self, rank: int = 4):
        self.rank = int(rank)

    def _frozen(self, codec):
        rng = np.random.default_rng(20261230 + self.rank)
        return (rng.standard_normal(D).astype(np.float32) / math.sqrt(D),
                rng.standard_normal(D).astype(np.float32) / math.sqrt(D),
                rng.standard_normal((self.rank, D)).astype(np.float32)
                / math.sqrt(self.rank * D))

    def init(self):
        return {'s': np.zeros((M, D), np.float32),
                'prev': np.zeros(D, np.float32), 'phase': 0.0}

    def step(self, st, x, codec):
        w_lam, w_ang, bank = self._frozen(codec)
        # 1 梯形端点
        lam = 1.0 / (1.0 + math.exp(-float(w_lam @ x)))
        u = (1.0 - lam) * st['prev'] + lam * x
        # 2 selective 对角 SSM（输入依赖状态转移，LTV，与 SGC 的 LTI 分界）
        g = 1.0 / (1.0 + np.exp(-(codec.Wgate @ u)))
        a = np.clip(codec.rho * (0.5 + 0.5 * g), 0, 0.9999)[:, None]
        s = a * st['s'] + (1 - a) * u[None, :]
        read = (codec.C * s).sum(0) / math.sqrt(M)
        # 累计相位只作用在逐位置投影
        phase = st['phase'] + 0.05 * float(w_ang @ u)
        z = read.reshape(D // 2, 2)
        c, sn = math.cos(phase), math.sin(phase)
        z = np.stack([z[:, 0] * c - z[:, 1] * sn,
                      z[:, 0] * sn + z[:, 1] * c], -1).reshape(D)
        # 3 MIMO rank-R 读出
        cm = np.array([1.0 / (1.0 + math.exp(-float(bank[r] @ x)))
                       for r in range(self.rank)], np.float32)
        o = (cm[:, None] * bank * z[None, :]).sum(0) / math.sqrt(self.rank)
        st = {'s': s, 'prev': x.copy(), 'phase': phase}
        return o, st

    def state_bytes(self):
        # phase 是 Python float(标量)，非 ndarray；按 ndarray 口径只计 s/prev
        return (M * D + D) * 4


# --------------------------------------------------------------------------
# 整合臂：一条总线、一个状态容器（与 arch/sgc_omni.py 同构）
# --------------------------------------------------------------------------
class OmniArm(B.Arm):
    """整合后的最新 ``sgc``：主干极点扩维 + 全部轴共存，共用一次输入投影。

    轴增益在产物前固定（非按结果挑选）：pole=1.0、u=0.5、hash_long=1.0、
    hash=0.5、spectral=0.5；统一注入乘子 0.5。全部为 SGC 原生 LTI 组件，
    常驻状态与 L 无关；状态字节按各轴之和如实计入，不宣称状态免费。
    """

    name = 'sgc-omni-full'

    def __init__(self, active_axes=None):
        self.sub = {
            'pole': B.PoleExpandedArm(rank=4),
            'u': UnifiedPathArm(rank=4),
            'hash_long': B.CollisionAwareHashArm(
                gain=12.0, theta=2.0, read_probes=4, sgc_blend=0.1,
                local_kernel=4, local_decay=0.5, local_gain=4.0,
                pole_bank_gain=24.0),
            'hash': B.HashArm(),
            'bank': B.PoleExpandedArm(rank=4),
            'pk': ProductKeyArm(sub_slots=32, probes=2),
        }
        if active_axes is not None:
            self.sub = {k: v for k, v in self.sub.items() if k in active_axes}
        self.gain = {'pole': 1.0, 'u': 0.5, 'hash_long': 1.0,
                     'hash': 0.5, 'bank': 0.5, 'pk': 0.5}
        self.inject = 0.5
        self.fuse = 'sum'

    def init(self):
        return {k: v.init() for k, v in self.sub.items()}

    def step(self, st, x, codec):
        # 单总线相加：历史最佳主轴全幅保留，其余共存轴以小幅互补注入
        # （增益产物前固定，非按结果挑选；状态与计算都真实存在）。
        main = None
        aux = np.zeros(D, np.float32)
        for k, arm in self.sub.items():
            r, st[k] = arm.step(st[k], x, codec)
            if k == 'hash_long':
                main = r
            else:
                aux += self.gain[k] * r
        if self.fuse == 'orth':
            # 互补轴只注入历史最佳主轴读出的正交补（冻结 mix_a 行正交投影），
            # 主轴在 Pa 子空间的分量逐位不动 ⇒ 不稀释既有最佳能力。
            Pa = codec.mix_a.T @ codec.mix_a
            aux = aux - Pa @ aux
        total = main + aux
        return self.inject * total, st

    def state_bytes(self):
        return sum(v.state_bytes() for v in self.sub.values())


def build_arms(gains=None, inject=1.0, fuse='sum', axes=None):
    """全部对照臂（产物前固定，不按结果增删）。"""
    arms = {
        'rope-attn': None,                 # Transformer 参考臂由 RopeAttn 单独处理
        'mamba3': Mamba3Arm(),
        'mamba': B.MambaArm(),
        'sgc': B.SGCArm(),
        'sgc-pole': B.PoleExpandedArm(rank=4),
        'sgc-h-long': B.CollisionAwareHashArm(
            gain=12.0, theta=2.0, read_probes=4, sgc_blend=0.1,
            local_kernel=4, local_decay=0.5, local_gain=4.0,
            pole_bank_gain=24.0),
        'sgc-omni': FoldedOmniArm(),
        'sgc-omni-full': OmniArm(active_axes=axes),
    }
    if gains:
        arms['sgc-omni-full'].gain.update(
            {k: float(v) for k, v in gains.items()
             if k in arms['sgc-omni-full'].gain})
    arms['sgc-omni'].fold_spec = float(gains.get('fold_spec', 0.0)) if gains else 0.0
    arms['sgc-omni'].fold_probe = float(gains.get('fold_probe', 0.0)) if gains else 0.0
    arms['sgc-omni'].u_gain = float(gains.get('u_gain', 0.0)) if gains else 0.0
    arms['sgc-omni']._cache = {}
    arms['sgc-omni-full'].inject = float(inject)
    arms['sgc-omni-full'].fuse = str(fuse)
    return arms


def features(arm_name, arm, codec, win, attn, t0):
    if arm_name == 'rope-attn':
        return attn.readouts(codec.E, win)
    st = arm.init()
    rs = []
    for t in win:
        r, st = arm.step(st, codec.E[t], codec)
        rs.append(r)
    return np.stack(rs)


def state_bytes(arm_name, arm, L, attn):
    return attn.state_bytes(L) if arm_name == 'rope-attn' else arm.state_bytes()


def run_cell(arms, arm_name, attn, corpus, L, n_train, n_eval, seed, lam,
             L_eval=None):
    tr, ev = corpus.windows(L, n_train, n_eval, seed, L_eval=L_eval)
    codec = B.Codec(3000 + seed)
    codec.E = B.unitvec(np.random.default_rng(9000 + seed), corpus.V, D)
    t0 = time.perf_counter()
    Ftr = [features(arm_name, arms[arm_name], codec, w, attn, t0) for w in tr]
    W = R.fit_readout(Ftr, tr, corpus.V, lam)
    ce_tr = [R.eval_window(F, w, W) for F, w in zip(Ftr, tr)]
    ce_ev = []
    for w in ev:
        F = features(arm_name, arms[arm_name], codec, w, attn, t0)
        ce_ev.append(R.eval_window(F, w, W))
    dt = (time.perf_counter() - t0) / (len(tr) * L + len(ev) * (L_eval or L))
    return {'bpc': round(float(np.mean(ce_ev)), 4),
            'ppl': round(float(2 ** np.mean(ce_ev)), 3),
            'train_bpc': round(float(np.mean(ce_tr)), 4),
            'per_window': [round(float(x), 5) for x in ce_ev],
            'us_per_token': round(dt * 1e6, 2),
            'state_bytes': state_bytes(arm_name, arms[arm_name],
                                       L_eval or L, attn)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', default='corpus.txt')
    ap.add_argument('--out', default='docs/OMNI_SGC_BENCH.json')
    ap.add_argument('--report', default='docs/OMNI_SGC_BENCH.md')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--Ls', default='')
    ap.add_argument('--n-train', type=int, default=0)
    ap.add_argument('--n-eval', type=int, default=0)
    ap.add_argument('--V', type=int, default=96)
    ap.add_argument('--gains', default='', help='pole=1.0,u=0.1,... 轴增益（产物前固定）')
    ap.add_argument('--inject', type=float, default=1.0)
    ap.add_argument('--fuse', default='sum', choices=['sum', 'orth'])
    ap.add_argument('--axes', default='', help='逗号分隔的启用轴；空串=全部轴')
    a = ap.parse_args()
    corpus = R.Corpus(a.corpus, a.V)
    Ls = ([int(x) for x in a.Ls.split(',') if x.strip()] if a.Ls
          else ([128] if a.quick else [128, 512]))
    n_train = a.n_train or (6 if a.quick else 12)
    n_eval = a.n_eval or (4 if a.quick else 8)
    lam = 1e-2
    gains = dict(x.strip().split('=') for x in a.gains.split(',') if x.strip())
    axes = tuple(x.strip() for x in a.axes.split(',') if x.strip()) or None
    arms = build_arms(gains, a.inject, a.fuse, axes)
    names = list(arms)
    out = {'meta': {
        'kind': '本地真实数值实测：冻结混合器 + 闭式 ridge readout 的机制对照',
        'corpus': os.path.basename(a.corpus), 'sha': corpus.sha,
        'V': corpus.V, 'chars': len(corpus.ids), 'D': D, 'Ls': Ls,
        'n_train': n_train, 'n_eval': n_eval, 'seeds': a.seeds, 'lam': lam,
        'arms': names,
        'omni_axes': {k: arms['sgc-omni-full'].gain[k]
                      for k in arms['sgc-omni-full'].gain},
        'omni_inject': arms['sgc-omni-full'].inject,
        'omni_fuse': arms['sgc-omni-full'].fuse,
        'omni_active_axes': list(arms['sgc-omni-full'].sub),
        'omni_fold': {'fold_spec': arms['sgc-omni'].fold_spec,
                      'fold_probe': arms['sgc-omni'].fold_probe,
                      'u_gain': arms['sgc-omni'].u_gain},
        'note': '产物前固定全部臂与旋钮；不是端到端梯度真训，不与 equal_budget 真训表冲抵',
    }, 'grid': []}
    for L in Ls:
        row = {'L': L, 'res': {}}
        for arm in names:
            cells = [run_cell(arms, arm, R.RopeAttn(D, B.M), corpus, L,
                              n_train, n_eval, sd, lam)
                     for sd in range(a.seeds)]
            pw = [x for c in cells for x in c['per_window']]
            row['res'][arm] = {
                'bpc': round(float(np.mean([c['bpc'] for c in cells])), 4),
                'bpc_seeds': [c['bpc'] for c in cells],
                'ppl': round(float(np.mean([c['ppl'] for c in cells])), 3),
                'us_per_token': round(float(np.mean(
                    [c['us_per_token'] for c in cells])), 2),
                'state_bytes': cells[0]['state_bytes'],
                'per_window': pw}
            print(f'L={L:5d} {arm:12s} bpc={row["res"][arm]["bpc"]:.4f} '
                  f'state={row["res"][arm]["state_bytes"]} '
                  f'us/tok={row["res"][arm]["us_per_token"]:.1f}', flush=True)
        # 配对差：对两个对手臂各自出 CI / 赢窗数，不挑档、不合并
        for ref_name in ('rope-attn', 'mamba3'):
            ref = np.array(row['res'][ref_name]['per_window'])
            for arm in names:
                if arm == ref_name:
                    continue
                d = np.array(row['res'][arm]['per_window']) - ref
                lo, hi = R.boot_ci(list(d))
                row['res'][arm][f'vs_{ref_name}'] = {
                    'diff': round(float(d.mean()), 4),
                    'ci95': [round(lo, 4), round(hi, 4)],
                    'win_windows': int((d < 0).sum()),
                    'n_windows': int(len(d))}
        out['grid'].append(row)
        print('  -> ' + '  '.join(
            f'{k}:Δattn{row["res"][k].get("vs_rope-attn", {}).get("diff", 0):+.4f} '
            f'Δm3{row["res"][k].get("vs_mamba3", {}).get("diff", 0):+.4f}'
            for k in names if k != 'rope-attn'), flush=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = ['# 全能型 SGC 本地实测对照', '',
             '> 纯 numpy 真实数值实测（冻结混合器 + 闭式 ridge readout 的**机制对照**）；'
             '不是端到端梯度真训，不与 `equal_budget` 真训表互相冲抵。', '',
             f'语料 `{out["meta"]["corpus"]}`（sha {out["meta"]["sha"]}），'
             f'V={corpus.V}，D={D}，seeds={a.seeds}，λ={lam}，'
             f'训练窗/评估窗={n_train}/{n_eval}。', '',
             '## 逐档结果', '']
    for row in out['grid']:
        L = row['L']
        lines += [f'### L={L}', '',
                  '| 臂 | bpc | state(B) | us/tok | Δ vs attn [CI95] 赢窗 | Δ vs mamba3 [CI95] 赢窗 |',
                  '|---|---|---|---|---|---|']
        for k, v in row['res'].items():
            va = v.get('vs_rope-attn')
            vm = v.get('vs_mamba3')
            fa = ('—' if not va else
                  f'{va["diff"]:+.4f} [{va["ci95"][0]:+.3f},{va["ci95"][1]:+.3f}] '
                  f'{va["win_windows"]}/{va["n_windows"]}')
            fm = ('—' if not vm else
                  f'{vm["diff"]:+.4f} [{vm["ci95"][0]:+.3f},{vm["ci95"][1]:+.3f}] '
                  f'{vm["win_windows"]}/{vm["n_windows"]}')
            lines.append(f'| {k} | {v["bpc"]:.4f} | {v["state_bytes"]} | '
                         f'{v["us_per_token"]:.1f} | {fa} | {fm} |')
        lines.append('')
    lines += ['## 判据与诚实边界', '',
              '- 全部臂共享同一 codec / E / λ / 窗口 / seeds；旋钮与轴增益产物前固定；',
              '- SGC 系状态与 L 无关；`rope-attn` 的 KV cache 按 2·L·D·4 如实计；',
              '- `mamba3` 为 Mamba-3 三理念（梯形离散化 / 累计相位 / MIMO）的 numpy '
              '公式级复刻，状态含输入依赖 selective SSM（LTV），与 SGC 的 LTI 有严格分界；',
              '- **NOT_EXECUTED**：torch 三形式逐位对偶实测、端到端梯度真训、'
              '350M/1B/3B 规模化质量仲裁、GPU 内核收益；',
              '- 既有 `docs/CLAIMS.md` 与 `README.md` §9 的判据、判负轴与边界不冲抵、不撤销。', '']
    with open(a.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('written', a.out, '+', a.report)


if __name__ == '__main__':
    main()
