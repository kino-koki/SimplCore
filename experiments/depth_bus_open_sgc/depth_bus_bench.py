#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""开放性主干：深度轴槽总线 × 纯度预算合同的统一对照台（纯 numpy）。

把 Loom 诊断翻译成「per-token 暂存表 M 沿层传递」的第二条残差流，与上一轮
`experiments/purity_budget` 的 P1 可寻址层合并；同 Codec、同 4 层预算、
同冻结投影、同 ridge 读出预算、同任务/语料/seed 对照六臂。
判据产物前固定在 `PREREG.md`，由 `check.py` 原样复算，不按结果改判据。

    python3 depth_bus_bench.py --out RESULTS.json [--quick]
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# 单一真源：复用上一轮纯度预算台（它又复用 longctx_sgc_bench 的冻结 Codec）
_s = importlib.util.spec_from_file_location(
    'pb', str(HERE.parent / 'purity_budget' / 'purity_budget_bench.py'))
PB = importlib.util.module_from_spec(_s)
_s.loader.exec_module(PB)
B = PB.B

D, V, M, NL = PB.D, PB.V, PB.M, PB.NL
S, DD = 16, D // 4            # 文档成本拐点：S=16，d=D/4=8
RNG_BUS = PB.RNG_SEED + 1


def unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


class DepthBus:
    """per-token 暂存表 M∈R^{S×d} 沿**深度**传递；x 流只当控制面。

    静态版：端口槽由层号固定 ⇒ 纯线性混合、无内容依赖（可折进固定线性映射）。
    动态版：端口槽由冻结 LSH 位码定桶、**单槽 gather**，无跨槽归一化权重、
        无 softmax、无 (L×L) 打分矩阵、无跨 token 矩阵递推（M 每 token 重置）。
    读前对整表做一次 RMSNorm 式幅度界定（只作用槽值，不改槽号/校验门）；
    写值先 Norm 只写方向、覆盖不拼接（不拓宽通道）。
    冻结端口投影由全局种子派生，所有臂共享 ⇒ 不新增可训练参数/参数键。
    """
    def __init__(self, dynamic):
        self.dynamic = bool(dynamic)
        rng = np.random.default_rng(RNG_BUS)
        self.Wr = B.ortho(rng, DD, D).T    # (D, DD)：槽 (DD) -> D 读出
        self.Ww = B.ortho(rng, DD, D)      # (DD, D)：层读出 (D) -> DD 写入
        self.wg = rng.standard_normal(D) / np.sqrt(D)   # 门控冻结投影
        # 注入幅度：Loom port「归一化管方向、门管幅度」+ 仓内
        # `_content_residual` 惯例（内容读出尺度 1.0、旁路尺度 0.1，见
        # sgc_h_long.py 的 sgc_blend=0.1 / out_proj=0.02 口径）。
        self.gate_scale = 0.1
        self.frozen_scalars = int(self.Wr.size + self.Ww.size + self.wg.size)

    def gate(self, x):
        """per-token 门控幅度 ∈ (0, 0.1)：σ(w_g·x)·λ0，冻结、不可训练。"""
        return float(1.0 / (1.0 + np.exp(-float(self.wg @ x)))) * self.gate_scale

    def init(self):
        return np.zeros((S, DD), np.float32)

    def slot(self, x, codec, layer_idx, code=None):
        if not self.dynamic:
            return layer_idx % S           # 静态：层号固定
        return code if code is not None else int(codec.codes(x)[0][0]) % S

    def step(self, M, x, codec, l, r_l, code=None):
        j = self.slot(x, codec, l, code)
        # MNorm：读前界住整表幅度（不按读次归一）
        Mn = M / (np.sqrt((M ** 2).mean()) + 1e-9)
        inj = unit(self.Wr @ Mn[j])        # 单槽 gather，无跨槽归一化权重
        w = unit(self.Ww @ r_l)            # 先 Norm 只写方向
        M[j] = w                           # 覆盖不拼接（原地，M 本就是本 token 暂存）
        return inj, M

    def work_bytes(self):
        # per-token 工作缓冲，不是常驻序列状态
        return S * DD * 4


class DepthBusArm:
    """合并候选：把上一轮 StackArm 的层堆栈与总线逐层串接。

    bus=False 时 step 逐位等于 base.step（G1 缺省不变）。
    """
    def __init__(self, name, layers, dynamic=False, bus=True):
        self.name, self.bus = name, bool(bus)
        self.base = PB.StackArm(name, layers)
        self.bl = DepthBus(dynamic) if bus else None

    def init(self):
        if not self.bus:
            return self.base.init()        # 与上一轮 StackArm 状态形状逐位一致
        return {'base': self.base.init(), 'M': self.bl.init()}

    def step(self, st, x, codec):
        if not self.bus:
            return self.base.step(st, x, codec)   # G1：逐位委托
        M, bst = st['M'], st['base']
        # 控制面位码每 token 只算一次，逐层共用（不改端口语义，纯实现去重）
        code = (int(codec.codes(x)[0][0]) % S) if self.bl.dynamic else None
        rs, injs = [], []
        for i, l in enumerate(self.base.layers):
            r, bst[i] = l.step(bst[i], x, codec)
            inj, M = self.bl.step(M, x, codec, i, r, code=code)
            rs.append(r)
            injs.append(inj)
        # 主干特征：与上一轮 StackArm 判定同源（谱态平均 / 可寻址层门控硬路由）
        main = unit(sum(r for r, l in zip(rs, self.base.layers)
                        if not l.addressable) /
                    max(1, sum(1 for l in self.base.layers if not l.addressable)))
        addr = next((r for r, l in zip(rs, self.base.layers)
                     if l.addressable and np.linalg.norm(r) > 0), None)
        base_feat = addr if addr is not None else main
        # 总线：沿深度累积的注入，按冻结门控幅度残差叠加在主干特征上
        # （不改主干、不凸组合、不与内容读出抢尺度）
        bus_feat = unit(sum(injs))
        st['M'] = M
        return unit(base_feat + self.bl.gate(x) * bus_feat), st

    def state_bytes(self):
        return self.base.state_bytes()      # G2：序列状态 0 字节增加

    def bus_work_bytes(self):
        return self.bl.work_bytes() if self.bus else 0

    def purity(self):
        p = self.base.purity()
        p.update(dict(bus=self.bus,
                      bus_dynamic=bool(self.bl.dynamic) if self.bus else None,
                      bus_work_bytes=self.bus_work_bytes(),
                      frozen_port_scalars=self.bl.frozen_scalars if self.bus else 0,
                      tier=('P1' if (self.bus and self.bl.dynamic) else p['tier'])))
        return p


def arms():
    sgc = lambda n: [PB.SGCLayer() for _ in range(n)]
    def mk(name, layers, dynamic=False, bus=True):
        return DepthBusArm(name, layers, dynamic=dynamic, bus=bus)
    # 上一轮两臂（无总线）
    a_p0 = mk('p0-sgc', sgc(NL), bus=False)
    a_p1 = mk('p1-addr', sgc(NL - 1) + [PB.HashAddressLayer(False)], bus=False)
    # 深度轴总线（不动 token 轴纯度）
    a_st = mk('depth-static', sgc(NL), dynamic=False, bus=True)
    a_dy = mk('depth-dyn', sgc(NL), dynamic=True, bus=True)
    # 合并候选：放弃部分纯度 × 深度轴
    a_open = mk('sgc-depth-open',
                sgc(NL - 1) + [PB.HashAddressLayer(False)],
                dynamic=True, bus=True)
    # 参考上界
    a_p3 = mk('p3-softmax', sgc(NL - 1) + [PB.SoftmaxLayer()], bus=False)
    return [a_p0, a_p1, a_st, a_dy, a_open, a_p3]


# --------------------------------------------------------------------------
# G4 前缀敏感度 excess：复刻 longctx_lm_bench.context_sensitivity 口径
#   excess = (前缀替换后目标区 NLL 变化) − (bigram 基线的同变化)，逐窗配对 CI
# --------------------------------------------------------------------------
def _bigram(ids, V_):
    bg = np.full((V_, V_), 1e-6, np.float64)
    for a, b in zip(ids[:-1], ids[1:]):
        bg[a, b] += 1.0
    bg /= bg.sum(1, keepdims=True)
    return np.log(bg)


def excess_cell(arms_, ids, seed, L=256, n_train=16, n_eval=24):
    rng = np.random.default_rng(seed * 104729 + 777)
    pool = ids[rng.integers(0, len(ids) - L - 2,
                            size=(n_train + n_eval) * (L + 1))]
    wins = np.array([pool[i * (L + 1):(i + 1) * (L + 1)]
                     for i in range(n_train + n_eval)], dtype=np.int64)
    tr, ev = wins[:n_train], wins[n_train:]
    codec = B.Codec(7000 + seed)
    logbg = _bigram(tr.reshape(-1), V)
    half = L // 2
    tok, tgt = ev[:, :-1], ev[:, 1:]
    tok2 = tok.copy()
    tok2[:, :half] = np.roll(tok[:, :half], 1, axis=0)
    prev = np.concatenate([tok[:, :1], tok[:, :-1]], axis=1)
    prev2 = np.concatenate([tok2[:, :1], tok2[:, :-1]], axis=1)
    bg_a = -logbg[prev, tgt][:, half:] / math.log(2)
    bg_b = -logbg[prev2, tgt][:, half:] / math.log(2)
    bigram_delta = (bg_b - bg_a).mean(axis=1)
    out = {}
    for arm in arms_:
        # 训练窗：逐 token 特征 -> 多类 ridge 闭式读出
        X, Y = [], []
        for w in tr:
            st = arm.init()
            for j in range(L):
                r, st = arm.step(st, codec.E[w[j]], codec)
                X.append(r)
                y = np.zeros(V, np.float32)
                y[w[j + 1]] = 1.0
                Y.append(y)
        W = np.linalg.solve(np.stack(X).T @ np.stack(X)
                            + 1e-2 * np.eye(D, dtype=np.float32),
                            np.stack(X).T @ np.stack(Y))
        def model_nll(t, g):
            rows = []
            for w, gw in zip(t, g):
                st, rr = arm.init(), []
                for j in range(L):
                    r, st = arm.step(st, codec.E[w[j]], codec)
                    rr.append(r)
                lg = np.stack(rr) @ W
                lg -= lg.max(1, keepdims=True)
                p = np.exp(lg)
                p /= p.sum(1, keepdims=True)
                rows.append(-np.log(p[np.arange(L), gw] + 1e-12) / math.log(2))
            return np.array(rows)[:, half:]
        mdl_a, mdl_b = model_nll(tok, tgt), model_nll(tok2, tgt)
        ex = (mdl_b - mdl_a).mean(axis=1) - bigram_delta
        lo, hi = PB.boot_ci(ex)
        out[arm.name] = dict(excess=round(float(ex.mean()), 5),
                             ci95=[round(lo, 5), round(hi, 5)],
                             ci_lower_positive=bool(lo > 0),
                             model_context_delta=round(float((mdl_b - mdl_a).mean()), 5),
                             bigram_context_delta=round(float(bigram_delta.mean()), 5),
                             per_window_excess=[float(x) for x in ex])
    return out


import math  # noqa: E402  (excess_cell 用到，置于函数后以保持上方结构清晰)


# --------------------------------------------------------------------------
# 主流程：复用上一轮 recall_cell / quality_cell / corpus_ids（同口径）
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(HERE / 'RESULTS.json'))
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    A = arms()
    Ls = [256, 1024] if a.quick else [256, 1024, 2048]
    pairs_list = [4, 16] if a.quick else [4, 8, 16]
    seeds = 3
    n_train, n_eval = (24, 12) if a.quick else (36, 24)
    qLs = [128, 256] if a.quick else [128, 256, 512]
    qn_train, qn_eval = (8, 6) if a.quick else (16, 12)
    ids = PB.corpus_ids()
    corpus_sha = hashlib.sha256(PB.CORPUS.read_bytes()).hexdigest()[:16]

    recall, quality, excess = [], [], []
    for L in Ls:
        for pairs in pairs_list:
            cells = [PB.recall_cell(A, sd + 1, L, pairs, n_train, n_eval)
                     for sd in range(seeds)]
            row = {'L': L, 'pairs': pairs, 'seeds': seeds,
                   'n_train': n_train, 'n_eval': n_eval, 'arms': {}}
            for arm in A:
                per = [x for c in cells for x in c[arm.name]['per_item']]
                row['arms'][arm.name] = {
                    'em': round(float(np.mean(per)), 4),
                    'us_per_token': round(float(np.mean(
                        [c[arm.name]['us_per_token'] for c in cells])), 2),
                    'state_bytes': cells[0][arm.name]['state_bytes'],
                    'per_item': per}
            base = np.array(row['arms']['p0-sgc']['per_item'])
            ref = np.array(row['arms']['p1-addr']['per_item'])
            for arm in A[1:]:
                d = np.array(row['arms'][arm.name]['per_item']) - base
                lo, hi = PB.boot_ci(d)
                d1 = np.array(row['arms'][arm.name]['per_item']) - ref
                lo1, _ = PB.boot_ci(d1)
                row['arms'][arm.name].update(
                    diff_vs_p0=round(float(d.mean()), 4),
                    ci95_vs_p0=[round(lo, 4), round(hi, 4)],
                    diff_vs_p1=round(float(d1.mean()), 4),
                    ci95_vs_p1_lower=round(lo1, 4))
            recall.append(row)
            print(f'recall L={L} pairs={pairs} ' +
                  ' '.join(f'{k}={v["em"]:.3f}' for k, v in row['arms'].items()),
                  flush=True)

    for L in qLs:
        cells = [PB.quality_cell(A, ids, sd + 1, L, qn_train, qn_eval)
                 for sd in range(seeds)]
        row = {'L': L, 'seeds': seeds, 'n_train': qn_train,
               'n_eval': qn_eval, 'arms': {}}
        for arm in A:
            per = [x for c in cells for x in c[arm.name]['per_window']]
            row['arms'][arm.name] = {
                'bpc': round(float(np.mean(per)), 4),
                'us_per_token': round(float(np.mean(
                    [c[arm.name]['us_per_token'] for c in cells])), 2),
                'state_bytes': cells[0][arm.name]['state_bytes'],
                'per_window': per}
        base = np.array(row['arms']['p0-sgc']['per_window'])
        for arm in A[1:]:
            d = np.array(row['arms'][arm.name]['per_window']) - base
            lo, hi = PB.boot_ci(d)
            row['arms'][arm.name].update(
                diff_vs_p0=round(float(d.mean()), 4),
                ci95=[round(lo, 4), round(hi, 4)])
        quality.append(row)
        print(f'quality L={L} ' +
              ' '.join(f'{k}={v["bpc"]:.4f}' for k, v in row['arms'].items()),
              flush=True)

    # G4：前缀敏感度 excess（3 seed；quick 档降评估窗）
    for sd in range(seeds):
        e = excess_cell(A, ids, sd + 1, n_eval=12 if a.quick else 24)
        excess.append(dict(seed=sd + 1, arms=e))
        print(f'excess seed={sd+1} ' +
              ' '.join(f'{k}:{v["excess"]:+.4f}[{v["ci95"][0]:+.4f}]'
                       for k, v in e.items()), flush=True)

    out = {
        'generated_by': 'experiments/depth_bus_open_sgc/depth_bus_bench.py',
        'created': time.strftime('%Y-%m-%d %H:%M:%S'),
        'prereg': 'PREREG.md', 'prereg_sha256': hashlib.sha256(
            (HERE / 'PREREG.md').read_bytes()).hexdigest(),
        'meta': dict(D=D, V=V, M=M, NL=NL, S=S, d=DD, seeds=seeds,
                     quick=a.quick, corpus=PB.CORPUS.name, corpus_sha=corpus_sha,
                     Ls=Ls, pairs=pairs_list, qLs=qLs,
                     bus_work_bytes=S * DD * 4,
                     note='冻结混合器 + 闭式 ridge 读出头的机制对照；非端到端梯度真训'),
        'purity': {ar.name: ar.purity() for ar in A},
        'recall': recall, 'quality': quality, 'excess': excess,
        'boundaries': ['机制对照，不等于 30–100M / 1B token 规模化真训',
                       '2 vCPU / 无 torch / 无 GPU；us_per_token 是台内相对成本',
                       'L 档远小于 32k / 128k / 1M，绝对 wall-clock 不外推',
                       '不改判负轴、不冲抵既有台、README §9 不撤销',
                       'Loom 3.19–3.25× 是等价算力、吞吐只有基线 85–95%，本台不宣称算力倍率']}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                           encoding='utf-8')
    print('written', a.out, flush=True)


if __name__ == '__main__':
    main()
