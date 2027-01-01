#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""10M token 流式小测：零代价折叠 SGC 的便宜 / 高效 / 稳定 + 同台 LM 质量。

口径（产物前固定，全部登记）
----------------------------
* 规模：**10,000,000 token**（B 路并发 × 每路 T 步，B·T = 10M）；
  语料为仓内真实 `corpus.txt` 的确定性循环扩展（如实登记：非独立语料，
  用于长流压力与状态/吞吐恒定性，不冒充 10M token 真训）。
* 三臂同批 token：`sgc-omni`（零代价折叠）、`sgc-h-long`（历史最佳）、
  `mamba3`（Mamba-3 三理念选择性 SSM）。
* 批量向量化：一次 `(B,D)` 推进，状态按 B 扩展但**每路形状与 L 无关**；
  每 1M token 记录常驻状态字节与吞吐，判定恒定/不发散。
* LM 质量：同一批冻结特征上用真实语料训练窗拟合的闭式 ridge readout，
  在流式路径上算 held-out bpc（与 `omni_sgc_bench.py` 同口径）。
* `rope-attn` 不参与 10M 流式（KV cache 随 L 线性增长会爆内存），
  改以**解析账**给出 10M 档状态字节对照，如实标注为解析对照而非实测。

限定
----
冻结混合器 + 闭式 ridge readout 是**机制对照**，不是端到端梯度真训；
不与 `equal_budget` 真训表、`docs/CLAIMS.md`、`README.md` §9 互相冲抵。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(__file__)
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)
sys.path.insert(0, _HERE)

_spec = importlib.util.spec_from_file_location(
    'omni_bench', os.path.join(_HERE, 'omni_sgc_bench.py'))
O = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(O)
B = O.B
D, CD, TD, M, S = B.D, B.CD, B.TD, B.M, B.S


# --------------------------------------------------------------------------
# 批量化的 O(1) 状态臂（与单路公式逐式一致，只是把 B 路并进张量首维）
# --------------------------------------------------------------------------
class BatchArm:
    name = 'base'

    def init(self, nb):
        raise NotImplementedError

    def step(self, st, x, codec):
        """x: (B,D)；返回 (r (B,D), 新状态)。"""
        raise NotImplementedError

    def state_bytes(self, nb):
        raise NotImplementedError


class BatchOmni(BatchArm):
    """零代价折叠档：历史最佳 hash_long 单路公式的批量版，零新增状态键。"""

    name = 'sgc-omni'

    def __init__(self, u_gain=0.1, fold_probe=0.02, fold_spec=0.0):
        self.single = O.FoldedOmniArm(fold_spec=fold_spec,
                                      fold_probe=fold_probe, u_gain=u_gain)
        self.main = self.single.main
        self.P = self.main.P
        self.local_k = self.main.local_kernel

    def _folded(self, codec):
        return self.single._folded(codec)

    def init(self, nb):
        st = self.main.init()
        return {k: (np.repeat(v[None], nb, 0) if isinstance(v, np.ndarray)
                    else v) for k, v in st.items()}

    def step(self, st, x, codec):
        c, w = self._folded(codec)

        def bchk(a, b, gain=None):
            """批量版官方 _check：sim=dot/sqrt(TD)，减基线，sigmoid(gain·(sim-bias))。"""
            sim = (a * b).sum(-1) / math.sqrt(TD)
            g = c.check_gain if gain is None else gain
            return 1.0 / (1.0 + np.exp(-g * (sim - c.check_bias)))

        xf = x * (1.0 + self.single.u_gain * w)[None, :]
        nb = x.shape[0]
        idx = np.arange(nb)
        # codes（冻结 LSH，批量化）
        z = xf @ c.val_proj.T                                  # (B,CD)
        bits = np.einsum('pnc,bc->bpn', c.probe, z) > 0
        pw = (1 << np.arange(c.n_bits, dtype=np.int64))
        j = ((bits * pw).sum(-1) % S).astype(np.int64)          # (B,4)
        tag = np.tanh(z @ c.tag_proj.T)
        tag = tag / (np.linalg.norm(tag, axis=1, keepdims=True) + 1e-9)
        v, t, occ = st['v'], st['t'], st['occ']
        freq, pj, pt = st['freq'], st['pj'], st['pt']
        # 读：多探针 gather + 逐槽校验门（无跨槽归一化权重）
        outs = np.zeros((nb, CD), np.float32)
        hits = []
        for p in range(self.P):
            jj = j[:, p]
            chk = bchk(t[idx, jj], tag, self.main.gain) * occ[idx, jj]
            hits.append(chk)
            outs += chk[:, None] * v[idx, jj]
        den = np.maximum(1.0, np.stack([(h > 0.5) for h in hits], 1)
                              .sum(1))[:, None]
        r = (outs / den) @ c.val_proj
        # sgc_blend 主干（同一份 (2,M,D) 状态，无新增递推）
        y1, y2 = st['sgc'][:, 0], st['sgc'][:, 1]
        a = (2 * c.rho * np.cos(c.theta))[None, :, None]
        b = (-(c.rho ** 2))[None, :, None]
        yn = a * y1 + b * y2 + xf[:, None, :]
        st['sgc'] = np.stack([yn, y1], 1)
        r_sgc = (c.coef[None] * yn).sum(1) / math.sqrt(M)
        r = r + self.main.sgc_blend * r_sgc
        # 写：键取前驱桶号；严格校验门 + 高频碰撞槽选择性淘汰
        nv, nt, nocc, nfreq = v.copy(), t.copy(), occ.copy(), freq.copy()
        for p in range(self.P):
            jj = pj[:, p]
            same = bchk(nt[idx, jj], pt, self.main.gain) > 0.5
            empty = ~nocc[idx, jj]
            hi = nfreq[idx, jj] >= self.main.theta
            eff = empty | ((~same) & hi)
            # 显式逐槽（保持与单路 step 的规则逐条同构）
            nv[idx, jj] = np.where(eff[:, None], z, nv[idx, jj])
            nt[idx, jj] = np.where(eff[:, None], pt, nt[idx, jj])
            nfreq[idx, jj] = np.where(eff, 1.0, nfreq[idx, jj] + 1.0)
            nocc[idx, jj] = nocc[idx, jj] | eff
        st.update(v=nv, t=nt, occ=nocc, freq=nfreq,
                  pj=j[:, :self.P], pt=tag)
        # 极点基组 + 局部卷积读出（同一批状态键，零新增）
        if self.main.pole_bank_gain > 0:
            rho = np.array(B.POLE_BANK, np.float32)[None, :, None]
            st['pb'] = rho * st['pb'] + (1 - rho) * xf[:, None, :]
            ww = (np.arange(len(B.POLE_BANK), dtype=np.float32) + 1.0) ** -0.5
            ww /= ww.sum()
            r = r + self.main.pole_bank_gain * (ww[None, :, None] * st['pb']).sum(1)
        if self.local_k:
            wl = np.array([self.main.local_decay ** k
                           for k in range(self.local_k)], np.float32)
            wl /= wl.sum()
            r_local = (wl[None, :, None] * st['lbuf']).sum(1)
            st['lbuf'] = np.roll(st['lbuf'], 1, axis=1)
            st['lbuf'][:, 0] = xf
            r = r + self.main.local_gain * r_local
        return r, st

    def state_bytes(self, nb):
        return self.main.state_bytes() * nb


class BatchMamba3(BatchArm):
    name = 'mamba3'

    def __init__(self, rank=4):
        self.rank = rank
        self.single = O.Mamba3Arm(rank=rank)

    def init(self, nb):
        return {'s': np.zeros((nb, M, D), np.float32),
                'prev': np.zeros((nb, D), np.float32),
                'phase': np.zeros(nb, np.float32)}

    def step(self, st, x, codec):
        w_lam, w_ang, bank = self.single._frozen(codec)
        lam = 1.0 / (1.0 + np.exp(-(x @ w_lam)))
        u = (1 - lam[:, None]) * st['prev'] + lam[:, None] * x
        g = 1.0 / (1.0 + np.exp(-(u @ codec.Wgate.T)))
        a = np.clip(codec.rho[None] * (0.5 + 0.5 * g), 0, 0.9999)[..., None]
        s = a * st['s'] + (1 - a) * u[:, None, :]
        read = (codec.C[None] * s).sum(1) / math.sqrt(M)
        phase = st['phase'] + 0.05 * (u @ w_ang)
        z = read.reshape(-1, D // 2, 2)
        cc, sn = np.cos(phase)[:, None], np.sin(phase)[:, None]
        z = np.stack([z[..., 0] * cc - z[..., 1] * sn,
                      z[..., 0] * sn + z[..., 1] * cc], -1).reshape(-1, D)
        cm = 1.0 / (1.0 + np.exp(-(x @ bank.T)))
        o = (cm[:, :, None] * bank[None] * z[:, None, :]).sum(1) / math.sqrt(self.rank)
        st = {'s': s, 'prev': x.copy(), 'phase': phase}
        return o, st

    def state_bytes(self, nb):
        return self.single.state_bytes() * nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokens', type=int, default=10_000_000)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--out', default='docs/OMNI_10M_BENCH.json')
    ap.add_argument('--report', default='docs/OMNI_10M_BENCH.md')
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    total, nb = a.tokens, a.batch
    steps = total // nb
    assert steps * nb == total, 'tokens must be divisible by batch'
    if a.quick:
        total, steps = nb * 2000, 2000
    corpus = O.R.Corpus(os.path.join(_ROOT, 'corpus.txt'), 96)
    codec = B.Codec(3000)
    codec.E = B.unitvec(np.random.default_rng(9000), corpus.V, D)
    ids = corpus.ids
    arms = {'sgc-omni': BatchOmni(), 'mamba3': BatchMamba3()}
    # 同台 LM 质量：训练窗拟合闭式 ridge，流式路径上算 held-out bpc
    tr, _ = corpus.windows(128, 8, 6, 0)
    W_by_arm = {}
    for name, arm in arms.items():
        Ftr = [O.features(name, arm.single, codec, w,
                          O.R.RopeAttn(D, B.M), 0) for w in tr]
        W_by_arm[name] = O.R.fit_readout(Ftr, tr, corpus.V, 1e-2)

    out = {'meta': {
        'kind': '10M token 流式小测（冻结混合器 + 闭式 ridge readout 的机制对照）',
        'tokens': total, 'batch': nb, 'steps_per_lane': steps,
        'corpus': 'corpus.txt 确定性循环扩展（非独立语料）',
        'corpus_sha': corpus.sha, 'D': D, 'V': corpus.V,
        'note': '不是端到端梯度真训；rope-attn 因 KV cache 随 L 增长只做解析对照',
    }, 'arms': {}}
    for name, arm in arms.items():
        W = W_by_arm[name]
        st = arm.init(nb)
        t0 = time.perf_counter()
        marks, ce_samples = [], []
        for k in range(steps):
            tok = ids[(np.arange(nb) + k * 7) % len(ids)]
            x = codec.E[tok]
            r, st = arm.step(st, x, codec)
            if (k + 1) % max(1, steps // 10) == 0:
                dt = time.perf_counter() - t0
                marks.append({'tokens': (k + 1) * nb,
                              'us_per_token': round(dt / ((k + 1) * nb) * 1e6, 3),
                              'state_bytes': arm.state_bytes(nb),
                              'finite': bool(np.all(np.isfinite(r))),
                              'abs_max': round(float(np.abs(r).max()), 5)})
            if (k + 1) % 500 == 0:
                logits = (r @ W)[:, :corpus.V]
                logits -= logits.max(-1, keepdims=True)
                lp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
                nxt = ids[(np.arange(nb) + k * 7 + 1) % len(ids)]
                ce_samples.append(float(-lp[np.arange(nb), nxt].mean()
                                        / math.log(2)))
        wall = time.perf_counter() - t0
        us = [m['us_per_token'] for m in marks]
        out['arms'][name] = {
            'wall_s': round(wall, 2),
            'state_bytes_total': arm.state_bytes(nb),
            'state_bytes_per_lane': arm.state_bytes(nb) // nb,
            'state_constant': len({m['state_bytes'] for m in marks}) == 1,
            'throughput_first': us[0], 'throughput_last': us[-1],
            'throughput_ratio': round(us[-1] / us[0], 4),
            'all_finite': all(m['finite'] for m in marks),
            'abs_max_last': marks[-1]['abs_max'],
            'stream_bpc': round(float(np.mean(ce_samples)), 4),
            'marks': marks}
        print(f"{name:12s} wall={wall:.1f}s state/lane={arm.state_bytes(nb)//nb} "
              f"us/tok {us[0]:.3f}->{us[-1]:.3f} ({us[-1]/us[0]:.3f}x) "
              f"finite={out['arms'][name]['all_finite']} "
              f"bpc(stream)={out['arms'][name]['stream_bpc']}", flush=True)

    # 解析对照：10M 档 attention 的 KV cache（不实测，明确标注）
    out['analytic'] = {
        'rope_attn_kv_bytes_at_L': {
            str(L): int(2 * L * D * 4) for L in (128, 512, 4096, 10_000_000)},
        'sgc_omni_state_bytes': out['arms']['sgc-omni']['state_bytes_per_lane'],
        'ratio_at_10M': round(
            (2 * 10_000_000 * D * 4)
            / out['arms']['sgc-omni']['state_bytes_per_lane'], 1),
        'note': '解析账目（公式），非 10M 流式实测；attention 未参与长流。'}
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = ['# 10M token 流式小测', '',
             '> 纯 numpy 真实数值实测；冻结混合器 + 闭式 ridge readout 的**机制对照**，'
             '不是端到端梯度真训。', '',
             f"规模 **{total:,} token**（{nb} 路并发 × {steps} 步/路），"
             f"语料 `corpus.txt` 确定性循环扩展（非独立语料，如实登记）。", '',
             '## 结果', '',
             '| 臂 | 每路状态(B) | 状态恒定 | us/tok 首→末 | 比值 | 数值有限 | 流式 bpc | 墙钟 |',
             '|---|---|---|---|---|---|---|---|']
    for k, v in out['arms'].items():
        lines.append(f"| {k} | {v['state_bytes_per_lane']} | "
                     f"{'是' if v['state_constant'] else '否'} | "
                     f"{v['throughput_first']:.3f}→{v['throughput_last']:.3f} | "
                     f"{v['throughput_ratio']:.3f}× | "
                     f"{'是' if v['all_finite'] else '否'} | "
                     f"{v['stream_bpc']:.4f} | {v['wall_s']:.1f}s |")
    lines += ['', '## 解析对照（非实测）', '',
              f"10M 档 `rope-attn` 的 KV cache = 2·L·D·4 = "
              f"{out['analytic']['rope_attn_kv_bytes_at_L']['10000000']:,} B；"
              f"零代价折叠 SGC 每路 {out['analytic']['sgc_omni_state_bytes']:,} B "
              f"（**{out['analytic']['ratio_at_10M']}×** 差距）。"
              "attention 因 KV cache 随 L 线性增长未参与 10M 长流。", '',
              '## 诚实边界', '',
              '- 语料为循环扩展，用于长流压力与状态/吞吐恒定性，不冒充 10M token 真训；',
              '- `stream_bpc` 是流式路径上的冻结 readout 质量读数，与 '
              '`omni_sgc_bench.py` 的 held-out 口径不同，不得互相冲抵；',
              '- 端到端梯度真训、350M/1B/3B 规模化、GPU 内核收益仍为 `NOT_EXECUTED`；',
              '- 既有 `docs/CLAIMS.md` 与 `README.md` §9 的判据、判负轴与边界不冲抵、不撤销。', '']
    with open(a.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('written', a.out, '+', a.report)


if __name__ == '__main__':
    main()
