#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""线性检查门：修正 Gram 分解档的时间判负，冻结表保持 O(V·TD)。

与 `gram_linearized_readout.GramLinearizedBatch` **同一新族、同一
Gram 分解**（引理 11 / 定理 10），只消去三处实现冗余：

- **引理 12（σ 判定化简）**：σ 严格单调且 σ(0)=1/2 ⇒
  σ(g(sim−bias))>0.5 ⟺ sim>bias。写路径的 same 判定不再需要 exp，
  每步 exp 次数减半。
- **引理 13（Gram 因子常量折叠）**：G := Text·√(g/√TD) ⇒
  ⟨G[a],G[b]⟩ = g·sim，故 u = ⟨G[a],G[b]⟩ − g·bias，
  写判定为 ⟨G[a],G[b]⟩ > g·bias。只需**一张** (V+1,TD) 因子表，
  消去每步 (B,P) 标量缩放乘。
- **引理 14（常量包缓存）**：step 内全部冻结量只依赖 codec，
  由一次按 codec 键控的常量包取得，消去每步 6 次方法调用与
  `np.asarray(Text)` 重建；数值逐式不变。

定理 12（修正律）：三条同用不改算子、状态键、McMillan 度、
下界链、能力口径与冻结表 O(V·TD) 阶，只消去每步 exp、标量缩放
与 Python 层重建 ⇒ 时间回落至不劣于 `folded-readout`。

引理 5~10（常数项折叠）与引理 11（Gram 分解）全部沿用；
浮点累加顺序在引理 6/8/10/13 改变 ⇒ 只声称**新族内 ε-等价**，
不声称逐位相同。

遵守 NAMING_POLICY.md §6：独立可选研究实现，语义名、无后缀与轮次标识。
产物前预注册 docs/LINEAR_GATE_PREREG.md（T1~T8）；
证明 docs/LINEAR_GATE.md。
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
import omni_sgc_bench as O
import longctx_sgc_bench as L
from omni_10m_lever3 import _unpack, _pack
from omni_frozen_chk import sentinel_lut
from folded_readout import FoldedReadoutBatch, FoldedReadoutAdapter

B = O.B
D = B.D
TD = L.TD


class LinearGateBatch(FoldedReadoutBatch):
    """新族内线性检查门档；与 folded-readout ε-等价、时间不劣。"""

    def __init__(self, sel=(7,), u_gain=0.1, fold_probe=0.02, P=None,
                 local_kernel=0, pole_bank_gain=24.0, sgc_blend=0.1):
        super().__init__(sel=sel, u_gain=u_gain, fold_probe=fold_probe, P=P,
                         local_kernel=local_kernel,
                         pole_bank_gain=pole_bank_gain,
                         sgc_blend=sgc_blend)
        self.name = 'linear-gate'
        self._bundle_cache = {}
        self._idx_cache = {}
        self._zero_cache = {}

    def _bundle(self, codec):
        """引理 14：一次构造/取回全部冻结常量。"""
        if codec in self._bundle_cache:
            return self._bundle_cache[codec]
        c, w, (X, Zt, T, Xext, Text) = self._tables(codec)
        J, K, ZV = (self._jtable(codec), self._const(codec),
                    self._zproj(codec))
        LUT = sentinel_lut(Text.shape[0])
        g = float(self.main.gain)
        bias = float(c.check_bias)
        # 引理 13：G = Text·sqrt(g/√TD)；⟨G[a],G[b]⟩ = g·sim
        G = np.asarray(Text, np.float32) * np.float32(math.sqrt(g / math.sqrt(TD)))
        gb = g * bias
        gain = self.main.pole_bank_gain
        b = {
            'X': X, 'X3': X[:, None, :],
            'ZV': ZV, 'J': J, 'G': G, 'LUT': LUT, 'K': K,
            'gb': gb, 'P': self.P, 'gain': gain,
            'g0': gain * K['ww'][0],
            'ww1': K['ww'][1:][None, :, None],
            'wpb': gain * K['ww'][1:][None, :, None],
            'coef0': c.coef[0] if self.K == 1 else None,
            'coef': c.coef,
            'blend': self.main.sgc_blend,
            'invsqrtM': 1.0 / math.sqrt(B.M),
            'w_sgc': ((self.main.sgc_blend * c.coef[0]
                       / math.sqrt(B.M))[None, :]
                      if self.K == 1 else None),
        }
        self._bundle_cache[codec] = b
        return b

    def frozen_table_detail(self, codec):
        b = self._bundle(codec)
        d = {'J': int(b['J'].nbytes),
             'G': int(b['G'].nbytes),
             'LUT': int(b['LUT'].nbytes),
             'const': sum(int(v.nbytes) for v in b['K'].values()
                          if v is not None),
             'ZV': int(b['ZV'].nbytes),
             'scalars': 24}
        return d

    def step_ids(self, st, tok, codec):
        b = self._bundle(codec)
        X, ZV, J, G, LUT, K = (b['X'], b['ZV'], b['J'], b['G'],
                              b['LUT'], b['K'])
        gb, P, gain = b['gb'], b['P'], b['gain']
        tid = np.asarray(tok, dtype=np.int64)
        nb = tid.shape[0]
        if nb not in self._idx_cache:
            self._idx_cache[nb] = np.arange(nb)
        idx = self._idx_cache[nb]
        xf = X[tid]
        xfe = b['X3'][tid]                 # 引理 17：X 的 (V,1,D) 零字节视图
        j = J[tid]
        v, tt, pt = st['v'], st['t'], st['pt']
        occ, freq = _unpack(st['occ']), _unpack(st['freq'])

        # 引理 11 + 13：Gram 因子重建检查门（读路径，唯一一次 exp）
        key = LUT[tt[idx[:, None], j]]
        u = (G[key] * G[tid[:, None]]).sum(-1) - gb
        chk_all = 1.0 / (1.0 + np.exp(-u))

        if P == 1:
            # 引理 15：P=1 读路径单次化；引理 16：常量折叠
            jj = j[:, 0]
            chk = chk_all[:, 0] * occ[idx, jj]
            r = chk[:, None] * ZV[v[idx, jj]]
            sg = st['sgc']
            y1, y2 = sg[:, 0], sg[:, 1]
            yn = K['a'] * y1 + K['b'] * y2 + xfe
            sg[:, 1] = y1
            sg[:, 0] = yn
            r = r + b['w_sgc'] * yn[:, 0]
            # 引理 15：P=1 写路径原地化；引理 12：σ-free 判定
            prev = LUT[pt]
            jj_all = st['pj'][:, :P]
            wj = jj_all[:, 0]
            sk = LUT[tt[idx[:, None], jj_all]]
            wg = (G[sk] * G[prev[:, None]]).sum(-1) - gb
            same = (occ[idx, wj] > 0) & (wg[:, 0] > 0)
            empty = occ[idx, wj] == 0
            hi = (occ[idx, wj] > 0) & (~same) & (freq[idx, wj] > 0)
            upd = empty | hi
            tu = tid.astype(np.uint8)
            v[idx, wj] = np.where(upd, tu, v[idx, wj])
            tt[idx, wj] = np.where(upd, pt, tt[idx, wj])
            occ[idx, wj] = np.where(empty, 1, occ[idx, wj])
            f = freq[idx, wj] + 1
            f = np.where(same, 1, f)
            freq[idx, wj] = np.where(upd, 0, f)
            st['occ'], st['freq'] = _pack(occ), _pack(freq)
            st['pj'] = j
            st['pt'] = tu
        else:
            # P>1 通用路径（召回档等）：逐式保持原语义
            od = np.zeros((nb, D), np.float32)
            hits = []
            for p in range(P):
                jj = j[:, p]
                chk = chk_all[:, p] * occ[idx, jj]
                hits.append(chk)
                od += chk[:, None] * ZV[v[idx, jj]]
            den = np.maximum(1.0, np.stack([(h > 0.5) for h in hits], 1)
                                  .sum(1))[:, None]
            r = od / den
            sg = st['sgc']
            y1, y2 = sg[:, 0], sg[:, 1]
            yn = K['a'] * y1 + K['b'] * y2 + xfe
            sg[:, 1] = y1
            sg[:, 0] = yn
            r_sgc = ((b['coef0'] * yn[:, 0]) if self.K == 1
                     else (b['coef'][None] * yn).sum(1)) * b['invsqrtM']
            r = r + b['blend'] * r_sgc
            nv, nt = v.copy(), tt.copy()
            nocc, nfreq = occ.copy(), freq.copy()
            prev = LUT[pt]
            jj_all = st['pj'][:, :P]
            sk = LUT[nt[idx[:, None], jj_all]]
            wg = (G[sk] * G[prev[:, None]]).sum(-1)
            same_all = wg > gb
            tu = tid.astype(np.uint8)
            for p in range(P):
                wj = jj_all[:, p]
                o = nocc[idx, wj]
                same = (o > 0) & same_all[:, p]
                empty = o == 0
                hi = (o > 0) & (~same) & (nfreq[idx, wj] > 0)
                upd = empty | hi
                nv[idx, wj] = np.where(upd, tu, nv[idx, wj])
                nt[idx, wj] = np.where(upd, pt, nt[idx, wj])
                nocc[idx, wj] = np.where(empty, 1, nocc[idx, wj])
                f = nfreq[idx, wj] + 1
                f = np.where(same, 1, f)
                nfreq[idx, wj] = np.where(upd, 0, f)
            st['v'], st['t'] = nv, nt
            st['occ'], st['freq'] = _pack(nocc), _pack(nfreq)
            st['pj'] = j[:, :P]
            st['pt'] = tu

        # 引理 10 + 16：pb 增益拆分与权重冻结
        if gain > 0:
            rho2 = K['rho'][:, 1:]
            st['pb'] = rho2 * st['pb'] + (1 - rho2) * xfe
            r = r + b['g0'] * xf + (b['wpb'] * st['pb']).sum(1)
        return r, st


class LinearGateAdapter(FoldedReadoutAdapter):
    """单路适配：复用折叠档的 tid 精确映射与批=1 步进。"""

    def __init__(self, batch=None, **kw):
        super().__init__(batch=batch or LinearGateBatch(**kw))
        self.name = 'linear-gate'


def linear_gate_fold(**kw):
    """返回批量档与单路适配器（同一实现，便于对偶与质量核验）。"""
    b = LinearGateBatch(**kw)
    return b, LinearGateAdapter(b)
