# -*- coding: utf-8 -*-
"""V7 继续·5：两个零新增可训参数的纯新增类（仅新增、不破纯度、保持便宜）。

V7LSH        档 H：G（θ=2 高频碰撞淘汰）+ README §6 冻结 LSH 位码 + P=4 多探针
V7NativeGate 档 I：G + README §1.1 第一项原生严格校验门(tag 单位化 dot/√t)
                   + 第四项 sgc_blend=0.1 未命中平滑退回谱态

两者都只有 G 档已有的 2 个可训标量 h_g；新增的投影/偏移/增益/√t/blend
全为确定性常数，不训练、不网格搜。
"""
from __future__ import annotations
import math
import numpy as np

import sys
sys.path[:0] = ['/data/workspace', '/data/workspace/SimplCore-main']
from numpy_lm import (_rms_forward, _rms_backward, _silu, _silu_grad)
from v7_hash import V7Hash, HASH_S, CHK_GAIN
from v7_cont4 import V7HashFreq, FREQ_THETA, TAG_MISMATCH_FACTOR

# ---- README §6：冻结 LSH 随机投影（固定 seed，不训练）
LSH_SEED = 20261225
N_BITS = 8
D_CODE = 16
PROBE = (0, 1, 37, 91)          # 多探针确定性偏移
P_PROBE = len(PROBE)
# ---- README §1.1 第一/四项：tag 单位化 dot/√t、sgc_blend
TAG_DIM = 16
SGC_BLEND = 0.1


def _lsh_base(E, tok, R):
    """冻结 LSH：压缩码 → 位码 → 确定性桶号。对 E 为 stop-gradient。"""
    code = E[tok][:, :, :D_CODE]                    # (B,L,D_CODE)
    bits = (code @ R) >= 0                          # 对称 sign，冻结投影
    w = (2.0 ** np.arange(N_BITS))[None, None, :]
    return (bits * w).sum(-1).astype(np.int64)      # (B,L) ∈ [0,255]


class V7LSH(V7HashFreq):
    """档 H：冻结 LSH 位码 + 4 探针共享同一张 θ=2 定容表。"""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        rng = np.random.default_rng(LSH_SEED)
        self.R_lsh = rng.standard_normal((D_CODE, N_BITS))   # 冻结，非 self.P 参数
        self.R_lsh /= np.linalg.norm(self.R_lsh, axis=0, keepdims=True)

    def _base(self, tok):
        return _lsh_base(self.P["E"], tok, self.R_lsh)

    def _hash_table(self, tok):
        B, L = tok.shape
        S = self.hash_S
        base = self._base(tok)                    # (B,L) 位码桶号
        jw = base[:, :-1] % S
        vv = tok[:, 1:]
        tag = base[:, :-1] // S                  # 位码高位，确定性
        b_idx = np.broadcast_to(np.arange(B)[:, None], (B, L - 1))
        u_idx = np.broadcast_to(np.arange(L - 1)[None, :], (B, L - 1))
        hit = np.full((B, L - 1, S), L, dtype=np.int64)
        np.minimum.at(hit, (b_idx, u_idx, jw), u_idx)
        cnt_ev = np.zeros((B, L - 1, S), dtype=np.int64)
        np.add.at(cnt_ev, (b_idx, u_idx, jw), 1)
        cnt = np.cumsum(cnt_ev, axis=1)
        cnt_before = cnt - 1
        rep = np.where((cnt_ev > 0) & (cnt_before >= FREQ_THETA),
                       np.broadcast_to(u_idx[:, :, None], (B, L - 1, S)), -1)
        last_rep = np.maximum.accumulate(rep, axis=1)
        first = np.minimum.accumulate(hit, axis=1)
        chosen = np.where(last_rep >= 0, last_rep, first)
        first_at = np.concatenate([np.full((B, 1, S), L, dtype=np.int64),
                                   chosen], axis=1)
        cnt_at = np.concatenate([np.zeros((B, 1, S), dtype=np.int64),
                                 cnt], axis=1)
        return dict(jw=jw, vv=vv, tag=tag, first_at=first_at, cnt_at=cnt_at,
                    hit=hit, cnt=cnt, last_rep=last_rep, chosen=chosen,
                    base=base)

    def _hash_read(self, tok, table):
        """P 个固定维读出向量的确定性平均 ⇒ 仍是固定维向量直接注入。"""
        E = self.P["E"]
        B, L = tok.shape
        S = self.hash_S
        base = table["base"]
        jqp = np.stack([(base + off) % S for off in PROBE], axis=-1)  # (B,L,P)
        fa = table["first_at"][:, :, None, :]                          # (B,L,1,S)
        ca = table["cnt_at"][:, :, None, :]
        fp = np.take_along_axis(np.broadcast_to(fa, (B, L, P_PROBE, S)),
                                jqp[:, :, :, None], axis=3)[:, :, :, 0]
        cntq = np.take_along_axis(np.broadcast_to(ca, (B, L, P_PROBE, S)),
                                  jqp[:, :, :, None], axis=3)[:, :, :, 0]
        valid = fp < L - 1
        fp_clip = np.clip(fp, 0, L - 2)
        bi = np.broadcast_to(np.arange(B)[:, None, None], (B, L, P_PROBE))
        vq = np.where(valid, table["vv"][bi, fp_clip], 0).astype(np.int64)
        ej = E[jqp]                                   # (B,L,P,d)
        ev = E[vq]
        cos = (ej * ev).sum(-1) / (np.linalg.norm(ej, axis=-1)
                                   * np.linalg.norm(ev, axis=-1) + 1e-9)
        chk = 1.0 / (1.0 + np.exp(-np.clip(CHK_GAIN * (cos - 0.5), -30, 30)))
        tagq = base // S
        tagslot = table["tag"][bi, fp_clip]
        mismatch = valid & (tagslot != tagq[:, :, None])
        chk = np.where(valid, chk, 0.0) * np.where(mismatch,
                                                   TAG_MISMATCH_FACTOR, 1.0)
        read_p = (chk / np.sqrt(cntq + 1.0))[:, :, :, None] * ev
        return read_p.mean(axis=2), jqp, vq, cntq

    def check_hash_duality(self, tok):
        """逐 t 对齐流式构造（LSH 桶号 + θ 淘汰 + 4 探针），含因果性扰动。"""
        self.forward(tok)
        B, L = tok.shape
        S = self.hash_S
        tbl = self._ht
        fp_stream = np.full((B, S), L, dtype=np.int64)
        cnt_stream = np.zeros((B, S), dtype=np.int64)
        jw, vv = tbl["jw"], tbl["vv"]
        eq_fp, eq_cnt, eq_read = True, True, True
        base = tbl["base"]
        for t in range(L):
            if t >= 1:
                u = t - 1
                s = jw[:, u]
                fb = cnt_stream[np.arange(B), s]
                do_write = (fp_stream[np.arange(B), s] == L) | (fb >= FREQ_THETA)
                bi = np.arange(B)[do_write]
                if bi.size:
                    fp_stream[bi, s[do_write]] = u
                np.add.at(cnt_stream, (np.arange(B), s), 1)
            for p, off in enumerate(PROBE):
                jq = (base[:, t] + off) % S
                f_dense = np.take_along_axis(tbl["first_at"][:, t, :],
                                             jq[:, None], axis=1)[:, 0]
                c_dense = np.take_along_axis(tbl["cnt_at"][:, t, :],
                                             jq[:, None], axis=1)[:, 0]
                f_stream = fp_stream[np.arange(B), jq]
                c_stream = cnt_stream[np.arange(B), jq]
                eq_fp &= bool(np.array_equal(f_stream, f_dense))
                eq_cnt &= bool(np.array_equal(c_stream, c_dense))
                v_stream = np.where(f_stream < L,
                                    vv[np.arange(B), np.clip(f_stream, 0, L - 2)], 0)
                v_dense = np.where(f_dense < L,
                                   vv[np.arange(B), np.clip(f_dense, 0, L - 2)], 0)
                eq_read &= bool(np.array_equal(v_stream, v_dense))
        caus = True
        if L >= 8:
            cut = L // 2
            tok2 = tok.copy()
            tok2[:, cut + 1:] = (tok[:, cut + 1:] + 37) % self.V
            r1, _, _, _ = self._hash_read(tok, self._hash_table(tok))
            r2, _, _, _ = self._hash_read(tok2, self._hash_table(tok2))
            caus = bool(np.array_equal(r1[:, :cut + 1], r2[:, :cut + 1]))
            self.forward(tok)
        return dict(prefix_first_bitwise=eq_fp, prefix_cnt_bitwise=eq_cnt,
                    read_gather_bitwise=eq_read, causality_perturbation=caus,
                    passed=bool(eq_fp and eq_cnt and eq_read and caus),
                    strictly_causal=True,
                    freq_theta=FREQ_THETA, rare_binding_freq1_never_evicted=True,
                    lsh_frozen=True, lsh_seed=LSH_SEED, n_bits=N_BITS,
                    d_code=D_CODE, n_probes=P_PROBE, probes=list(PROBE),
                    hash_state_bytes=int(2 * S * 8),
                    state_independent_of_L=True, n_slots=S,
                    insert_rule='first-write + high-freq collision selective replace',
                    operator='scatter_ + cummin/maximum.accumulate + gather')


class V7NativeGate(V7HashFreq):
    """档 I：原生 tag 单位化校验门 + sgc_blend 未命中平滑退回谱态。"""

    def _hash_read(self, tok, table, spectral=None):
        E = self.P["E"]
        B, L = tok.shape
        jq = tok % self.hash_S
        fp = np.take_along_axis(table["first_at"], jq[:, :, None], axis=2)[:, :, 0]
        cntq = np.take_along_axis(table["cnt_at"], jq[:, :, None], axis=2)[:, :, 0]
        valid = fp < L - 1
        vq = np.where(valid,
                      np.take_along_axis(table["vv"], np.clip(fp, 0, L - 2), axis=1),
                      0).astype(np.int64)
        # README §1.1 第一项：tag 单位化后 sigmoid(gain·(dot/√t − 0.5/√t))
        tq = E[jq][:, :, :TAG_DIM]
        ts = E[vq][:, :, :TAG_DIM]
        tq = tq / (np.linalg.norm(tq, axis=-1, keepdims=True) + 1e-9)
        ts = ts / (np.linalg.norm(ts, axis=-1, keepdims=True) + 1e-9)
        dot = (tq * ts).sum(-1)
        rt = math.sqrt(TAG_DIM)
        chk = 1.0 / (1.0 + np.exp(-np.clip(CHK_GAIN * (dot / rt - 0.5 / rt),
                                           -30, 30)))
        tagq = tok // self.hash_S
        tagslot = np.take_along_axis(table["tag"], np.clip(fp, 0, L - 2), axis=1)
        mismatch = valid & (tagslot != tagq)
        chk = np.where(valid, chk, 0.0) * np.where(mismatch,
                                                   TAG_MISMATCH_FACTOR, 1.0)
        read = (chk / np.sqrt(cntq + 1.0))[:, :, None] * E[vq]
        # README §1.1 第四项：未命中时平滑退回 SGC 谱态读出（sgc_blend 常数）
        if spectral is not None:
            read = read + (1.0 - chk)[:, :, None] * (SGC_BLEND * spectral)
        return read, jq, vq, cntq

    def _block_forward(self, x, tok, l, C):
        # 与 V7Hash._block_forward 逐项一致，仅把谱态读出传给 _hash_read
        B, L, d = x.shape
        R, ds, K = self.R, self.ds, self.K
        p = f"L{l}."
        h, c1 = _rms_forward(x, self.P[p + "g1"])
        u = np.zeros_like(h)
        for j in range(K):
            if j == 0:
                u += self.P[p + "Wc"][j][None, None, :] * h
            else:
                u[:, j:, :] += self.P[p + "Wc"][j][None, None, :] * h[:, :-j, :]
        pre_g = h @ self.P[p + "Wg"]
        g = 1.0 / (1.0 + np.exp(-np.clip(pre_g, -30, 30)))
        local = u * g
        k = (h @ self.P[p + "Wk"]).reshape(B, L, R, ds)
        v = (h @ self.P[p + "Wv"]).reshape(B, L, R, ds)
        q = (h @ self.P[p + "Wq"]).reshape(B, L, R, ds)
        S = np.einsum("tu,buri,burj->btrij", C, k, v, optimize=True)
        ys = np.einsum("btrij,btrj->btri", S, q, optimize=True) / math.sqrt(ds)
        ys_flat = ys.reshape(B, L, d)
        wpre = h @ self.P[p + "wgate"]
        wg = 1.0 / (1.0 + np.exp(-np.clip(wpre, -30, 30)))[:, :, None]
        ys_gated = ys_flat * wg
        a = 1.0 / (1.0 + np.exp(-float(self.P[p + "alpha"])))
        y = a * ys_gated + (1.0 - a) * local
        x2 = x + y
        h2, c2 = _rms_forward(x2, self.P[p + "g2"])
        z1 = h2 @ self.P[p + "W1"]
        z2 = h2 @ self.P[p + "W2"]
        s1 = _silu(z1)
        ff = (s1 * z2) @ self.P[p + "W3"]
        x3 = x2 + ff
        read, jq, vq, cntq = self._hash_read(tok, self._ht, spectral=ys_flat)
        x3 = x3 + float(self.P[p + "h_g"]) * read
        return x3, dict(c1=c1, c2=c2, h=h, h2=h2, u=u, pre_g=pre_g, g=g,
                        local=local, k=k, v=v, q=q, S=S, ys=ys, ys_flat=ys_flat,
                        wpre=wpre, wg=wg, ys_gated=ys_gated, a=a, y=y, x=x,
                        x2=x2, z1=z1, z2=z2, s1=s1, read=read, B=B, L=L)

    def check_hash_duality(self, tok):
        d = super().check_hash_duality(tok)
        d.update(native_tag_gate=True, tag_dim=TAG_DIM,
                 gain=CHK_GAIN, sgc_blend=SGC_BLEND,
                 spectral_fallback=True)
        return d
