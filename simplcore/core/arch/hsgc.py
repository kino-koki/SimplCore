# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""simplcore/core/arch/hsgc.py —— 哈希寻址 SGC（mixer="sgc-h"）。

第四条路：不是 O(L^2) 成对打分，不是线性/增量式关联记忆矩阵，
而是**经典数据结构**（SimHash/LSH + 开放寻址定容哈希表 + 多探针冲突消解）
挂到 SGC 的内容通路钩子上。

无归一化指数算子；无查询/键/值三投影；无跨槽归一化权重；
无随 L 增长的表；状态与 L 无关；三形式（整段/分块/流式）逐位一致。

算子全部自写：scatter_ + cummax + gather，不复制 cad.py / bsgc.py 逻辑；
只使用 SpectralGlobalConv 的公开钩子接口。
"""
from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sgc import SpectralGlobalConv


Table = torch.Tensor   # (B, S+1, code_dim+tag_dim)：前 S 行为哈希表，末行存前驱


def _sym_sign(x: torch.Tensor) -> torch.Tensor:
    """符号码 + 直通估计（STE）：前向 ±1，反向按恒等回传。"""
    y = torch.sign(x)
    return x + (y - x).detach()


def _pack_bits(bits: torch.Tensor, n_bits: int) -> torch.Tensor:
    """(B,L,P) 的 0/1 位 → (B,L) 整数桶号，取低 log2(S) 位。"""
    w = (1 << torch.arange(n_bits, device=bits.device, dtype=torch.long))
    return (bits.long() * w.view(1, 1, -1)).sum(-1)


# ===========================================================================
# 新模块 1：哈希寻址记忆（自写算子）
# ===========================================================================
class HashAddressedMemory(nn.Module):
    """定容哈希表内容寻址。借鉴 SimHash + 开放寻址 + 多探针冲突消解。

    没有打分矩阵，没有归一化权重，没有"读所有槽再加权"这一步。
    """

    def __init__(self, dim: int, n_slots: int = 64, tag_dim: int = 16,
                 n_probes: int = 2, n_bits: int = 12, seed: int = 0,
                 code_dim: int = 64, guard: bool = False,
                 guard_gain: float = 6.0, ste_hash: bool = True,
                 learn_hash: bool = False, gate_init: float = 0.0,
                 check_gain: float = 4.0, check_bias: float = 0.0,
                 eps: float = 1e-6,
                 frozen_code: bool = False, frozen_tag: bool = False,
                 write_gate: bool = False, first_write: bool = False) -> None:
        super().__init__()
        if n_slots & (n_slots - 1):
            raise ValueError("n_slots must be a power of two")
        self.dim, self.n_slots, self.tag_dim = int(dim), int(n_slots), int(tag_dim)
        self.n_probes, self.n_bits = int(n_probes), int(n_bits)
        self.code_dim, self.guard = int(code_dim), bool(guard)
        self.guard_gain = float(guard_gain)
        self.ste_hash = bool(ste_hash)
        self.frozen_code, self.frozen_tag = bool(frozen_code), bool(frozen_tag)
        self.write_gate = bool(write_gate)
        self.first_write = bool(first_write)
        self.learn_hash, self.check_gain, self.eps = bool(learn_hash), float(check_gain), eps
        self.check_bias = float(check_bias)
        g = torch.Generator().manual_seed(seed)
        P = torch.randn(n_probes, n_bits, code_dim, generator=g)
        P = F.normalize(P, dim=-1)
        self.register_buffer("probe", P)                 # 冻结 LSH 投影
        self.hash_in = nn.Linear(code_dim, code_dim, bias=False) if learn_hash else None
        if self.hash_in is not None:
            nn.init.eye_(self.hash_in.weight)
        self.val_proj = nn.Linear(dim, code_dim, bias=False)
        self.tag_proj = nn.Linear(code_dim, tag_dim, bias=False)
        self.out_proj = nn.Linear(code_dim, dim, bias=False)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.read_scale = nn.Parameter(torch.tensor(1.0))
        nn.init.normal_(self.val_proj.weight, std=1.0 / math.sqrt(dim))
        nn.init.normal_(self.out_proj.weight, std=1.0 / math.sqrt(code_dim))
        if self.frozen_code:
            # 冻结压缩码：LSH 桶号成为与训练无关的确定性索引函数，
            # 杜绝"码随训练漂移 → 写入桶与查询桶不再同源"的坍缩。
            with torch.no_grad():
                q, _ = torch.linalg.qr(torch.randn(dim, code_dim, generator=g))
                self.val_proj.weight.copy_(q.T.contiguous())  # (code_dim, dim)，行正交
            self.val_proj.weight.requires_grad_(False)
        if self.frozen_tag:
            self.tag_proj.weight.requires_grad_(False)
        if self.write_gate:
            # 只依赖 (前驱码, 当前码) 的局部写入门：不读表状态，
            # 故与事件展平的因果并行化兼容，整段/分块/流式三形式一致。
            # 与门控递归的 input gate 同性质，不构成跨槽兼容性打分。
            self.wgate = nn.Linear(2 * code_dim, 1)
            nn.init.zeros_(self.wgate.weight)
            nn.init.constant_(self.wgate.bias, 1.0)   # 初值 β≈0.73 > 0.5，全写

    def diagnostics(self, h: torch.Tensor) -> dict:
        """无副作用的诊断量：桶占用熵 / 校验门均值 / 码漂移。"""
        with torch.no_grad():
            z = self.vals(h)
            j, tag = self.codes(z)
            P = self.n_probes
            hist = torch.zeros(j.shape[0], self.n_slots, P, device=h.device)
            hist.scatter_add_(1, j, torch.ones_like(j, dtype=hist.dtype))
            pr = hist / hist.sum(dim=1, keepdim=True).clamp_min(1e-9)
            ent = -(pr * (pr + 1e-9).log()).sum(1).mean().item()
            return {"slot_entropy": round(ent, 4),
                    "max_entropy": round(math.log(self.n_slots), 4),
                    "gate": round(float(torch.sigmoid(self.gate)), 4),
                    "read_scale": round(float(self.read_scale), 4),
                    "code_rms": round(float(z.pow(2).mean().sqrt()), 4)}

    # -- 哈希 ---------------------------------------------------------------
    def codes(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """z 为 code_dim 维压缩码 → (桶号 (B,L,P), tag (B,L,tag_dim))"""
        x = z if self.hash_in is None else self.hash_in(z)
        x = F.normalize(x, dim=-1, eps=self.eps)
        s = torch.einsum("bld,pnd->bpln", x, self.probe)
        bits = ((_sym_sign(s) if self.ste_hash else torch.sign(s).detach()) > 0).long()
        j = _pack_bits(bits, self.n_bits) & (self.n_slots - 1)
        j = j.permute(0, 2, 1).contiguous()
        tag = F.normalize(self.tag_proj(z), dim=-1, eps=self.eps)
        # 零向量（首个 token 的前驱 z=0）经 normalize 后仍为 0，会让流式
        # "槽 tag 非零"的空槽判据与整段 cummin 的 inf 判据不一致：后续落
        # 同桶的 token 会被流式重复覆写。把零 tag 换成确定性常数单位向量，
        # 保证任一写入后表内 tag 必非零，两形式判据严格对齐。
        zero = (tag.abs().sum(-1, keepdim=True) <= 0).to(tag.dtype)
        tag = tag + zero * (1.0 / math.sqrt(self.tag_dim))
        return j, tag

    def vals(self, h: torch.Tensor) -> torch.Tensor:
        return self.val_proj(h)                              # (B,L,code_dim)

    # -- 状态：前 S 行为哈希表，最后一行存前驱 (z_prev, tag_prev) ----------
    def init_state(self, batch: int, device=None, dtype=torch.float32) -> Table:
        return torch.zeros(batch, self.n_slots + 1, self.code_dim + self.tag_dim,
                           device=device, dtype=dtype)

    @staticmethod
    def _vt(t: Table, cd: int):
        return t[:, :-1, :cd], t[:, :-1, cd:], t[:, -1:, :cd], t[:, -1:, cd:]

    def state_bytes(self, batch: int, dtype=torch.float32) -> int:
        it = torch.empty(0, dtype=dtype).element_size()
        return batch * (self.n_slots + 1) * (self.code_dim + self.tag_dim) * it

    def _check(self, tag_q: torch.Tensor, tag_s: torch.Tensor) -> torch.Tensor:
        # tag 已是 L2 单位向量：同向 dot=1，正交 dot≈0。
        # 除以 sqrt(t) 后同向=1/sqrt(t)、正交≈0；必须减去基线 0.5/sqrt(t)，
        # 否则 sigmoid(0)=0.5 会把碰撞槽以半幅放行（实测 check_gate_mean=0.64）。
        sim = (tag_q * tag_s).sum(-1) / math.sqrt(self.tag_dim)
        return torch.sigmoid(self.check_gain * (sim - self.check_bias))

    def _sim(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (a * b).sum(-1) / math.sqrt(self.tag_dim)

    @staticmethod
    def _hard_gate(g: torch.Tensor) -> torch.Tensor:
        """二值接受门 + 直通估计：保证整段/流式逐位一致，梯度仍回 tag 投影。"""
        h = (g > 0.5).to(g.dtype)
        return h.detach() + g - g.detach()

    # -- 相邻配对：写入键取前驱 token，写入值取当前 token ------------------
    def _events(self, h):
        B, L, D = h.shape
        P, cd = self.n_probes, self.code_dim
        z = self.vals(h)
        j, tag = self.codes(z)
        zp = torch.cat([z.new_zeros(B, 1, cd), z[:, :-1]], dim=1)
        jw, tw = self.codes(zp)
        jf = jw.reshape(B, L * P)
        beta = None
        if self.write_gate:
            zp = torch.cat([z.new_zeros(B, 1, cd), z[:, :-1]], dim=1)
            beta = self._hard_gate(torch.sigmoid(
                self.wgate(torch.cat([zp, z], dim=-1)).squeeze(-1)))  # (B,L) 0/1
        return z, j, tag, jf, tw, L * P, L, beta

    def _marks(self, h, jf, accept, N, occupied=None):
        """最后一次有效写入的位置标记（块内相对序号，0/inf 表示无写入）。

        ``occupied`` 为继承表已占用槽的 (B, S) 掩码：分块时 first-write
        语义必须屏蔽这些槽，否则块内的 cummin 会覆写前一块更早的绑定。
        last-occurrence 语义天然可分块（块内新值覆写继承值），不需掩码。
        """
        B = h.shape[0]
        ar = torch.arange(1, N + 1, device=h.device, dtype=torch.float32)
        src = (ar.view(1, N) * accept).unsqueeze(1).expand(B, 1, N)
        if self.first_write:
            # insert-if-absent：cummin 取最早一次写入，避免后段干扰 token
            # 以同一个 key 作前驱时把已建立的绑定覆写掉（经典开放寻址语义）。
            marks = h.new_full((B, self.n_slots, N), float("inf"))
            src = torch.where(accept.unsqueeze(1) > 0, src,
                              torch.full_like(src, float("inf")))
            if occupied is not None:
                src = src.masked_fill(occupied.unsqueeze(-1), float("inf"))
            marks.scatter_(1, jf.unsqueeze(1).expand(B, 1, N), src)
            return marks.cummin(dim=2).values
        marks = h.new_zeros(B, self.n_slots, N)
        marks.scatter_(1, jf.unsqueeze(1).expand(B, 1, N), src)
        return marks.cummax(dim=2).values

    def _guard(self, cm_all, jf, tw, N, P, occupied=None):
        """两遍并行：先找每桶当前键 tag，再决定本次写入是否被接受。"""
        B = jf.shape[0]
        ext = F.pad(cm_all, (1, 0))
        before = ext[..., :N].gather(1, jf.unsqueeze(1)).squeeze(1).long()
        tok = ((before - 1) // P).clamp(min=0)
        twf = tw.repeat_interleave(P, dim=1)
        slot_tag = twf.gather(1, tok.unsqueeze(-1).expand(-1, -1, self.tag_dim))
        g = torch.sigmoid(self.guard_gain * self._sim(twf, slot_tag))
        slot_empty = (before <= 0).to(g.dtype)
        g = torch.maximum(g, slot_empty)          # 空槽必接受
        if occupied is not None:
            g = g * (~occupied).to(g.dtype)
        return self._hard_gate(g)

    def _read_last(self, cm, L, P, j):
        B = cm.shape[0]
        ext = F.pad(cm, (1, 0),
                    value=float("inf") if self.first_write else 0.0)
        ki = (torch.arange(L, device=cm.device) * P).view(1, 1, L).expand(B, self.n_slots, L)
        return ext.gather(2, ki)

    def _decode_pos(self, posf, P):
        """(B,L) 的 cm 值 → (tok (B,L), have (B,L))；兼容 cummin(inf)/cummax(0)。"""
        have = (posf > 0) & torch.isfinite(posf)
        pos = posf.masked_fill(~have, 1.0).long()
        return (pos - 1) // P, have

    # -- 整段全并行 ---------------------------------------------------------
    def forward(self, h: torch.Tensor,
                state: Optional[Table] = None) -> Tuple[torch.Tensor, Table]:
        B, L, D = h.shape
        P, cd = self.n_probes, self.code_dim
        z, j, tag, jf, tw, N, L, beta = self._events(h)
        base_acc = (beta.repeat_interleave(P, dim=1) if beta is not None
                    else torch.ones(B, N, device=h.device))
        cm0 = self._marks(h, jf, base_acc, N)
        acc = self._guard(cm0, jf, tw, N, P) * base_acc if self.guard else base_acc
        cm = self._marks(h, jf, acc, N)
        last = self._read_last(cm, L, P, j)
        outs = []
        for p in range(P):
            posf = last.gather(1, j[:, :, p].unsqueeze(1)).squeeze(1)
            tok, have = self._decode_pos(posf, P)
            rd = z.gather(1, tok.unsqueeze(-1).expand(-1, -1, cd))
            tg = tw.gather(1, tok.unsqueeze(-1).expand(-1, -1, self.tag_dim))
            outs.append(rd * (self._check(tag, tg) * have.to(rd.dtype)).unsqueeze(-1))
        finf = cm[:, :, -1]
        # cummin 空槽 = inf、cummax 空槽 = 0，两者都表示"无有效写入"；
        # 只判 isfinite 会把 cummax 的 0 当成位置 0，凭空填满整张表。
        fin_ok = torch.isfinite(finf) & (finf > 0)
        ftok = (finf.masked_fill(~fin_ok, 1.0).long() - 1) // P
        tab_v = z.gather(1, ftok.clamp(min=0).unsqueeze(-1).expand(-1, -1, cd))
        tab_t = tw.gather(1, ftok.clamp(min=0).unsqueeze(-1).expand(-1, -1, self.tag_dim))
        empty = (~fin_ok).unsqueeze(-1)
        tab_v, tab_t = tab_v.masked_fill(empty, 0.0), tab_t.masked_fill(empty, 0.0)
        prev = torch.cat([z[:, -1:], tag[:, -1:]], dim=-1)
        tab = torch.cat([torch.cat([tab_v, tab_t], -1), prev], dim=1)
        o = torch.stack(outs, 0).sum(0) / math.sqrt(P)
        o = self.read_scale.to(o.dtype) * self.out_proj(o)
        return torch.sigmoid(self.gate).to(o.dtype) * o, tab

    # -- 分块（跨块继承表；块内仍全并行）---------------------------------
    def chunk_forward(self, h: torch.Tensor, state: Optional[Table] = None
                      ) -> Tuple[torch.Tensor, Table]:
        B, L, D = h.shape
        P, cd = self.n_probes, self.code_dim
        z, j, tag, jf, tw, N, L, beta = self._events(h)
        tab = state if state is not None else self.init_state(B, h.device, torch.float32)
        tab = tab.to(h.dtype)
        tab_v, tab_t, prev_z, prev_t = self._vt(tab, cd)
        jpw, tpw = self.codes(prev_z)
        jf = jf.clone().view(B, L, P); jf[:, 0, :] = jpw[:, 0, :]
        jf = jf.reshape(B, N)
        tw = torch.cat([tpw, tw[:, 1:]], dim=1)
        occupied = (tab_t.abs().sum(-1) > 0)   # (B, S)：继承表已有绑定的槽
        base_acc = (beta.repeat_interleave(P, dim=1) if beta is not None
                    else torch.ones(B, N, device=h.device))
        cm0 = self._marks(h, jf, base_acc, N, occupied)
        acc = (self._guard(cm0, jf, tw, N, P, occupied) * base_acc
               if self.guard else base_acc)
        cm = self._marks(h, jf, acc, N, occupied)
        last = self._read_last(cm, L, P, j)
        outs = []
        for p in range(P):
            jp = j[:, :, p]
            posf = last.gather(1, jp.unsqueeze(1)).squeeze(1)
            tok, have = self._decode_pos(posf, P)
            jg = jp.unsqueeze(-1)
            rd = torch.where(have.unsqueeze(-1),
                             z.gather(1, tok.unsqueeze(-1).expand(-1, -1, cd)),
                             tab_v.gather(1, jg.expand(-1, -1, cd)))
            tg = torch.where(have.unsqueeze(-1),
                             tw.gather(1, tok.unsqueeze(-1).expand(-1, -1, self.tag_dim)),
                             tab_t.gather(1, jg.expand(-1, -1, self.tag_dim)))
            # 块内无写入时读的是继承表；此时 have=False 但不能把读出乘掉，
            # 否则跨块续跑会整段丢掉前一块建立的绑定。有效判据须含继承槽。
            valid = have | (tab_t.gather(1, jg.expand(-1, -1, self.tag_dim))
                            .abs().sum(-1) > 0)
            outs.append(rd * (self._check(tag, tg) * valid.to(rd.dtype)).unsqueeze(-1))
        finf = cm[:, :, -1]
        wr = torch.isfinite(finf) & (finf > 0)
        ftok = ((finf.masked_fill(~wr, 1.0).long() - 1) // P).clamp(min=0)
        nv = z.gather(1, ftok.unsqueeze(-1).expand(-1, -1, cd))
        nt = tw.gather(1, ftok.unsqueeze(-1).expand(-1, -1, self.tag_dim))
        wr = wr.unsqueeze(-1)
        tab_v, tab_t = torch.where(wr, nv, tab_v), torch.where(wr, nt, tab_t)
        prev = torch.cat([z[:, -1:], tag[:, -1:]], dim=-1)
        newtab = torch.cat([torch.cat([tab_v, tab_t], -1), prev], dim=1)
        o = torch.stack(outs, 0).sum(0) / math.sqrt(P)
        o = self.read_scale.to(o.dtype) * self.out_proj(o)
        return torch.sigmoid(self.gate).to(o.dtype) * o, newtab.detach().to(
            state.dtype if state is not None else torch.float32)

    # -- 流式（先全读后全写，写入键用前驱）--------------------------------
    def step(self, h_t: torch.Tensor, state: Table) -> Tuple[torch.Tensor, Table]:
        B = h_t.shape[0]
        P, cd = self.n_probes, self.code_dim
        z = self.vals(h_t)
        j, tag = self.codes(z)
        # 递推状态恒为 fp32；低精度计算时先取同 dtype 的计算副本，
        # 避免 fp32 表值 → bf16 out_proj 的 dtype 冲突，写回仍保 fp32。
        work = state.to(h_t.dtype)
        tab_v, tab_t, prev_z, prev_t = self._vt(work, cd)
        jw, tw = self.codes(prev_z)
        beta = None
        if self.write_gate:
            beta = self._hard_gate(torch.sigmoid(self.wgate(
                torch.cat([prev_z, z], dim=-1)).squeeze(-1))).squeeze(1)  # (B,)
        ar = torch.arange(B, device=h_t.device)
        parts, gates = [], []
        for p in range(P):
            jp = j[:, 0, p]
            rv = tab_v[ar, jp]
            rt = tab_t[ar, jp]
            parts.append(rv * self._check(tag[:, 0], rt).unsqueeze(-1))
            if self.guard:
                g = torch.sigmoid(self.guard_gain * self._sim(tw[:, 0], rt))
                empty = (rt.abs().sum(-1) <= 0).to(g.dtype)
                gates.append(self._hard_gate(torch.maximum(g, empty)))
            else:
                gates.append(None)
        for p in range(P):
            idx = jw[:, 0, p].view(B, 1, 1)
            if self.first_write:
                # 必须用「当前已更新的表」判空：同一 token 的两个探针可能
                # 落到同一桶，若沿用读出阶段捕获的 rt，第二次写入会覆盖
                # 第一次，与整段 cummin 的「最早事件」语义不一致。
                rt_now = tab_t[ar, jw[:, 0, p]]
                empty = (rt_now.abs().sum(-1) <= 0).to(z.dtype).view(B, 1, 1)
                onehot = torch.zeros(B, self.n_slots, 1, device=h_t.device, dtype=z.dtype)
                onehot.scatter_(1, idx, 1.0)
                w = onehot * empty
                tab_v = (1 - w) * tab_v + w * z
                tab_t = (1 - w) * tab_t + w * tw
            elif beta is not None:
                m = beta.view(B, 1, 1).to(z.dtype)
                onehot = torch.zeros(B, self.n_slots, 1, device=h_t.device, dtype=z.dtype)
                onehot.scatter_(1, idx, 1.0)
                w = onehot * m
                tab_v = (1 - w) * tab_v + w * z
                tab_t = (1 - w) * tab_t + w * tw
            elif gates[p] is not None:
                m = gates[p].view(B, 1, 1).to(z.dtype)
                # 硬门：只在 accept 时覆写；用逐桶 onehot 实现 out-of-place
                onehot = torch.zeros(B, self.n_slots, 1, device=h_t.device, dtype=z.dtype)
                onehot.scatter_(1, idx, 1.0)
                w = onehot * m
                tab_v = (1 - w) * tab_v + w * z
                tab_t = (1 - w) * tab_t + w * tw
            else:
                tab_v = tab_v.scatter(1, idx.expand(B, 1, cd), z)
                tab_t = tab_t.scatter(1, idx.expand(B, 1, self.tag_dim), tw)
        prev = torch.cat([z, tag], dim=-1)
        tab = torch.cat([torch.cat([tab_v, tab_t], -1), prev], dim=1).to(state.dtype)
        o = torch.stack(parts, 0).sum(0) / math.sqrt(P)
        o = self.read_scale.to(o.dtype) * self.out_proj(o)
        return torch.sigmoid(self.gate).to(o.dtype) * o.unsqueeze(1), tab


# ===========================================================================
# 新模块 2：挂 SGC 钩子（只用框架公开接口，不抄 cad/bsgc 代码）
# ===========================================================================
class HashAddressedSGC(SpectralGlobalConv):
    def __init__(self, dim: int, n_slots: int = 64, tag_dim: int = 16,
                 n_probes: int = 2, learn_hash: bool = False,
                 code_dim: int = 64, guard: bool = False, ste_hash: bool = True,
                 frozen_code: bool = False, frozen_tag: bool = False,
                 check_gain: float = 4.0, check_bias: float = 0.0,
                 n_bits: int = 12, write_gate: bool = False,
                 first_write: bool = False,
                 hash_seed: int = 0, **kwargs: Any) -> None:
        super().__init__(dim=dim, **kwargs)
        self.mem = HashAddressedMemory(dim=dim, n_slots=n_slots, tag_dim=tag_dim,
                                       n_probes=n_probes, seed=hash_seed,
                                       code_dim=code_dim, guard=guard,
                                       ste_hash=ste_hash, learn_hash=learn_hash,
                                       frozen_code=frozen_code, frozen_tag=frozen_tag,
                                       check_gain=check_gain,
                                       check_bias=check_bias, n_bits=n_bits,
                                       write_gate=write_gate,
                                       first_write=first_write)
        self.base_scale = nn.Parameter(torch.tensor(0.1))
        self.content_scale = nn.Parameter(torch.tensor(1.0))

    def _scale_base(self, y):
        return y * self.base_scale.to(y.dtype)

    def _content_residual(self, res, content):
        return res if content is None else \
            res + self.content_scale.to(res.dtype) * content.to(res.dtype)

    def _content_branch(self, h):
        o, _ = self.mem.forward(h)
        return o.to(h.dtype)

    def _content_chunk(self, h, state):
        s = state.content_state if state is not None else None
        return self.mem.chunk_forward(h, s)

    def _content_step(self, h, state):
        s = state.content_state
        if s is None:
            s = self.mem.init_state(h.shape[0], h.device, torch.float32)
        return self.mem.step(h, s)

    def init_state(self, batch, device, dtype):
        st = super().init_state(batch, device, dtype)
        st.content_state = self.mem.init_state(batch, device, torch.float32)
        return st

    def streaming_state_bytes(self, batch, dtype=torch.float32):
        return super().streaming_state_bytes(batch, dtype) + \
            self.mem.state_bytes(batch, dtype)


