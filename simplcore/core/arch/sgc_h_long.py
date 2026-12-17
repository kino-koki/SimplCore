# -*- coding: utf-8 -*-
"""长上下文主干 ``sgc-h-long`` 的 torch 实现（SGC 原生，opt-in）。

机制（与 ``scripts/longctx_sgc_bench.py`` 的 ``CollisionAwareHashArm`` 逐条对应）
----------------------------------------------------------------------------
1. **严格逐槽校验门**：tag 单位化后 ``sigmoid(gain*(dot/sqrt(td) - 0.5/sqrt(td)))``，
   gain=12。云端默认 ``check_bias=0`` 会让碰撞槽以约 0.64 半幅放行；带基线后
   同向≈0.89、正交≈0.11，长上下文的信噪比不再随 filler 数退化。
2. **高频碰撞槽选择性淘汰**：每槽一个 ``freq`` 标量（与 L 无关）。写入时
   - 空槽 ⇒ 写入；
   - 同 key 复现（校验门 > 0.5）⇒ 只加固 freq，不动值；
   - 不同 key 碰撞 且 freq ≥ θ ⇒ **替换**（高频 ⇒ 疑似 filler 绑定）；
   - 否则丢弃。
   稀有真绑定（freq=1）永不淘汰，表永远可写，破除 insert-if-absent 的表满饱和。
   这与仓库预注册证伪的「last-occurrence 无差别覆写」是不同机制：只在严格校验门
   判定为碰撞、且槽频次达阈值时替换。对照台实测相对 sgc-h 显著为正。
3. **谱卷积融合**：哈希读出经 ``out_proj`` 后由 ``_content_residual`` 注入 SGC 主干，
   主干二阶 IIR 与 FFT/IIR 对偶原样保留；未命中时天然退回纯 SGC。

约束：无 Q/K/V 三投影、无 softmax 打分矩阵、无跨槽归一化权重、无 RoPE / 位置表、
无随 L 增长的 KV。状态 = 哈希 (B,S,c+t) + occ/freq (B,2S) + 前驱码 (B,P+td)，
**全部与 L 无关**。整段 / chunk / step 三形式由「forward 即反复 step」构造保证对偶。

注意：本环境无 torch，本模块只经语法编译、AST 纯度标识符与注册表一致性静态核对，
未在有 torch 的机器上实跑三形式对偶与梯度检查；实证结论见
``docs/SGC_H_LONGCONTEXT_REPORT.md``（纯 numpy 对照台）。
"""
# purity: sgc-native
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hsgc import HashAddressedSGC

__all__ = ["LongContextHashMemory", "LongContextHashSGC"]

Table = Dict[str, torch.Tensor]


# SGC 阻尼振荡基的实极点退化组（θ=0）：ρ 常数 ⇒ LTI，非输入依赖 selective SSM。
# 0.0 = 逐通道瞬时项；其余为三个固定衰减实极点。由 pole_bank_gain 旋钮启用。
POLE_BANK = (0.0, 0.5, 0.9, 0.99)


class LongContextHashMemory(nn.Module):
    """定容哈希表 + 严格校验门 + 高频碰撞槽选择性淘汰。"""

    def __init__(self, dim: int, n_slots: int = 128, tag_dim: int = 16,
                 code_dim: int = 16, n_probes: int = 2, n_bits: int = 12,
                 seed: int = 0, check_gain: float = 12.0,
                 theta: float = 2.0, local_read_k: int = 0,
                 local_read_decay: float = 0.5,
                 local_read_gain: float = 0.0,
                 pole_bank_gain: float = 0.0) -> None:
        super().__init__()
        if n_slots & (n_slots - 1):
            raise ValueError("n_slots must be a power of two")
        self.dim, self.n_slots = int(dim), int(n_slots)
        self.cd, self.td = int(code_dim), int(tag_dim)
        self.P, self.n_bits = int(n_probes), int(n_bits)
        self.gain, self.theta = float(check_gain), float(theta)
        self.check_bias = 0.5 / math.sqrt(self.td)
        # SGC 原生短程深度因果卷积读出：固定小窗口、确定性加权，状态 K·D 与 L 无关
        self.local_read_k = int(local_read_k)
        self.local_read_decay = float(local_read_decay)
        self.local_read_gain = float(local_read_gain)
        if self.local_read_k:
            w = torch.tensor([self.local_read_decay ** k for k in range(self.local_read_k)])
            self.register_buffer("local_w", (w / w.sum()).float(), persistent=False)
        # 固定实极点基组读出：只读旋钮，0 = 关闭且逐位不变。ρ 常数、无输入依赖
        # 状态转移；状态 K·D 与 L 无关。任务相关：真实语料台启用，召回台取 0。
        self.pole_bank_gain = float(pole_bank_gain)
        if self.pole_bank_gain > 0:
            rho = torch.tensor(POLE_BANK)
            self.register_buffer("pole_rho", rho.float(), persistent=False)
            w = (torch.arange(len(POLE_BANK)).float() + 1.0) ** -0.5
            self.register_buffer("pole_w", (w / w.sum()).float(), persistent=False)
        g = torch.Generator().manual_seed(seed)
        P = torch.randn(self.P, self.n_bits, self.cd, generator=g)
        self.register_buffer("probe", F.normalize(P, dim=-1))   # 冻结 LSH
        self.register_buffer("pw", (1 << torch.arange(self.n_bits, dtype=torch.int64)).float())
        q, _ = torch.linalg.qr(torch.randn(dim, self.cd, generator=g))
        self.register_buffer("val_proj", q.T.contiguous())       # 冻结正交压缩码
        self.tag_proj = nn.Linear(self.cd, self.td, bias=False)
        self.out_proj = nn.Linear(self.cd, dim, bias=False)
        nn.init.normal_(self.out_proj.weight, std=1.0 / math.sqrt(self.cd))

    # -- 编码 --------------------------------------------------------------
    def codes(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x: (B,D) -> (桶号 (B,P), 单位 tag (B,td), 码 (B,cd))。"""
        z = x @ self.val_proj.T                                  # (B,cd)
        proj = torch.einsum("pnc,bc->bpn", self.probe, z)        # (B,P,n_bits)
        bits = (proj > 0).to(self.pw.dtype)
        j = ((bits * self.pw).sum(-1).long() % self.n_slots)     # (B,P)
        tag = torch.tanh(self.tag_proj(z))
        tag = F.normalize(tag, dim=-1)
        return j, tag, z

    @torch.no_grad()
    def check(self, tag_q: torch.Tensor, tag_s: torch.Tensor) -> torch.Tensor:
        """逐槽标量门；与官方 _check 同形，但强制带 0.5/sqrt(td) 基线。"""
        sim = (tag_q * tag_s).sum(-1) / math.sqrt(self.td)
        return torch.sigmoid(self.gain * (sim - self.check_bias))

    # -- 状态 --------------------------------------------------------------
    def init_state(self, batch: int, device=None, dtype=torch.float32) -> Table:
        v = torch.zeros(batch, self.n_slots, self.cd, device=device, dtype=dtype)
        t = torch.zeros(batch, self.n_slots, self.td, device=device, dtype=dtype)
        return {"v": v, "t": t,
                "occ": torch.zeros(batch, self.n_slots, device=device, dtype=torch.bool),
                "freq": torch.zeros(batch, self.n_slots, device=device, dtype=dtype),
                "pj": torch.zeros(batch, self.P, device=device, dtype=torch.long),
                "pt": torch.zeros(batch, self.td, device=device, dtype=dtype),
                "lbuf": (torch.zeros(batch, self.local_read_k, self.dim, device=device,
                                     dtype=dtype) if self.local_read_k else None),
                "pb": (torch.zeros(batch, len(POLE_BANK), self.dim, device=device,
                                   dtype=dtype) if self.pole_bank_gain > 0 else None)}

    def state_bytes(self, batch: int = 1, dtype=torch.float32) -> int:
        it = torch.empty(0, dtype=dtype).element_size()
        return int(batch * (self.n_slots * (self.cd + self.td)
                            + 2 * self.n_slots + self.td
                            + self.local_read_k * self.dim
                            + (len(POLE_BANK) * self.dim if self.pole_bank_gain > 0 else 0)) * it)

    # -- 单步（整段 / chunk / step 共用的唯一实现）-------------------------
    def step(self, x: torch.Tensor, st: Table) -> Tuple[torch.Tensor, Table]:
        B = x.shape[0]
        j, tag, z = self.codes(x)
        v, t, occ, freq = st["v"], st["t"], st["occ"], st["freq"]
        # 读：多探针 gather + 逐槽校验门（无跨槽归一化权重）
        outs = torch.zeros(B, self.cd, device=x.device, dtype=v.dtype)
        hits = []
        for p in range(self.P):
            jj = j[:, p]                                        # (B,)
            chk = self.check(tag, t[torch.arange(B, device=x.device), jj])
            chk = chk * occ[torch.arange(B, device=x.device), jj].to(chk.dtype)
            hits.append(chk)
            outs = outs + chk.unsqueeze(-1) * v[torch.arange(B, device=x.device), jj]
        nhit = torch.stack([(h > 0.5).to(outs.dtype) for h in hits], 0).sum(0)
        rd = outs / nhit.clamp(min=1.0).unsqueeze(-1)
        o = self.out_proj(rd)
        # 写：键取前驱码桶号；精确绑定永不覆写
        idx = torch.arange(B, device=x.device)
        nv, nt, nocc, nfreq = v, t, occ, freq
        for p in range(self.P):
            jj = st["pj"][:, p]
            same = self.check(st["pt"], nt[idx, jj]) > 0.5
            empty = ~nocc[idx, jj]
            hi = nfreq[idx, jj] >= self.theta
            replace = empty | ((~same) & hi)
            keep = (~replace) & same
            nv = nv.clone(); nt = nt.clone(); nocc = nocc.clone(); nfreq = nfreq.clone()
            nv[idx, jj] = torch.where(replace.unsqueeze(-1), z, nv[idx, jj])
            nt[idx, jj] = torch.where(replace.unsqueeze(-1), st["pt"], nt[idx, jj])
            nocc[idx, jj] = nocc[idx, jj] | replace
            nfreq[idx, jj] = torch.where(replace, torch.ones_like(nfreq[idx, jj]),
                                        nfreq[idx, jj] + torch.ones_like(nfreq[idx, jj]))
        # SGC 原生固定实极点基组读出：pb_i = ρ_i·pb_i + (1-ρ_i)·x，ρ_i 常数 ⇒ LTI。
        # 无输入依赖状态转移、无打分 / 归一化；状态 K·D 与 L 无关。
        if self.pole_bank_gain > 0:
            pb = st["pb"]
            npb = (self.pole_rho.view(1, -1, 1) * pb
                   + (1.0 - self.pole_rho.view(1, -1, 1)) * x.unsqueeze(1))
            o = o + self.pole_bank_gain * (npb * self.pole_w.view(1, -1, 1)).sum(1)
        else:
            npb = None
        # SGC 原生局部卷积读出（确定性加权，无打分 / 无归一化）
        if self.local_read_k:
            buf = st["lbuf"]
            r_local = (buf * self.local_w.view(1, -1, 1)).sum(1)
            nbuf = torch.roll(buf, 1, dims=1)
            nbuf[:, 0] = x
            o = o + self.local_read_gain * r_local
        else:
            nbuf = None
        return o, {"v": nv, "t": nt, "occ": nocc, "freq": nfreq,
                   "pj": j, "pt": tag, "lbuf": nbuf, "pb": npb}

    # -- 三形式：forward 即反复 step（构造性对偶）-------------------------
    def forward(self, h: torch.Tensor, state: Optional[Table] = None
                ) -> Tuple[torch.Tensor, Table]:
        B, L, _ = h.shape
        st = state if state is not None else self.init_state(B, h.device, torch.float32)
        outs = []
        for t in range(L):
            o, st = self.step(h[:, t], st)
            outs.append(o)
        return torch.stack(outs, 1), st

    chunk_forward = forward

class LongContextHashSGC(HashAddressedSGC):
    """唯一主名 ``mixer="sgc"`` 的长上下文本干实现（``sgc_h_long_enabled=true``）。

    把哈希定容表作为谱卷积共存的本干调制源；``mixer="sgc-h-long"`` 仅是
    指向本类的兼容别名，不再是独立机制名。全部改动仍为 SGC 原生组件。
    """

    def __init__(self, dim: int, *, check_gain: float = 12.0,
                 collision_theta: float = 2.0, n_probes: int = 2,
                 sgc_blend: float = 0.0, local_read_k: int = 0,
                 local_read_decay: float = 0.5, local_read_gain: float = 0.0,
                 pole_bank_gain: float = 0.0,
                 scale_groups: int = 4,
                 hit_modulation: float = 1.0, hash_alpha: float = 0.0,
                 **kwargs: Any) -> None:
        tag_dim = int(kwargs.get("tag_dim", 16))
        n_slots = int(kwargs.get("n_slots", 128))
        code_dim = int(kwargs.get("code_dim", 16))
        seed = int(kwargs.pop("hash_seed", 0))
        super().__init__(dim=dim, n_probes=n_probes,
                         check_gain=check_gain,
                         check_bias=0.5 / math.sqrt(tag_dim), **kwargs)
        self.mem = LongContextHashMemory(
            dim=dim, n_slots=n_slots, tag_dim=tag_dim, code_dim=code_dim,
            n_probes=n_probes, seed=seed,
            check_gain=check_gain, theta=collision_theta,
            local_read_k=local_read_k, local_read_decay=local_read_decay,
            local_read_gain=local_read_gain, pole_bank_gain=pole_bank_gain)
        self.sgc_blend = float(sgc_blend)
        # 兼容早期旋钮名（实验期登记，不参与当前实现）
        self.scale_groups = int(scale_groups)
        self.hit_modulation = float(hit_modulation)
        self.hash_alpha = float(hash_alpha)
        with torch.no_grad():
            # 与 numpy 对照台 r = r_hash + sgc_blend * r_sgc 同构：
            # _content_residual 把哈希读出加到谱态残差上，故 content_scale=1、
            # base_scale=sgc_blend 即谱态兜底幅度（0 = 纯哈希主干）。
            self.base_scale.fill_(self.sgc_blend)
            self.content_scale.fill_(1.0)

